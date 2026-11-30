# -*- coding: utf-8 -*-
"""
翻译 Pipeline：OCR → 清洗/排序/过滤 → 翻译 → 擦除 + 绘制中文 → 保存 JPG
"""
import os
import time
import traceback
import logging

logger = logging.getLogger(__name__)

# 进度阶段定义
PROGRESS_OCR_DET = 10
PROGRESS_OCR_REC = 20
PROGRESS_CLEAN = 30
PROGRESS_TRANSLATE = 60
PROGRESS_ERASE = 75
PROGRESS_DRAW = 85
PROGRESS_SAVE = 95
PROGRESS_DONE = 100


def _translate_resilient(translator, texts, task_id=""):
    """分块翻译；失败时二分重试，最终只回退失败的单行。"""
    if not texts:
        return []

    chunk_size = max(1, int(os.environ.get("TRANSLATE_CHUNK_SIZE", "64")))

    def translate_part(part):
        try:
            result = translator.translate(part, context={"task_id": task_id})
            if len(result) != len(part):
                raise RuntimeError(
                    f"翻译返回数量不一致: input={len(part)} output={len(result)}"
                )
            return result
        except Exception as exc:
            if len(part) == 1:
                logger.error(
                    "[%s] 单行翻译失败，保留原文: %r (%s)",
                    task_id, part[0], exc,
                )
                return [part[0]]
            middle = len(part) // 2
            logger.warning(
                "[%s] %d 行批量翻译失败，拆分为 %d+%d 重试: %s",
                task_id, len(part), middle, len(part) - middle, exc,
            )
            return translate_part(part[:middle]) + translate_part(part[middle:])

    translated = []
    for start in range(0, len(texts), chunk_size):
        translated.extend(translate_part(texts[start:start + chunk_size]))
    return translated


def run_pipeline_async(task_id: str, input_path: str, output_path: str, store):
    """
    后台线程执行的真实翻译 pipeline。

    流程：
    OCR → block 清洗 + 阅读顺序排序 + 主体过滤
    → 批量翻译（带术语表）
    → 擦除原文 → 原 bbox 绘制中文
    → 保存 JPG
    → 更新 task_store
    """
    timing = {}
    t_start = time.time()

    try:
        # ---- 1. OCR ----
        store.update_field(task_id, progress=PROGRESS_OCR_DET)
        from menu_translate.ocr_paddle import run_ocr
        blocks = run_ocr(input_path)
        store.update_field(task_id, progress=PROGRESS_OCR_REC)
        timing['ocr_ms'] = int((time.time() - t_start) * 1000)

        # OCR 失败（无识别结果）也继续处理，但记录警告
        if not blocks:
            logger.warning(f"[{task_id}] OCR 未识别到任何文本块")
            # 直接复制原图作为输出
            from PIL import Image
            img = Image.open(input_path)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            img.save(output_path, 'JPEG', quality=95)
            store.save(task_id, {
                "status": "completed",
                "progress": PROGRESS_DONE,
                "finished": True,
                "original_text": [],
                "translated_text": [],
                "error": "",
            })
            return

        # ---- 2. 清洗 + 排序 + 逐行价格拆分 + 过滤 ----
        from menu_translate.utils import (
            sort_blocks_reading_order, should_skip_translation,
            merge_paragraph_blocks,
        )

        # 2.1 排序
        blocks = sort_blocks_reading_order(blocks)

        # 2.2 v3.0 默认逐行。仅显式 MERGE_PARAGRAPHS=1 时保留旧实验路径。
        blocks = merge_paragraph_blocks(blocks)

        # 2.3 拆出高置信度行尾价格，渲染时保留价格原像素。
        from menu_translate.price_preserve import attach_price_regions
        for b in blocks:
            attach_price_regions(b)

        # 2.4 过滤：基于去掉价格后的正文决定是否翻译。
        for b in blocks:
            b['should_translate'] = not b.get('price_only', False) and not should_skip_translation(
                b.get('translation_text', b['text'])
            )

        store.update_field(task_id, progress=PROGRESS_CLEAN)

        original_text = [b['text'] for b in blocks]
        texts_to_translate = [
            b.get('translation_text', b['text'])
            for b in blocks if b['should_translate']
        ]

        logger.info(f"[{task_id}] 总 block: {len(blocks)}, 需翻译: {len(texts_to_translate)}, 跳过: {len(blocks) - len(texts_to_translate)}")

        # DEBUG: 打印所有 OCR 结果（方便排查 badcase）
        # 单次日志调用输出完整 dump：密集菜单 200+ 块时逐条 logger.info 有可观开销
        logger.info("\n".join(
            f"[{task_id}] OCR[{i}] conf={b['confidence']:.3f} skip={not b['should_translate']} | {b['text']!r}"
            for i, b in enumerate(blocks)
        ))
        # RAG 命中率在 translator 中统计（避免重复计算模糊匹配）

        # ---- 3. 翻译 ----
        translated_texts = []
        if texts_to_translate:
            t_trans_start = time.time()
            try:
                # 与 warmup.py 保持同一 TRANSLATOR 分发逻辑：
                # warmup 已按环境变量预加载对应引擎，pipeline 必须拿同一个实例，
                # 否则会二次加载另一个模型导致显存叠加 OOM（v2.1 生产事故：
                # warmup 载了 Qwen14B 16GB，pipeline 又载 Hy-MT2 → 仅剩 1.49GB）
                translator_name = os.environ.get("TRANSLATOR", "hymt2")
                if translator_name == "qwen14b":
                    from menu_translate.translator_qwen14b import get_translator as get_qwen
                elif translator_name == "qwen30b":
                    from menu_translate.translator_qwen30b import get_translator as get_qwen
                else:
                    from menu_translate.translator_hymt2 import get_translator as get_qwen
                translator = get_qwen()
                translated_texts = _translate_resilient(
                    translator, texts_to_translate, task_id=task_id
                )
                timing['translate_ms'] = int((time.time() - t_trans_start) * 1000)
            except Exception as e:
                logger.error(f"[{task_id}] 翻译失败: {e}")
                traceback.print_exc()
                _mark_failed(store, task_id, f"翻译模型加载或执行失败: {str(e)}")
                return
        else:
            logger.info(f"[{task_id}] 无需翻译，直接保留原图")

        store.update_field(task_id, progress=PROGRESS_TRANSLATE)

        # ---- 3.5 后处理：OCR噪点恢复逐行正文 ----
        trans_idx = 0
        for i, b in enumerate(blocks):
            if b['should_translate'] and trans_idx < len(translated_texts):
                t = translated_texts[trans_idx]
                if '[OCR噪点]' in t or '[OCR错误]' in t:
                    translated_texts[trans_idx] = b.get('translation_text', b['text'])
                    logger.info(f"[{task_id}] OCR噪点: {b['text']!r} → 保留原文")
                trans_idx += 1

        # DEBUG: 打印翻译结果对照（方便排查 badcase），单次日志调用
        trans_idx = 0
        trans_lines = []
        for i, b in enumerate(blocks):
            if b['should_translate'] and trans_idx < len(translated_texts):
                trans_lines.append(f"[{task_id}] TRANS[{i}] {b['text']!r} → {translated_texts[trans_idx]!r}")
                trans_idx += 1
        logger.info("\n".join(trans_lines))

        # ---- 4. 图片重绘：擦除 + 绘制中文 ----
        from menu_translate.render import render_translated_image
        store.update_field(task_id, progress=PROGRESS_ERASE)

        try:
            t_render_start = time.time()
            render_translated_image(
                input_path=input_path,
                output_path=output_path,
                blocks=blocks,
                translated_texts=translated_texts
            )
            timing['render_ms'] = int((time.time() - t_render_start) * 1000)
        except Exception as e:
            logger.error(f"[{task_id}] 图片渲染失败: {e}")
            traceback.print_exc()
            _mark_failed(store, task_id, f"图片渲染失败: {str(e)}")
            return

        store.update_field(task_id, progress=PROGRESS_SAVE)

        # ---- 5. 完成任务 ----
        # final_translated_text 按 block 顺序还原（含不翻译的原文）
        from menu_translate.price_preserve import compose_translated_line
        final_original = []
        final_translated = []
        trans_idx = 0
        for b in blocks:
            final_original.append(b['text'])
            if b.get('should_translate', True) and trans_idx < len(translated_texts):
                final_translated.append(
                    compose_translated_line(b, translated_texts[trans_idx])
                )
                trans_idx += 1
            else:
                final_translated.append(b['text'])

        # 先读取现有任务数据，增量更新以保留 output_path 等字段
        task_data = store.get(task_id) or {}
        task_data.update({
            "status": "completed",
            "progress": PROGRESS_DONE,
            "finished": True,
            "original_text": final_original,
            "translated_text": final_translated,
            "error": "",
        })
        store.save(task_id, task_data)
        timing['total_ms'] = int((time.time() - t_start) * 1000)
        logger.info(f"[{task_id}] 翻译完成，总耗时: {timing['total_ms']}ms, timing={timing}")

        # v1.9: 任务结束主动 GC —— 线上 1_21 渲染期 SIGKILL（RAM OOM），
        # 及时回收大图数组/PIL 对象，压低常驻水位
        import gc
        gc.collect()

    except Exception as e:
        logger.error(f"[{task_id}] Pipeline 异常: {e}")
        traceback.print_exc()
        _mark_failed(store, task_id, f"Pipeline 异常: {str(e)}")


def _mark_failed(store, task_id: str, error_msg: str):
    store.save(task_id, {
        "status": "failed",
        "progress": PROGRESS_DONE,
        "finished": True,
        "results": {},
        "error": error_msg,
    })
