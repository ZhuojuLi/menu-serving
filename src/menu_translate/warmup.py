# -*- coding: utf-8 -*-
"""服务启动预热：预加载 OCR 引擎 + 翻译模型 + 字体渲染"""

import os
import sys
import time
import logging
import threading

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)

_state_lock = threading.Lock()
_warmup_state = {
    "started": False,
    "ready": False,
    "error": "模型尚未预热",
    "updated_at": 0.0,
}


def _set_warmup_state(**values):
    with _state_lock:
        _warmup_state.update(values)
        _warmup_state["updated_at"] = time.time()


def get_warmup_status():
    """返回 readiness 使用的进程内模型状态。"""
    with _state_lock:
        return dict(_warmup_state)


def warmup():
    """预加载所有模型并跑一次推理预热

    加载顺序：翻译模型（4.4G 最大分配）必须最先，避免 OCR/embedding
    的分配碎片化显存导致 vLLM 大块连续分配失败。
    """
    t0 = time.time()
    _set_warmup_state(started=True, ready=False, error="模型预热中")

    # 0. torch 必须最先导入（比 onnxruntime 先初始化 CUDA）
    import torch
    logger.info(f"torch CUDA: {torch.cuda.is_available()}")

    # 1. 翻译模型预热 — 必须先加载（最大 GPU 分配，避免显存碎片）
    #    通过 TRANSLATOR 环境变量切换翻译引擎:
    #      TRANSLATOR=qwen14b  → Qwen3-14B-AWQ (~9.3GB, zero-shot)
    #      TRANSLATOR=qwen30b  → Qwen3-30B-A3B-GPTQ-Int4 (~16GB, 20G OOM, 不可用)
    #      TRANSLATOR=hymt2    → Hy-MT2-7B-Menu-v1-AutoRound (~4.4G, 默认)
    translator_name = os.environ.get("TRANSLATOR", "hymt2")
    if translator_name == "qwen14b":
        logger.info("预热翻译模型 (Qwen3-14B-AWQ, ~9.3GB, zero-shot)...")
        from menu_translate.translator_qwen14b import get_translator
    elif translator_name == "qwen30b":
        logger.info("预热翻译模型 (Qwen3-30B-A3B-GPTQ-Int4, ~16GB, zero-shot)...")
        from menu_translate.translator_qwen30b import get_translator
    else:
        logger.info("预热翻译模型 (Hy-MT2, 最大分配先加载)...")
        from menu_translate.translator_hymt2 import get_translator
    translator = get_translator()
    t1 = time.time()
    logger.info(f"翻译模型就绪 ({t1 - t0:.1f}s)")

    # 2. 向量检索预热（嵌入模型 ~120MB，在翻译模型后加载）
    logger.info("预热向量检索...")
    try:
        from menu_translate.vector_retriever import get_retriever
        retriever = get_retriever()
        _ = retriever.search("test", top_k=3)
        logger.info(f"向量检索就绪 (FAISS {retriever.index.ntotal if retriever.index else 0} 条)")
    except Exception as e:
        logger.warning(f"向量检索预热失败（将回退到子串匹配）: {e}")

    # 3. OCR 引擎预热（PP-OCRv6 ONNX + 泰语/阿拉伯语回退引擎）
    logger.info("预热 OCR 引擎...")
    from menu_translate.ocr_paddle import _init_engines, _get_fallback_engine, run_ocr
    _init_engines()
    for fb_name in ("thai", "arabic"):
        try:
            _get_fallback_engine(fb_name)
            logger.info(f"回退引擎预热完成: {fb_name}")
        except Exception as e:
            logger.warning(f"回退引擎 {fb_name} 预热失败（可忽略）: {e}")
    t2 = time.time()
    logger.info(f"OCR 引擎就绪 ({t2 - t1:.1f}s)")

    # 3. 字体加载（字体文件一次性读入内存，后续所有字号从 BytesIO 即时生成）
    # v1.9: 预生成常用字号 —— freetype getfont 在线上 CPU 上 ~200ms/个，
    # 密集菜单首图要现加载 ~11 种字号（约 2s），预热后运行期零加载
    logger.info("加载字体文件到内存...")
    from menu_translate.render import get_font
    for _fs in range(8, 65, 2):
        get_font(_fs)
    logger.info("字体就绪 (内存加载, 8-64 全字号预生成)")
    t3 = time.time()
    logger.info(f"字体就绪 ({t3 - t2:.1f}s)")

    # 4. 跑一次端到端推理预热
    warmup_imgs = [
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "menu.png"),
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "warmup_test.jpg"),
        "/app/assets/warmup_test.jpg",
    ]
    warmup_img = None
    for p in warmup_imgs:
        if os.path.exists(p):
            warmup_img = p
            break
    if warmup_img:
        logger.info("端到端推理预热...")
        try:
            blocks = run_ocr(warmup_img)
            texts = [b['text'] for b in blocks if b.get('text', '').strip()]
            if texts:
                _ = translator.translate(texts[:3])
            t4 = time.time()
            logger.info(f"推理预热完成 ({t4 - t3:.1f}s)")
        except Exception as e:
            logger.warning(f"推理预热异常（可忽略）: {e}")
    else:
        logger.info("未找到测试图片，跳过推理预热")
        t4 = t3

    # 5. 预编译 CUDA graphs（多 batch size）
    logger.info("预编译 CUDA graphs（64 条 dummy batch）...")
    try:
        dummy_texts = [
            "Caesar Salad", "Pasta", "Coffee", "Espresso",
            "Soup", "Grilled Fish", "Steak", "Pizza",
            "Ice Cream", "Cake", "Red Wine", "Beer",
            "Bread", "Cheese", "Fruit", "Water",
            "Rice", "Noodles", "Chicken", "Beef",
            "Pork", "Lamb", "Duck", "Tofu",
            "Vegetables", "Egg", "Butter", "Olive Oil",
            "Salt", "Black Pepper", "Sugar", "Honey",
            "Salmon", "Tuna", "Shrimp", "Crab",
            "Lobster", "Oyster", "Mussel", "Clam",
            "Tomato Soup", "Onion Rings", "French Fries", "Mashed Potato",
            "Green Salad", "Coleslaw", "Garlic Bread", "Corn",
            "Bacon", "Sausage", "Ham", "Turkey",
            "Apple Pie", "Pudding", "Chocolate", "Cookie",
            "Lemonade", "Orange Juice", "Milk", "Tea",
            "Whiskey", "Vodka", "Rum", "Gin",
        ]
        _ = translator.translate(dummy_texts)
        t5 = time.time()
        logger.info(f"CUDA graphs 预编译完成 ({t5 - t4:.1f}s)")
    except Exception as e:
        logger.warning(f"CUDA graphs 预编译异常（可忽略）: {e}")

    total = time.time() - t0
    logger.info(f"全部预热完成，总耗时 {total:.1f}s")
    _set_warmup_state(started=True, ready=True, error="")
    return True


if __name__ == '__main__':
    try:
        warmup()
        print("WARMUP_OK")
    except Exception as e:
        _set_warmup_state(started=True, ready=False, error=str(e))
        logger.error(f"预热失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
