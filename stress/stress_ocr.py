# -*- coding: utf-8 -*-
"""OCR 压测：循环跑混合尺寸图集，复现/验证 ORT arena OOM。

用法（容器内）: python3 /work/stress_ocr.py [rounds]
只跑 OCR（run_ocr），不加载翻译模型 —— arena OOM 是 session 内 3G 上限问题，
与 vLLM 无关，OCR-only 即可复现且迭代快。
"""
import glob
import logging
import os
from pathlib import Path
import sys
import time

logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("stress")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    img_dir = sys.argv[2] if len(sys.argv) > 2 else "/work/imgs2"
    from menu_translate.ocr_paddle import run_ocr

    imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    logger.info(f"压测图集: {len(imgs)} 张 × {rounds} 轮 = {len(imgs)*rounds} 次 run_ocr")

    fails = 0
    t_all = time.time()
    for r in range(rounds):
        for i, p in enumerate(imgs):
            name = os.path.basename(p)
            t0 = time.time()
            try:
                blocks = run_ocr(p)
                logger.info(f"[r{r} {i+1}/{len(imgs)}] {name}: {len(blocks)}块 "
                            f"{int((time.time()-t0)*1000)}ms")
            except Exception as e:
                fails += 1
                logger.error(f"[r{r} {i+1}/{len(imgs)}] {name}: OCR 失败 #{fails}: "
                             f"{type(e).__name__}: {str(e)[:300]}")
    logger.info(f"压测完成: {len(imgs)*rounds} 次, 失败 {fails}, "
                f"总耗时 {time.time()-t_all:.0f}s")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
