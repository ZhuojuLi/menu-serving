# -*- coding: utf-8 -*-
"""E2E 压测驱动：通过 HTTP API 串行上传图片并等待结果，模拟线上行为"""
import sys
import time
import glob
import os
import requests

BASE = sys.argv[1]           # http://ip
IMG_DIR = sys.argv[2]        # 图片目录
LIMIT = int(sys.argv[3]) if len(sys.argv) > 3 else 20

imgs = sorted(glob.glob(os.path.join(IMG_DIR, "*.jpg")) + glob.glob(os.path.join(IMG_DIR, "*.png")))[:LIMIT]
print(f"E2E: {len(imgs)} 张图 → {BASE}")

fails = 0
for i, p in enumerate(imgs):
    name = os.path.basename(p)
    t0 = time.time()
    try:
        with open(p, "rb") as f:
            r = requests.post(f"{BASE}/menu_translate/upload",
                              files={"file": f}, data={"filename": name}, timeout=30)
        assert r.status_code == 200, f"upload {r.status_code}"
        # 轮询进度
        deadline = time.time() + 180
        status = "timeout"
        while time.time() < deadline:
            pr = requests.get(f"{BASE}/menu_translate/progress",
                              params={"filename": name}, timeout=10).json()
            if pr.get("finished"):
                status = pr.get("status", "?")
                break
            time.sleep(1)
        dt = time.time() - t0
        ok = status == "completed"
        if not ok:
            fails += 1
        print(f"[{i+1}/{len(imgs)}] {name}: {status} {dt:.1f}s", flush=True)
    except Exception as e:
        fails += 1
        print(f"[{i+1}/{len(imgs)}] {name}: 异常 {e}", flush=True)

print(f"E2E 完成: {len(imgs)} 张, 失败 {fails}")
sys.exit(1 if fails else 0)
