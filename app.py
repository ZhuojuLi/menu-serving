#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""菜单翻译服务 - Flask 入口

接口对标评测系统 starting-kit 规范，内部采用 module 化拆分。
"""
import os
import sys
import time
import json
import logging
from pathlib import Path
from io import BytesIO

# 日志配置（确保 Docker/gunicorn worker 中可见）
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s %(name)s: %(message)s',
    datefmt='%H:%M:%S',
    force=True,
)

from flask import Flask, request, jsonify, send_file, Response

# UTF-8 强制覆盖
if sys.version_info[0] >= 3:
    import io as _io
    sys.stdout = _io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    sys.stderr = _io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False
app.config['JSONIFY_MIMETYPE'] = 'application/json; charset=utf-8'

# === 路径常量 ===
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / 'data'
UPLOAD_DIR = DATA_DIR / 'uploads'
OUTPUT_DIR = DATA_DIR / 'outputs'
TASK_DIR = DATA_DIR / 'tasks'

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TASK_DIR.mkdir(parents=True, exist_ok=True)

# === 导入内部模块 (运行时延迟 import，避免模型初始化阻塞 import) ===
# pipeline / task_store / utils 在第一次请求/线程中才初始化模型


def json_response(data, status_code=200):
    """统一 JSON 响应，ensure_ascii=False"""
    return Response(
        json.dumps(data, ensure_ascii=False, indent=2),
        status=status_code,
        mimetype='application/json; charset=utf-8'
    )


def sanitize_filename(filename: str) -> str:
    """提取 basename 并去掉扩展名作为 task_id"""
    filename = os.path.basename(filename)
    # 去掉常见图片扩展名
    for ext in ['.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif']:
        if filename.lower().endswith(ext):
            filename = filename[:-len(ext)]
            break
    # 只保留字母数字下划线横线点，防止路径注入
    import re
    filename = re.sub(r'[^\w\-\.]', '_', filename)
    return filename


@app.route('/ready', methods=['GET'])
def ready():
    """只有当前 worker 的 OCR/翻译模型完成预热后才报告就绪。"""
    try:
        from menu_translate.warmup import get_warmup_status
        status = get_warmup_status()
    except Exception as exc:
        logging.getLogger(__name__).error("读取预热状态失败: %s", exc)
        return Response("False", status=503, mimetype="text/plain")
    if status.get("ready"):
        return Response("True", status=200, mimetype="text/plain")
    return Response("False", status=503, mimetype="text/plain")


@app.route('/menu_translate/upload', methods=['POST'])
def upload():
    """上传图片并启动异步翻译任务"""
    try:
        # 1. 校验参数
        if 'file' not in request.files:
            return json_response({
                "success": False,
                "message": "缺少 file 字段"
            }, 400)

        file = request.files['file']
        if file.filename == '':
            return json_response({
                "success": False,
                "message": "file 为空"
            }, 400)

        filename = request.form.get('filename', '')
        if not filename:
            return json_response({
                "success": False,
                "message": "缺少 filename 字段"
            }, 400)

        task_id = sanitize_filename(filename)
        input_path = UPLOAD_DIR / f"{task_id}.jpg"

        # 2. 保存原图（统一转为 RGB JPG）
        from PIL import Image
        img = Image.open(file.stream)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        img.save(input_path, 'JPEG', quality=95)

        # 3. 创建任务状态
        output_path = OUTPUT_DIR / f"{task_id}_translated.jpg"
        task_data = {
            "filename": task_id,
            "status": "processing",
            "progress": 0,
            "finished": False,
            "original_text": [],
            "translated_text": [],
            "input_path": str(input_path),
            "output_path": str(output_path),
            "error": "",
            "created_at": int(time.time()),
            "updated_at": int(time.time())
        }

        from menu_translate.task_store import TaskStore
        store = TaskStore(str(TASK_DIR))
        store.save(task_id, task_data)

        # 4. 入队后台任务（单 worker 串行处理，防止 GPU 争抢）
        from menu_translate.pipeline import run_pipeline_async
        from menu_translate.task_queue import enqueue
        enqueue(
            lambda: run_pipeline_async(task_id, str(input_path), str(output_path), store),
            task_label=task_id,
        )

        return json_response({
            "success": True,
            "message": "图片上传成功，翻译任务已启动",
            "filename": task_id
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return json_response({
            "success": False,
            "message": f"上传失败: {str(e)}"
        }, 500)


@app.route('/menu_translate/progress', methods=['GET'])
def progress():
    """查询任务进度"""
    filename = request.args.get('filename', '')
    if not filename:
        return json_response({
            "success": False,
            "message": "缺少 filename 参数"
        }, 400)

    task_id = sanitize_filename(filename)

    from menu_translate.task_store import TaskStore
    store = TaskStore(str(TASK_DIR))
    task = store.get(task_id)

    if task is None:
        return json_response({
            "success": False,
            "message": f"任务不存在: {task_id}"
        }, 404)

    results = {}
    if task.get('finished') and task.get('status') == 'completed':
        results = {
            "original_text": task.get('original_text', []),
            "translated_text": task.get('translated_text', [])
        }

    return json_response({
        "success": True,
        "filename": task_id,
        "status": task.get('status', 'processing'),
        "progress": task.get('progress', 0),
        "finished": task.get('finished', False),
        "results": results,
        "error": task.get('error', '')
    })


@app.route('/menu_translate/download/<filename>', methods=['GET'])
def download(filename):
    """下载翻译后的图片"""
    task_id = sanitize_filename(filename)

    from menu_translate.task_store import TaskStore
    store = TaskStore(str(TASK_DIR))
    task = store.get(task_id)

    if task is None:
        return json_response({
            "success": False,
            "message": f"任务不存在: {task_id}"
        }, 404)

    if task.get('status') != 'completed':
        return json_response({
            "success": False,
            "message": f"翻译尚未完成，当前状态: {task.get('status', 'unknown')}"
        }, 403)

    output_path = task.get('output_path', '')
    if not output_path or not Path(output_path).exists():
        return json_response({
            "success": False,
            "message": "翻译后图片文件不存在"
        }, 404)

    return send_file(
        output_path,
        mimetype="image/jpg",
        as_attachment=False,
        download_name=f"{task_id}_translated.jpg"
    )


if __name__ == '__main__':
    port = int(os.getenv('PORT', '80'))
    app.run(host='0.0.0.0', port=port, debug=False, threaded=True)
