# -*- coding: utf-8 -*-
"""Gunicorn 配置 — worker 启动后预加载模型"""

import logging
import os

logger = logging.getLogger(__name__)


def post_worker_init(worker):
    """在 worker 进程启动后预加载模型（GPU 上下文有效）"""
    logger.info(f"Worker {worker.pid} 启动，开始预加载模型...")
    try:
        from menu_translate.warmup import warmup
        warmup()
        logger.info(f"Worker {worker.pid} 模型预加载完成")
        # 标记预热已完成，防止 pipeline 重复初始化
        os.environ['_WARMUP_DONE'] = '1'
    except Exception as e:
        try:
            from menu_translate.warmup import _set_warmup_state
            _set_warmup_state(started=True, ready=False, error=str(e))
        except Exception:
            pass
        logger.error(f"Worker {worker.pid} 模型预加载失败: {e}")
        import traceback
        traceback.print_exc()
