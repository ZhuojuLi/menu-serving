# -*- coding: utf-8 -*-
"""后台任务队列 — 单 worker 串行处理，防止 GPU 争抢和 OOM"""

import queue
import threading
import logging

logger = logging.getLogger(__name__)

_task_queue = queue.Queue()
_worker_started = False
_lock = threading.Lock()


def _worker():
    """单线程 worker，逐个处理队列中的任务"""
    while True:
        try:
            task_fn = _task_queue.get()
            if task_fn is None:
                # shutdown signal
                logger.info("任务队列收到 shutdown 信号")
                break
            task_fn()
        except Exception as e:
            logger.error(f"任务执行异常: {e}")
            import traceback
            traceback.print_exc()
        finally:
            _task_queue.task_done()


def start_worker():
    """启动后台任务 worker（仅一次）"""
    global _worker_started
    with _lock:
        if _worker_started:
            return
        t = threading.Thread(target=_worker, daemon=True, name="menu-translate-worker")
        t.start()
        _worker_started = True
        logger.info("后台任务 worker 已启动")


def enqueue(task_fn, task_label: str = ""):
    """
    将任务放入队列，由 worker 线程串行执行。

    Args:
        task_fn: 无参数的可调用对象
        task_label: 任务标签（用于日志）
    """
    start_worker()
    qsize = _task_queue.qsize()
    if qsize > 0:
        logger.info(f"队列中有 {qsize} 个任务，新任务 {task_label} 已入队")
    _task_queue.put(task_fn)


def queue_size() -> int:
    """当前队列长度"""
    return _task_queue.qsize()
