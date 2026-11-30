# -*- coding: utf-8 -*-
"""轻量 file-backed 任务状态存储

线程安全 + 原子写（先写临时文件再 rename）。
"""
import os
import json
import time
import fcntl
import tempfile
from pathlib import Path
from typing import Optional


class TaskStore:
    """基于文件的任务状态存储器"""

    def __init__(self, task_dir: str):
        self.task_dir = Path(task_dir)
        self.task_dir.mkdir(parents=True, exist_ok=True)
        self._lock_file = self.task_dir / '.store.lock'

    def _task_path(self, task_id: str) -> Path:
        return self.task_dir / f"{task_id}.json"

    def _atomic_write(self, path: Path, data: dict):
        """原子写：先写临时文件，再 rename"""
        tmp_path = path.with_suffix('.tmp')
        with open(tmp_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)

    def save(self, task_id: str, data: dict):
        """保存完整任务数据"""
        path = self._task_path(task_id)
        data['updated_at'] = int(time.time())
        with open(self._lock_file, 'w') as lock_fd:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
            try:
                self._atomic_write(path, data)
            finally:
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)

    def get(self, task_id: str) -> Optional[dict]:
        """读取任务数据"""
        path = self._task_path(task_id)
        if not path.exists():
            return None
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            return None

    def update_field(self, task_id: str, **kwargs):
        """增量更新字段（线程安全）"""
        with open(self._lock_file, 'w') as lock_fd:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
            try:
                task = self.get(task_id) or {}
                task.update(kwargs)
                task['updated_at'] = int(time.time())
                self._atomic_write(self._task_path(task_id), task)
            finally:
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
