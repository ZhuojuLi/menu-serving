# -*- coding: utf-8 -*-
"""数据模型 / schema 定义"""
from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class TaskStatus:
    filename: str
    status: str = "processing"       # processing / completed / failed
    progress: int = 0
    finished: bool = False
    original_text: List[str] = field(default_factory=list)
    translated_text: List[str] = field(default_factory=list)
    input_path: str = ""
    output_path: str = ""
    error: str = ""
    created_at: int = 0
    updated_at: int = 0

    def to_dict(self) -> dict:
        return {
            "filename": self.filename,
            "status": self.status,
            "progress": self.progress,
            "finished": self.finished,
            "original_text": self.original_text,
            "translated_text": self.translated_text,
            "input_path": self.input_path,
            "output_path": self.output_path,
            "error": self.error,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass
class OCRBlock:
    """OCR 文本块"""
    text: str
    bbox: List[List[float]]  # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
    confidence: float
    should_translate: bool = True


@dataclass
class TranslationResult:
    original_text: List[str]
    translated_text: List[str]
    blocks: List[Dict[str, Any]]
    timing_ms: Dict[str, int]
    output_path: str
