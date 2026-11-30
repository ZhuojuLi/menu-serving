# -*- coding: utf-8 -*-
"""术语库检索模块 — 语言专项词典 + 最长子串匹配

设计：
  每个语言维护独立的 glossary_{lang}.json（key=原文, value=中文翻译）
  OCR 后根据 Unicode 字符集检测语言 → 加载对应词典 → 子串匹配

优势：
  - 不再依赖 kb_full.jsonl（11,903 条但阿拉伯语仅 233 条，且多数为拉丁转写）
  - 最长子串匹配，O(n) 复杂度，不会跨语言误匹配
  - 语言专项文件易于维护和扩充
"""
import json
import re
import os
import logging
import functools
from typing import List, Dict, Optional
from pathlib import Path

logger = logging.getLogger(__name__)

# OCR 常见错误纠正规则（匹配前归一化）
_OCR_FIXES = [
    (r'\bEMEL\b', 'MEL'),             # MOSTARDA EMEL → 蜂蜜芥末
    (r'\bFOMNA\b', 'FORNO'),          # fomna → forno 烤炉
    (r'\bALIVE\b', 'OLIVE'),          # alive oil → olive oil
    (r'\bSAY\s+SAUCE\b', 'SOY SAUCE'),# say sauce → soy sauce
    (r'\bCOMCONEY\b', 'COM CARNE'),   # comconey → com carne
    (r'\bORTUQU[EÊ]S\b', 'PORTUGUÊS'),# ortuquês → português
]


def _normalize_ocr(text: str) -> str:
    """OCR 常见错误纠正（在匹配前对文本做归一化）"""
    import re as _re
    for pattern, repl in _OCR_FIXES:
        text = _re.sub(pattern, repl, text, flags=_re.IGNORECASE)
    return text

# 数据目录
_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# 语言 → 词典文件映射
_LANG_FILES = {
    "ar": "glossary_ar.json",
    "th": "glossary_th.json",
    "ja": "glossary_ja.json",
    "de": "glossary_de.json",
    "fr": "glossary_fr.json",
    "es": "glossary_es.json",
    "pt": "glossary_pt.json",
    "it": "glossary_it.json",
    "en": "glossary_en.json",
}

# 已加载的词典缓存 {lang: {term: translation}}
_glossary_cache: Dict[str, Dict[str, str]] = {}

# 通用回退词典（拉丁语系共享，避免重复加载）
_fallback_glossary: Optional[Dict[str, str]] = None

# 拉丁语系合并词典（首次使用时预计算，避免每次 get_rag_hint 重复 merge）
_latin_merged: Optional[Dict[str, str]] = None


def _detect_lang(text: str) -> str:
    """根据 Unicode 字符集检测语言，返回语言代码"""
    if re.search(r'[؀-ۿ]', text):
        return "ar"
    if re.search(r'[฀-๿]', text):
        return "th"
    if re.search(r'[぀-ゟ゠-ヿ]', text):
        return "ja"
    if re.search(r'[가-힯]', text):
        return "ko"
    # 拉丁语系：通过变音符号区分
    if re.search(r'[äöüßÄÖÜ]', text):
        return "de"
    if re.search(r'[éèêëàâîïôùûçœ]', text):
        return "fr"
    if re.search(r'[ñáéíóúü]', text):
        return "es"
    if re.search(r'[ãõÃÕâêô]', text):
        return "pt"
    if re.search(r'[ìÌùÙ]', text):
        return "it"
    return "en"


def _load_glossary(lang: str) -> Dict[str, str]:
    """加载语言专项词典（首次加载后缓存）

    词典格式：{"原文": "中文翻译", ...}
    按 key 长度降序排列（最长子串优先匹配）
    """
    global _fallback_glossary

    if lang in _glossary_cache:
        return _glossary_cache[lang]

    # 查找对应文件
    filename = _LANG_FILES.get(lang, "glossary_en.json")
    filepath = _DATA_DIR / filename

    glossary = {}
    if filepath.exists():
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                glossary = json.load(f)
            logger.debug(f"加载术语库 {filename}: {len(glossary)} 条")
        except Exception as e:
            logger.warning(f"术语库加载失败 {filepath}: {e}")
    else:
        logger.debug(f"术语库文件不存在: {filepath}（将使用空词典）")

    # 按 key 长度降序排列（长术语优先匹配）
    glossary = dict(sorted(glossary.items(), key=lambda x: -len(x[0])))

    _glossary_cache[lang] = glossary
    return glossary


def _get_latin_merged() -> Dict[str, str]:
    """拉丁语系 6 词典预合并（首次调用计算，后续直接复用）"""
    global _latin_merged
    if _latin_merged is not None:
        return _latin_merged
    merged = {}
    for lang in ("en", "de", "fr", "es", "it", "pt"):
        g = _load_glossary(lang)
        if g:
            merged.update(g)
    _latin_merged = dict(sorted(merged.items(), key=lambda x: -len(x[0])))
    logger.info(f"拉丁合并词典已缓存: {len(_latin_merged)} 条")
    return _latin_merged


def _match_terms(text: str, glossary: Dict[str, str]) -> List[tuple]:
    """在 text 中查找 glossary 中所有匹配的子串

    增强版：精确子串 + RapidFuzz 模糊匹配（OCR 容错）

    最长子串匹配：遍历 glossary 所有 key，检查是否出现在 text 中。
    已按 key 长度降序排列，长术语优先返回。

    返回: [(原文, 中文翻译), ...]
    """
    if not glossary or not text.strip():
        return []

    import re as _re
    # OCR 归一化：修复常见错误后再匹配
    text_normalized = _normalize_ocr(text)
    text_clean = _re.sub(r'[\s\-_\.\,]+', ' ', text_normalized.strip().lower())
    text_len = len(text_clean)

    matches = []
    seen_terms = set()

    for term, translation in glossary.items():
        if not term or not translation:
            continue
        if term == translation:  # 跳过无效条目（原文==译文）
            continue

        term_lower = term.lower()
        term_len = len(term_lower)
        if term_lower in seen_terms:
            continue

        # 策略1：精确子串匹配（优先级最高，置信度100%）
        if term_lower in text_clean:
            already_covered = any(
                len(existing) > term_len and term_lower in existing.lower()
                for existing, _ in matches
            )
            if not already_covered:
                matches.append((term, translation))
                seen_terms.add(term_lower)
            continue

        # 策略2：模糊匹配 — OCR 容错
        # 跳过过短术语（<3 字符）和过短文本（<5 字符）
        if term_len < 3 or text_len < 5:
            continue

        try:
            from rapidfuzz import fuzz
            partial = fuzz.partial_ratio(term_lower, text_clean)
            token_set = fuzz.token_set_ratio(term_lower, text_clean)
            score = max(partial, token_set)
        except ImportError:
            continue  # rapidfuzz 未安装，退回精确匹配

        # 自适应阈值：防止短文本碎片/长文本随机子串误匹配
        if text_len <= 6:
            effective_threshold = 92   # 5-6 字符极短文本，极高阈值
        elif term_len * 3 < text_len:
            effective_threshold = 93   # 术语远短于文本 → 提高阈值
        elif term_len * 2 < text_len:
            effective_threshold = 90   # 术语较文本短
        else:
            effective_threshold = 85   # 正常情况

        if score >= effective_threshold:
            # 长文本额外检查：词集合重叠不能太低
            if text_len > 20 and token_set < 60:
                continue

            already_covered = any(
                len(existing) > term_len and term_lower in existing.lower()
                for existing, _ in matches
            )
            if not already_covered:
                matches.append((term, translation))
                seen_terms.add(term_lower)

    return matches


@functools.lru_cache(maxsize=2048)
def get_rag_hint(text: str, top_k: int = 5) -> str:
    """获取 RAG 术语提示字符串（LRU 缓存，菜单内重复文本直接命中）

    检测语言 → 加载对应词典 → 最长子串匹配 → 返回术语提示

    Args:
        text: OCR 识别的文本
        top_k: 最多返回的术语数

    Returns:
        格式: "term1=zh1; term2=zh2"（可直接注入 prompt）
    """
    if not text or not text.strip():
        return ""

    lang = _detect_lang(text)

    # 拉丁语系：使用预合并词典（首次调用计算，后续复用）
    if lang in ("en", "de", "fr", "es", "it", "pt"):
        glossary = _get_latin_merged()
    else:
        glossary = _load_glossary(lang)
        if not glossary:
            return ""

    matches = _match_terms(text, glossary)
    if not matches:
        return ""

    # 取前 top_k（已按 key 长度降序）
    hints = [f"{term}={trans}" for term, trans in matches[:top_k]]
    return "; ".join(hints)


def search(query: str, top_k: int = 5, min_score: float = 0.0,
           lang: Optional[str] = None) -> List[Dict]:
    """兼容旧接口：返回匹配结果列表

    保留此函数是为了向后兼容，新代码请使用 get_rag_hint()。
    """
    if not query or not query.strip():
        return []

    detected_lang = lang or _detect_lang(query)
    glossary = _load_glossary(detected_lang)

    if detected_lang in ("en", "de", "fr", "es", "it", "pt"):
        glossary = _get_latin_merged()
    elif not glossary:
        return []

    matches = _match_terms(query, glossary)
    results = []
    for term, trans in matches[:top_k]:
        results.append({
            "original": term,
            "zh_name": trans,
            "language": detected_lang,
            "category": "",
            "score": 1.0,
            "match_type": "substring",
        })

    return results


def lookup_exact(text: str) -> Optional[str]:
    """在所有语言词典中查找精确匹配，返回中文翻译

    大小写不敏感，去除首尾空白后精确比对。
    用于 OCR 后直接替换已知术语，避免 LLM 翻译。

    Returns:
        中文翻译 if exact match found, else None
    """
    if not text or not text.strip():
        return None

    key = text.strip()
    # 去除前导标点符号（•, -, *, –, —, · 等），避免干扰精确匹配
    import re as _re
    key = _re.sub(r'^[\•\-\*\–\—\·\•\►\▸]\s*', '', key)
    key_lower = key.lower()

    # 先检测语言，优先查对应词典
    lang = _detect_lang(text)
    for check_lang in [lang] + [l for l in _LANG_FILES if l != lang]:
        glossary = _load_glossary(check_lang)
        if not glossary:
            continue
        # 精确匹配（大小写不敏感）
        for term, trans in glossary.items():
            if term.strip().lower() == key_lower:
                if term != trans:  # 跳过无效条目
                    return trans

    return None


def init_kb():
    """兼容旧接口：预加载所有已存在的语言词典"""
    global _glossary_cache
    for lang, filename in _LANG_FILES.items():
        filepath = _DATA_DIR / filename
        if filepath.exists():
            _load_glossary(lang)
    loaded = ', '.join(f'{k}({len(v)})' for k, v in _glossary_cache.items())
    if loaded:
        logger.info(f"术语库已加载: {loaded}")
    else:
        logger.warning("未找到任何术语库文件")
