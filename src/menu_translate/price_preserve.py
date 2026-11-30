# -*- coding: utf-8 -*-
"""菜单行价格拆分与像素保护。

只处理高置信度的行尾价格；普通尾随整数必须带点线/破折号分隔，避免把
``FRENCH 75``、``serves 2`` 之类菜单正文误判为价格。
"""
import re
from typing import Dict, List


_AMOUNT = r"\d+(?:[\s.,،٬٫'’]\d+)*"
_SLASH_AMOUNT = rf"{_AMOUNT}(?:\s*/\s*{_AMOUNT})+"
_PRICE_AMOUNT = rf"(?:{_SLASH_AMOUNT}|{_AMOUNT})"
_DECIMAL_AMOUNT = r"\d+[.,]\d{1,2}"
_RANGE_AMOUNT = rf"{_AMOUNT}\s*[-–—]\s*{_AMOUNT}"
_THAI_DOT_DASH_PRICE = rf"(?:{_RANGE_AMOUNT}|{_AMOUNT})\s*\.(?:-|\u2013|\u2014)"
_ISO_CURRENCY = (
    r"(?:USD|EUR|GBP|THB|JPY|EGP|AED|SAR|QAR|KWD|BRL|MXN|ARS|CLP|COP|PEN|"
    r"AUD|CAD|NZD|SGD|HKD)"
)
_LOCAL_CURRENCY_CODE = r"(?:L\.?\s*E\.?|QR|B)"
_PREFIX_CURRENCY = rf"(?:US\$|R\$|[$€¥£฿]|{_ISO_CURRENCY})"
_WORD_CURRENCY = r"(?:円|บาท|جنيه|ريال|درهم|ج(?:\.\s?م)?|ر\.\s?س|د\.\s?إ)"
_SUFFIX_CURRENCY = (
    rf"(?:[$€¥£฿]|{_ISO_CURRENCY}|{_LOCAL_CURRENCY_CODE}|{_WORD_CURRENCY})"
)
_HISTORICAL_PRICE = r"\d+\s*(?:[csd]|¢)\.?"
_PRICE_BODY = (
    rf"(?:{_THAI_DOT_DASH_PRICE}|"
    rf"{_PREFIX_CURRENCY}\s*{_PRICE_AMOUNT}|"
    rf"{_PRICE_AMOUNT}\s*{_SUFFIX_CURRENCY}|"
    rf"{_HISTORICAL_PRICE}|"
    # OCR 偶尔把欧元符号读作 E；仅接受带两位小数的形式。
    rf"{_DECIMAL_AMOUNT}\s*[Ee]|"
    rf"{_DECIMAL_AMOUNT})"
)
_PRICE_LEADERS = r"(?:\.{2,}|[·•…_\-–—]+)"
_TRAILING_PRICE_RE = re.compile(
    rf"(?P<separator>\s*{_PRICE_LEADERS}\s*|\s+)?"
    rf"(?P<price>{_PRICE_BODY})\s*$",
    re.I,
)
_TRAILING_BARE_PRICE_RE = re.compile(
    rf"(?P<separator>(?:\s+{_PRICE_LEADERS}\s*|\s*\.{{2,}}\s*))"
    rf"(?P<price>{_AMOUNT})\s*$",
    re.I,
)

# 价格列常被 OCR 合并成一个 block（例如 ``17,00 € 30,00 €`` 或
# ``€500€5.50``）。这里故意只接受带货币标记的价格列表，避免把菜名中的
# 尺寸、年份或份数误判成价格。
_LIST_AMOUNT = r"\d+(?:[.,،٬٫'’]\d+){0,3}"
_LIST_PRICE = rf"(?:{_PREFIX_CURRENCY}\s*{_LIST_AMOUNT}|{_LIST_AMOUNT}\s*{_SUFFIX_CURRENCY})"
_PRICE_ONLY_LIST_RE = re.compile(
    rf"^\s*{_LIST_PRICE}(?:\s*(?:[/|,;]?\s*){_LIST_PRICE})*\s*$", re.I
)
_TRAILING_PRICE_LIST_RE = re.compile(
    rf"(?P<separator>\s+)?(?P<price>{_LIST_PRICE}(?:\s*(?:[/|,;]?\s*){_LIST_PRICE})+)\s*$",
    re.I,
)
_PER_UNIT_SUFFIX_RE = re.compile(
    r"^(?P<main>.*(?:แก้วละ|ขวดละ|ชิ้นละ|จานละ|ละ|"
    r"\beach\s+(?:bottle|glass|cup|piece|serving)|"
    r"\bper\s+(?:bottle|glass|cup|piece|serving)|"
    r"لكل\s+(?:زجاجة|كأس|كوب|قطعة|حصة)|每))\s*"
    r"(?P<value>\d+(?:[.,]\d+)?(?:\s*[-–—]\s*\d+(?:[.,]\d+)?)?"
    r"(?:\s*(?:mg|g|kg|ml|cl|dl|l|oz|fl\s*oz|lb|kcal|kj|%))?)\s*$",
    re.I,
)


def is_price_only(text: str) -> bool:
    """Return True for a price-only OCR block, including joined price columns.

    A one-letter residue is tolerated only when a currency symbol is present;
    it covers common OCR confusions such as ``€5,50/&G00`` without treating
    ordinary menu prose as a price.
    """
    source = (text or "").strip()
    if not source or not any(ch.isdigit() for ch in source):
        return False
    if _PRICE_ONLY_LIST_RE.fullmatch(source):
        return True

    has_currency = bool(re.search(r"[$€¥£฿]", source))
    letters = re.sub(r"[^A-Za-z]", "", source)
    return has_currency and len(letters) <= 1


def _parts(main_text, leader="", price="", preserve_suffix="", price_only=False):
    """Keep every split result structurally identical for pipeline callers."""
    return {
        "main_text": main_text,
        "leader": leader,
        "price": price,
        "preserve_suffix": preserve_suffix,
        "price_only": price_only,
    }


def split_menu_line(text: str) -> Dict[str, str]:
    """拆出可翻译正文和应原样保留的行尾价格。"""
    source = text or ""
    if is_price_only(source):
        # Do not send a joined price column to the translation model and do not
        # redraw it. The original pixels remain exactly where OCR found them.
        return _parts("", price_only=True)

    per_unit = _PER_UNIT_SUFFIX_RE.fullmatch(source.strip())
    if per_unit:
        return _parts(
            per_unit.group("main").strip(),
            price=per_unit.group("value").strip(),
            preserve_suffix=per_unit.group("value").strip(),
        )

    match = _TRAILING_PRICE_LIST_RE.search(source)
    if not match:
        match = _TRAILING_PRICE_RE.search(source)
    if (
        match and match.start() > 0 and source[match.start() - 1] == "."
        and not re.search(r"[$€¥£฿]", match.group("price"))
    ):
        # Singha..95 应由 leader + 整数规则处理，不能从最后一个点读成 .95。
        match = None
    if (
        match
        and match.start() > 0
        and source[match.start() - 1].isalpha()
        and match.group(0).lstrip()[:1].isalpha()
    ):
        # 防止 Caesar 16 被误读为 Cae + SAR 16。
        match = None
    if not match:
        match = _TRAILING_BARE_PRICE_RE.search(source)

    if not match:
        return _parts(source)

    core = source[:match.start()].rstrip()
    if not core or not any(ch.isalpha() for ch in core):
        return _parts(source)

    separator = match.group("separator") or ""
    leader_match = re.search(_PRICE_LEADERS, separator)
    leader = leader_match.group(0) if leader_match else ""
    price = match.group("price").strip()
    suffix = f"{leader} {price}".strip() if leader else price
    return _parts(core, leader=leader, price=price, preserve_suffix=suffix)


def _is_rtl_dominant(text: str) -> bool:
    arabic = sum(1 for ch in text if "\u0600" <= ch <= "\u06ff")
    latin = sum(1 for ch in text if ch.isascii() and ch.isalpha())
    return arabic > latin and arabic >= 2


def _lerp(a: List[float], b: List[float], ratio: float) -> List[float]:
    return [
        float(a[0]) + (float(b[0]) - float(a[0])) * ratio,
        float(a[1]) + (float(b[1]) - float(a[1])) * ratio,
    ]


def attach_price_regions(block: Dict) -> Dict:
    """给 OCR block 附加逐行翻译文本、绘制框及价格保护框。

    bbox 按 OCR 通用的 TL/TR/BR/BL 顺序沿文字方向切分，保留原有旋转角度。
    """
    parts = split_menu_line(block.get("text", ""))
    block["translation_text"] = parts["main_text"]
    block["preserve_suffix"] = parts["preserve_suffix"]
    block["price"] = parts["price"]
    block["price_only"] = parts["price_only"]

    source = block.get("text", "")
    suffix = parts["preserve_suffix"]
    bbox = block.get("bbox") or []
    if not suffix or len(bbox) != 4 or not source:
        return block

    suffix_start = source.rfind(parts["price"])
    if parts["leader"]:
        leader_start = source.rfind(parts["leader"], 0, max(0, suffix_start + 1))
        if leader_start >= 0:
            suffix_start = leader_start
    suffix_start = max(0, suffix_start)

    # 给价格一侧留约 2% 安全带，避免 mask 膨胀碰到价格笔画。
    suffix_ratio = min(0.80, max(0.08, (len(source) - suffix_start) / len(source) + 0.02))
    p0, p1, p2, p3 = bbox
    if block.get("vertical", False):
        boundary = min(0.92, max(0.08, 1.0 - suffix_ratio))
        left = _lerp(p0, p3, boundary)
        right = _lerp(p1, p2, boundary)
        block["render_bbox"] = [p0, p1, right, left]
        block["preserve_bboxes"] = [[left, right, p2, p3]]
    elif _is_rtl_dominant(parts["main_text"]):
        boundary = suffix_ratio
        top = _lerp(p0, p1, boundary)
        bottom = _lerp(p3, p2, boundary)
        block["render_bbox"] = [top, p1, p2, bottom]
        block["preserve_bboxes"] = [[p0, top, bottom, p3]]
    else:
        boundary = min(0.92, max(0.08, 1.0 - suffix_ratio))
        top = _lerp(p0, p1, boundary)
        bottom = _lerp(p3, p2, boundary)
        block["render_bbox"] = [p0, top, bottom, p3]
        block["preserve_bboxes"] = [[top, p1, p2, bottom]]
    return block


def compose_translated_line(block: Dict, translated_main: str) -> str:
    """生成与原 OCR block 一一对齐的公开翻译文本。"""
    suffix = block.get("preserve_suffix", "")
    if suffix:
        return " ".join(part for part in (translated_main.strip(), suffix) if part)
    return translated_main
