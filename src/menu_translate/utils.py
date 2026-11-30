# -*- coding: utf-8 -*-
"""工具函数：安全清洗、版面排序、主体过滤、段落合并"""
import os
import re
import logging
from typing import List, Dict

import numpy as np

logger = logging.getLogger(__name__)

# 段落合并配置（可通过环境变量覆盖）
MERGE_GAP_RATIO = float(os.environ.get("MERGE_GAP_RATIO", "1.0"))
MERGE_X_OVERLAP = float(os.environ.get("MERGE_X_OVERLAP", "0.25"))


def sanitize_filename(filename: str) -> str:
    """提取 basename 并去掉扩展名"""
    filename = __import__('os').path.basename(filename)
    for ext in ['.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif']:
        if filename.lower().endswith(ext):
            filename = filename[:-len(ext)]
            break
    filename = re.sub(r'[^\w\-\.]', '_', filename)
    return filename


def sort_blocks_reading_order(blocks: List[Dict]) -> List[Dict]:
    """
    按菜单阅读顺序排序 OCR block。

    规则：
    1. 先上后下
    2. 先左后右
    3. 多栏时：左栏从上到下，再右栏从上到下

    实现：
    - 先按 x 坐标分组（判断为同一栏的阈值）
    - 栏内按 y 坐标排序
    - 栏再按 x 坐标排序
    """
    if not blocks:
        return []

    def center_y(block):
        ys = [p[1] for p in block['bbox']]
        return sum(ys) / len(ys)

    def center_x(block):
        xs = [p[0] for p in block['bbox']]
        return sum(xs) / len(xs)

    def height(block):
        ys = [p[1] for p in block['bbox']]
        return max(ys) - min(ys)

    # 按 x 坐标聚类分栏（两栏之间有较大间隔的菜单）
    # 简单策略：按 x 先排序，相邻两个 x 差值超过平均高度的 1.5 倍视为新栏
    sorted_by_x = sorted(blocks, key=lambda b: center_x(b))

    if len(sorted_by_x) <= 1:
        return sorted(blocks, key=lambda b: center_y(b))

    columns = []
    current_col = [sorted_by_x[0]]
    avg_h = sum(height(b) for b in blocks) / len(blocks)
    threshold = max(avg_h * 2, 30)

    for b in sorted_by_x[1:]:
        last_x = center_x(current_col[-1])
        this_x = center_x(b)
        if abs(this_x - last_x) > threshold:
            columns.append(current_col)
            current_col = [b]
        else:
            current_col.append(b)
    columns.append(current_col)

    # 每栏内按 y 排序，栏按 x 排序
    result = []
    for col in sorted(columns, key=lambda c: center_x(c[0])):
        col_sorted = sorted(col, key=lambda b: center_y(b))
        result.extend(col_sorted)

    return result


def should_skip_translation(text: str) -> bool:
    """
    判断文本是否应保留但不翻译（或直接跳过不传给翻译模型）。

    跳过：纯数字/价格、纯标点/符号、引号碎片、无实际文本内容的噪声块。
    """
    t = text.strip()
    if not t:
        return True

    # 单个大写字母 —— 菜单分类标记（A/B/C套餐）或OCR噪声
    if re.match(r'^[A-Z]$', t):
        return True

    # 单个常见数量汉字 —— 菜单数量标记（如"十碗饭"中的"十"）
    if re.match(r'^[一二三四五六七八九十百千]$', t):
        return True

    # 纯数字 / 价格（扩展覆盖各语种格式及 OCR 噪声碎片）
    # R$64,90 | 25.00€ | 0.60 € | $12.99 | ¥100 | -$51 | ,48,90 | .68,90
    # BS 7,00 | RS 8,50 | B$ 12,80 | S60 | 1922-R | 130 SAR | 40 baht
    # .$14.95 | ..$15.95 | (6) 4.99 (12) 8.99 | 59,50€/kg | 3,25€/unidad
    # 0,000 円 | 130円
    price_patterns = [
        # 货币前缀: $12.99, ¥100, R$64,90, €25.00, -$51, BS 7,00
        # 前导字符增加 "."，覆盖 OCR 噪声点（.$14.95, ..$15.95）
        r'^[\-\.\s]*[A-Za-z]{0,3}\s*[\$\£\€\¥R]\s*[\-\d][\d\.,\s]*[\€\$£¥円]?\s*[\.]?$',

        # 货币后缀: 25.00€, 25.00 €, 11.00€., 130円, 0,000 円
        # 货币符号集增加 "円"
        r'^[\d\s\.,]+[\€\$£¥%円]\.?$',

        # OCR 价格碎片: ,48,90 / .68,90 / -$51 / 1922-R / S60 / .$14.95
        # 前导字符增加 "."
        r'^[\-\.\s]*\d+[\d\.,\-\s]*[A-Za-z]?[\$\€£¥円]?\s*$',

        # 前缀字符+数字: BS 7,00 / RS 8,50 / S 9,00
        # 货币符号集增加 "円"
        r'^[A-Za-z]{1,3}\s+[\-\d][\d\.,\s]*[\€\$£¥円]?\s*\.?$',

        # 纯数字+标点: 11.00, 12,50, 18.00€., 300 ml
        # 货币符号集增加 "円"
        r'^[\d\s\.,]+\s*[\€\$£¥Rm]?[\$\€£¥円]?\s*\.?$',

        # 数字 + 货币代码/名称 (130 SAR, 13 EGP, 40 baht, 120 baht)
        # 覆盖常见货币代码和货币单词名称（含大小写不敏感）
        r'^[\d\.,\s]+\s*(?:SAR|EGP|AED|QAR|OMR|BHD|KWD|JOD|LBP|USD|EUR|GBP|JPY|CNY|THB|KRW|INR|RUB|AUD|CAD|CHF|SEK|NOK|DKK|NZD|SGD|HKD|TWD|MOP|ZAR|BRL|ARS|MXN|CLP|COP|PEN|UYU|VES|BOB|PYG|GYD|SRD|XOF|XAF|CVE|GMD|GNF|SLL|LRD|GHS|NGN|ETB|KES|UGX|TZS|RWF|BIF|CDF|AOA|ZMW|MWK|MZN|BWP|NAD|LSL|SZL|ERN|DJF|SOS|KMF|MGA|SCR|MUR|BND|MYR|IDR|PHP|VND|MMK|KHR|LAK|BDT|NPR|PKR|LKR|MVR|BYN|UAH|PLN|CZK|HUF|RON|BGN|HRK|RSD|MKD|ALL|BAM|ISK|KGS|TJS|UZS|AFN|IRR|IQD|SYP|YER|SDG|TND|DZD|MAD|MRU|LYD|XCD|FJD|PGK|WST|TOP|VUV|SBD|KID|TVD|baht|yen|yuan|won|rupee|rupees|peso|pesos|dirham|dirhams|riyal|riyals|rial|rials|ruble|rubles|pence|pounds?|euros?|dollars?|francs?)\.?$',

        # 价格 + 计量单位后缀 (59,50€/kg, 3,25€/unidad, 15.00$/pc, 10.00€/pax)
        r'^[\d\.,\s]+[\€\$£¥円]\s*[\/\.][A-Za-z]+$',

        # 括号数量+价格列表 ((6) 4.99 (12) 8.99)
        r'^\(\d+\)\s*[\d\.,]+(?:\s+\(\d+\)\s*[\d\.,]+)+$',
    ]

    for pat in price_patterns:
        if re.match(pat, t, re.IGNORECASE):
            # 额外检查：不能是纯字母+数字的菜名（如 "4 Queijos"）
            alpha_ratio = sum(1 for c in t if c.isalpha()) / max(len(t), 1)
            # 阈值从 0.5 放宽到 0.6，覆盖 13 EGP / 40 baht 等边界情况
            if alpha_ratio < 0.6:
                return True

    # 纯标点/符号/分隔符（含引号）
    if re.match(r'^[^\w一-鿿぀-ゟ゠-ヿ가-힯]+$', t):
        return True

    # 极短噪声：≤2 字符且不含字母/CJK/假名/韩文
    if len(t) <= 2:
        if not re.search(r'[A-Za-z一-鿿぀-ゟ゠-ヿ가-힯؀-ۿ฀-๿]', t):
            return True

    # 单引号/双引号碎片（OCR 误检的装饰元素）
    if t in ('"', "'", '"', '"', ''', ''', '",', ',"', ",'", "',", '"'):
        return True


    return False


# 常见连接词/介词开头（说明当前行是上一行的语义补全）
_CONNECTING_STARTS = (
    # 西班牙语
    'y ', 'de ', 'con ', 'en ', 'por ', 'sin ', 'sobre ', 'para ', 'del ', 'al ',
    'el ', 'la ', 'los ', 'las ', 'un ', 'una ', 'su ', 'sus ',
    # 英语
    'and ', 'with ', 'or ', 'in ', 'on ', 'by ', 'for ', 'to ', 'of ',
    # 德语
    'und ', 'mit ', 'von ', 'zu ', 'auf ', 'bei ', 'aus ',
    # 法语
    'et ', 'sur ', 'avec ', 'dans ', 'pour ', 'sans ', 'aux ', 'des ',
    # 意大利语
    'e ', 'di ', 'da ', 'su ', 'per ', 'tra ', 'fra ',
)


def _starts_with_connection(text: str) -> bool:
    """文本是否以连接词/介词开头（说明是上一行的补全）。

    匹配两种形式：
      - "de pancon tomate" 以 "de " 开头 → True
      - "de" 是纯连接词（用于检测行末连接词）→ True
    """
    t = text.strip().lower()
    for cw in _CONNECTING_STARTS:
        if t.startswith(cw) or t == cw.strip():
            return True
    return False


def _share_content_words(text1: str, text2: str, min_len: int = 4) -> int:
    """两段文本共享的实义词数量（≥min_len 字符的词，过滤标点）。

    双语菜单中，意大利语原料行和英语原料行会共享大量词汇
    （如 mozzarella、scamorza、gorgonzola），据此判断为同一内容的不同语言版本。
    """
    def _words(t):
        return {w.lower().strip(',;:.!?()[]"\'')
                for w in t.split() if len(w) >= min_len}
    w1, w2 = _words(text1), _words(text2)
    return len(w1 & w2)


def _is_continuation(text: str) -> bool:
    """判断文本是否为多行段落的续行。

    只合并有明确"续行信号"的 block，防止密集菜单中相邻菜品名被误合并。

    续行信号：
      1. 含逗号/分号/冒号 → 段落中间行（排除价格中的千位分隔逗号）
      2. > 4 词 → 通常为描述文字而非菜品名
      3. 以连接词/介词开头 → 上一行的语义补全（如 "de pancon tomate"）

    不含上述信号的短文本（菜品名、标题、独立标注）永不合并。
    """
    t = text.strip()
    if not t:
        return False
    # 价格块中的逗号是小数点/千位分隔，不是续行信号
    if _is_price_like(t):
        return False
    # 信号 1：含逗号/分号/冒号 → 段落续行
    if any(ch in t for ch in ',;:'):
        return True
    # 信号 2：较长文本（>4 词）→ 很可能是描述文字
    words = t.split()
    if len(words) > 4:
        return True
    # 信号 3：以连接词/介词开头 → 上一行的语义补全
    if _starts_with_connection(t):
        return True
    return False


def _is_price_like(text: str) -> bool:
    """快速判断文本是否为价格/数字块（不依赖 ocr_paddle 模块避免循环导入）"""
    t = text.strip()
    if not t or len(t) > 12:
        return False
    has_digit = any(ch.isdigit() for ch in t)
    has_currency = any(ch in t for ch in '$€£¥円.')
    if not (has_digit or has_currency):
        return False
    letters = sum(1 for ch in t if ch.isalpha())
    return letters == 0 or letters / max(1, len(t)) <= 0.5


def merge_paragraph_blocks(blocks: List[Dict]) -> List[Dict]:
    """合并属于同一段落的 OCR 文本块。

    DBNet 检测常把多行段落拆成逐行 block，导致翻译模型缺少上下文。
    此函数基于空间关系和文本特征将相邻行合并为段落。

    合并策略（保守，防止密集菜单误合并）：
      只有「当前行是续行」且「上一行也是续行」时才合并。
      续行 = 含逗号/分号/冒号 或 >4词（参见 _is_continuation）。
      菜品名/标题等短文本不会被识别为续行，永不合并。

    合并条件（全部满足才合并）：
      1. 同一栏：水平重叠 > MERGE_X_OVERLAP（默认 25%）
      2. 间距小：垂直间隙在 [-h_max, MERGE_GAP_RATIO × max(h, median_h)) 范围内
      3. 非价格：两个 block 都不是价格/数字
      4. 双续行：当前行和上一行都有续行信号

    输入 blocks 应按阅读顺序排列（调用方需先 sort_blocks_reading_order）。

    控制：MERGE_PARAGRAPHS 环境变量（v3.0 默认 0=关闭，设 1 才开启）
    """
    if not os.environ.get("MERGE_PARAGRAPHS", "0").strip().lower() in ("1", "true", "yes", "on"):
        return blocks

    n = len(blocks)
    if n <= 1:
        return blocks

    # ---- 计算每个 block 的空间属性 ----
    heights = []
    x_ranges = []
    y_ranges = []
    for b in blocks:
        pts = np.array(b['bbox'])
        h = float(np.max(pts[:, 1]) - np.min(pts[:, 1]))
        heights.append(h)
        x_ranges.append((float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))))
        y_ranges.append((float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))))

    if not heights:
        return blocks

    median_h = float(np.median(heights))

    def _h_overlap(i: int, j: int) -> float:
        xi0, xi1 = x_ranges[i]
        xj0, xj1 = x_ranges[j]
        ov = min(xi1, xj1) - max(xi0, xj0)
        if ov <= 0:
            return 0.0
        return ov / max(1.0, min(xi1 - xi0, xj1 - xj0))

    # ---- 贪心合并：按输入顺序扫描 ----
    # 核心规则：只有双续行（prev 和 curr 都有续行信号）才合并。
    # 菜品名（无逗号、≤4词）不是续行，自动形成独立 block。
    groups = []
    current = [0]

    for i in range(1, n):
        prev = current[-1]

        # 垂直间隙
        prev_bottom = y_ranges[prev][1]
        this_top = y_ranges[i][0]
        edge_gap = this_top - prev_bottom
        max_h = max(heights[prev], heights[i])

        # 条件 1：水平重叠（同一栏）
        h_ov = _h_overlap(prev, i)
        same_col = h_ov >= MERGE_X_OVERLAP

        # 条件 2：垂直间隙合理
        gap_threshold = MERGE_GAP_RATIO * max(max_h, median_h)
        small_gap = (-max_h <= edge_gap < gap_threshold)

        # 条件 3：非价格
        not_price = (not _is_price_like(blocks[i]['text'])
                     and not _is_price_like(blocks[prev]['text']))

        # 条件 4：续行检查（核心保护）
        this_cont = _is_continuation(blocks[i]['text'])
        prev_cont = _is_continuation(blocks[prev]['text'])
        both_continuation = this_cont and prev_cont

        # 例外：上一行末尾开放（以冒号/逗号结尾，或末词是连接介词），
        # 此时当前行即使不是续行也应合并（是上一行的语义补全）。
        # 例如 "confit uro de" + "Pimientos Asados." → 应合并
        prev_ends_open = False
        if prev_cont and not this_cont:
            prev_text = blocks[prev]['text'].strip()
            if prev_text and prev_text[-1] in ',:':
                prev_ends_open = True
            elif prev_text:
                words = prev_text.split()
                if words:
                    last_word = words[-1].strip(',;:.').lower()
                    if _starts_with_connection(last_word + ' '):
                        prev_ends_open = True

        # 条件 5：不是双语翻译对（共享实义词说明是同一内容的不同语言版本）
        not_bilingual = _share_content_words(
            blocks[i]['text'], blocks[prev]['text']) == 0

        should_merge = same_col and small_gap and not_price and not_bilingual and (
            both_continuation or prev_ends_open
        )

        if should_merge:
            current.append(i)
            logger.debug(
                f"段落合并: [{prev}] + [{i}] "
                f"gap={edge_gap:.0f} h_ov={h_ov:.2f} | "
                f"{blocks[prev]['text'][:30]!r} + {blocks[i]['text'][:30]!r}"
            )
        else:
            groups.append(current)
            current = [i]

    groups.append(current)

    # ---- 合并每组 ----
    merged = []
    for group in groups:
        if len(group) == 1:
            merged.append(blocks[group[0]])
            continue

        # 合并文本：用空格连接
        merged_text = ' '.join(blocks[i]['text'].strip() for i in group)

        # 合并 bbox（外接矩形）
        all_x, all_y = [], []
        for i in group:
            for p in blocks[i]['bbox']:
                all_x.append(p[0])
                all_y.append(p[1])
        x1, y1 = min(all_x), min(all_y)
        x2, y2 = max(all_x), max(all_y)
        merged_bbox = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

        avg_conf = sum(blocks[i].get('confidence', 0.0) for i in group) / len(group)
        is_vertical = any(blocks[i].get('vertical', False) for i in group)

        merged.append({
            'text': merged_text,
            'bbox': merged_bbox,
            'confidence': avg_conf,
            'vertical': is_vertical,
        })

    n_merged = len(blocks) - len(merged)
    if n_merged > 0:
        logger.info(f"段落合并: {len(blocks)}块 → {len(merged)}块（合并 {n_merged} 行）")

    return merged
