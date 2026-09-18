"""PDF 表格翻译模块 — 矢量保留 + 精准文字替换

直接复制原始页面（保留矢量内容），用 redact 只删除文字而保留表格线，
然后写入译文。不翻译的内容（数字、编号、表格线）完全不动。
"""

import io
import json
import logging
import math
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import fitz
import pdfplumber

logger = logging.getLogger(__name__)

# ===== 配置 =====
TABLE_REBUILD_ENABLED = True
TABLE_DETECTION_CONFIDENCE = 0.5
TABLE_BBOX_PADDING = 4
TABLE_MIN_SIZE = (50, 30)
TABLE_CELL_FONT_MAX = 11
TABLE_CELL_FONT_MIN = 5
TABLE_CELL_INSET = 1.0
TRANSLATE_WORKERS = 32


# ===== 数据结构 =====

@dataclass
class TableCell:
    text: str
    translated: str = ""
    row: int = 0
    col: int = 0
    rowspan: int = 1
    colspan: int = 1
    bbox: tuple = (0, 0, 0, 0)


@dataclass
class TableStructure:
    page_num: int
    bbox: tuple
    rows: int
    cols: int
    cells: list
    col_widths: list
    row_heights: list
    has_border: bool = True


# ===== 自适应字号写入 =====

def _fit_textbox_font(page, rect, text, max_size=TABLE_CELL_FONT_MAX, min_size=TABLE_CELL_FONT_MIN, max_bottom=None):
    """自适应字号写入文本。返回使用的字号。

    最小字号仍装不下时在 max_bottom 限制内向下扩展重试；
    扩展到头仍装不下则在受限框内截断写入（原文已被 redact，不写=丢失），
    不再无限制下扩把小字盖到下方内容上。
    """
    from translate_service import ensure_output_font
    fontname = ensure_output_font(page)
    size = max_size
    while size >= min_size:
        rc = page.insert_textbox(rect, text, fontname=fontname, fontsize=size, align=0)
        if rc >= 0:
            return size
        size -= 0.5
    limit = max_bottom if max_bottom is not None else rect.y1 + 12
    ext = fitz.Rect(rect)
    for _ in range(8):
        ext.y1 = min(ext.y1 + 12, limit)
        if ext.y1 <= rect.y1:
            break
        rc = page.insert_textbox(ext, text, fontname=fontname, fontsize=min_size, align=0)
        if rc >= 0:
            return min_size
        if ext.y1 >= limit:
            break
    logger.info(f"文本超框，受限截断写入: {text[:24]}")
    page.insert_textbox(ext, text, fontname=fontname, fontsize=min_size, align=0)
    return min_size


# ===== 表格检测（YOLO）=====

def detect_tables_for_rebuild(page: fitz.Page, model) -> list:
    """检测页面中的表格区域，返回 PDF 点坐标 bbox 列表。"""
    import numpy as np

    if model is None:
        return []

    pix = page.get_pixmap(dpi=150, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    if pix.n == 4:
        img = img[:, :, :3]

    scale_x = page.rect.width / pix.w
    scale_y = page.rect.height / pix.h

    try:
        results = model.predict(img, imgsz=1024)
    except Exception as e:
        logger.warning(f"表格检测推理失败: {e}")
        return []

    tables = []
    for box in results[0].boxes:
        if int(box.cls) != 5 or float(box.conf) < TABLE_DETECTION_CONFIDENCE:
            continue

        xyxy = box.xyxy
        if hasattr(xyxy, 'tolist'):
            coords = xyxy.tolist()
            if isinstance(coords[0], list):
                px0, py0, px1, py1 = coords[0]
            else:
                px0, py0, px1, py1 = coords
        else:
            px0, py0, px1, py1 = float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])

        x0 = px0 * scale_x - TABLE_BBOX_PADDING
        y0 = py0 * scale_y - TABLE_BBOX_PADDING
        x1 = px1 * scale_x + TABLE_BBOX_PADDING
        y1 = py1 * scale_y + TABLE_BBOX_PADDING

        x0 = max(0, x0)
        y0 = max(0, y0)
        x1 = min(page.rect.width, x1)
        y1 = min(page.rect.height, y1)

        if (x1 - x0) < TABLE_MIN_SIZE[0] or (y1 - y0) < TABLE_MIN_SIZE[1]:
            continue

        tables.append({
            "bbox": (x0, y0, x1, y1),
            "confidence": float(box.conf),
            "page_num": page.number,
        })
    return tables


# ===== 表格结构提取（pdfplumber）=====

def extract_table_structure(pdf_bytes: bytes, page_num: int, bbox: tuple):
    """提取表格单元格位置和文本。返回 TableStructure 或 None。"""
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            if page_num >= len(pdf.pages):
                return None
            page = pdf.pages[page_num]
            x0, y0, x1, y1 = bbox
            cropped = page.within_bbox((x0, y0, x1, y1))

            tables = cropped.find_tables(table_settings={
                "vertical_strategy": "lines",
                "horizontal_strategy": "lines",
                "intersection_x_tolerance": 5,
                "intersection_y_tolerance": 5,
            })
            if tables and tables[0].rows:
                return _parse_table(tables[0], bbox, page_num, has_border=True)

            # 学术表格常见：只有水平三线表边框、无竖直边框 → 行用 lines、列用 text
            tables = cropped.find_tables(table_settings={
                "vertical_strategy": "text",
                "horizontal_strategy": "lines",
                "intersection_x_tolerance": 5,
                "intersection_y_tolerance": 5,
            })
            if tables and tables[0].rows:
                return _parse_table(tables[0], bbox, page_num, has_border=True)

            tables = cropped.find_tables(table_settings={
                "vertical_strategy": "text",
                "horizontal_strategy": "text",
                "min_words_vertical": 2,
                "min_words_horizontal": 2,
            })
            if tables and tables[0].rows:
                return _parse_table(tables[0], bbox, page_num, has_border=False)

    except Exception as e:
        logger.warning(f"表格结构提取失败 page={page_num}: {e}")

    return None


def _parse_table(table, bbox, page_num, has_border):
    """将 pdfplumber table 对象转为 TableStructure，保留单元格绝对坐标。"""
    rows_data = table.extract()
    if not rows_data:
        return None

    num_rows = len(rows_data)
    num_cols = max(len(row) for row in rows_data)

    col_edges = sorted(set(c[0] for c in table.cells) | set(c[2] for c in table.cells))
    row_edges = sorted(set(c[1] for c in table.cells) | set(c[3] for c in table.cells))

    col_widths = [col_edges[i + 1] - col_edges[i] for i in range(len(col_edges) - 1)]
    row_heights = [row_edges[i + 1] - row_edges[i] for i in range(len(row_edges) - 1)]

    cells = []
    occupied = set()

    for cell_bbox in table.cells:
        cx0, cy0, cx1, cy1 = cell_bbox
        col_start = _find_edge_index(col_edges, cx0)
        col_end = _find_edge_index(col_edges, cx1)
        row_start = _find_edge_index(row_edges, cy0)
        row_end = _find_edge_index(row_edges, cy1)

        colspan = max(1, col_end - col_start)
        rowspan = max(1, row_end - row_start)

        if (row_start, col_start) in occupied:
            continue

        for r in range(row_start, row_end):
            for c in range(col_start, col_end):
                occupied.add((r, c))

        text = ""
        if row_start < num_rows and col_start < len(rows_data[row_start]):
            text = rows_data[row_start][col_start] or ""

        cells.append(TableCell(
            text=text.strip(),
            row=row_start,
            col=col_start,
            rowspan=rowspan,
            colspan=colspan,
            bbox=(cx0, cy0, cx1, cy1),
        ))

    while len(col_widths) < num_cols:
        col_widths.append(col_widths[-1] if col_widths else 50)
    while len(row_heights) < num_rows:
        row_heights.append(row_heights[-1] if row_heights else 20)

    return TableStructure(
        page_num=page_num,
        bbox=bbox,
        rows=num_rows,
        cols=num_cols,
        cells=cells,
        col_widths=col_widths[:num_cols],
        row_heights=row_heights[:num_rows],
        has_border=has_border,
    )


def _find_edge_index(edges, value, tolerance=2):
    for i, edge in enumerate(edges):
        if abs(edge - value) <= tolerance:
            return i
    return 0


# ===== 单元格翻译 =====

def translate_table_cells(table, lang_in, lang_out, translate_fn):
    """逐 cell 并行翻译。

    translate_fn 已套用与正文一致的翻译模板（微调模型熟悉的格式），
    单元格文本直接作为待译段传入，不再使用模型未见过的 [CELL] 批量格式。
    """
    targets = [(i, c) for i, c in enumerate(table.cells) if _should_translate_cell(c.text)]
    for i, c in enumerate(table.cells):
        if not _should_translate_cell(c.text):
            c.translated = c.text
    if not targets:
        return

    workers = max(min(len(targets), TRANSLATE_WORKERS), 1)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {executor.submit(translate_fn, c.text): i for i, c in targets}
        for future in as_completed(future_map):
            idx = future_map[future]
            try:
                result = future.result()
                if result:
                    table.cells[idx].translated = \
                        _sane_translation(table.cells[idx].text,
                                          _clean_cell_translation(result)) or table.cells[idx].text
            except Exception as e:
                logger.warning(f"cell 翻译失败: {e}")
    for i, c in targets:
        if not c.translated:
            c.translated = c.text


_UNIT_RE = re.compile(r'^[A-Za-z°%‰μ]+(?:[/·^][A-Za-z°%‰μ\d]+)+$')


def _should_translate_cell(text):
    if not text or not text.strip():
        return False
    text = text.strip()
    if re.match(r'^[\d.,% +\-$€¥£()（）±<>=~^:：]+$', text):
        return False
    if re.match(r'^https?://', text):
        return False
    if re.match(r'^[^\w一-鿿]+$', text):
        return False
    if re.match(r'^[A-Za-zА-Яа-яЁё]{1,5}[\-./]?\d+$', text):
        return False
    if re.match(r'^[A-ZА-ЯЁ]{2,6}$', text):
        return False
    if ' ' not in text and len(text) <= 10 and _UNIT_RE.match(text):
        return False
    if re.match(r'^[A-Za-zА-Яа-яЁё][A-Za-zА-Яа-яЁё\s\-.,/()]*$', text) and \
            re.search(r'[A-Za-zА-Яа-яЁё]{2,}', text):
        return True
    if ' ' not in text and len(text) <= 15:
        digit_ratio = sum(1 for c in text if c.isdigit()) / len(text)
        if digit_ratio >= 0.4:
            return False
    return True


def _sane_translation(src, zh):
    """过滤坏译文：模型回抄术语表/超长输出视为失败。"""
    if not zh:
        return ''
    # 仅拦截 "x = y" 式术语表回抄；n=400 这类合法内容不含空格等号，放行
    if ' = ' in zh or '术语' in zh or 'Terminology' in zh:
        return ''
    if len(zh) > max(80, 4 * max(len(src), 1)):
        return ''
    return zh


def _clean_cell_translation(text):
    if not text:
        return text
    text = re.sub(r'\s*[（(]\s*[)）]\s*$', '', text)
    text = re.sub(r'\s*[（(][А-Яа-яЁёA-Za-z\s]+[)）]\s*$', '', text)
    text = re.sub(r'^\d+[.)]\s*', '', text)
    text = re.sub(r'^(翻译[：:]|意思[是为][：:]|即[：:])\s*', '', text)
    return text.strip()


# ===== 辅助函数 =====

def _rect_in_any_table(rect, table_regions):
    """判断一个 rect 的中心点是否落在任何表格区域内。"""
    cx = (rect.x0 + rect.x1) / 2
    cy = (rect.y0 + rect.y1) / 2
    for region in table_regions:
        bx0, by0, bx1, by1 = region['bbox']
        if bx0 <= cx <= bx1 and by0 <= cy <= by1:
            return True
    return False


def _rect_in_table(rect, region):
    """判断一个 rect 的中心点是否落在指定表格区域内。"""
    cx = (rect.x0 + rect.x1) / 2
    cy = (rect.y0 + rect.y1) / 2
    bx0, by0, bx1, by1 = region['bbox']
    return bx0 <= cx <= bx1 and by0 <= cy <= by1


def _translate_with_retry(translate_fn, text, attempts=3):
    """在线 API 偶发 401/超时，失败退避重试，避免表格单元格整块漏翻。"""
    last = None
    for k in range(attempts):
        try:
            return translate_fn(text)
        except Exception as e:
            last = e
            time.sleep(1.0 * (k + 1))
    raise last


def _parallel_translate(items, translate_fn, workers=None):
    """并行翻译，返回 {index: translated_text}。"""
    results = {}
    if not items:
        return results
    workers = min(len(items), workers or TRANSLATE_WORKERS)
    with ThreadPoolExecutor(max_workers=max(workers, 1)) as executor:
        future_map = {
            executor.submit(_translate_with_retry, translate_fn, seg['text']): i
            for i, seg in items
        }
        for future in as_completed(future_map):
            idx = future_map[future]
            try:
                results[idx] = future.result()
            except Exception as e:
                logger.warning(f"翻译失败: {e}")
    return results


# ===== 页面处理 =====

def _process_text_segments(page, src_page, lang_in, translate_fn):
    """处理无表格页面：提取文本 → 按段翻译 → redact 原文 → 写入译文。"""
    from translate_service import ensure_output_font, extract_page_segments_with_rects, _needs_translation, \
        group_lines_into_paragraphs, plan_text_placement, max_bottom_for, split_segments_by_columns

    segments = extract_page_segments_with_rects(src_page)
    if not segments:
        return

    paragraphs = [
        p
        for col_segs in split_segments_by_columns(segments)
        for p in group_lines_into_paragraphs(col_segs, page_width=src_page.rect.width)
    ]
    to_translate = [(i, s) for i, s in enumerate(paragraphs) if _needs_translation(s['text'], lang_in)]
    if not to_translate:
        return

    translations = _parallel_translate(to_translate, translate_fn)

    # 写入前试排：装不下的段落保留原文（不涂白）
    plans = {}
    for k, (i, seg) in enumerate(to_translate):
        t = translations.get(i)
        if not t or t.strip() == seg['text'].strip():
            continue
        bottom = max_bottom_for(paragraphs, i, page.rect.height)
        placement = plan_text_placement(seg['rect'], t, TABLE_CELL_FONT_MAX, TABLE_CELL_FONT_MIN,
                                        max_bottom=bottom)
        if placement is not None:
            plans[i] = (placement, bottom)

    for i, seg in to_translate:
        if i in plans:
            page.add_redact_annot(seg['rect'], fill=(1, 1, 1))
    page.apply_redactions(images=0, graphics=0)

    for i, seg in to_translate:
        if i in plans:
            (_size, draw_rect), bottom = plans[i]
            _fit_textbox_font(page, draw_rect, translations[i], max_bottom=bottom)


def _process_page_with_tables(page, src_page, pdf_bytes, page_num, table_regions, lang_in, lang_out, translate_fn):
    """处理有表格的页面：非表格文本 + 表格单元格分别处理。"""
    from translate_service import extract_page_segments_with_rects, _needs_translation, \
        group_lines_into_paragraphs, plan_text_placement, max_bottom_for, split_segments_by_columns

    all_segments = extract_page_segments_with_rects(src_page)

    # 0. 校验表格区域：YOLO 会把密集正文误检为表格。提取不出表格结构、
    # 且区域内多为长散文行时视为误检，交还给普通段落处理，避免逐行小字
    # 写入与段落大字重叠。
    validated_regions = []
    for region in table_regions:
        table_struct = extract_table_structure(pdf_bytes, page_num, region['bbox'])
        if table_struct is not None and table_struct.has_border:
            validated_regions.append((region, table_struct))
            continue
        if table_struct is not None:
            # 无边框（text 策略）：内容确像表格才信任（多列、单元格短）
            non_empty = [c.text for c in table_struct.cells if c.text]
            long_cells = [t for t in non_empty if len(t) > 25]
            if table_struct.cols >= 2 and len(long_cells) < max(2, len(non_empty) // 3):
                validated_regions.append((region, table_struct))
                continue
        lines = [s for s in all_segments if _rect_in_table(s['rect'], region)]
        prose = [s for s in lines if len(s['text']) > 30]
        if lines and len(prose) >= max(2, len(lines) // 3):
            logger.info(f"第{page_num}页表格区域判为正文误检，回退普通段落处理")
        else:
            logger.info(f"第{page_num}页表格区域无可靠结构，回退普通段落处理")
        continue
    table_regions = [r for r, _ in validated_regions]

    # 1. 非表格区域文本（按逻辑段落合并，避免行级小文本框写不进译文）
    non_table_segments = [s for s in all_segments if not _rect_in_any_table(s['rect'], table_regions)]
    non_table_paragraphs = [
        p
        for col_segs in split_segments_by_columns(non_table_segments)
        for p in group_lines_into_paragraphs(col_segs, page_width=src_page.rect.width)
    ]
    non_table_to_translate = [(i, s) for i, s in enumerate(non_table_paragraphs)
                              if _needs_translation(s['text'], lang_in)]
    non_table_translations = _parallel_translate(non_table_to_translate, translate_fn)

    # 2. 表格单元格（按区域收集，同表统一字号）
    region_cells = []
    for region, table_struct in validated_regions:
        translate_table_cells(table_struct, lang_in, lang_out, translate_fn)
        cells = []
        for cell in table_struct.cells:
            if cell.translated and cell.translated != cell.text and cell.bbox != (0, 0, 0, 0):
                cx0, cy0, cx1, cy1 = cell.bbox
                inset = TABLE_CELL_INSET
                cell_rect = fitz.Rect(cx0 + inset, cy0 + inset, cx1 - inset, cy1 - inset)
                if cell_rect.width >= 5 and cell_rect.height >= 5:
                    cells.append((cell_rect, cell.translated))
        region_cells.append(cells)

    # 3. 写入前试排：装不下的保留原文（不涂白、不碎截）
    region_blockers = [fitz.Rect(*r['bbox']) for r, _ in validated_regions]
    para_plans = {}
    for k, (i, seg) in enumerate(non_table_to_translate):
        t = non_table_translations.get(i)
        if not t or t.strip() == seg['text'].strip():
            continue
        bottom = max_bottom_for(non_table_paragraphs, i, page.rect.height,
                                blockers=region_blockers)
        placement = plan_text_placement(seg['rect'], t, TABLE_CELL_FONT_MAX, TABLE_CELL_FONT_MIN,
                                        max_bottom=bottom)
        if placement is not None:
            para_plans[i] = (placement, bottom)

    cell_plans = []
    for cells in region_cells:
        candidates = []
        for cell_rect, translated in cells:
            if cell_rect.width < 6 or cell_rect.height < 5:
                continue
            placement = plan_text_placement(cell_rect, translated, TABLE_CELL_FONT_MAX, TABLE_CELL_FONT_MIN,
                                            max_bottom=cell_rect.y1 + 3, extend=True)
            if placement is not None:
                candidates.append((cell_rect, translated, placement))
        if not candidates:
            continue
        uniform = min(size for _r, _t, (size, _d) in candidates)
        for cell_rect, translated, (_s, _d) in candidates:
            placement = plan_text_placement(cell_rect, translated, uniform, uniform,
                                            max_bottom=cell_rect.y1 + 3, extend=True)
            if placement is not None:
                cell_plans.append((cell_rect, translated, placement))

    # 4. 统一 redact（一次 apply，只删文字保留图形）
    for i, seg in non_table_to_translate:
        if i in para_plans:
            page.add_redact_annot(seg['rect'], fill=(1, 1, 1))
    for cell_rect, _, _ in cell_plans:
        page.add_redact_annot(cell_rect, fill=(1, 1, 1))

    page.apply_redactions(images=0, graphics=0)

    # 5. 写入所有译文
    for i, seg in non_table_to_translate:
        if i in para_plans:
            (_size, draw_rect), bottom = para_plans[i]
            _fit_textbox_font(page, draw_rect, non_table_translations[i], max_bottom=bottom)
    for cell_rect, translated, (_size, draw_rect) in cell_plans:
        _fit_textbox_font(page, draw_rect, translated, max_bottom=cell_rect.y1 + 3)


# ===== 集成入口 =====

def translate_text_pdf_with_table_rebuild(
    task_id, pdf_bytes, lang_in, lang_out, on_progress, enhanced=False,
    call_llm_translate_func=None, call_enhanced_translate_func=None,
    build_hunyuan_prompt_func=None, table_overlay_func=None,
    rebuild_dual_func=None, model_instance=None,
):
    """
    表格翻译：矢量保留 + 精准文字替换。
    复制原始页面保留所有矢量内容，只替换需要翻译的文字。
    """
    if not TABLE_REBUILD_ENABLED:
        return table_overlay_func(task_id, pdf_bytes, lang_in, lang_out, on_progress, enhanced)

    src_doc = fitz.open(stream=pdf_bytes, filetype='pdf')

    # 检测所有页面的表格区域
    page_tables = {}
    for page_num in range(src_doc.page_count):
        tables = detect_tables_for_rebuild(src_doc[page_num], model_instance)
        if tables:
            page_tables[page_num] = tables

    if not page_tables:
        src_doc.close()
        return table_overlay_func(task_id, pdf_bytes, lang_in, lang_out, on_progress, enhanced)

    logger.info(f"任务 {task_id} 检测到 {sum(len(v) for v in page_tables.values())} 个表格区域，"
                f"涉及 {len(page_tables)} 页")

    # 构建翻译函数
    prompt_tmpl = build_hunyuan_prompt_func(lang_in, lang_out)
    if enhanced:
        translate_fn = lambda t: call_enhanced_translate_func(t, lang_in, lang_out)
    else:
        translate_fn = lambda t: call_llm_translate_func(t, lang_in, lang_out, prompt_tmpl)

    # 逐页处理
    mono_doc = fitz.open()
    total_pages = src_doc.page_count

    for page_num in range(total_pages):
        mono_doc.insert_pdf(src_doc, from_page=page_num, to_page=page_num)
        page = mono_doc[-1]

        if page_num in page_tables:
            _process_page_with_tables(
                page, src_doc[page_num], pdf_bytes, page_num,
                page_tables[page_num], lang_in, lang_out, translate_fn
            )
        else:
            _process_text_segments(page, src_doc[page_num], lang_in, translate_fn)

        on_progress(page_num + 1, total_pages)

    src_doc.close()
    mono_bytes = mono_doc.tobytes(garbage=3, deflate=True)
    mono_doc.close()

    logger.info(f"任务 {task_id} 矢量翻译完成")

    # 构建 dual
    try:
        dual_bytes = rebuild_dual_func(pdf_bytes, mono_bytes)
    except Exception as e:
        logger.warning(f"任务 {task_id} 重建 dual 失败: {e}")
        dual_bytes = pdf_bytes

    return mono_bytes, dual_bytes


# ===== pdf2zh 译后后处理：表格单元格 + 参考文献逐条 =====
# pdf2zh 正文原位替换质量好，但表格保留原文、参考文献整块成段。
# 以下在 pdf2zh 产出的 mono 上做后处理，均带"仍是原文"守卫防二次覆盖。

REF_START_RE = re.compile(r'^(\[\d{1,3}\]|\d{1,3}[.)、])\s')
REF_FONT_MAX = 9
REF_FONT_MIN = 5


def _extract_line_segments(page, clip=None):
    segments = []
    try:
        page_dict = page.get_text('dict') or {}
    except Exception:
        return segments
    for block in page_dict.get('blocks', []):
        if block.get('type') != 0:
            continue
        for line in block.get('lines', []):
            spans = line.get('spans', [])
            if not spans:
                continue
            text = ''.join(s.get('text', '') for s in spans).strip()
            if len(text) < 2:
                continue
            bbox = line.get('bbox')
            if not bbox:
                continue
            rect = fitz.Rect(bbox)
            if rect.width < 5 or rect.height < 5:
                continue
            if clip is not None:
                cx = (rect.x0 + rect.x1) / 2
                cy = (rect.y0 + rect.y1) / 2
                if not (clip.x0 <= cx <= clip.x1 and clip.y0 <= cy <= clip.y1):
                    continue
            segments.append({'text': text, 'rect': rect, 'scores': [1.0]})
    return segments


def detect_reference_blocks(page) -> list:
    """按行流检测参考文献区域（不依赖 fitz block 划分）。"""
    lines = []
    try:
        page_dict = page.get_text('dict') or {}
    except Exception:
        return []
    for block in page_dict.get('blocks', []):
        if block.get('type') != 0:
            continue
        for line in block.get('lines', []):
            text = ''.join(s.get('text', '') for s in line.get('spans', [])).strip()
            if text and line.get('bbox'):
                lines.append((text, fitz.Rect(line['bbox'])))
    # 先按水平重叠聚成栏，避免双栏参考文献的行按 y 序互相串组
    cols = []
    for text, rect in sorted(lines, key=lambda tl: (tl[1].y0, tl[1].x0)):
        for col in cols:
            overlap = min(rect.x1, col['x1']) - max(rect.x0, col['x0'])
            if overlap >= 0.5 * min(rect.width, col['x1'] - col['x0']):
                col['x0'] = min(col['x0'], rect.x0)
                col['x1'] = max(col['x1'], rect.x1)
                col['lines'].append((text, rect))
                break
        else:
            cols.append({'x0': rect.x0, 'x1': rect.x1, 'lines': [(text, rect)]})

    blocks = []
    for col in sorted(cols, key=lambda c: c['x0']):
        groups = []
        current = None
        for text, rect in sorted(col['lines'], key=lambda tl: tl[1].y0):
            if REF_START_RE.match(text):
                if current:
                    groups.append(current)
                current = [{'text': text, 'rect': rect}]
            elif current:
                last = current[-1]['rect']
                if rect.y0 - last.y1 > last.height * 1.5:
                    groups.append(current)
                    current = None
                else:
                    current.append({'text': text, 'rect': rect})
        if current:
            groups.append(current)

        merged = None
        for g in groups:
            g_rect = g[0]['rect']
            for item in g[1:]:
                g_rect = g_rect | item['rect']
            if merged is not None and g_rect.y0 - merged['rect'].y1 <= g_rect.height * 1.5:
                merged['lines'].extend((i['text'], i['rect']) for i in g)
                merged['rect'] = merged['rect'] | g_rect
                merged['entries'] += 1
            else:
                if merged is not None:
                    blocks.append(merged)
                merged = {
                    'lines': [(i['text'], i['rect']) for i in g],
                    'rect': g_rect,
                    'entries': 1,
                }
        if merged is not None:
            blocks.append(merged)

    return [b for b in blocks if b['entries'] >= 2]


def _join_ref(prev, cur):
    if prev and prev[-1].isascii() and prev[-1].isalnum() and \
            cur and cur[0].isascii() and cur[0].isalnum():
        return prev + ' ' + cur
    return prev + cur


def _group_reference_entries(lines) -> list:
    entries = []
    for text, rect in lines:
        if not entries or REF_START_RE.match(text):
            entries.append({'text': text, 'rect': fitz.Rect(rect)})
        else:
            e = entries[-1]
            e['text'] = _join_ref(e['text'], text)
            e['rect'] = e['rect'] | rect
    return entries


def _est_height(text, width, fs):
    try:
        from translate_service import output_font_obj
        w = output_font_obj().text_length(text, fontsize=fs)
    except Exception:
        w = len(text) * fs
    lines = max(1, math.ceil(w / max(width, 10)))
    return lines * fs * 1.3 + 2


def _process_references(mono_page, src_page, translate_fn, workers=None):
    """参考文献块：整块涂白后按条目顺序重排写回。"""
    blocks = detect_reference_blocks(src_page)
    if not blocks:
        return
    page_bottom = src_page.rect.height - 24

    for block in blocks:
        entries = _group_reference_entries(block['lines'])
        if not entries:
            continue

        # 保守策略：若多数条目已被 pdf2zh 主线就地翻译，则不再整块重写，避免英中叠印
        still = sum(1 for e in entries if _cell_still_original(mono_page, e['rect'], e['text']))
        if still * 2 < len(entries):
            continue

        res_map = _parallel_translate(
            [(i, {'text': e['text']}) for i, e in enumerate(entries)], translate_fn, workers)
        translated = [_sane_translation(entries[i]['text'], res_map.get(i, '')) or entries[i]['text']
                      for i in range(len(entries))]

        limit = page_bottom
        try:
            for b in src_page.get_text('blocks'):
                r = fitz.Rect(b[0], b[1], b[2], b[3])
                if r.y0 > block['rect'].y1 + 2 and \
                        r.x1 > block['rect'].x0 + 5 and r.x0 < block['rect'].x1 - 5:
                    limit = min(limit, r.y0 - 2)
        except Exception:
            pass

        width = block['rect'].width
        available = max(limit - block['rect'].y0, 40)

        from translate_service import ensure_output_font, measure_textbox

        def _needed(t, fs):
            """实测文本在栏宽下所需高度，杜绝写回溢出压行。"""
            h = int(fs * 1.3) + 2
            while measure_textbox(fitz.Rect(0, 0, width, h), t, fs) < 0 and h < 400:
                h += 2
            return h

        fs = REF_FONT_MIN
        heights = None
        for cand in (REF_FONT_MAX, 8, 7, 6, REF_FONT_MIN):
            heights = [_needed(t, cand) for t in translated]
            if sum(h + 2 for h in heights) <= available:
                fs = cand
                break
        else:
            heights = [_needed(t, REF_FONT_MIN) for t in translated]

        mono_page.add_redact_annot(block['rect'], fill=(1, 1, 1))
        mono_page.apply_redactions(images=0, graphics=0)

        fontname = ensure_output_font(mono_page)
        cursor = block['rect'].y0
        for text, h in zip(translated, heights):
            if cursor + h > limit:
                break
            rect = fitz.Rect(block['rect'].x0, cursor, block['rect'].x1, cursor + h + 2)
            mono_page.insert_textbox(rect, text, fontname=fontname, fontsize=fs, align=0)
            cursor += h + 2
        logger.info(f"参考文献块重排: {len(entries)} 条逐条翻译")


def _cell_still_original(mono_page, cell_rect, original_text):
    norm = lambda s: re.sub(r'\s+', '', s or '')
    if not norm(original_text):
        return False
    try:
        words = mono_page.get_text("words", clip=cell_rect)
    except Exception:
        return False
    mono_text = norm("".join(w[4] for w in words))
    if not mono_text:
        return False
    return mono_text == norm(original_text) or norm(original_text) in mono_text


def _region_still_original(mono_page, region_rect, paragraphs, min_coverage=0.8):
    """区域内原文是否仍在 mono 中（词序可能不同，按行覆盖率判断）。"""
    norm = lambda s: re.sub(r'\s+', '', s or '')
    texts = [norm(p['text']) for p in paragraphs if norm(p['text'])]
    if not texts:
        return False
    try:
        words = mono_page.get_text("words", clip=region_rect)
    except Exception:
        return False
    mono_text = norm("".join(w[4] for w in words))
    if not mono_text:
        return False
    hit = sum(1 for t in texts if t in mono_text)
    return hit >= max(1, int(len(texts) * min_coverage))


def _process_region_paragraphs(mono_page, src_page, region, translate_fn, group=True, workers=None):
    """区域兜底：按段（group=True）或逐行（group=False）翻译并原子涂白写回。

    表格区域用 group=False 逐行原位翻译，保持行位置与列对齐。
    """
    from translate_service import group_lines_into_paragraphs, plan_text_placement, \
        split_segments_by_columns

    segs = _extract_line_segments(src_page, clip=fitz.Rect(*region['bbox']))
    if not segs:
        return
    if group:
        paragraphs = [
            p
            for col_segs in split_segments_by_columns(segs)
            for p in group_lines_into_paragraphs(col_segs, page_width=src_page.rect.width)
        ]
    else:
        # 表格区域：逐行原位翻译（上一版的稳定行为），保持行位置与列对齐
        paragraphs = [p for p in segs if _should_translate_cell(p['text'])]

    if not paragraphs:
        return
    if not _region_still_original(mono_page, fitz.Rect(*region['bbox']), paragraphs,
                                  min_coverage=0.3):
        return

    res_map = _parallel_translate(
        [(i, {'text': p['text']}) for i, p in enumerate(paragraphs)], translate_fn, workers)
    translated = [_sane_translation(paragraphs[i]['text'], res_map.get(i, '')) or paragraphs[i]['text']
                  for i in range(len(paragraphs))]

    # 字号上限跟随原表行高，避免译文比原文表格字体明显大
    med_h = sorted(p['rect'].height for p in paragraphs)[len(paragraphs) // 2]
    max_fs = min(TABLE_CELL_FONT_MAX, max(6.0, med_h * 0.85))

    for i, (para, text) in enumerate(zip(paragraphs, translated)):
        if not text or text.strip() == para['text'].strip():
            continue
        next_top = region['bbox'][3] + 12
        for other in paragraphs[i + 1:]:
            o = other['rect']
            overlap = min(o.x1, para['rect'].x1) - max(o.x0, para['rect'].x0)
            if o.y0 > para['rect'].y1 and overlap >= 0.5 * min(o.width, para['rect'].width):
                next_top = o.y0 - 1
                break
        placement = plan_text_placement(para['rect'], text,
                                        max_fs, TABLE_CELL_FONT_MIN,
                                        max_bottom=next_top, extend=True)
        if placement is None:
            continue
        try:
            mono_page.add_redact_annot(para['rect'], fill=(1, 1, 1))
            mono_page.apply_redactions(images=0, graphics=0)
            _size, draw_rect = placement
            _fit_textbox_font(mono_page, draw_rect, text, max_size=max_fs, max_bottom=next_top)
        except Exception as e:
            logger.warning(f"区域段落回填失败: {e}")


def _process_mono_page(mono_page, src_page, src_pdf_bytes, page_num, model, translate_fn, workers=None):
    # 参考文献逐条（pdf2zh 会整块成段）
    _process_references(mono_page, src_page, translate_fn, workers)

    regions = detect_tables_for_rebuild(src_page, model)
    if not regions:
        return

    validated = []
    # 表格区域统一逐行原位翻译：pdfplumber 对三线表常提取出整列巨格，
    # 单元格路径会把整列译文堆叠错位；逐行路径在旧版验证过最稳
    unvalidated = list(regions)

    for region in unvalidated:
        _process_region_paragraphs(mono_page, src_page, region, translate_fn, group=False, workers=workers)

    from translate_service import plan_text_placement

    cell_plans = []
    for region, struct in validated:
        translate_table_cells(struct, 'en', 'zh', translate_fn)
        candidates = []
        for cell in struct.cells:
            if not cell.translated or cell.translated == cell.text or cell.bbox == (0, 0, 0, 0):
                continue
            cx0, cy0, cx1, cy1 = cell.bbox
            cell_rect = fitz.Rect(cx0 + TABLE_CELL_INSET, cy0 + TABLE_CELL_INSET,
                                  cx1 - TABLE_CELL_INSET, cy1 - TABLE_CELL_INSET)
            if cell_rect.width < 6 or cell_rect.height < 5:
                continue
            if not _cell_still_original(mono_page, cell_rect, cell.text):
                continue
            placement = plan_text_placement(cell_rect, cell.translated,
                                            TABLE_CELL_FONT_MAX, TABLE_CELL_FONT_MIN,
                                            max_bottom=cell_rect.y1 + 3, extend=True)
            if placement is not None:
                candidates.append((cell_rect, cell.translated, placement))
        if not candidates:
            continue
        uniform = min(size for _r, _t, (size, _d) in candidates)
        for cell_rect, translated, (_s, _d) in candidates:
            placement = plan_text_placement(cell_rect, translated, uniform, uniform,
                                            max_bottom=cell_rect.y1 + 3, extend=True)
            if placement is not None:
                cell_plans.append((cell_rect, translated, placement))

    done = 0
    written_rects = []
    for cell_rect, translated, (_size, draw_rect) in cell_plans:
        try:
            mono_page.add_redact_annot(cell_rect, fill=(1, 1, 1))
            mono_page.apply_redactions(images=0, graphics=0)
            _fit_textbox_font(mono_page, draw_rect, translated, max_bottom=cell_rect.y1 + 3)
            done += 1
            written_rects.append(cell_rect)
        except Exception as e:
            logger.warning(f"单元格回填失败: {e}")
    if done:
        logger.info(f"第{page_num}页表格后处理: {done}/{len(cell_plans)} 个单元格回填译文")


def post_process_mono(mono_bytes: bytes, src_pdf_bytes: bytes, translate_fn, model,
                      workers: int = 16) -> bytes:
    """pdf2zh 译后后处理主入口：表格单元格翻译 + 参考文献逐条。失败页跳过。"""
    mono_doc = fitz.open(stream=mono_bytes, filetype='pdf')
    src_doc = fitz.open(stream=src_pdf_bytes, filetype='pdf')

    total = min(mono_doc.page_count, src_doc.page_count)
    try:
        for page_num in range(total):
            try:
                _process_mono_page(mono_doc[page_num], src_doc[page_num],
                                   src_pdf_bytes, page_num, model, translate_fn, workers)
            except Exception as e:
                logger.warning(f"第{page_num}页后处理失败，跳过: {e}")
    finally:
        src_doc.close()

    out = mono_doc.tobytes(garbage=3, deflate=True)
    mono_doc.close()
    return out


# ===== 表格文本列：按栏聚类整体重排回填 =====

def _reflow_segments(mono_page, segs, translate_fn, limit):
    """把一组同栏行整体涂白、按序堆叠写回（译文或原文），用于表格文本列。"""
    from translate_service import ensure_output_font, measure_textbox

    union = segs[0]['rect']
    for s in segs[1:]:
        union = union | s['rect']

    norm = lambda s: re.sub(r'\s+', '', s or '')

    def _cur(rect):
        words = mono_page.get_text("words", clip=rect)
        return "".join(w[4] for w in words)

    texts = []
    to_tr = []
    for i, s in enumerate(segs):
        cur = _cur(s['rect'])
        still_original = not cur.strip() or norm(s['text']) in norm(cur)
        if still_original and _should_translate_cell(s['text']):
            to_tr.append((i, s))
            texts.append(None)
        elif still_original:
            texts.append(s['text'])
        else:
            texts.append(cur)

    res = _parallel_translate(to_tr, translate_fn)
    for i, s in to_tr:
        texts[i] = _sane_translation(s['text'], res.get(i, '')) or s['text']

    width = union.width
    limit = max(limit, union.y1 + 2)
    available = max(limit - union.y0, 20)
    fs, heights = 5, None
    for cand in (10, 9, 8, 7, 6, 5):
        heights = [_est_height(t, width, cand) for t in texts]
        if sum(h + 2 for h in heights) <= available:
            fs = cand
            break

    mono_page.add_redact_annot(union, fill=(1, 1, 1))
    mono_page.apply_redactions(images=0, graphics=0)

    fontname = ensure_output_font(mono_page)
    cursor = union.y0
    for text, h in zip(texts, heights):
        if cursor >= limit - 2:
            break
        while measure_textbox(fitz.Rect(0, 0, width, h), text, fs) < 0 and cursor + h + 8 <= limit:
            h += 6
        write_fs = fs
        while measure_textbox(fitz.Rect(0, 0, width, h), text, write_fs) < 0 and write_fs > 5:
            write_fs -= 1
        rect = fitz.Rect(union.x0, cursor, union.x1,
                         max(min(cursor + h + 2, limit), cursor + 4))
        mono_page.insert_textbox(rect, text, fontname=fontname, fontsize=write_fs, align=0)
        cursor += h + 2


def cluster_lines_by_column(segs):
    """按水平重叠把行聚成栏簇。"""
    clusters = []
    for s in sorted(segs, key=lambda x: (x['rect'].y0, x['rect'].x0)):
        r = s['rect']
        for cl in clusters:
            overlap = min(r.x1, cl['x1']) - max(r.x0, cl['x0'])
            if overlap >= 0.5 * min(r.width, cl['x1'] - cl['x0']):
                cl['x0'] = min(cl['x0'], r.x0)
                cl['x1'] = max(cl['x1'], r.x1)
                cl['segs'].append(s)
                break
        else:
            clusters.append({'x0': r.x0, 'x1': r.x1, 'segs': [s]})
    return [cl['segs'] for cl in sorted(clusters, key=lambda c: c['x0'])]


# ===== 文档级术语表 =====

_STOP = {'the', 'of', 'in', 'and', 'with', 'for', 'to', 'a', 'an', 'was', 'were',
         'is', 'are', 'on', 'at', 'by', 'or', 'as', 'be', 'been', 'being', 'than',
         'that', 'this', 'these', 'those', 'from', 'into', 'after', 'before', 'not',
         'no', 'yes', 'et', 'al', 'vs', 'per', 'via', 'between', 'during', 'each'}


def extract_doc_terms(src_bytes, max_terms=40):
    """从全文提取高频术语短语（2/3-gram，出现>=3 次）。"""
    import re as _re
    doc = fitz.open(stream=src_bytes, filetype='pdf')
    words_all = []
    try:
        for page in doc:
            words_all.extend(w[4] for w in page.get_text('words'))
    finally:
        doc.close()

    clean = [w.strip('.,;:()[]%"\'').lower() for w in words_all]
    clean = [w for w in clean if w and _re.match(r'^[a-z][a-z\-]+$', w) and w not in _STOP]

    from collections import Counter
    bi = Counter(zip(clean, clean[1:]))
    tri = Counter(zip(clean, clean[1:], clean[2:]))
    bi = {f"{a} {b}": c for (a, b), c in bi.items() if c >= 3}
    tri = {f"{a} {b} {c}": n for (a, b, c), n in tri.items() if n >= 3}

    terms = []
    for t, n in sorted(tri.items(), key=lambda kv: -kv[1]):
        if not any(len(set(t.split()) & set(x.split())) >= 2 for x in terms):
            terms.append(t)
    for t, n in sorted(bi.items(), key=lambda kv: -kv[1]):
        if not any(len(set(t.split()) & set(x.split())) >= 2 for x in terms):
            terms.append(t)
        if len(terms) >= max_terms:
            break
    return terms[:max_terms]


# ============================================================
# 方案1: 静态术语库 (权威药品/医学术语对照)
# 数据源: terms_all_cleaned.jsonl (60,487 条清洗后术语)
# 自包含实现，不依赖 translate/pipeline/glossary.py，便于部署到生产服务器
# ============================================================

_STATIC_GLOSSARY = None   # {en_lower: zh}
_STATIC_INDEX = None      # {word: [term, ...]} 倒排索引

# 倒排索引停用词：出现在太多术语中，索引会导致候选集爆炸
_TERMS_INDEX_STOPWORDS = {
    "of", "and", "for", "the", "in", "on", "at", "to", "a", "an", "with", "without",
    "by", "from", "up", "about", "into", "through", "during", "including",
}


def _terms_glossary_path():
    """定位静态术语库文件 (env 优先，本地/远程多路径回退)。找不到返回 None。"""
    candidates = [
        os.getenv('TERMS_GLOSSARY_PATH'),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'terminologies', 'terms_all_cleaned.jsonl'),
        '/workspace/Ranxd/datasets/terminologies/terms_all_cleaned.jsonl',
        '/root/Med_translate/terminologies/terms_all_cleaned.jsonl',
    ]
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return None


def _load_static_glossary():
    """加载静态术语库 + 构建倒排索引 (进程级缓存)。

    Returns: (glossary dict, index dict)。文件缺失/损坏时返回 ({}, {})，调用方优雅降级。
    """
    global _STATIC_GLOSSARY, _STATIC_INDEX
    if _STATIC_GLOSSARY is not None:
        return _STATIC_GLOSSARY, _STATIC_INDEX

    gloss = {}
    path = _terms_glossary_path()
    if path:
        try:
            with open(path, encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    d = json.loads(line)
                    en = (d.get('source_term') or '').strip().lower()
                    zh = (d.get('target_term') or '').strip()
                    if en and zh and en not in gloss:
                        gloss[en] = zh
            logger.info(f'[glossary] 静态术语库加载 {len(gloss)} 条 from {path}')
        except Exception as e:
            logger.warning(f'[glossary] 静态术语库加载失败 ({path}): {e}')
            gloss = {}
    else:
        logger.warning('[glossary] 未找到静态术语库文件，回退纯模型自译 '
                       '(设置 TERMS_GLOSSARY_PATH 或放置 terminologies/terms_all_cleaned.jsonl)')

    index = {}
    for term in gloss:
        for word in term.split():
            if word in _TERMS_INDEX_STOPWORDS:
                continue
            index.setdefault(word, []).append(term)

    _STATIC_GLOSSARY = gloss
    _STATIC_INDEX = index
    return gloss, index


_STATIC_REGEX_CACHE = {}


def _static_term_regex(en):
    """词边界匹配，末词允许复数 s；避免子串假阳性。带缓存。"""
    pat = _STATIC_REGEX_CACHE.get(en)
    if pat is None:
        words = en.split()
        last = re.escape(words[-1])
        prefix = r"\s+".join(re.escape(w) for w in words[:-1])
        body = f"{prefix}\\s+{last}" if prefix else last
        pat = re.compile(rf"(?<![a-z0-9]){body}(?:s)?(?![a-z0-9])", re.I)
        _STATIC_REGEX_CACHE[en] = pat
    return pat


def _extract_doc_text(src_bytes):
    """提取 PDF 全文文本 (用于静态术语匹配)。"""
    doc = fitz.open(stream=src_bytes, filetype='pdf')
    try:
        parts = [page.get_text('text') for page in doc]
        return '\n'.join(parts)
    finally:
        doc.close()


def _match_static_terms(text, top_k=40):
    """在全文中匹配静态术语库，返回 {en: zh} (最长优先，去覆盖)。

    三重优化 (与 translate/pipeline/glossary.py 一致):
    1. 倒排索引(排除停用词)缩小候选
    2. 字符串包含预过滤
    3. 正则词边界验证
    """
    gloss, index = _load_static_glossary()
    if not gloss or not text:
        return {}
    lower = text.lower()

    # Step 1: 倒排索引查候选
    text_words = set(lower.split())
    candidates = set()
    for w in text_words:
        if w in index and w not in _TERMS_INDEX_STOPWORDS:
            candidates.update(index[w])
    if not candidates:
        return {}

    # Step 2+3: 字符串包含预过滤 + 正则验证
    matched = [t for t in candidates if t in lower and _static_term_regex(t).search(lower)]
    if not matched:
        return {}

    # Step 4: 最长优先，去掉被长术语覆盖的短术语
    matched.sort(key=len, reverse=True)
    result = {}
    covered = []
    for t in matched:
        if any(t in c for c in covered):
            continue
        result[t] = gloss[t]
        covered.append(t)
        if len(result) >= top_k:
            break
    return result


# ============================================================
# 方案5+3: 规则音译兜底 (未收录药名)
# 数据源: stem_rules_v3.json (INN 词干→中文后缀) + syllable_table_v3.json (音节→汉字)
# 静态术语库查不到的"药名样"token → 词干后缀(确定) + 前缀音节音译(统计)
# 自包含实现; artifacts 缺失时优雅降级(跳过音译, 回退模型自译, 不报错)
# ============================================================

_TRANSLIT_STEM_RULES = None   # {stem: {'zh_suffix': ..}}
_TRANSLIT_SYL = None          # {syllable: {zh: count}}
_TRANSLIT_CHAR = None         # {char: {zh: count}}

# 可安全用于"全文扫描提取"的特异药名后缀 (排除 cept/pride/tan/dil/sone/dine 等歧义词干,
# 避免 concept/pride/iodine 之类普通英文词被误判为药名)
_DRUG_SUFFIX_WHITELIST = sorted({
    'tinib', 'sidenib', 'zanib', 'vanib', 'serib', 'gratinib', 'rectinib', 'parib',
    'ciclib', 'zomib', 'sertib', 'lisib', 'rasib', 'nib', 'sib', 'estrant',
    'tumumab', 'cizumab', 'lizumab', 'tuximab', 'vudumab', 'iximab', 'zumab', 'lumab',
    'omab', 'mumab', 'sumab', 'mab', 'deruxtecan', 'vedotin', 'govitecan',
    'soravtansine', 'mafodine',
    'gliflozin', 'gliptin', 'glutide', 'dutide', 'exanatide',
    'sartan', 'pril', 'olol', 'dipine', 'statin', 'vastatin', 'setron', 'triptan',
    'coxib', 'profen', 'lukast', 'terol', 'ditan', 'gepan',
    'cillin', 'mycin', 'cycline', 'penem', 'floxacin', 'ciclovir', 'conazole',
    'nidazole', 'previr', 'asvir', 'buvir', 'fosbuvir',
    'platin', 'mustine', 'trexate', 'metrexate', 'asparaginase',
    'caine', 'epam', 'azolam', 'barbital', 'hydantoin',
    'insulin', 'heparin', 'interferon', 'leukin', 'dronate', 'methasone', 'cortisone',
    'prednisone', 'estradiol', 'solone',
}, key=len, reverse=True)
_DRUG_MIN_LEN = 6
# 英文音节首音簇 (合法 onset, 拆分时应整体跟后面的元音)
_ONSET_CLUSTERS = {'bl', 'br', 'ch', 'cl', 'cr', 'dr', 'fl', 'fr', 'gl', 'gr', 'pl',
                   'pr', 'sc', 'sh', 'sk', 'sl', 'sm', 'sn', 'sp', 'st', 'sw', 'th',
                   'tr', 'tw', 'wh', 'wr', 'str', 'spr', 'thr', 'scr', 'spl', 'squ',
                   'ph', 'kn', 'gn', 'pf', 'tl', 'kl'}


def _translit_data_paths():
    """定位音译 artifacts。返回 (stem_rules_path, syllable_path) 或 (None, None)。"""
    dirs = []
    env = os.getenv('TRANSLIT_DATA_DIR')
    if env:
        dirs.append(env)
    gp = _terms_glossary_path()
    if gp:
        dirs.append(os.path.dirname(gp))
    dirs.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'terminologies'))
    dirs.append('/workspace/Ranxd/sft_medfull_drug_v2/results/transliteration')
    for d in dirs:
        sr = os.path.join(d, 'stem_rules_v3.json')
        st = os.path.join(d, 'syllable_table_v3.json')
        if os.path.exists(sr) and os.path.exists(st):
            return sr, st
    return None, None


def _load_translit():
    """加载音译数据 (进程级缓存)。缺失返回 ({}, {}, {})，调用方优雅降级。"""
    global _TRANSLIT_STEM_RULES, _TRANSLIT_SYL, _TRANSLIT_CHAR
    if _TRANSLIT_STEM_RULES is not None:
        return _TRANSLIT_STEM_RULES, _TRANSLIT_SYL, _TRANSLIT_CHAR
    stem_rules, syl, char = {}, {}, {}
    stem_path, syl_path = _translit_data_paths()
    if stem_path and syl_path:
        try:
            with open(stem_path, encoding='utf-8') as f:
                stem_rules = json.load(f)
            with open(syl_path, encoding='utf-8') as f:
                d = json.load(f)
                syl = d.get('syllable', {})
                char = d.get('char', {})
            logger.info(f'[translit] 音译数据加载: {len(stem_rules)} 词干, {len(syl)} 音节, '
                        f'{len(char)} 字符兜底 from {os.path.dirname(stem_path)}')
        except Exception as e:
            logger.warning(f'[translit] 音译数据加载失败: {e}')
            stem_rules, syl, char = {}, {}, {}
    else:
        logger.warning('[translit] 未找到 stem_rules_v3.json/syllable_table_v3.json，'
                       '未收录药名回退模型自译 (设置 TRANSLIT_DATA_DIR 或放入 terminologies/)')
    _TRANSLIT_STEM_RULES, _TRANSLIT_SYL, _TRANSLIT_CHAR = stem_rules, syl, char
    return stem_rules, syl, char


def _split_syllables(word):
    """音节拆分 (处理辅音簇 onset: infigra→in-fi-gra, 而非 i-nfi-gra)。"""
    word = word.lower()
    vowels = 'aeiouy'
    syllables = []
    i, n, cur = 0, len(word), ''
    while i < n:
        ch = word[i]
        if ch in vowels:
            cur += ch
            i += 1
            while i < n and word[i] in vowels:
                cur += word[i]
                i += 1
            cons = ''
            while i < n and word[i] not in vowels:
                cons += word[i]
                i += 1
            if not cons:
                syllables.append(cur)
                cur = ''
                break
            if i >= n:
                cur += cons
                syllables.append(cur)
                cur = ''
                break
            if cons in _ONSET_CLUSTERS or len(cons) == 1:
                syllables.append(cur)
                cur = cons
            else:
                for sp in range(1, len(cons)):
                    rest = cons[sp:]
                    if rest in _ONSET_CLUSTERS or len(rest) == 1:
                        syllables.append(cur + cons[:sp])
                        cur = rest
                        break
                else:
                    syllables.append(cur + cons[0])
                    cur = cons[1:]
        else:
            cur += ch
            i += 1
    if cur:
        syllables.append(cur)
    return [s for s in syllables if s]


def _transliterate_prefix(prefix_en, syl_table, char_table):
    """前缀音译: 音节精确 → 模糊音节 → 单字符兜底。返回 (中文, 明细)。"""
    from collections import Counter
    if not prefix_en:
        return '', []
    syls = _split_syllables(prefix_en)
    result, detail = [], []
    for s in syls:
        if s in syl_table:
            best = max(syl_table[s].items(), key=lambda x: x[1])[0]
            result.append(best)
            detail.append((s, best, 'exact'))
            continue
        best_match, best_score = None, 0
        for ts in syl_table:
            if abs(len(ts) - len(s)) > 1:
                continue
            score = sum(1 for a, b in zip(s, ts) if a == b) / max(len(s), len(ts))
            if score > best_score:
                best_score, best_match = score, ts
        if best_match and best_score >= 0.55:
            best = max(syl_table[best_match].items(), key=lambda x: x[1])[0]
            result.append(best)
            detail.append((s, best, f'fuzzy:{best_match}'))
            continue
        char_counts = Counter()
        for ch in s:
            if ch in char_table:
                for z, c in char_table[ch].items():
                    char_counts[z] += c
        if char_counts:
            best = char_counts.most_common(1)[0][0]
            result.append(best)
            detail.append((s, best, 'char'))
        else:
            result.append('?')
            detail.append((s, '?', 'none'))
    return ''.join(result), detail


def _transliterate_drug(drug_en, stem_rules, syl_table, char_table):
    """药名(单/多 token) → 中文音译。不可靠(含?/残留英文/长度异常)时返回 ''。"""
    drug_clean = (drug_en or '').lower().strip()
    words = [w for w in drug_clean.replace('-', ' ').split() if w and w != 'fam']
    if not words:
        return ''
    stem_keys = sorted(stem_rules.keys(), key=len, reverse=True)
    parts = []
    for word in words:
        matched = None
        for stem in stem_keys:
            if word.endswith(stem) and len(word) > len(stem):
                matched = stem
                break
        if matched:
            zh_suf = stem_rules[matched].get('zh_suffix', '')
            prefix_en = word[:-len(matched)]
            prefix_zh, _ = _transliterate_prefix(prefix_en, syl_table, char_table)
            parts.append((prefix_zh or '') + zh_suf)
        else:
            prefix_zh, _ = _transliterate_prefix(word, syl_table, char_table)
            parts.append(prefix_zh or '')
    out = ''.join(parts)
    if not out or '?' in out:
        return ''
    if re.search(r'[a-z]', out):          # 残留英文 → 不可靠, 放弃注入
        return ''
    if not (2 <= len(out) <= 15):
        return ''
    return out


def _extract_unseen_drugs(text, gloss, limit=20):
    """全文扫描"药名样"token (静态库未收录) → 规则音译，返回 {en_lower: zh}。"""
    stem_rules, syl_table, char_table = _load_translit()
    if not stem_rules or not text:
        return {}
    gloss_lower = {k.lower() for k in gloss}
    found = {}
    for m in re.finditer(r'[A-Za-z][A-Za-z\-]+', text):
        raw = m.group(0)
        if raw.isupper():                 # 全大写多为缩写, 跳过
            continue
        w = raw.lower().strip('-')
        if len(w) < _DRUG_MIN_LEN or w in gloss_lower or w in found:
            continue
        core = w.replace('-', '')
        if not any(core.endswith(sfx) and len(core) > len(sfx) + 1
                   for sfx in _DRUG_SUFFIX_WHITELIST):
            continue
        zh = _transliterate_drug(w, stem_rules, syl_table, char_table)
        if zh:
            found[w] = zh
            if len(found) >= limit:
                break
    return found


def build_doc_glossary(src_bytes, translate_fn, max_terms=40, workers=None):
    """提取术语并翻译，返回 {en: zh}。

    三级优先:
    1. 静态术语库(权威药品/医学术语对照, 药名准确度 57.9%→92.1%)
    1.5 未收录药名规则音译(INN 词干 + 音节表, 静态库查不到的"药名样"token)
    2. 模型自译补充(高频短语, 填满剩余预算)

    任一级数据/文件缺失均优雅降级到下一级, 不报错。
    """
    glossary = {}
    doc_text = ''
    try:
        doc_text = _extract_doc_text(src_bytes)
    except Exception as e:
        logger.warning(f'[glossary] 全文提取失败: {e}')

    # 1. 静态术语库匹配 (权威对照，优先级最高，含单词药名)
    try:
        static_matched = _match_static_terms(doc_text, top_k=max_terms)
        if static_matched:
            glossary.update(static_matched)
            logger.info(f'[glossary] 静态术语库命中 {len(static_matched)} 条')
    except Exception as e:
        logger.warning(f'[glossary] 静态术语库匹配失败，回退模型自译: {e}')

    # 1.5 未收录药名规则音译 (静态库没有的"药名样"token → 词干后缀 + 前缀音节音译)
    try:
        drug_budget = max_terms - len(glossary)
        if drug_budget > 0 and doc_text:
            novel = _extract_unseen_drugs(doc_text, glossary, limit=min(20, drug_budget))
            if novel:
                glossary.update(novel)
                preview = ', '.join(f'{k}→{v}' for k, v in list(novel.items())[:5])
                logger.info(f'[glossary] 未收录药名音译 {len(novel)} 条: {preview}')
    except Exception as e:
        logger.warning(f'[glossary] 药名音译失败: {e}')

    # 2. 模型自译补充 (静态库+音译都没覆盖的高频短语，填满 max_terms 预算)
    remaining = max_terms - len(glossary)
    if remaining > 0:
        terms = extract_doc_terms(src_bytes, remaining)
        gloss_lower = {k.lower() for k in glossary}
        terms = [t for t in terms if t.lower() not in gloss_lower]
        if terms:
            res = _parallel_translate([(i, {'text': t}) for i, t in enumerate(terms)], translate_fn, workers)
            for i, t in enumerate(terms):
                zh = (res.get(i) or '').strip()
                zh = re.sub(r'^[\s•·\-–—]+', '', zh)
                zh = re.sub(r'[\s.。]+$', '', zh)
                if zh and '\n' not in zh and zh != t and not _re_match_ascii_only(zh):
                    glossary[t] = zh
    return glossary


def _re_match_ascii_only(s):
    import re as _re
    return bool(_re.match(r'^[A-Za-z\s\-.,]+$', s))


def glossary_prompt_text(glossary):
    return "; ".join(f"{k}={v}" for k, v in glossary.items())
