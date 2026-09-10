# PDF 表格翻译重建 - AI 实施指令

## 任务概述

在 `/home/xczy/xs/kuangye_ai/kuangye_ai-main/` 项目中实现 PDF 表格翻译的"整体重建"方案。当前的表格处理方式是逐行涂白回填（`translate_text_pdf_with_table_overlay` 函数），需要替换为：检测表格区域 → 提取结构 → 翻译单元格 → reportlab 重建表格 → 矢量贴回。

## 项目关键文件

- `translate_service.py` — 主服务文件（2327 行），包含所有翻译逻辑
- `requirements.txt` — 依赖清单
- 现有表格检测函数：`detect_table_regions`（第 522 行）
- 现有表格处理入口：`translate_text_pdf_with_table_overlay`（第 660 行）
- 现有 dual 重建函数：`rebuild_dual_side_by_side`（第 1397 行）
- 翻译调用函数：`call_llm_translate`（第 270 行）、`call_enhanced_translate`（第 296 行）
- 配置区域：第 29-90 行
- `run_translation` 入口：第 1834 行，其中第 1891 行判断 `table_page_ratio >= 0.4` 进入表格处理分支

## 现有依赖（无需新增说明）

- `pymupdf (fitz)` — PDF 读写
- `pdfplumber` — 表格结构提取（pdf2zh 已依赖）
- `DocLayout-YOLO` — 表格区域检测（ONNX 模型已加载）

## 需要新增的依赖

```
reportlab>=4.0
```

添加到 `requirements.txt` 中。

---

## 实施步骤

### 步骤 1：新建 `table_rebuild.py`

在 `/home/xczy/xs/kuangye_ai/kuangye_ai-main/table_rebuild.py` 创建文件，包含以下完整代码：

```python
"""PDF 表格翻译重建模块

独立于 translate_service.py，通过函数调用集成。
表格不做原位替换，只做整体重建：提取结构 → 翻译 → reportlab 渲染 → 矢量贴回。
"""

import io
import logging
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import fitz
import pdfplumber
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase.pdfmetrics import stringWidth, registerFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

logger = logging.getLogger(__name__)

# ===== 配置 =====
TABLE_REBUILD_ENABLED = True
TABLE_DETECTION_CONFIDENCE = 0.5
TABLE_BBOX_PADDING = 4
TABLE_MIN_SIZE = (50, 30)
TABLE_MIN_FONT_SIZE = 7
TABLE_MAX_FONT_SIZE = 12
TABLE_CELL_PADDING = 4
TABLE_HEIGHT_OVERFLOW_LIMIT = 1.15
TABLE_FONT_PATH = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
TABLE_FONT_NAME = 'DroidSansFallback'
TABLE_TRANSLATION_BATCH_SIZE = 20
TABLE_CELL_SEPARATOR = "\n[CELL]\n"

# ===== 字体注册 =====
_font_registered = False

def _ensure_font():
    global _font_registered
    if not _font_registered:
        try:
            registerFont(TTFont(TABLE_FONT_NAME, TABLE_FONT_PATH))
        except Exception:
            pass
        _font_registered = True


# ===== 数据结构 =====

@dataclass
class TableCell:
    text: str
    translated: str = ""
    row: int = 0
    col: int = 0
    rowspan: int = 1
    colspan: int = 1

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
    confidence: float = 0.0


# ===== 阶段 1：表格检测 =====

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


# ===== 阶段 2：表格结构提取 =====

def extract_table_structure(pdf_bytes: bytes, page_num: int, bbox: tuple):
    """提取表格结构，返回 TableStructure 或 None。使用内存模式，无临时文件。"""
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            if page_num >= len(pdf.pages):
                return None
            page = pdf.pages[page_num]
            x0, y0, x1, y1 = bbox
            cropped = page.within_bbox((x0, y0, x1, y1))

            # Level 1: 有线表格
            tables = cropped.find_tables(table_settings={
                "vertical_strategy": "lines",
                "horizontal_strategy": "lines",
                "intersection_x_tolerance": 5,
                "intersection_y_tolerance": 5,
            })
            if tables and tables[0].rows:
                return _parse_table(tables[0], bbox, page_num, has_border=True)

            # Level 2: 无线表格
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
    """将 pdfplumber table 对象转为 TableStructure。"""
    rows_data = table.extract()
    if not rows_data:
        return None

    num_rows = len(rows_data)
    num_cols = max(len(row) for row in rows_data)

    col_edges = sorted(set(c[0] for c in table.cells) | set(c[2] for c in table.cells))
    row_edges = sorted(set(c[1] for c in table.cells) | set(c[3] for c in table.cells))

    col_widths = [col_edges[i+1] - col_edges[i] for i in range(len(col_edges)-1)]
    row_heights = [row_edges[i+1] - row_edges[i] for i in range(len(row_edges)-1)]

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


# ===== 阶段 3：单元格批量翻译 =====

def translate_table_cells(table, lang_in, lang_out, translate_func):
    """
    批量翻译表格单元格。
    translate_func 签名: (text: str) -> str
    """
    texts_to_translate = []
    cell_indices = []

    for i, cell in enumerate(table.cells):
        if _should_translate_cell(cell.text):
            texts_to_translate.append(cell.text)
            cell_indices.append(i)
        else:
            cell.translated = cell.text

    if not texts_to_translate:
        return

    for batch_start in range(0, len(texts_to_translate), TABLE_TRANSLATION_BATCH_SIZE):
        batch = texts_to_translate[batch_start:batch_start + TABLE_TRANSLATION_BATCH_SIZE]
        batch_indices = cell_indices[batch_start:batch_start + TABLE_TRANSLATION_BATCH_SIZE]

        prompt = _build_table_translation_prompt(batch, lang_in, lang_out)
        try:
            raw_result = translate_func(prompt)
        except Exception as e:
            logger.warning(f"表格批量翻译调用失败: {e}, 降级逐 cell")
            for j, idx in enumerate(batch_indices):
                try:
                    table.cells[idx].translated = translate_func(batch[j]).strip()
                except Exception:
                    table.cells[idx].translated = batch[j]
            continue

        translated_cells = raw_result.split("[CELL]")
        translated_cells = [t.strip() for t in translated_cells if t.strip()]

        if len(translated_cells) == len(batch):
            for j, idx in enumerate(batch_indices):
                table.cells[idx].translated = translated_cells[j]
        else:
            logger.warning(
                f"表格批量翻译对齐失败: 期望 {len(batch)} 个, "
                f"得到 {len(translated_cells)} 个, 降级逐 cell"
            )
            for j, idx in enumerate(batch_indices):
                try:
                    table.cells[idx].translated = translate_func(batch[j]).strip()
                except Exception:
                    table.cells[idx].translated = batch[j]


def _should_translate_cell(text):
    if not text or not text.strip():
        return False
    text = text.strip()
    if re.match(r'^[\d.,% +\-$€¥£()]+$', text):
        return False
    if re.match(r'^https?://', text):
        return False
    if re.match(r'^[^\w一-鿿]+$', text):
        return False
    return True


def _build_table_translation_prompt(cells, lang_in, lang_out):
    from translate_service import LANG_NAMES
    target = LANG_NAMES.get(lang_out, lang_out)
    cells_text = TABLE_CELL_SEPARATOR.join(cells)
    return (
        f"将以下表格单元格内容翻译成{target}。\n"
        f"规则：\n"
        f"- 保持简洁精炼，适合表格显示\n"
        f"- 专有名词、品牌名、缩写保留原文\n"
        f"- 每个单元格翻译结果之间用 [CELL] 分隔\n"
        f"- 输入有 {len(cells)} 个单元格，输出必须也是 {len(cells)} 个\n"
        f"- 不要添加解释、编号或额外内容\n\n"
        f"输入：\n{cells_text}\n\n翻译结果："
    )


# ===== 阶段 4：自适应布局计算 =====

def calculate_adaptive_layout(table):
    """约束布局求解器，返回 col_widths/row_heights/font_size/padding/font_name。"""
    _ensure_font()
    total_width = table.bbox[2] - table.bbox[0]
    total_height = table.bbox[3] - table.bbox[1]
    padding = TABLE_CELL_PADDING

    col_weights = _calculate_col_weights(table)
    new_col_widths = _distribute_col_widths(col_weights, total_width, table, padding)

    font_size = min(TABLE_MAX_FONT_SIZE, _estimate_original_font_size(table))
    row_heights = None

    while font_size >= TABLE_MIN_FONT_SIZE:
        row_heights = _calculate_row_heights(table, new_col_widths, font_size, padding)
        if sum(row_heights) <= total_height * TABLE_HEIGHT_OVERFLOW_LIMIT:
            break
        font_size -= 0.5

    if row_heights is None:
        row_heights = _calculate_row_heights(table, new_col_widths, TABLE_MIN_FONT_SIZE, padding)
        font_size = TABLE_MIN_FONT_SIZE

    actual_height = sum(row_heights)
    if actual_height > total_height * TABLE_HEIGHT_OVERFLOW_LIMIT:
        scale = (total_height * TABLE_HEIGHT_OVERFLOW_LIMIT) / actual_height
        row_heights = [h * scale for h in row_heights]
        font_size = max(TABLE_MIN_FONT_SIZE, font_size * scale)

    return {
        "col_widths": new_col_widths,
        "row_heights": row_heights,
        "font_size": round(font_size, 1),
        "padding": padding,
        "font_name": TABLE_FONT_NAME,
    }


def _calculate_col_weights(table):
    weights = []
    for col_idx in range(table.cols):
        col_cells = [c for c in table.cells if c.col == col_idx and c.colspan == 1]
        if col_cells:
            ratios = []
            for c in col_cells:
                orig_len = max(len(c.text), 1)
                trans_len = max(len(c.translated), 1)
                ratios.append(trans_len / orig_len)
            ratios.sort()
            p75_idx = min(int(len(ratios) * 0.75), len(ratios) - 1)
            weights.append(ratios[p75_idx] * table.col_widths[col_idx])
        else:
            weights.append(table.col_widths[col_idx])
    return weights


def _distribute_col_widths(weights, total_width, table, padding):
    weight_sum = sum(weights)
    if weight_sum == 0:
        return [total_width / table.cols] * table.cols

    col_widths = [w / weight_sum * total_width for w in weights]

    min_char_width = stringWidth("国国", TABLE_FONT_NAME, TABLE_MIN_FONT_SIZE)
    min_col_width = min_char_width + padding * 2

    deficit = 0
    for i in range(len(col_widths)):
        if col_widths[i] < min_col_width:
            deficit += min_col_width - col_widths[i]
            col_widths[i] = min_col_width

    if deficit > 0:
        surplus_cols = [(i, col_widths[i] - min_col_width)
                       for i in range(len(col_widths))
                       if col_widths[i] > min_col_width]
        surplus_total = sum(s for _, s in surplus_cols)
        if surplus_total > 0:
            for i, surplus in surplus_cols:
                col_widths[i] -= deficit * (surplus / surplus_total)

    current_sum = sum(col_widths)
    if current_sum > 0:
        scale = total_width / current_sum
        col_widths = [w * scale for w in col_widths]
    return col_widths


def _calculate_row_heights(table, col_widths, font_size, padding):
    style = ParagraphStyle(
        'Measure',
        fontName=TABLE_FONT_NAME,
        fontSize=font_size,
        leading=font_size * 1.3,
        wordWrap='CJK',
    )

    row_heights = [0.0] * table.rows

    for cell in table.cells:
        cell_width = sum(col_widths[cell.col:cell.col + cell.colspan]) - padding * 2
        cell_width = max(cell_width, 10)

        text = (cell.translated or "")
        text = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        text = text.replace('\n', '<br/>')

        para = Paragraph(text, style)
        _, h = para.wrap(cell_width, 9999)
        cell_height = h + padding * 2

        per_row = cell_height / cell.rowspan
        for r in range(cell.row, cell.row + cell.rowspan):
            if r < len(row_heights):
                row_heights[r] = max(row_heights[r], per_row)

    min_row_height = font_size * 1.3 + padding * 2
    return [max(h, min_row_height) for h in row_heights]


def _estimate_original_font_size(table):
    if table.row_heights:
        avg_height = sum(table.row_heights) / len(table.row_heights)
        estimated = (avg_height - TABLE_CELL_PADDING * 2) / 1.3
        return max(TABLE_MIN_FONT_SIZE, min(TABLE_MAX_FONT_SIZE, estimated))
    return 10.0


# ===== 阶段 5：表格渲染 =====

def render_table_pdf(table, layout):
    """生成包含重建表格的单页 PDF 字节流。"""
    _ensure_font()
    total_width = sum(layout['col_widths'])
    total_height = sum(layout['row_heights'])
    font_name = layout['font_name']
    font_size = layout['font_size']
    padding = layout['padding']

    cell_style = ParagraphStyle(
        'TableCell',
        fontName=font_name,
        fontSize=font_size,
        leading=font_size * 1.3,
        wordWrap='CJK',
    )

    matrix = [[""] * table.cols for _ in range(table.rows)]

    for cell in table.cells:
        text = (cell.translated or "")
        text = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
        text = text.replace('\n', '<br/>')
        para = Paragraph(text, cell_style)
        matrix[cell.row][cell.col] = para

    t = Table(matrix, colWidths=layout['col_widths'], rowHeights=layout['row_heights'])

    style_commands = [
        ('FONTNAME', (0, 0), (-1, -1), font_name),
        ('FONTSIZE', (0, 0), (-1, -1), font_size),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), padding),
        ('BOTTOMPADDING', (0, 0), (-1, -1), padding),
        ('LEFTPADDING', (0, 0), (-1, -1), padding),
        ('RIGHTPADDING', (0, 0), (-1, -1), padding),
    ]

    if table.has_border:
        style_commands.append(('GRID', (0, 0), (-1, -1), 0.5, colors.black))
    else:
        style_commands.append(('LINEBELOW', (0, 0), (-1, -2), 0.3, colors.grey))

    for cell in table.cells:
        if cell.rowspan > 1 or cell.colspan > 1:
            end_col = min(cell.col + cell.colspan - 1, table.cols - 1)
            end_row = min(cell.row + cell.rowspan - 1, table.rows - 1)
            if end_col >= cell.col and end_row >= cell.row:
                style_commands.append((
                    'SPAN', (cell.col, cell.row), (end_col, end_row)
                ))

    t.setStyle(TableStyle(style_commands))

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(total_width, total_height))
    t.wrapOn(c, total_width, total_height)
    t.drawOn(c, 0, total_height - sum(layout['row_heights']))
    c.save()
    return buf.getvalue()


# ===== 阶段 6：贴回原 PDF =====

def overlay_rebuilt_table(page, table_bbox, table_pdf_bytes):
    """白色覆盖原表格区域 + 矢量贴入新表格。"""
    rect = fitz.Rect(table_bbox)

    shape = page.new_shape()
    shape.draw_rect(rect)
    shape.finish(color=None, fill=(1, 1, 1))
    shape.commit(overlay=True)

    table_doc = fitz.open("pdf", table_pdf_bytes)
    page.show_pdf_page(rect, table_doc, 0)
    table_doc.close()


# ===== 集成入口 =====

def translate_text_pdf_with_table_rebuild(
    task_id, pdf_bytes, lang_in, lang_out, on_progress, enhanced=False,
    call_llm_translate_func=None, call_enhanced_translate_func=None,
    build_hunyuan_prompt_func=None, table_overlay_func=None,
    rebuild_dual_func=None, model_instance=None,
):
    """
    替代 translate_text_pdf_with_table_overlay。
    表格区域独立重建，非表格区域走现有涂白回填。

    参数说明（由 translate_service.py 传入）：
    - call_llm_translate_func: translate_service.call_llm_translate
    - call_enhanced_translate_func: translate_service.call_enhanced_translate
    - build_hunyuan_prompt_func: translate_service.build_hunyuan_prompt
    - table_overlay_func: translate_service.translate_text_pdf_with_table_overlay
    - rebuild_dual_func: translate_service.rebuild_dual_side_by_side
    - model_instance: pdf2zh.doclayout.ModelInstance.value
    """
    if not TABLE_REBUILD_ENABLED:
        return table_overlay_func(task_id, pdf_bytes, lang_in, lang_out, on_progress, enhanced)

    prompt_tmpl = build_hunyuan_prompt_func(lang_in, lang_out)
    src_doc = fitz.open(stream=pdf_bytes, filetype='pdf')

    # 1. 检测所有页面的表格区域
    all_table_regions = []
    for page_num in range(src_doc.page_count):
        page = src_doc[page_num]
        tables = detect_tables_for_rebuild(page, model_instance)
        all_table_regions.extend(tables)
    src_doc.close()

    if not all_table_regions:
        return table_overlay_func(task_id, pdf_bytes, lang_in, lang_out, on_progress, enhanced)

    logger.info(f"任务 {task_id} 检测到 {len(all_table_regions)} 个表格区域，启动重建")

    # 2. Mask 表格区域
    masked_bytes = _mask_table_regions(pdf_bytes, all_table_regions)

    # 3. 对 masked PDF 做正文翻译
    mono_bytes, dual_bytes = table_overlay_func(
        task_id, masked_bytes, lang_in, lang_out, on_progress, enhanced
    )

    # 4. 对每个表格执行重建 pipeline
    if enhanced:
        def _translate_fn(text):
            return call_enhanced_translate_func(text, lang_in, lang_out)
    else:
        def _translate_fn(text):
            return call_llm_translate_func(text, lang_in, lang_out, prompt_tmpl)

    mono_doc = fitz.open(stream=mono_bytes, filetype='pdf')

    tables_by_page = defaultdict(list)
    for region in all_table_regions:
        tables_by_page[region['page_num']].append(region)

    def process_page_tables(page_num, regions):
        results = []
        for region in regions:
            try:
                table_struct = extract_table_structure(pdf_bytes, region['page_num'], region['bbox'])
                if table_struct is None:
                    results.append((region, None, "extract_failed"))
                    continue
                translate_table_cells(table_struct, lang_in, lang_out, _translate_fn)
                layout = calculate_adaptive_layout(table_struct)
                table_pdf = render_table_pdf(table_struct, layout)
                results.append((region, table_pdf, "success"))
            except Exception as e:
                logger.error(f"任务 {task_id} 表格重建失败 page={page_num}: {e}")
                results.append((region, None, "error"))
        return results

    all_results = []
    with ThreadPoolExecutor(max_workers=min(4, len(tables_by_page))) as executor:
        futures = {
            executor.submit(process_page_tables, pn, regions): pn
            for pn, regions in tables_by_page.items()
        }
        for future in as_completed(futures):
            try:
                all_results.extend(future.result())
            except Exception as e:
                logger.error(f"任务 {task_id} 并行处理异常: {e}")

    success_count = 0
    for region, table_pdf, status in all_results:
        if status == "success" and table_pdf:
            page = mono_doc[region['page_num']]
            overlay_rebuilt_table(page, region['bbox'], table_pdf)
            success_count += 1

    logger.info(f"任务 {task_id} 表格重建完成: {success_count}/{len(all_table_regions)} 成功")

    mono_bytes = mono_doc.tobytes(garbage=3, deflate=True)
    mono_doc.close()

    # 5. 重建 dual
    try:
        dual_bytes = rebuild_dual_func(pdf_bytes, mono_bytes)
    except Exception as e:
        logger.warning(f"任务 {task_id} 重建 dual 失败，保留涂白回填版本: {e}")

    return mono_bytes, dual_bytes


def _mask_table_regions(pdf_bytes, regions):
    """将表格区域涂白，防止后续翻译流程处理表格内文字。"""
    doc = fitz.open(stream=pdf_bytes, filetype='pdf')
    for region in regions:
        page = doc[region['page_num']]
        rect = fitz.Rect(region['bbox'])
        shape = page.new_shape()
        shape.draw_rect(rect)
        shape.finish(color=None, fill=(1, 1, 1))
        shape.commit(overlay=True)
    result = doc.tobytes()
    doc.close()
    return result
```

### 步骤 2：修改 `requirements.txt`

在 `/home/xczy/xs/kuangye_ai/kuangye_ai-main/requirements.txt` 末尾添加：

```
# ===== 表格重建 =====
reportlab>=4.0
```

### 步骤 3：修改 `translate_service.py`

需要修改的位置和内容：

#### 3.1 在文件顶部 import 区域（约第 23 行之后）添加：

```python
from table_rebuild import (
    TABLE_REBUILD_ENABLED,
    translate_text_pdf_with_table_rebuild,
)
```

#### 3.2 修改 `run_translation` 函数中的表格处理分支

找到 `translate_service.py` 第 1891-1931 行附近的代码块（`table_page_ratio >= 0.4` 的 if 分支），将整个 if 分支体替换为：

```python
        table_page_ratio = _detect_table_ratio(pdf_bytes)
        if table_page_ratio >= 0.4:
            logger.info(
                f'任务 {task_id} 文本型 PDF 表格页占比 {table_page_ratio:.0%}，'
                f'走表格重建路径'
            )

            def on_text_progress(current, total):
                with tasks_lock:
                    tasks[task_id]['progress'] = {'current': current, 'total': total}

            try:
                from pdf2zh.doclayout import ModelInstance
                mono_bytes, dual_bytes = translate_text_pdf_with_table_rebuild(
                    task_id=task_id,
                    pdf_bytes=pdf_bytes,
                    lang_in=lang_in,
                    lang_out=lang_out,
                    on_progress=on_text_progress,
                    enhanced=enhanced_mode,
                    call_llm_translate_func=call_llm_translate,
                    call_enhanced_translate_func=call_enhanced_translate,
                    build_hunyuan_prompt_func=build_hunyuan_prompt,
                    table_overlay_func=translate_text_pdf_with_table_overlay,
                    rebuild_dual_func=rebuild_dual_side_by_side,
                    model_instance=ModelInstance.value,
                )
            except Exception as e:
                logger.warning(f'任务 {task_id} 表格重建失败，回退涂白回填: {e}')
                mono_bytes, dual_bytes = translate_text_pdf_with_table_overlay(
                    task_id, pdf_bytes, lang_in, lang_out, on_text_progress,
                    enhanced=enhanced_mode,
                )

            pure_bytes = None
            if pure_mode:
                try:
                    pure_bytes = generate_pure_pdf(mono_bytes, lang_in, lang_out)
                except Exception as e:
                    logger.warning(f'任务 {task_id} 纯净版生成失败：{e}')

            with tasks_lock:
                tasks[task_id].update({
                    'status': 'done',
                    'mono': mono_bytes,
                    'dual': dual_bytes,
                    'pure': pure_bytes,
                    'source_bytes': pdf_bytes,
                    'lang_in': lang_in,
                    'lang_out': lang_out,
                })
            logger.info(f'任务 {task_id} 表格重建翻译完成')
            return
```

---

## 约束和注意事项

1. **不要删除** `translate_text_pdf_with_table_overlay` 函数，它作为 fallback 仍然需要。
2. **不要修改** 非表格相关的翻译路径（OCR 分支、pdf2zh 分支）。
3. `table_rebuild.py` 中的 `_build_table_translation_prompt` 会 `from translate_service import LANG_NAMES`，确保不产生循环导入（table_rebuild 只在函数内部运行时导入 translate_service 的常量，而 translate_service 在顶部导入 table_rebuild 的函数，不会循环）。
4. 如果 `TABLE_REBUILD_ENABLED = False`，整个新逻辑被跳过，完全走旧路径。
5. fitz.Page 对象不是线程安全的，所以"贴回"操作必须串行执行（代码中已处理）。
6. pdfplumber 使用 `io.BytesIO(pdf_bytes)` 内存模式，不写临时文件。

---

## 验证方法

实施完成后，按以下顺序验证：

1. `python -c "import table_rebuild; print('OK')"` — 确认模块可导入
2. `python translate_service.py` — 确认服务正常启动
3. 上传一个包含有线表格的 PDF，检查翻译结果中表格是否被正确重建
4. 上传一个无表格的 PDF，确认行为与修改前一致
5. 设置 `TABLE_REBUILD_ENABLED = False`，确认完全走旧逻辑
6. 上传一个扫描件 PDF（表格线是图片），确认 fallback 正常工作

---

## Fallback 逻辑总结

```
translate_text_pdf_with_table_rebuild 被调用
  |
  +-- TABLE_REBUILD_ENABLED == False → 直接调用 table_overlay_func（旧逻辑）
  |
  +-- 检测到 0 个表格 → 直接调用 table_overlay_func（旧逻辑）
  |
  +-- 检测到表格 → mask + 正文翻译 + 逐表格重建
  |     |
  |     +-- 单个表格 extract_table_structure 返回 None → 该表格保持涂白回填结果
  |     +-- 单个表格 pipeline 抛异常 → 该表格保持涂白回填结果
  |     +-- 全部表格处理完 → 贴回 mono + rebuild_dual
  |
  +-- 整个函数抛异常 → translate_service.py 中 try/except 捕获，回退 table_overlay_func
```
