# -*- coding: utf-8 -*-
"""图内文字翻译：图区域定位（DocLayout-YOLO cls=3）→ OCR（RapidOCR）→ LLM 翻译 → 擦除回写。

只处理栅格图（折线图/柱状图/流程图等）里的像素文字；
文本层里的文字由 pdf2zh 主线处理，不在此重复。
"""
import io
import logging
import re

import fitz
import numpy as np

from table_rebuild import detect_tables_for_rebuild, _translate_with_retry

logger = logging.getLogger(__name__)

FIGURE_DETECTION_CONFIDENCE = 0.35   # 问卷/示意图等整版图置信度常低于 0.5，放宽
FIGURE_CLASSES = (3, 4)              # 3=figure, 4=figure_caption（栅格图内的图注也走 OCR）
FIGURE_MIN_SIZE = (60, 40)          # PDF 点，过小的图不值得处理
OCR_RENDER_DPI = 280                 # 图区域渲染精度（影响小字 OCR 准确率）
OCR_MIN_CONF = 0.5
OCR_MIN_CHARS = 3                    # 少于 3 个字母的文本不翻
FIGURE_FONT_MAX = 10                 # 上限压低，避免译文比原图文字大导致重叠
FIGURE_FONT_MIN = 5
FIGURE_TEXT_COLOR = (0.1, 0.1, 0.1)

_LATIN_RE = re.compile(r'[A-Za-z]')
_NOISE_RE = re.compile(r'^[\s\d\.,;:%()\[\]±<>=/\-–—|*#&@^~]+$')

_ocr_engine = None


def _get_ocr():
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR
        _ocr_engine = RapidOCR()
    return _ocr_engine


def _needs_figure_translation(text: str) -> bool:
    text = text.strip()
    if len(text) < OCR_MIN_CHARS:
        return False
    if _NOISE_RE.match(text):
        return False
    latin = len(_LATIN_RE.findall(text))
    return latin >= max(3, int(0.5 * len(text)))


def detect_figures(page: fitz.Page, model, table_regions=()) -> list:
    """检测页面中的图区域（cls=3），跳过与表格重叠的区域。"""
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
        logger.warning(f"图区域检测推理失败: {e}")
        return []

    figures = []
    for box in results[0].boxes:
        if int(box.cls) not in FIGURE_CLASSES or float(box.conf) < FIGURE_DETECTION_CONFIDENCE:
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

        x0 = max(0, px0 * scale_x)
        y0 = max(0, py0 * scale_y)
        x1 = min(page.rect.width, px1 * scale_x)
        y1 = min(page.rect.height, py1 * scale_y)

        if (x1 - x0) < FIGURE_MIN_SIZE[0]:
            continue
        min_h = 10 if int(box.cls) == 4 else FIGURE_MIN_SIZE[1]
        if (y1 - y0) < min_h:
            continue

        rect = fitz.Rect(x0, y0, x1, y1)
        if any(rect.intersects(t.get('rect') or fitz.Rect(t['bbox'])) for t in table_regions):
            continue
        figures.append({'rect': rect, 'confidence': float(box.conf)})
    return figures


def _sample_bg_color(img, x0, y0, x1, y1, margin=4):
    """取文本框外圈像素的中位数作为背景色（0~1）。"""
    h, w = img.shape[:2]
    ex0, ey0 = max(0, x0 - margin), max(0, y0 - margin)
    ex1, ey1 = min(w, x1 + margin), min(h, y1 + margin)
    ring = []
    if ey0 < h and ex0 < w:
        ring.append(img[ey0:max(ey0 + margin, ey0 + 1), ex0:ex1])                       # 上
        ring.append(img[min(h - 1, ey1 - margin):ey1, ex0:ex1])                         # 下
        ring.append(img[ey0:ey1, ex0:max(ex0 + margin, ex0 + 1)])                       # 左
        ring.append(img[ey0:ey1, min(w - 1, ex1 - margin):ex1])                         # 右
    pixs = np.concatenate([r.reshape(-1, r.shape[-1]) for r in ring if r.size], axis=0)
    if pixs.size == 0:
        return (1.0, 1.0, 1.0)
    med = np.median(pixs[:, :3], axis=0) / 255.0
    return (float(med[0]), float(med[1]), float(med[2]))


def _merge_line_boxes(items):
    """把同一行的相邻 OCR 框合并（OCR 常把一条轴标签拆成多段）。"""
    # 先按行聚类（垂直重叠），行内按 x 排序，再合并水平间隙小的框
    lines = []
    for rect, text, conf in sorted(items, key=lambda it: it[0].y0):
        for line in lines:
            lr = line[0][0]
            if min(rect.y1, lr.y1) - max(rect.y0, lr.y0) > 0.5 * min(rect.height, lr.height):
                line.append((rect, text, conf))
                break
        else:
            lines.append([(rect, text, conf)])

    merged = []
    for line in lines:
        line.sort(key=lambda it: it[0].x0)
        for rect, text, conf in line:
            if merged:
                p_rect, p_text, p_conf = merged[-1]
                h_gap = rect.x0 - p_rect.x1
                line_h = min(rect.height, p_rect.height)
                v_ok = min(rect.y1, p_rect.y1) - max(rect.y0, p_rect.y0) > 0.5 * line_h
                if v_ok and 0 <= h_gap < max(8.0, 0.6 * line_h):
                    merged[-1] = (p_rect | rect, (p_text + ' ' + text).strip(), min(p_conf, conf))
                    continue
            merged.append((rect, text, conf))
    return merged


def _ocr_figure_region(src_page: fitz.Page, region_rect: fitz.Rect):
    """对图区域做 OCR，返回 [(pdf_rect, text, conf), ...]（PDF 点坐标）。"""
    zoom = OCR_RENDER_DPI / 72.0
    mat = fitz.Matrix(zoom, zoom)
    pix = src_page.get_pixmap(matrix=mat, clip=region_rect, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    if pix.n == 4:
        img = img[:, :, :3]

    try:
        result, _ = _get_ocr()(img)
    except Exception as e:
        logger.warning(f"图内 OCR 失败: {e}")
        return []

    items = []
    for box, text, conf in (result or []):
        if conf < OCR_MIN_CONF or not text.strip():
            continue
        pts = np.array(box, dtype=float)          # 4x2，区域图像素坐标
        px0, py0 = pts.min(axis=0)
        px1, py1 = pts.max(axis=0)
        rect = fitz.Rect(
            region_rect.x0 + px0 / zoom,
            region_rect.y0 + py0 / zoom,
            region_rect.x0 + px1 / zoom,
            region_rect.y0 + py1 / zoom,
        )
        if rect.width < 8 or rect.height < 5.5:
            continue
        # 竖长条 = 旋转坐标轴文字，横排回写会成竖排乱字，跳过保留原文
        if rect.height > rect.width * 1.5:
            continue
        items.append((rect, text.strip(), float(conf)))

    items = _merge_line_boxes(items)
    return [(r, t, c) for r, t, c in items if _needs_figure_translation(t)]


def _fit_figure_text(mono_page, rect, text, bg_color):
    """把译文画进图内原位：背景色擦除 + 自适应字号多行回写。"""
    # 擦除框外扩，覆盖 OCR 框外的抗锯齿残字
    pad_x = max(1.5, rect.width * 0.08)
    pad_y = max(1.0, rect.height * 0.15)
    box = fitz.Rect(rect.x0 - pad_x, rect.y0 - pad_y, rect.x1 + pad_x, rect.y1 + pad_y)
    # 向下扩展上限收紧（密集表单里扩太多会压到下一行），放不下宁可缩字/截断
    ext = fitz.Rect(box.x0, box.y0, box.x1, box.y0 + box.height + min(box.height * 0.8, 12))
    mono_page.draw_rect(box, color=None, fill=bg_color, overlay=True)

    from translate_service import ensure_output_font
    fontname = ensure_output_font(mono_page)
    height = box.height
    # 字号跟随 OCR 行高（≈原文字号），不放大，避免与相邻文字重叠
    fontsize = min(FIGURE_FONT_MAX, max(FIGURE_FONT_MIN, height * 0.75))
    while fontsize > FIGURE_FONT_MIN:
        rc = mono_page.insert_textbox(ext, text, fontname=fontname,
                                      fontsize=fontsize, align=1,
                                      color=FIGURE_TEXT_COLOR)
        if rc >= 0:
            return
        fontsize -= 0.5
    mono_page.insert_textbox(ext, text, fontname=fontname,
                             fontsize=FIGURE_FONT_MIN, align=1,
                             color=FIGURE_TEXT_COLOR)


def _text_layer_lines(src_page, region_rect):
    """取区域内「已被翻译」的文本层行框（含中文才算）。

    pdf2zh 主线会翻译普通文本层文字，OCR 不重复处理；
    但图内的矢量文字 pdf2zh 翻不到，文本层仍是英文——这种要留给 OCR 路径。
    """
    lines = []
    try:
        d = src_page.get_text('dict', clip=region_rect) or {}
    except Exception:
        return lines
    for b in d.get('blocks', []):
        for l in b.get('lines', []):
            t = ''.join(s.get('text', '') for s in l.get('spans', [])).strip()
            if t and sum(1 for c in t if '一' <= c <= '鿿') >= 2:
                lines.append(fitz.Rect(l['bbox']))
    return lines


def _covered_by_text_layer(rect, tl_lines):
    for lr in tl_lines:
        inter = rect & lr
        if inter.is_empty:
            continue
        if inter.width * inter.height >= 0.5 * min(rect.width * rect.height, lr.width * lr.height):
            return True
    return False


def process_figure_regions(mono_page, src_page, regions, translate_fn):
    """处理一页内的全部图区域。返回替换的文字框数量。"""
    total = 0
    for region in regions:
        items = _ocr_figure_region(src_page, region['rect'])
        if not items:
            continue
        tl_lines = _text_layer_lines(mono_page, region['rect'])
        if tl_lines:
            items = [it for it in items if not _covered_by_text_layer(it[0], tl_lines)]
        if not items:
            continue

        translations = []
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(_translate_with_retry, translate_fn, text): (rect, text)
                    for rect, text, conf in items}
            for fut in futs:
                rect, text = futs[fut]
                try:
                    zh = fut.result()
                except Exception as e:
                    logger.warning(f"图内文字翻译失败（{text[:30]}）: {e}")
                    zh = None
                if zh and zh.strip() and zh.strip() != text.strip():
                    translations.append((rect, text, zh))
        if not translations:
            continue

        for rect, text, zh in translations:
            pix = src_page.get_pixmap(dpi=OCR_RENDER_DPI, clip=rect, alpha=False)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
            bg = _sample_bg_color(img, 0, 0, pix.w, pix.h, margin=2) if pix.h > 4 and pix.w > 4 else (1, 1, 1)
            _fit_figure_text(mono_page, rect, zh, bg)
            total += 1
    return total


def restore_rotated_text(mono_bytes: bytes, src_pdf_bytes: bytes) -> bytes:
    """pdf2zh 会把旋转的文本层文字（坐标轴标签、侧边水印）弄坏成乱字，
    这里擦除坏渲染并按原旋转角度用原文重绘（保留原文优于乱字）。"""
    src_doc = fitz.open(stream=src_pdf_bytes, filetype='pdf')
    mono_doc = fitz.open(stream=mono_bytes, filetype='pdf')
    changed = False
    try:
        for i in range(min(src_doc.page_count, mono_doc.page_count)):
            src_page = src_doc[i]
            mono_page = mono_doc[i]
            for b in src_page.get_text('dict').get('blocks', []):
                for l in b.get('lines', []):
                    dx, dy = l.get('dir', (1, 0))
                    if abs(dx) > 0.9:
                        continue
                    text = ''.join(s.get('text', '') for s in l.get('spans', [])).strip()
                    if not text or len(text) < 2:
                        continue
                    rect = fitz.Rect(l['bbox'])
                    if rect.width < 2 or rect.height < 2:
                        continue
                    size = max((s.get('size', 8) for s in l['spans']), default=8)
                    pix = mono_page.get_pixmap(dpi=150, clip=rect, alpha=False)
                    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
                    bg = _sample_bg_color(img, 0, 0, pix.w, pix.h, margin=2)
                    mono_page.draw_rect(rect, color=None, fill=bg, overlay=True)
                    rotate = 90 if dy < 0 else 270
                    if rotate == 90:
                        point = fitz.Point(rect.x0 + size * 0.75, rect.y1)
                    else:
                        point = fitz.Point(rect.x1 - size * 0.75, rect.y0)
                    mono_page.insert_text(
                        point, text, fontname='helv', fontsize=size * 0.95,
                        color=(0, 0, 0), rotate=rotate, overlay=True)
                    changed = True
    except Exception as e:
        logger.warning(f"旋转文字修复异常: {e}")
    finally:
        src_doc.close()
    if not changed:
        mono_doc.close()
        return mono_bytes
    out = mono_doc.tobytes(garbage=3, deflate=True)
    mono_doc.close()
    return out


def post_process_figures(mono_bytes: bytes, src_pdf_bytes: bytes, translate_fn, model) -> bytes:
    """对译后 PDF 的所有图区域补翻图内文字。失败时返回原样。"""
    if model is None:
        return mono_bytes

    try:
        src_doc = fitz.open(stream=src_pdf_bytes, filetype='pdf')
        mono_doc = fitz.open(stream=mono_bytes, filetype='pdf')
    except Exception as e:
        logger.warning(f"图内文字后处理打开 PDF 失败: {e}")
        return mono_bytes

    replaced = 0
    try:
        for i in range(min(src_doc.page_count, mono_doc.page_count)):
            src_page = src_doc[i]
            table_regions = detect_tables_for_rebuild(src_page, model)
            figures = detect_figures(src_page, model, table_regions=table_regions)
            if not figures:
                continue
            n = process_figure_regions(mono_doc[i], src_page, figures, translate_fn)
            if n:
                logger.info(f"图内文字后处理：第 {i + 1} 页替换 {n} 处")
                replaced += n
    except Exception as e:
        logger.warning(f"图内文字后处理异常: {e}")
    finally:
        src_doc.close()

    if replaced == 0:
        mono_doc.close()
        return mono_bytes

    out = mono_doc.tobytes(garbage=3, deflate=True)
    mono_doc.close()
    return out
