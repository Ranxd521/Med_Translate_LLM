"""PDF 翻译微服务

独立进程运行，通过 HTTP 接口提供 PDF 翻译能力。
使用 pdf2zh 1.9.11 的 translate_stream() API，后端走本地 vLLM
（双卡 TP=2 加载 Hunyuan-MT-7B，OpenAI 兼容协议）。

启动方式：python translate_service.py
默认端口：11009
依赖：本地 vLLM 服务运行在 LLM_BASE_URL（默认 http://127.0.0.1:8000/v1）
"""

import io
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from string import Template

import fitz
import requests
from flask import Flask, jsonify, request, send_file

from table_rebuild import (
    TABLE_REBUILD_ENABLED,
    translate_text_pdf_with_table_rebuild,
)

# ===== 配置 =====
PORT = 11009
# vLLM（OpenAI 兼容）配置；可用环境变量覆盖（跨机部署时指向模型服务器）；不校验 API Key，给个占位即可
LLM_API_KEY = os.getenv('LLM_API_KEY', 'EMPTY')
LLM_BASE_URL = os.getenv('LLM_BASE_URL', 'http://127.0.0.1:8000/v1')
LLM_MODEL = os.getenv('LLM_MODEL', 'hunyuan-mt-7b')
TRANSLATE_THREAD = 32  # 并发请求数；提到 32 让 vLLM 拼批更饱
MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500MB

# 增强翻译：DeepSeek 通道（阿里云 MaaS OpenAI 兼容接口，配置从 .env 读取）
def _load_dotenv():
    import re as _re
    for cand in (os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.env'),
                 os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')):
        if os.path.isfile(cand):
            try:
                for line in open(cand, encoding='utf-8'):
                    m = _re.match(r'\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*"?([^"\r\n]*)"?[\r\n]*$', line)
                    if m and m.group(1) not in os.environ:
                        os.environ[m.group(1)] = m.group(2).strip()
            except Exception:
                pass
            break

_load_dotenv()

ENHANCED_API_KEY = os.getenv('DEEPSEEK_API_KEY') or os.getenv('API_KEY', '')
ENHANCED_API_URL = (os.getenv('DEEPSEEK_BASE_URL') or os.getenv('BASE_URL')
                    or 'https://api.deepseek.com').rstrip('/') + '/chat/completions'
ENHANCED_MODEL = os.getenv('DEEPSEEK_MODEL') or os.getenv('MODEL_NAME', 'deepseek-chat')
ENHANCED_THREAD = 8  # 在线 API 并发数控制

# 预上传临时目录（用户选中文件即上传，后续用 upload_id 触发翻译）
_HERE = os.path.dirname(os.path.abspath(__file__))
TMP_UPLOAD_DIR = os.path.join(_HERE, 'backend', 'tmp_uploads')
TMP_UPLOAD_TTL = 3600  # 1 小时未消费的孤儿文件启动时清理

# Hunyuan-MT 支持的语言：代码 → 可读名称（用于拼 prompt）
# 模型卡里给出的 33 个语种
LANG_NAMES = {
    'zh': '中文', 'zh-Hant': '繁体中文', 'yue': '粤语',
    'en': 'English', 'fr': 'French', 'pt': 'Portuguese', 'es': 'Spanish',
    'ja': 'Japanese', 'tr': 'Turkish', 'ru': 'Russian', 'ar': 'Arabic',
    'ko': 'Korean', 'th': 'Thai', 'it': 'Italian', 'de': 'German',
    'vi': 'Vietnamese', 'ms': 'Malay', 'id': 'Indonesian', 'tl': 'Filipino',
    'hi': 'Hindi', 'pl': 'Polish', 'cs': 'Czech', 'nl': 'Dutch',
    'km': 'Khmer', 'my': 'Burmese', 'fa': 'Persian', 'gu': 'Gujarati',
    'ur': 'Urdu', 'te': 'Telugu', 'mr': 'Marathi', 'he': 'Hebrew',
    'bn': 'Bengali', 'ta': 'Tamil', 'uk': 'Ukrainian', 'bo': 'Tibetan',
    'kk': 'Kazakh', 'mn': 'Mongolian', 'ug': 'Uyghur',
}

OCR_LANG_MAP = {
    'ru': 'rus',
    'en': 'eng',
    'zh': 'chi_sim',
    'fr': 'fra',
    'es': 'spa',
    'mn': 'rus',
}
OCR_DPI = 300
SCAN_TEXT_THRESHOLD = 20
OCR_PARAGRAPH_CONFIDENCE_THRESHOLD = 55
OCR_PARAGRAPH_COUNT_THRESHOLD = 80
OCR_OVERLAP_THRESHOLD = 0.3
OCR_READABLE_PAGE_SIZE = fitz.paper_rect('a4')
OCR_READABLE_FONT_SIZE = 14
OCR_LAYOUT_FONT_START = 14
OCR_LAYOUT_FONT_MIN = 6
OCR_LAYOUT_READABLE_MIN = 8
OCR_PAGE_MARGIN = 36
OCR_HEADER_GAP = 20
OCR_FAILURE_TEXT = '(此页 OCR 失败)'
TEXT_FALLBACK_SEGMENT_CHARS = 1800
PDF_VALIDATE_MIN_TEXT_RATIO = 0.3
PDF_VALIDATE_SEVERE_TEXT_RATIO = 0.18
PDF_VALIDATE_MIN_PAGE_TEXT = 120
PDF_VALIDATE_OFFPAGE_TOLERANCE = 8
PDF_VALIDATE_RIGHT_EDGE_RATIO = 0.82


def build_hunyuan_prompt(lang_in: str, lang_out: str, glossary=None) -> Template:
    """构造 pdf2zh 的 prompt Template。

    pdf2zh 用 string.Template 的 ${text} 注入待译段落。
    英译中使用与 SFT 训练一致的模板（Segment/Chinese translation 格式），
    让微调模型发挥最佳效果；其他语向沿用通用格式走基座能力。
    附加占位符保护说明（pdf2zh 把公式标记为 {{v0}} {{v1}} ...）。
    glossary：文档级锁定术语 {en: zh}，按训练见过的 Terminology 块注入，
    保证同文档内同一术语译法一致。
    """
    if lang_in == 'en' and lang_out == 'zh':
        term_block = ''
        if glossary:
            lines = '\n'.join(f'- {k} -> {v}' for k, v in glossary.items())
            term_block = f'Terminology (must use these translations):\n{lines}\n\n'
        head = (
            'Translate the following segment from English to Chinese, '
            'without additional explanation. '
            'Keep placeholders like {{v0}} unchanged.\n\n'
            + term_block +
            'Segment: ${text}\n\n'
            'Chinese translation:'
        )
        return Template(head)

    if lang_out == 'zh':
        target = '中文'
    elif lang_in == 'zh':
        target = LANG_NAMES.get(lang_out, lang_out)
    else:
        target = LANG_NAMES.get(lang_out, lang_out)

    if lang_in == 'zh' or lang_out == 'zh':
        head = (
            '将以下内容翻译成' + target +
            '，直接输出译文，保留 {{v0}} 等占位符不变。'
        )
    else:
        head = (
            'Translate into ' + target +
            '. Output translation only, keep {{v0}} placeholders unchanged.'
        )
    return Template(head + '\n\n${text}')

# ===== 初始化 =====
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# 任务存储
tasks = {}
tasks_lock = threading.Lock()


# ===== 翻译历史持久化（重启后仍可查看/下载）=====
HISTORY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'translate_history')
HISTORY_INDEX = os.path.join(HISTORY_DIR, 'history.json')
HISTORY_MAX = 50
_history_lock = threading.Lock()
os.makedirs(HISTORY_DIR, exist_ok=True)


def _load_history():
    try:
        with open(HISTORY_INDEX, encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return []


def _history_bytes(task_id, kind):
    p = os.path.join(HISTORY_DIR, task_id, f'{kind}.pdf')
    if os.path.isfile(p):
        with open(p, 'rb') as f:
            return f.read()
    return None


def persist_history(task_id, original_name, lang_in, lang_out, mono_bytes, dual_bytes, owner=''):
    """译文落盘 + 写历史索引，供侧边栏查看与下载。owner 用于按用户隔离记录。"""
    try:
        d = os.path.join(HISTORY_DIR, task_id)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'mono.pdf'), 'wb') as f:
            f.write(mono_bytes)
        with open(os.path.join(d, 'dual.pdf'), 'wb') as f:
            f.write(dual_bytes)
        with _history_lock:
            hist = [h for h in _load_history() if h.get('task_id') != task_id]
            hist.insert(0, {
                'task_id': task_id,
                'filename': original_name or 'translated.pdf',
                'lang_in': lang_in,
                'lang_out': lang_out,
                'owner': owner,
                'created_at': datetime.now().strftime('%m-%d %H:%M'),
                'size_kb': round(len(mono_bytes) / 1024),
            })
            for old in hist[HISTORY_MAX:]:
                shutil.rmtree(os.path.join(HISTORY_DIR, old['task_id']), ignore_errors=True)
            hist = hist[:HISTORY_MAX]
            with open(HISTORY_INDEX, 'w', encoding='utf-8') as f:
                json.dump(hist, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning(f'翻译历史持久化失败: {e}')


class TaskCancelled(BaseException):
    """任务被用户手动取消。继承 BaseException 以便穿透各层 except Exception 兜底。"""


def _raise_if_cancelled(task_id):
    with tasks_lock:
        t = tasks.get(task_id)
        if t and t.get('cancelled'):
            raise TaskCancelled()

# 已上传待消费的文件存储：upload_id -> {path, original_name, created_at}
uploads = {}
uploads_lock = threading.Lock()

# 文件名清洗：剥离控制字符与文件系统非法字符，保留中文与常见标点
_FN_BAD_CHARS = re.compile(r'[\x00-\x1f/\\:*?"<>|]')


def safe_stem(filename: str) -> str:
    """从原始文件名取出无扩展名部分，并去掉非法字符；为空时回退到 'translated'。"""
    if not filename:
        return 'translated'
    base = os.path.basename(filename)
    stem = os.path.splitext(base)[0]
    cleaned = _FN_BAD_CHARS.sub('', stem).strip()
    return cleaned or 'translated'


def cleanup_orphan_uploads():
    """启动时清理 tmp_uploads 中超过 TTL 的孤儿文件。"""
    if not os.path.isdir(TMP_UPLOAD_DIR):
        return
    now = time.time()
    removed = 0
    for name in os.listdir(TMP_UPLOAD_DIR):
        path = os.path.join(TMP_UPLOAD_DIR, name)
        try:
            if os.path.isfile(path) and now - os.path.getmtime(path) > TMP_UPLOAD_TTL:
                os.remove(path)
                removed += 1
        except OSError:
            pass
    if removed:
        logger.info(f'清理 {removed} 个过期上传文件')


def init_model():
    """启动时加载 ONNX 布局检测模型（一次性）"""
    from pdf2zh.doclayout import ModelInstance, OnnxModel
    logger.info('正在加载 ONNX 布局检测模型...')
    ModelInstance.value = OnnxModel.load_available()
    logger.info('ONNX 模型加载完成')


def _is_text_layer_usable(pdf_bytes: bytes) -> bool:
    """检查 PDF 文本层是否可用（非乱码）。

    对蒙古语 PDF，部分文件的字体编码映射有问题，提取出来是乱码。
    通过检查提取文本中西里尔字母的比例来判断。
    """
    doc = fitz.open(stream=pdf_bytes, filetype='pdf')
    try:
        sample_text = ''
        for page in doc:
            sample_text += page.get_text()
            if len(sample_text) > 500:
                break
        if len(sample_text) < 20:
            return False
        cyrillic_count = sum(1 for c in sample_text if 'Ѐ' <= c <= 'ӿ')
        latin_count = sum(1 for c in sample_text if 'A' <= c <= 'z')
        total_alpha = cyrillic_count + latin_count
        if total_alpha == 0:
            return False
        # 蒙古语文本应该有大量西里尔字母
        return cyrillic_count / total_alpha > 0.3
    finally:
        doc.close()


def _needs_translation(text: str, lang_in: str) -> bool:
    """判断一行文本是否需要翻译。

    纯数字、编号（如 XV-021723、MV-016997）、化学符号（Cu, Au）、
    日期等不含源语言文字的内容不需要翻译。
    """
    if not text or len(text) < 2:
        return False
    if lang_in == 'mn' or lang_in == 'ru':
        # 蒙古语/俄语：检查是否含西里尔字母
        return any('Ѐ' <= c <= 'ӿ' for c in text)
    elif lang_in == 'zh':
        return any('一' <= c <= '鿿' for c in text)
    elif lang_in == 'ja':
        return any(('぀' <= c <= 'ゟ') or ('゠' <= c <= 'ヿ') or ('一' <= c <= '鿿') for c in text)
    elif lang_in == 'ko':
        return any('가' <= c <= '힯' for c in text)
    elif lang_in == 'ar':
        return any('؀' <= c <= 'ۿ' for c in text)
    else:
        # 其他语言（拉丁字母系）：含字母就翻译
        return any(c.isalpha() for c in text)


def is_scanned_pdf(pdf_bytes: bytes) -> bool:
    doc = fitz.open(stream=pdf_bytes, filetype='pdf')
    try:
        if doc.page_count == 0:
            return False
        total_chars = 0
        for page in doc:
            total_chars += len(page.get_text().strip())
        avg_chars = total_chars / doc.page_count
        logger.info(f'PDF 文本层检测：pages={doc.page_count} total_chars={total_chars} avg_chars={avg_chars:.1f}')
        return avg_chars < SCAN_TEXT_THRESHOLD
    finally:
        doc.close()


def normalize_lang_for_ocr(lang_code: str) -> str:
    if not lang_code:
        return 'eng'
    return OCR_LANG_MAP.get(lang_code, OCR_LANG_MAP.get(lang_code.split('-')[0], 'eng'))


_CLEAN_PATTERNS = [
    re.compile(r'^\d+\)\s*.{0,50}$', re.MULTILINE),
    re.compile(r'\*\*'),
    re.compile(r'Page\s+numbers?\s*[:：]\s*/?\s*\d+\s+\d+', re.IGNORECASE),
]


def _clean_translation(result: str, source: str) -> str:
    """清理翻译结果中的残留指令、格式符号和未翻译原文。"""
    if not result:
        return result
    lines = result.split('\n')
    cleaned = []
    for line in lines:
        stripped = line.strip()
        if re.match(r'^\d+\)\s*(不要|保留|专有|人名|No additional|Keep placeholder|For person)', stripped):
            continue
        if re.match(r'^(要求|Requirements)\s*[:：]', stripped):
            continue
        if re.match(r'^Page\s+numbers?\s*[:：]', stripped, re.IGNORECASE):
            continue
        line = re.sub(r'\*\*', '', line)
        cleaned.append(line)
    return '\n'.join(cleaned)


def call_llm_translate(text: str, lang_in: str, lang_out: str, prompt_tmpl: Template) -> str:
    text = text.strip()
    if not text:
        return ''
    prompt = prompt_tmpl.substitute(text=text)
    resp = requests.post(
        f'{LLM_BASE_URL}/chat/completions',
        headers={
            'Authorization': f'Bearer {LLM_API_KEY}',
            'Content-Type': 'application/json',
        },
        json={
            'model': LLM_MODEL,
            'messages': [
                {'role': 'user', 'content': prompt},
            ],
            'temperature': 0,
        },
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    result = data['choices'][0]['message']['content'].strip()
    return _clean_translation(result, text)


def call_enhanced_translate(text: str, lang_in: str, lang_out: str) -> str:
    """使用在线大模型（DeepSeek-V3）进行增强翻译，翻译质量更高。"""
    text = text.strip()
    if not text:
        return ''
    target = LANG_NAMES.get(lang_out, lang_out)
    prompt = (
        f'将以下文本翻译成{target}。'
        f'保留数字、编号、日期、化学符号不变，只翻译文字部分。'
        f'直接输出译文，不要解释。\n\n{text}'
    )
    resp = requests.post(
        ENHANCED_API_URL,
        headers={
            'Authorization': f'Bearer {ENHANCED_API_KEY}',
            'Content-Type': 'application/json',
        },
        json={
            'model': ENHANCED_MODEL,
            'messages': [
                {'role': 'user', 'content': prompt},
            ],
            'temperature': 0,
        },
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    return data['choices'][0]['message']['content'].strip()


def rect_iou(rect1, rect2):
    x0 = max(rect1[0], rect2[0])
    y0 = max(rect1[1], rect2[1])
    x1 = min(rect1[2], rect2[2])
    y1 = min(rect1[3], rect2[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    area1 = max(rect1[2] - rect1[0], 0) * max(rect1[3] - rect1[1], 0)
    area2 = max(rect2[2] - rect2[0], 0) * max(rect2[3] - rect2[1], 0)
    union = area1 + area2 - inter
    if union <= 0:
        return 0.0
    return inter / union


def should_use_layout_mode(paragraphs) -> bool:
    if not paragraphs or len(paragraphs) > OCR_PARAGRAPH_COUNT_THRESHOLD:
        return False
    conf_values = [p['confidence'] for p in paragraphs if p['confidence'] is not None]
    if not conf_values:
        return False
    avg_conf = sum(conf_values) / len(conf_values)
    if avg_conf < OCR_PARAGRAPH_CONFIDENCE_THRESHOLD:
        return False
    rects = [p['rect'] for p in paragraphs]
    for i, rect1 in enumerate(rects):
        for rect2 in rects[i + 1:]:
            if rect_iou(rect1, rect2) >= OCR_OVERLAP_THRESHOLD:
                return False
    return True


def scale_rect_from_pixels(rect, scale):
    return fitz.Rect(rect[0] * scale, rect[1] * scale, rect[2] * scale, rect[3] * scale)


def parse_tsv_row(line: str):
    parts = line.rstrip('\n').split('\t')
    if len(parts) < 12:
        return None
    return {
        'level': parts[0],
        'page_num': parts[1],
        'block_num': parts[2],
        'par_num': parts[3],
        'line_num': parts[4],
        'word_num': parts[5],
        'left': parts[6],
        'top': parts[7],
        'width': parts[8],
        'height': parts[9],
        'conf': parts[10],
        'text': parts[11],
    }


def ocr_page_paragraphs(image_path: str, ocr_lang: str):
    proc = subprocess.run(
        ['tesseract', image_path, 'stdout', '-l', ocr_lang, '--psm', '1', 'tsv'],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or 'tesseract 执行失败')
    lines = proc.stdout.splitlines()
    if not lines:
        return []
    paragraphs = {}
    for raw_line in lines[1:]:
        row = parse_tsv_row(raw_line)
        if not row:
            continue
        text = row['text'].strip()
        if not text:
            continue
        try:
            conf = float(row['conf'])
            left = int(row['left'])
            top = int(row['top'])
            width = int(row['width'])
            height = int(row['height'])
        except ValueError:
            continue
        if conf < 0 or width <= 0 or height <= 0:
            continue
        key = (row['block_num'], row['par_num'])
        info = paragraphs.setdefault(key, {
            'texts': [],
            'confidences': [],
            'left': left,
            'top': top,
            'right': left + width,
            'bottom': top + height,
        })
        info['texts'].append(text)
        info['confidences'].append(conf)
        info['left'] = min(info['left'], left)
        info['top'] = min(info['top'], top)
        info['right'] = max(info['right'], left + width)
        info['bottom'] = max(info['bottom'], top + height)
    result = []
    for _, info in sorted(paragraphs.items(), key=lambda item: (item[1]['top'], item[1]['left'])):
        text = ' '.join(info['texts']).strip()
        if not text:
            continue
        result.append({
            'text': text,
            'confidence': sum(info['confidences']) / len(info['confidences']),
            'rect': (info['left'], info['top'], info['right'], info['bottom']),
        })
    return result


def measure_textbox(rect, text, fontsize):
    """在临时页上试排，返回剩余高度（>=0 即装得下）。"""
    doc = fitz.open()
    page = doc.new_page(width=max(rect.width + 1, 10), height=max(rect.height + 1, 10))
    test_rect = fitz.Rect(0, 0, rect.width, rect.height)
    remaining = page.insert_textbox(
        test_rect,
        text,
        fontname=ensure_output_font(page),
        fontsize=fontsize,
        align=0,
    )
    doc.close()
    return remaining


def count_paragraphs_needing_shrink(paragraphs, translated_texts, page_rect):
    """统计有多少段译文必须压到 OCR_LAYOUT_READABLE_MIN 以下才能塞进段落框。"""
    if not paragraphs:
        return 0
    scale = 72 / OCR_DPI
    content_top = OCR_PAGE_MARGIN
    undersized = 0
    for paragraph, translated in zip(paragraphs, translated_texts):
        if not translated:
            continue
        rect = scale_rect_from_pixels(paragraph['rect'], scale)
        rect = fitz.Rect(rect.x0, max(rect.y0, content_top), rect.x1, rect.y1)
        if rect.height < 12:
            rect.y1 = rect.y0 + 12
        if rect.width < 24:
            rect.x1 = rect.x0 + 24
        if measure_textbox(rect, translated, OCR_LAYOUT_READABLE_MIN) < 0:
            undersized += 1
    return undersized


def fit_textbox_font(page, rect, text, start_size, min_size):
    low = min_size
    high = start_size
    best = -1
    while low <= high:
        mid = (low + high) // 2
        if measure_textbox(rect, text, mid) >= 0:
            best = mid
            low = mid + 1
        else:
            high = mid - 1
    final_size = best if best > 0 else min_size
    page.insert_textbox(
        rect,
        text,
        fontname=ensure_output_font(page),
        fontsize=final_size,
        align=0,
    )
    return final_size


PLACEMENT_EXTEND_STEP = 12.0
PLACEMENT_EXTEND_MAX = 8


def max_bottom_for(paragraphs, idx, page_height, pad=2.0, blockers=()):
    """段落 idx 向下扩展允许的最大底边。

    取所有位于其下方、且水平方向重叠（同栏）的段落上沿的最小值；
    双栏排版中另一栏的段落不参与限制。blockers（如表格区域）同样
    作为下边界，避免扩展写入表格单元格。
    """
    limit = page_height - 4
    r = paragraphs[idx]['rect']
    for j, other in enumerate(paragraphs):
        if j == idx:
            continue
        o = other['rect']
        if o.y0 <= r.y0:
            continue
        if o.x1 < r.x0 + 5 or o.x0 > r.x1 - 5:
            continue
        limit = min(limit, o.y0 - pad)
    for o in blockers:
        if o.y0 <= r.y0:
            continue
        if o.x1 < r.x0 + 5 or o.x0 > r.x1 - 5:
            continue
        limit = min(limit, o.y0 - pad)
    return limit


def plan_text_placement(rect, text, max_size, min_size, max_bottom=None, extend=True):
    """写入前用真实字体试排。

    先在原 rect 内二分 max_size→min_size；装不下且允许扩展时按
    PLACEMENT_EXTEND_STEP 向下扩展（不超过 max_bottom，最多
    PLACEMENT_EXTEND_MAX 次）再试 min_size。
    返回 (fontsize, draw_rect)；始终装不下返回 None → 调用方保留原文。
    """
    low, high = min_size, max_size
    best = -1
    while low <= high:
        mid = (low + high) // 2
        if measure_textbox(rect, text, mid) >= 0:
            best = mid
            low = mid + 1
        else:
            high = mid - 1
    if best > 0:
        return best, fitz.Rect(rect)
    if not extend:
        return None
    limit = max_bottom if max_bottom is not None else rect.y1 + PLACEMENT_EXTEND_STEP * PLACEMENT_EXTEND_MAX
    ext = fitz.Rect(rect)
    for _ in range(PLACEMENT_EXTEND_MAX):
        ext.y1 = min(ext.y1 + PLACEMENT_EXTEND_STEP, limit)
        if ext.y1 <= rect.y1:
            break
        if measure_textbox(ext, text, min_size) >= 0:
            return min_size, ext
        if ext.y1 >= limit:
            break
    return None


def add_page_header(page, text: str):
    """保留接口以便复用，但当前不再画页眉。"""
    return


def render_layout_page(out_doc, page_rect, paragraphs, translated_texts, page_index, total_pages):
    page = out_doc.new_page(width=page_rect.width, height=page_rect.height)
    scale = 72 / OCR_DPI
    content_top = OCR_PAGE_MARGIN
    for paragraph, translated in zip(paragraphs, translated_texts):
        if not translated:
            continue
        rect = scale_rect_from_pixels(paragraph['rect'], scale)
        rect = fitz.Rect(rect.x0, max(rect.y0, content_top), rect.x1, rect.y1)
        if rect.height < 12:
            rect.y1 = rect.y0 + 12
        if rect.width < 24:
            rect.x1 = rect.x0 + 24
        fit_textbox_font(page, rect, translated, OCR_LAYOUT_FONT_START, OCR_LAYOUT_FONT_MIN)


def detect_table_regions(image_path):
    """用 DocLayout-YOLO 模型检测页面中的表格区域。

    返回表格区域的像素坐标列表 [(x0, y0, x1, y1), ...]。
    """
    from pdf2zh.doclayout import ModelInstance
    import numpy as np
    from PIL import Image

    if ModelInstance.value is None:
        return []
    try:
        img = np.array(Image.open(image_path).convert('RGB'))
        results = ModelInstance.value.predict(img, imgsz=1024)
        if not results:
            return []
        table_rects = []
        for box in results[0].boxes:
            cls_id = int(box.cls)
            if cls_id == 5 and box.conf >= TABLE_DETECT_CONFIDENCE:
                x0, y0, x1, y1 = box.xyxy
                table_rects.append((float(x0), float(y0), float(x1), float(y1)))
        return table_rects
    except Exception as e:
        logger.warning(f'表格检测失败：{e}')
        return []


def is_paragraph_in_table(paragraph, table_rects):
    """判断一个 OCR 段落是否位于某个表格区域内。"""
    px0, py0, px1, py1 = paragraph['rect']
    pcx = (px0 + px1) / 2
    pcy = (py0 + py1) / 2
    for tx0, ty0, tx1, ty1 in table_rects:
        if tx0 <= pcx <= tx1 and ty0 <= pcy <= ty1:
            return True
    return False


def render_table_overlay_page(out_doc, page, paragraphs, translated_texts, table_rects):
    """表格涂白回填渲染：保留原页图片，在表格内文字区域涂白后写入译文。

    当译文装不下原始区域时，向下扩展涂白区域。
    """
    page_rect = page.rect
    new_page = out_doc.new_page(width=page_rect.width, height=page_rect.height)

    # 将原页渲染为图片作为背景（JPEG 压缩减小体积）
    pix = page.get_pixmap(dpi=200, alpha=False)
    img_bytes = pix.tobytes('jpeg', jpg_quality=85)
    new_page.insert_image(page_rect, stream=img_bytes)

    scale = 72 / OCR_DPI
    padding = TABLE_OVERLAY_PADDING

    for idx, (paragraph, translated) in enumerate(zip(paragraphs, translated_texts)):
        if not translated:
            continue
        # 将 OCR 像素坐标转为 PDF 点坐标
        px0, py0, px1, py1 = paragraph['rect']
        rect = fitz.Rect(
            px0 * scale - padding,
            py0 * scale - padding,
            px1 * scale + padding,
            py1 * scale + padding,
        )
        rect = rect & page_rect
        if rect.is_empty:
            continue

        # 确定可扩展的最大底部
        next_top = page_rect.height - 20
        for j in range(idx + 1, len(paragraphs)):
            pj_top = paragraphs[j]['rect'][1] * scale
            if pj_top > rect.y1:
                next_top = pj_top - 2
                break

        # 检查是否装得下，装不下则扩展
        white_rect = fitz.Rect(rect)
        test_rect = fitz.Rect(white_rect.x0 + 1, white_rect.y0 + 1,
                              white_rect.x1 - 1, white_rect.y1 - 1)
        if measure_textbox(test_rect, translated, TABLE_OVERLAY_FONT_MIN) < 0:
            expanded_bottom = min(rect.y1 + (rect.y1 - rect.y0), next_top)
            white_rect = fitz.Rect(rect.x0, rect.y0, rect.x1, expanded_bottom)
            test_rect = fitz.Rect(white_rect.x0 + 1, white_rect.y0 + 1,
                                  white_rect.x1 - 1, white_rect.y1 - 1)
            if measure_textbox(test_rect, translated, TABLE_OVERLAY_FONT_MIN) < 0:
                white_rect = fitz.Rect(20, rect.y0, page_rect.width - 20, expanded_bottom)
                test_rect = fitz.Rect(white_rect.x0 + 1, white_rect.y0 + 1,
                                      white_rect.x1 - 1, white_rect.y1 - 1)

        white_rect = white_rect & page_rect
        if white_rect.is_empty:
            continue
        # 始终装不下 → 保留原文，不涂白不写碎截
        if measure_textbox(test_rect, translated, TABLE_OVERLAY_FONT_MIN) < 0:
            continue
        # 涂白原文区域
        new_page.draw_rect(white_rect, color=None, fill=(1, 1, 1))
        # 在涂白区域写入译文（自适应字号）
        text_rect = fitz.Rect(
            white_rect.x0 + 1, white_rect.y0 + 1,
            white_rect.x1 - 1, white_rect.y1 - 1,
        )
        if text_rect.width < 10 or text_rect.height < 8:
            continue
        fit_textbox_font(new_page, text_rect, translated,
                         TABLE_OVERLAY_FONT_MAX, TABLE_OVERLAY_FONT_MIN)


def _detect_table_ratio(pdf_bytes):
    """检测 PDF 中表格页的占比。用 DocLayout-YOLO 对前几页采样检测。"""
    from pdf2zh.doclayout import ModelInstance
    import numpy as np
    from PIL import Image

    if ModelInstance.value is None:
        return 0.0
    doc = fitz.open(stream=pdf_bytes, filetype='pdf')
    try:
        total = doc.page_count
        sample_pages = min(total, 5)
        table_pages = 0
        for idx in range(sample_pages):
            page = doc[idx]
            pix = page.get_pixmap(dpi=150, alpha=False)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
            if pix.n == 4:
                img = img[:, :, :3]
            try:
                results = ModelInstance.value.predict(img, imgsz=1024)
                for box in results[0].boxes:
                    if int(box.cls) == 5 and box.conf >= TABLE_DETECT_CONFIDENCE:
                        table_pages += 1
                        break
            except Exception:
                pass
        return table_pages / sample_pages if sample_pages > 0 else 0.0
    finally:
        doc.close()


def translate_text_pdf_with_table_overlay(task_id, pdf_bytes, lang_in, lang_out, on_progress, enhanced=False):
    """文本型 PDF 的表格翻译。

    逐页处理：提取文本块 → 翻译 → 原图+底部附译文。
    enhanced=True 时使用在线大模型（DeepSeek-V3）获得更高翻译质量。
    """
    from pdf2zh.doclayout import ModelInstance
    import numpy as np
    from PIL import Image

    prompt_tmpl = build_hunyuan_prompt(lang_in, lang_out)
    src_doc = fitz.open(stream=pdf_bytes, filetype='pdf')
    mono_doc = fitz.open()
    dual_doc = fitz.open()
    try:
        total = src_doc.page_count
        for idx, page in enumerate(src_doc, start=1):
            page_rect = page.rect
            mono_before = mono_doc.page_count

            # 提取文本块及其位置
            segments = extract_page_segments_with_rects(page)

            if not segments:
                # 空页直接复制原页
                mono_doc.insert_pdf(src_doc, from_page=idx - 1, to_page=idx - 1)
            else:
                # 只翻译含源语言文字的行，其他行（数字、编号等）保持不动
                # 先按栏拆分、再栏内行合并为逻辑段落：
                # 避免跨栏合并毁掉多栏版式，也避免逐行回填造成行中换行
                segments = [
                    p
                    for col_segs in split_segments_by_columns(segments)
                    for p in group_lines_into_paragraphs(col_segs, page_width=page.rect.width)
                ]
                translated = [None] * len(segments)  # None = 不动，'' = 翻译失败
                texts = [s['text'] for s in segments]
                need_translate = []
                for i, t in enumerate(texts):
                    if _needs_translation(t, lang_in):
                        need_translate.append(i)

                if enhanced:
                    workers = min(len(need_translate), ENHANCED_THREAD)
                    translate_fn = lambda t: call_enhanced_translate(t, lang_in, lang_out)
                else:
                    workers = min(len(need_translate), TRANSLATE_THREAD)
                    translate_fn = lambda t: call_llm_translate(t, lang_in, lang_out, prompt_tmpl)

                if need_translate:
                    with ThreadPoolExecutor(max_workers=max(workers, 1)) as executor:
                        future_map = {
                            executor.submit(translate_fn, texts[i]): i
                            for i in need_translate
                        }
                        for future in as_completed(future_map):
                            pos = future_map[future]
                            try:
                                translated[pos] = future.result()
                            except Exception as e:
                                logger.warning(f'任务 {task_id} 第 {idx} 页段落 {pos+1} 翻译失败：{e}')
                                translated[pos] = texts[pos]

                # 涂白回填（只处理 translated[i] 不为 None 的行）
                render_text_overlay_page(mono_doc, page, segments, translated)

            # dual：左右并排
            mono_after = mono_doc.page_count
            if mono_after > mono_before:
                build_side_by_side_dual(dual_doc, src_doc, idx - 1, mono_doc, mono_before, mono_after)
            else:
                dual_doc.insert_pdf(src_doc, from_page=idx - 1, to_page=idx - 1)

            on_progress(idx, total)

        mono_bytes = mono_doc.tobytes(garbage=3, deflate=True)
        dual_bytes = dual_doc.tobytes(garbage=3, deflate=True)
        return mono_bytes, dual_bytes
    finally:
        src_doc.close()
        mono_doc.close()
        dual_doc.close()


def extract_page_segments_with_rects(page):
    """从文本型 PDF 页面按行提取文本及其精确坐标。

    使用 dict 模式按行提取（而非 blocks 模式），避免整个表格被合并为一个大块。
    返回 [{'text': str, 'rect': fitz.Rect}, ...]
    """
    try:
        page_dict = page.get_text('dict') or {}
    except Exception:
        return []
    result = []
    for block_idx, block in enumerate(page_dict.get('blocks', [])):
        if block.get('type') != 0:
            continue
        for line in block.get('lines', []):
            spans = line.get('spans', [])
            if not spans:
                continue
            # 合并同一行的所有 span 文本
            line_text = ''.join(s.get('text', '') for s in spans).strip()
            if not line_text or len(line_text) < 2:
                continue
            # 行的 bbox
            bbox = line.get('bbox')
            if not bbox:
                continue
            rect = fitz.Rect(bbox)
            if rect.width < 5 or rect.height < 5:
                continue
            result.append({
                'text': line_text,
                'rect': rect,
                'block': block_idx,
            })
    return result


def _roughly_centered(rect, page_width):
    """左右边距大致对称 → 视为居中行（标题、作者行等）。"""
    if not page_width:
        return False
    return abs(rect.x0 - (page_width - rect.x1)) <= max(18.0, page_width * 0.10)


def split_segments_by_columns(segments, min_overlap_ratio=0.5):
    """把行级 segment 按水平重叠聚成栏（多栏版面拆栏）。

    同栏的行水平方向大体重叠；跨栏的行（y 相同但 x 相距远）
    归入不同簇，避免后续段落合并把两栏文字混成一段。
    返回 [ [segments...], ... ]，簇内按阅读顺序（y, x）。
    """
    columns = []  # [{'x0','x1','segs'}]
    for seg in sorted(segments, key=lambda s: (s['rect'].y0, s['rect'].x0)):
        r = seg['rect']
        placed = False
        for col in columns:
            overlap = min(r.x1, col['x1']) - max(r.x0, col['x0'])
            if overlap >= min_overlap_ratio * min(r.width, col['x1'] - col['x0']):
                col['x0'] = min(col['x0'], r.x0)
                col['x1'] = max(col['x1'], r.x1)
                col['segs'].append(seg)
                placed = True
                break
        if not placed:
            columns.append({'x0': r.x0, 'x1': r.x1, 'segs': [seg]})
    return [col['segs'] for col in columns]


def group_lines_into_paragraphs(segments, page_width=None):
    """把行级 segment 按版式启发式合并为逻辑段落。

    fitz 的 block 切分常与逻辑段落不一致（如整栏参考文献被识为一个 block），
    依据版式特征重新切段：
    - 行回到页面上方（负间隙，如双栏换栏） → 新段
    - 行间距明显大于行内行距 → 新段
    - 行首缩进（x0 明显右移）且非居中/小间隙 → 新段
    - 编号开头（如 "1. "、"12) "） → 新段（参考文献条目等）
    返回 [{'text', 'rect'}, ...]，rect 为段内所有行的并集。
    """
    paragraphs = []
    for seg in segments:
        rect = seg['rect']
        is_new = True
        if paragraphs:
            last = paragraphs[-1]['_last']
            gap = rect.y0 - last.y1
            if gap < -last.height * 0.5:
                is_new = True
            else:
                numbered = re.match(r'^\d{1,3}[.)]?(\s|$)', seg['text'])
                small_gap = gap <= max(last.height * 0.35, 2.0)
                x_shift_ok = (rect.x0 <= last.x0 + 3
                              or small_gap
                              or _roughly_centered(rect, page_width)
                              or _roughly_centered(last, page_width))
                is_new = bool(numbered) or gap > last.height * 0.5 or not x_shift_ok
        if is_new:
            paragraphs.append({
                'text': seg['text'],
                'rect': fitz.Rect(rect),
                '_last': rect,
            })
        else:
            prev = paragraphs[-1]
            prev['text'] = _join_lines(prev['text'] + '\n' + seg['text'])
            prev['rect'] = prev['rect'] | rect
            prev['_last'] = rect

    # 跨栏续段合并：前段未以终结标点收尾、后段以小写字母开头 → 同一句被栏位切断
    merged = []
    for p in paragraphs:
        if merged:
            prev_text = merged[-1]['text'].rstrip()
            if (prev_text and prev_text[-1] not in '.。!?!?;；…'
                    and not prev_text.endswith(')')
                    and re.match(r'^[a-z]', p['text'])):
                merged[-1]['text'] = _join_lines(merged[-1]['text'] + '\n' + p['text'])
                merged[-1]['rect'] = merged[-1]['rect'] | p['rect']
                merged[-1]['_last'] = p['_last']
                continue
        merged.append(p)
    paragraphs = merged

    for p in paragraphs:
        p.pop('_last', None)
    return paragraphs


def render_text_overlay_page(out_doc, page, segments, translated_texts):
    """文本型 PDF 涂白回填：保留原页视觉，在文字区域涂白后写入译文。

    译文装不下时缩小字号到最小值，仍装不下则截断（不溢出表格区域）。
    """
    page_rect = page.rect
    new_page = out_doc.new_page(width=page_rect.width, height=page_rect.height)

    # 原页渲染为背景图
    pix = page.get_pixmap(dpi=200, alpha=False)
    img_bytes = pix.tobytes('jpeg', jpg_quality=85)
    new_page.insert_image(page_rect, stream=img_bytes)

    padding = TABLE_OVERLAY_PADDING

    for idx, (segment, translated) in enumerate(zip(segments, translated_texts)):
        if not translated:
            continue
        rect = segment['rect']
        # 涂白区域 = 原始文本块区域 + padding
        white_rect = fitz.Rect(
            rect.x0 - padding, rect.y0 - padding,
            rect.x1 + padding, rect.y1 + padding,
        )

        # 装不下时向下扩展（不超过下一段上沿/页底）
        if measure_textbox(white_rect, translated, TABLE_OVERLAY_FONT_MIN) < 0:
            next_top = page_rect.height - 4
            for j in range(idx + 1, len(segments)):
                if segments[j]['rect'].y0 > rect.y1:
                    next_top = segments[j]['rect'].y0 - 2
                    break
            expanded = fitz.Rect(white_rect.x0, white_rect.y0,
                                 white_rect.x1, min(white_rect.y1 + (white_rect.y1 - white_rect.y0), next_top))
            if measure_textbox(expanded, translated, TABLE_OVERLAY_FONT_MIN) >= 0:
                white_rect = expanded

        white_rect = white_rect & page_rect
        if white_rect.is_empty:
            continue
        # 始终装不下 → 保留原文，不涂白不写碎截
        if measure_textbox(white_rect, translated, TABLE_OVERLAY_FONT_MIN) < 0:
            continue
        # 涂白
        new_page.draw_rect(white_rect, color=None, fill=(1, 1, 1))
        # 写入译文区域
        text_rect = fitz.Rect(
            white_rect.x0 + 1, white_rect.y0 + 1,
            white_rect.x1 - 1, white_rect.y1 - 1,
        )
        if text_rect.width < 10 or text_rect.height < 8:
            continue
        # 自适应字号（已验证可容纳）
        fit_textbox_font(new_page, text_rect, translated,
                         TABLE_OVERLAY_FONT_MAX, TABLE_OVERLAY_FONT_MIN)


def split_for_readable(text, rect, fontsize):
    """二分找到放得下的最长前缀，按字符切（兼容中英混排）。"""
    if measure_textbox(rect, text, fontsize) >= 0:
        return text, ''
    low = 1
    high = len(text)
    best = 0
    while low <= high:
        mid = (low + high) // 2
        if measure_textbox(rect, text[:mid], fontsize) >= 0:
            best = mid
            low = mid + 1
        else:
            high = mid - 1
    if best <= 0:
        best = 1
    return text[:best], text[best:]


def render_readable_pages(out_doc, translated_text, page_index, total_pages, page_rect=None):
    if not translated_text or not translated_text.strip():
        translated_text = OCR_FAILURE_TEXT
    remaining = translated_text.strip()
    target_rect = page_rect if page_rect is not None else OCR_READABLE_PAGE_SIZE
    rect = fitz.Rect(
        OCR_PAGE_MARGIN,
        OCR_PAGE_MARGIN,
        target_rect.width - OCR_PAGE_MARGIN,
        target_rect.height - OCR_PAGE_MARGIN,
    )
    measure_rect = fitz.Rect(0, 0, rect.width, rect.height)
    while remaining:
        page = out_doc.new_page(
            width=target_rect.width,
            height=target_rect.height,
        )
        chunk, remaining = split_for_readable(remaining, measure_rect, OCR_READABLE_FONT_SIZE)
        page.insert_textbox(
            rect,
            chunk,
            fontname=ensure_output_font(page),
            fontsize=OCR_READABLE_FONT_SIZE,
            align=0,
        )


ADAPTIVE_FONT_MIN = 7
ADAPTIVE_FONT_MAX = 14
IMAGE_MIN_SIZE = 80


def overlay_images_from_source(target_page, src_page):
    """从源页面提取较大的图片并叠加到目标页面对应位置。"""
    try:
        image_list = src_page.get_images(full=True)
    except Exception:
        return
    for img_info in image_list:
        xref = img_info[0]
        try:
            img_rects = src_page.get_image_rects(xref)
            if not img_rects:
                continue
            base_image = src_page.parent.extract_image(xref)
            if not base_image:
                continue
            img_bytes = base_image['image']
            for rect in img_rects:
                if rect.width < IMAGE_MIN_SIZE or rect.height < IMAGE_MIN_SIZE:
                    continue
                target_page.insert_image(rect, stream=img_bytes)
        except Exception:
            continue


def render_readable_pages_adaptive(out_doc, translated_text, page_rect, src_page=None):
    """自适应字号渲染：尽量让一页原文对应一页译文。

    二分搜索最大字号使全部译文装入一页；若最小字号仍装不下则多页输出。
    可选传入 src_page 以保留原页图片。
    """
    if not translated_text or not translated_text.strip():
        translated_text = OCR_FAILURE_TEXT
    text = translated_text.strip()
    target_rect = page_rect if page_rect is not None else OCR_READABLE_PAGE_SIZE
    content_rect = fitz.Rect(
        OCR_PAGE_MARGIN, OCR_PAGE_MARGIN,
        target_rect.width - OCR_PAGE_MARGIN,
        target_rect.height - OCR_PAGE_MARGIN,
    )
    measure_rect = fitz.Rect(0, 0, content_rect.width, content_rect.height)

    low, high = ADAPTIVE_FONT_MIN, ADAPTIVE_FONT_MAX
    best_size = ADAPTIVE_FONT_MIN
    while low <= high:
        mid = (low + high) // 2
        if measure_textbox(measure_rect, text, mid) >= 0:
            best_size = mid
            low = mid + 1
        else:
            high = mid - 1

    if measure_textbox(measure_rect, text, best_size) >= 0:
        page = out_doc.new_page(width=target_rect.width, height=target_rect.height)
        page.insert_textbox(content_rect, text, fontname=ensure_output_font(page), fontsize=best_size, align=0)
        if src_page:
            overlay_images_from_source(page, src_page)
    else:
        remaining = text
        first_page = True
        while remaining:
            page = out_doc.new_page(width=target_rect.width, height=target_rect.height)
            chunk, remaining = split_for_readable(remaining, measure_rect, ADAPTIVE_FONT_MIN)
            page.insert_textbox(content_rect, chunk, fontname=ensure_output_font(page), fontsize=ADAPTIVE_FONT_MIN, align=0)
            if first_page and src_page:
                overlay_images_from_source(page, src_page)
                first_page = False


TABLE_DETECT_CONFIDENCE = 0.5
TABLE_OVERLAY_FONT_MIN = 6
TABLE_OVERLAY_FONT_MAX = 12
TABLE_OVERLAY_PADDING = 2


class _NoLayoutModel:
    """空布局模型：返回空检测结果，让 pdf2zh 不跳过任何区域。"""

    def predict(self, image, imgsz=1024, **kwargs):
        class _EmptyResult:
            boxes = []
            names = {}
        return [_EmptyResult()]


_NO_LAYOUT_MODEL = _NoLayoutModel()

HEADER_FOOTER_MARGIN = 50


def detect_repeating_headers_footers(src_doc):
    """扫描所有页面，识别重复出现在页眉/页脚区域的文本（含页码）。

    返回一个 set，包含应跳过的归一化文本。
    """
    from collections import Counter
    header_texts = Counter()
    footer_texts = Counter()
    total = src_doc.page_count
    if total < 2:
        return set()

    for page in src_doc:
        h = page.rect.height
        try:
            blocks = page.get_text('blocks') or []
        except Exception:
            continue
        for block in blocks:
            if len(block) < 5:
                continue
            x0, y0, x1, y1, text = block[:5]
            if not isinstance(text, str):
                continue
            text_clean = text.replace('\x00', '').strip()
            if not text_clean:
                continue
            normalized = re.sub(r'^\d+$', '<PAGE_NUM>', text_clean)
            if y0 < HEADER_FOOTER_MARGIN:
                header_texts[normalized] += 1
            elif y1 > h - HEADER_FOOTER_MARGIN:
                footer_texts[normalized] += 1

    threshold = max(2, total * 0.4)
    skip_set = set()
    for text, count in header_texts.items():
        if count >= threshold:
            skip_set.add(text)
    for text, count in footer_texts.items():
        if count >= threshold:
            skip_set.add(text)
    skip_set.add('<PAGE_NUM>')
    return skip_set


def extract_page_segments(page, skip_texts=None):
    """从一页里提取按阅读顺序排序的文本块，并清洗掉空白与控制字符。"""
    try:
        raw_blocks = page.get_text('blocks') or []
    except Exception:
        return []
    page_h = page.rect.height
    cleaned = []
    for block in raw_blocks:
        if len(block) < 5:
            continue
        x0, y0, x1, y1, text = block[:5]
        if not isinstance(text, str):
            continue
        text = text.replace('\x00', '').strip()
        if not text:
            continue
        # 跳过页码格式（如 "2 12", "3/12", "Page 2 of 12"）
        if re.match(r'^\d+\s*/?\s*\d*$', text) and len(text) < 10:
            if y0 < HEADER_FOOTER_MARGIN or y1 > page_h - HEADER_FOOTER_MARGIN:
                continue
        if skip_texts:
            normalized = re.sub(r'^\d+$', '<PAGE_NUM>', text)
            if normalized in skip_texts:
                continue
            if (y0 < HEADER_FOOTER_MARGIN or y1 > page_h - HEADER_FOOTER_MARGIN) and re.match(r'^\d+$', text):
                continue
        cleaned.append((y0, x0, text))
    cleaned.sort(key=lambda item: (round(item[0], 1), item[1]))
    return [text for _, _, text in cleaned]


def pack_segments_for_translation(segments, max_chars=TEXT_FALLBACK_SEGMENT_CHARS):
    """按阅读顺序把段落打包成若干批，单批字符数控制在 max_chars 内。

    保证不会在段落中间切断：单个段落超过 max_chars 时独立成批。
    """
    batches = []
    buffer = []
    used = 0
    for segment in segments:
        seg = segment.strip()
        if not seg:
            continue
        seg_len = len(seg)
        if seg_len > max_chars:
            if buffer:
                batches.append('\n\n'.join(buffer))
                buffer = []
                used = 0
            batches.append(seg)
            continue
        if buffer and used + seg_len + 2 > max_chars:
            batches.append('\n\n'.join(buffer))
            buffer = []
            used = 0
        buffer.append(seg)
        used += seg_len + 2
    if buffer:
        batches.append('\n\n'.join(buffer))
    return batches


# ===== 输出字体：霞鹜文楷优先 =====

WENKAI_FONT_PATH = os.path.join(_HERE, 'static', 'fonts', 'LXGWWenKai-Regular.ttf')
WENKAI_FONT_NAME = 'wenkai'
WENKAI_AVAILABLE = os.path.isfile(WENKAI_FONT_PATH)
_wenkai_buffer = None
_wenkai_font_obj = None


def _wenkai_fontbuffer():
    global _wenkai_buffer
    if _wenkai_buffer is None and WENKAI_AVAILABLE:
        with open(WENKAI_FONT_PATH, 'rb') as f:
            _wenkai_buffer = f.read()
    return _wenkai_buffer


def ensure_output_font(page) -> str:
    """在页面上注册输出字体（霞鹜文楷优先），返回可用 fontname；缺失/失败回退内置 china-s。"""
    if WENKAI_AVAILABLE:
        try:
            if any(item[4] == WENKAI_FONT_NAME for item in page.get_fonts(full=True)):
                return WENKAI_FONT_NAME
            page.insert_font(fontname=WENKAI_FONT_NAME, fontbuffer=_wenkai_fontbuffer())
            return WENKAI_FONT_NAME
        except Exception as e:
            logging.warning(f'WenKai 字体注册失败，回退内置字体: {e}')
    return 'china-s'


def output_font_obj():
    global _wenkai_font_obj
    if _wenkai_font_obj is None:
        _wenkai_font_obj = fitz.Font(fontfile=WENKAI_FONT_PATH) if WENKAI_AVAILABLE else fitz.Font('china-s')
    return _wenkai_font_obj


def measure_text_width(text: str, fontsize: float) -> float:
    return output_font_obj().text_length(text, fontsize=fontsize)


# ===== 纯净版 PDF 生成 =====

PURE_FONT_SIZE = 11
PURE_TITLE_FONT_SIZE = 14
PURE_MARGIN_TOP = 60
PURE_MARGIN_BOTTOM = 60
PURE_MARGIN_LEFT = 60
PURE_MARGIN_RIGHT = 60
PURE_LINE_SPACING = 1.6
PURE_PARA_SPACING = 14
PURE_PAGE_NUM_SIZE = 9
if WENKAI_AVAILABLE:
    PURE_FONT_PATH = WENKAI_FONT_PATH
    PURE_FONT_NAME = WENKAI_FONT_NAME
    # 文楷完整覆盖 ASCII 与常用标点，无需全角归一化
    PURE_FONT_NEEDS_NORMALIZE = False
else:
    PURE_FONT_PATH = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
    PURE_FONT_NAME = 'droid'
    # droid 字体覆盖不全需要字符归一化；回退字体（如文泉驿）支持完整 ASCII 则不需要
    PURE_FONT_NEEDS_NORMALIZE = True
    if not os.path.exists(PURE_FONT_PATH):
        for _cand in (
            '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
            '/usr/share/fonts/wqy-zenhei/wqy-zenhei.ttc',
            '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
            '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        ):
            if os.path.exists(_cand):
                PURE_FONT_PATH = _cand
                PURE_FONT_NAME = 'cjkfallback'
                PURE_FONT_NEEDS_NORMALIZE = False
                break

# 纯净版文本整理：复用本地 vLLM（与 PDF 翻译同一服务，8000 端口）
PURE_AI_MODEL = LLM_MODEL
PURE_AI_URL = LLM_BASE_URL + '/chat/completions'
PURE_AI_KEY = LLM_API_KEY
PURE_AI_BATCH_PAGES = 5


def _normalize_text_for_font(text: str) -> str:
    """将文本中字体不支持的字符替换为支持的等价字符。"""
    replacements = {
        '“': '「',  # " → 「
        '”': '」',  # " → 」
        '‘': '「',  # ' → 「
        '’': '」',  # ' → 」
        '—': '－',  # — → －
        '–': '－',  # – → －
        '…': '。。。',  # … → 。。。
        '⋯': '。。。',  # ⋯ → 。。。
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    # ASCII 可打印字符 (0x21-0x7E) 转全角 (0xFF01-0xFF5E)
    result = []
    for ch in text:
        code = ord(ch)
        if 0x21 <= code <= 0x7E:
            result.append(chr(code + 0xFEE0))
        else:
            result.append(ch)
    return ''.join(result)


def _call_ai_clean(raw_text: str) -> str:
    """调用本地模型（vLLM）整理 PDF 提取的原始文本为干净段落。"""
    prompt = (
        '请将以下从PDF提取的文本整理为结构清晰的段落。严格遵守以下格式要求：\n\n'
        '【格式规则】\n'
        '- 标题独占一行，前后各空一行，用《》包裹\n'
        '- 每个自然段落独占一段，段落之间必须用一个空行隔开\n'
        '- 每段不超过200字，超过的按语义在句号处分段\n'
        '- 对话内容每句独占一行\n\n'
        '【内容规则】\n'
        '- 去除页眉、页脚、页码、网站广告等无关内容\n'
        '- 合并被分页打断的句子\n'
        '- 保留所有正文内容，不要删减或概括\n'
        '- 去除残留的英文原文，只保留中文译文\n'
        '- 引号统一使用「」\n'
        '- 直接输出整理后的文本，不要加任何说明\n\n'
        '文本内容：\n' + raw_text
    )
    resp = requests.post(
        PURE_AI_URL,
        headers={
            'Authorization': f'Bearer {PURE_AI_KEY}',
            'Content-Type': 'application/json',
        },
        json={
            'model': PURE_AI_MODEL,
            'messages': [{'role': 'user', 'content': prompt}],
            'temperature': 0,
            'max_tokens': 4096,
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()['choices'][0]['message']['content'].strip()


def _fallback_clean(batch_texts):
    """AI 超时时的程序化 fallback 清洗：去除明显垃圾，合并断行。"""
    skip_patterns = re.compile(
        r'(^---$|Planet\s*eBook|Free\s*eBooks|Download\s*free|'
        r'^Aesop.s\s*Fables$|^Subscribe\s|^\d+\s*$|'
        r'^and\s+email\s+newsletter)',
        re.IGNORECASE
    )
    lines = []
    for text in batch_texts:
        for line in text.split('\n'):
            line = line.strip()
            if not line:
                lines.append('')
                continue
            if skip_patterns.search(line):
                continue
            lines.append(line)
    # 合并连续非空行为段落
    paragraphs = []
    buf = []
    for line in lines:
        if line:
            buf.append(line)
        else:
            if buf:
                paragraphs.append(''.join(buf))
                buf = []
    if buf:
        paragraphs.append(''.join(buf))
    return '\n\n'.join(paragraphs)


def _post_format_paragraphs(text):
    """对模型输出做程序化后处理：确保段落分隔、标题独立、长段切分。"""
    if not text:
        return []
    # 先按空行分段
    raw_parts = re.split(r'\n\s*\n', text)
    result = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        # 合并段内换行（模型有时在段内加换行）
        lines = [l.strip() for l in part.split('\n') if l.strip()]
        # 检测是否有标题行混在段落中
        for line in lines:
            if _is_title_line(line) and len(lines) > 1:
                # 标题独立成段
                result.append(line)
            else:
                # 非标题行合并
                if result and not _is_title_line(result[-1]) and not _is_title_line(line):
                    # 如果上一段不是标题且当前也不是标题，检查是否应该合并
                    last = result[-1]
                    if len(last) < 50 and not last.endswith(('。', '！', '？', '」', '…')):
                        result[-1] = last + line
                        continue
                result.append(line)

    # 对超长段落按句号切分
    final = []
    for para in result:
        if len(para) <= 250 or _is_title_line(para):
            final.append(para)
            continue
        # 按句号分割，每段控制在 150-250 字
        sentences = re.split(r'(。|！|？)', para)
        buf = ''
        for i in range(0, len(sentences) - 1, 2):
            sentence = sentences[i] + (sentences[i + 1] if i + 1 < len(sentences) else '')
            if len(buf) + len(sentence) > 200 and buf:
                final.append(buf)
                buf = sentence
            else:
                buf += sentence
        # 处理最后一个可能没有标点的片段
        if len(sentences) % 2 == 1 and sentences[-1].strip():
            buf += sentences[-1]
        if buf:
            final.append(buf)

    return [p for p in final if p.strip()]


def _is_title_line(text):
    """判断一行文本是否像标题。"""
    text = text.strip()
    if not text or len(text) > 60:
        return False
    if text.endswith(('。', '，', '；', '.', ',', ';')):
        return False
    if text.startswith(('《', '第', 'Chapter', '#')):
        return True
    if re.match(r'^[\d一二三四五六七八九十]+[、.．]', text):
        return True
    if len(text) < 20 and not text.endswith(('」', '…')):
        return True
    return False


def generate_pure_pdf(mono_bytes, lang_in='en', lang_out='zh'):
    """从已翻译的 mono PDF 提取文本，通过 AI 整理段落后排版为纯净版 PDF。

    流程：mono PDF -> 提取全文 -> AI 整理段落 -> 嵌入字体排版
    """
    try:
        mono_doc = fitz.open(stream=mono_bytes, filetype='pdf')
    except Exception:
        return None

    if mono_doc.page_count == 0:
        mono_doc.close()
        return None

    # 分批提取文本并调用 AI 整理（超长自动对半拆分重试，避免超出模型上下文）
    all_cleaned = []
    total_pages = mono_doc.page_count
    batch_size = PURE_AI_BATCH_PAGES

    def clean_batch(batch_texts):
        raw_text = '\n---\n'.join(batch_texts)
        try:
            cleaned = _call_ai_clean(raw_text)
            if cleaned:
                return [cleaned]
        except Exception as e:
            if len(batch_texts) > 1:
                logger.warning(f'纯净版 AI 整理失败（{e}），拆分重试')
                mid = len(batch_texts) // 2
                return clean_batch(batch_texts[:mid]) + clean_batch(batch_texts[mid:])
            logger.warning(f'纯净版 AI 整理单页失败：{e}')
        return [_fallback_clean(batch_texts)]

    for start in range(0, total_pages, batch_size):
        end = min(start + batch_size, total_pages)
        batch_texts = []
        for i in range(start, end):
            page_text = mono_doc[i].get_text()
            if page_text and page_text.strip():
                batch_texts.append(page_text.strip())
        if not batch_texts:
            continue
        all_cleaned.extend(clean_batch(batch_texts))

    mono_doc.close()

    if not all_cleaned:
        return None

    full_text = '\n\n'.join(all_cleaned)
    paragraphs = _post_format_paragraphs(full_text)

    if not paragraphs:
        return None

    # 排版输出（嵌入 TTF 字体）
    out_doc = fitz.open()
    page_size = fitz.paper_rect('a4')
    page_w = page_size.width
    page_h = page_size.height
    content_w = page_w - PURE_MARGIN_LEFT - PURE_MARGIN_RIGHT

    current_page = None
    cursor_y = 0
    page_num = 0
    page_font = PURE_FONT_NAME

    def new_page():
        nonlocal current_page, cursor_y, page_num, page_font
        page_num += 1
        current_page = out_doc.new_page(width=page_w, height=page_h)
        try:
            if os.path.exists(PURE_FONT_PATH):
                current_page.insert_font(fontname=PURE_FONT_NAME, fontfile=PURE_FONT_PATH)
                page_font = PURE_FONT_NAME
            else:
                page_font = ensure_output_font(current_page)
        except Exception:
            page_font = ensure_output_font(current_page)
        cursor_y = PURE_MARGIN_TOP
        pn_rect = fitz.Rect(0, page_h - 35, page_w, page_h - 15)
        current_page.insert_textbox(
            pn_rect, f'- {page_num} -', fontname='helv',
            fontsize=PURE_PAGE_NUM_SIZE, align=1
        )

    def available_height():
        return page_h - PURE_MARGIN_BOTTOM - cursor_y

    new_page()

    prev_is_title = False
    for para in paragraphs:
        if PURE_FONT_NEEDS_NORMALIZE:
            para = _normalize_text_for_font(para)
        is_title = _is_title_line(para)
        font_size = PURE_TITLE_FONT_SIZE if is_title else PURE_FONT_SIZE
        line_h = font_size * PURE_LINE_SPACING

        chars_per_line = int(content_w / font_size)
        if chars_per_line < 1:
            chars_per_line = 1
        num_lines = max(1, (len(para) + chars_per_line - 1) // chars_per_line)
        block_h = num_lines * line_h + 4

        # 标题前加大间距
        if is_title and cursor_y > PURE_MARGIN_TOP + 10:
            cursor_y += 20
        # 标题后的正文段也加一点间距
        elif prev_is_title:
            cursor_y += 6

        if block_h > available_height():
            new_page()

        text_rect = fitz.Rect(
            PURE_MARGIN_LEFT, cursor_y,
            page_w - PURE_MARGIN_RIGHT, cursor_y + block_h + 12
        )
        current_page.insert_textbox(
            text_rect, para, fontname=page_font,
            fontsize=font_size, align=0
        )
        cursor_y += block_h + PURE_PARA_SPACING
        prev_is_title = is_title

    try:
        return out_doc.tobytes(garbage=3, deflate=True)
    except Exception:
        return out_doc.tobytes()
    finally:
        out_doc.close()


def _join_lines(text: str, space_ascii_alnum: bool = True) -> str:
    """把提取出的断行合并为自然段落（空行保留为段落分隔）。"""
    out = []
    for line in text.split('\n'):
        line = line.strip()
        if not line:
            if out and out[-1] != '':
                out.append('')
            continue
        if out and out[-1] != '':
            prev = out[-1]
            if (space_ascii_alnum
                    and prev[-1].isascii() and prev[-1].isalnum()
                    and line[0].isascii() and line[0].isalnum()):
                out[-1] = prev + ' ' + line
            else:
                out[-1] = prev + line
        else:
            out.append(line)
    while out and out[-1] == '':
        out.pop()
    return '\n'.join(out)


def build_side_by_side_dual(dual_doc, src_doc, src_page_idx, mono_doc, trans_start, trans_end):
    """创建左右并排的双语对照页。

    左半页矢量复制原文页，右半页矢量复制译文页（mono 已保留原文版式、
    表格线与图片），避免文本重建丢失图形元素。
    """
    src_page = src_doc[src_page_idx]
    orig_w = src_page.rect.width
    orig_h = src_page.rect.height

    for trans_idx in range(trans_start, trans_end):
        trans_page = mono_doc[trans_idx]
        trans_w = trans_page.rect.width
        trans_h = trans_page.rect.height
        page_h = max(orig_h, trans_h)
        page_w = orig_w + trans_w

        new_page = dual_doc.new_page(width=page_w, height=page_h)
        # 旋转页：show_pdf_page 不带源页 /Rotate，需手动补偿旋转角度
        src_rot = (360 - src_page.rotation) % 360
        trans_rot = (360 - trans_page.rotation) % 360
        new_page.show_pdf_page(fitz.Rect(0, 0, orig_w, orig_h), src_doc, src_page_idx,
                               rotate=src_rot)
        new_page.show_pdf_page(fitz.Rect(orig_w, 0, orig_w + trans_w, trans_h),
                               mono_doc, trans_idx, rotate=trans_rot)


def rebuild_dual_side_by_side(src_bytes, mono_bytes):
    """从源 PDF 和译文 PDF 重建左右并排的双语对照 PDF。

    假设两者页数一致（pdf2zh 保证），逐页配对生成并排页面。
    """
    src_doc = fitz.open(stream=src_bytes, filetype='pdf')
    mono_doc = fitz.open(stream=mono_bytes, filetype='pdf')
    dual_doc = fitz.open()
    try:
        src_count = src_doc.page_count
        mono_count = mono_doc.page_count
        pages = min(src_count, mono_count)
        for idx in range(pages):
            build_side_by_side_dual(dual_doc, src_doc, idx, mono_doc, idx, idx + 1)
        dual_bytes = dual_doc.tobytes(garbage=3, deflate=True)
        return dual_bytes
    finally:
        src_doc.close()
        mono_doc.close()
        dual_doc.close()


def translate_text_pdf_readable(task_id, pdf_bytes, lang_in, lang_out, on_progress, skip_dual=False, pure_mode=False):
    """文本 PDF 兜底：按页提取文字 → 整段翻译 → 重新排版到干净页面。

    不再追求原版式回填，而是把每一页变成一份"干净可读"的中文版本，避免 pdf2zh
    回填导致的内容流损坏与文本框跑位。dual 输出仍保留原页+译文页对照。
    skip_dual=True 时跳过 dual 构建（纯净版场景）。
    pure_mode=True 时不叠加图片（纯白底文字）。
    """
    src_doc = fitz.open(stream=pdf_bytes, filetype='pdf')
    mono_doc = fitz.open()
    dual_doc = fitz.open() if not skip_dual else None
    prompt_tmpl = build_hunyuan_prompt(lang_in, lang_out)
    try:
        total = src_doc.page_count
        skip_texts = detect_repeating_headers_footers(src_doc)
        for idx, page in enumerate(src_doc, start=1):
            page_rect = page.rect
            mono_before = mono_doc.page_count
            segments = extract_page_segments(page, skip_texts=skip_texts)

            if not segments:
                render_readable_pages(mono_doc, '', idx, total, page_rect)
            else:
                batches = pack_segments_for_translation(segments)
                translated_chunks = [''] * len(batches)
                if batches:
                    workers = min(len(batches), TRANSLATE_THREAD)
                    with ThreadPoolExecutor(max_workers=max(workers, 1)) as executor:
                        futures = {
                            executor.submit(call_llm_translate, batch, lang_in, lang_out, prompt_tmpl): pos
                            for pos, batch in enumerate(batches)
                        }
                        for future in as_completed(futures):
                            pos = futures[future]
                            try:
                                translated_chunks[pos] = future.result()
                            except Exception as e:
                                logger.warning(
                                    f'任务 {task_id} 文本 fallback 第 {idx} 页第 {pos + 1} 段翻译失败：{e}'
                                )
                                translated_chunks[pos] = batches[pos]
                full_text = '\n\n'.join(c for c in translated_chunks if c).strip()
                render_readable_pages_adaptive(
                    mono_doc, full_text, page_rect,
                    src_page=None if pure_mode else page
                )

            if not skip_dual:
                mono_after = mono_doc.page_count
                if mono_after > mono_before:
                    build_side_by_side_dual(dual_doc, src_doc, idx - 1, mono_doc, mono_before, mono_after)
                else:
                    dual_doc.insert_pdf(src_doc, from_page=idx - 1, to_page=idx - 1)

            try:
                on_progress(idx, total)
            except Exception:
                pass

        try:
            mono_bytes = mono_doc.tobytes(garbage=3, deflate=True)
        except Exception as e:
            logger.warning(f'任务 {task_id} 文本 fallback mono 写出失败，关闭压缩重试：{e}')
            mono_bytes = mono_doc.tobytes()
        if skip_dual:
            return mono_bytes, None
        try:
            dual_bytes = dual_doc.tobytes(garbage=3, deflate=True)
        except Exception as e:
            logger.warning(f'任务 {task_id} 文本 fallback dual 写出失败，关闭压缩重试：{e}')
            dual_bytes = dual_doc.tobytes()
        return mono_bytes, dual_bytes
    finally:
        src_doc.close()
        mono_doc.close()
        if dual_doc:
            dual_doc.close()


def _measure_source_text_per_page(pdf_bytes):
    """按页统计源 PDF 的可见文本长度，用于和译后版本做长度比对。"""
    lengths = []
    try:
        doc = fitz.open(stream=pdf_bytes, filetype='pdf')
    except Exception:
        return lengths
    try:
        for page in doc:
            try:
                txt = page.get_text() or ''
            except Exception:
                txt = ''
            lengths.append(len(re.sub(r'\s+', '', txt.replace('\x00', ''))))
    finally:
        doc.close()
    return lengths


def validate_translated_pdf(translated_bytes, source_bytes=None):
    """对译后 PDF 做一次质量体检。

    返回 (ok: bool, reason: str)。校验项：
    - 能否成功打开、是否还有页
    - 译后页数是否和源 PDF 匹配（仅当提供 source_bytes 时）
    - 是否出现"文字层几乎为空 + 源页文本充足"的坏页
    - 是否出现大面积文本块被挤到右侧或溢出页外
    """
    if not translated_bytes:
        return False, 'empty'
    try:
        doc = fitz.open(stream=translated_bytes, filetype='pdf')
    except Exception as e:
        return False, f'open-failed:{e}'
    try:
        if doc.page_count == 0:
            return False, 'no-page'
        source_lengths = _measure_source_text_per_page(source_bytes) if source_bytes else []
        if source_lengths and len(source_lengths) != doc.page_count:
            return False, f'page-count-mismatch:{len(source_lengths)}->{doc.page_count}'

        suspicious_pages = []
        severe_drop_pages = []
        offpage_pages = []
        for idx, page in enumerate(doc):
            try:
                blocks = page.get_text('blocks') or []
            except Exception:
                suspicious_pages.append(idx + 1)
                continue
            try:
                page_text = page.get_text() or ''
            except Exception:
                page_text = ''
            translated_len = len(re.sub(r'\s+', '', page_text.replace('\x00', '')))

            if source_lengths:
                source_len = source_lengths[idx]
                if source_len >= PDF_VALIDATE_MIN_PAGE_TEXT:
                    ratio = translated_len / max(source_len, 1)
                    if ratio < PDF_VALIDATE_SEVERE_TEXT_RATIO:
                        severe_drop_pages.append(idx + 1)
                    elif ratio < PDF_VALIDATE_MIN_TEXT_RATIO:
                        suspicious_pages.append(idx + 1)

            page_w = max(page.rect.width, 1)
            page_h = max(page.rect.height, 1)
            offpage = 0
            far_right = 0
            counted = 0
            for block in blocks:
                if len(block) < 5:
                    continue
                x0, y0, x1, y1, text = block[:5]
                if not isinstance(text, str) or not text.strip():
                    continue
                counted += 1
                if (x1 - page_w > PDF_VALIDATE_OFFPAGE_TOLERANCE
                        or y1 - page_h > PDF_VALIDATE_OFFPAGE_TOLERANCE
                        or x0 < -PDF_VALIDATE_OFFPAGE_TOLERANCE
                        or y0 < -PDF_VALIDATE_OFFPAGE_TOLERANCE):
                    offpage += 1
                if x0 / page_w >= PDF_VALIDATE_RIGHT_EDGE_RATIO:
                    far_right += 1
            if counted >= 4 and (offpage * 3 >= counted or far_right * 2 >= counted):
                offpage_pages.append(idx + 1)

        if severe_drop_pages:
            return False, f'severe-text-drop:{severe_drop_pages[:5]}'
        if offpage_pages:
            return False, f'offpage-blocks:{offpage_pages[:5]}'
        max_suspicious = max(2, doc.page_count // 6)
        if len(suspicious_pages) >= max_suspicious:
            return False, f'low-text-pages:{suspicious_pages[:5]}'
        return True, 'ok'
    finally:
        doc.close()


def ocr_translate_pdf(task_id, pdf_bytes, lang_in, lang_out, on_progress):
    prompt_tmpl = build_hunyuan_prompt(lang_in, lang_out)
    ocr_lang = normalize_lang_for_ocr(lang_in)
    src_doc = fitz.open(stream=pdf_bytes, filetype='pdf')
    mono_doc = fitz.open()
    dual_doc = fitz.open()
    temp_dir = os.path.join(TMP_UPLOAD_DIR, f'ocr-{task_id}')
    os.makedirs(temp_dir, exist_ok=True)
    try:
        total_pages = src_doc.page_count
        for idx, page in enumerate(src_doc, start=1):
            page_rect = page.rect
            pix = page.get_pixmap(dpi=OCR_DPI, alpha=False)
            image_path = os.path.join(temp_dir, f'page-{idx}.png')
            pix.save(image_path)
            try:
                paragraphs = ocr_page_paragraphs(image_path, ocr_lang)
            except Exception as e:
                logger.warning(f'任务 {task_id} 第 {idx} 页 OCR 失败：{e}')
                paragraphs = []

            mono_before = mono_doc.page_count
            if not paragraphs:
                render_readable_pages(mono_doc, OCR_FAILURE_TEXT, idx, total_pages, page_rect)
            else:
                # 检测页面中是否有表格区域
                table_rects = detect_table_regions(image_path)
                has_table = len(table_rects) > 0

                if has_table:
                    # 表格页：逐段落翻译 + 涂白回填（保留原始页面图片）
                    logger.info(
                        f'任务 {task_id} 第 {idx} 页检测到 {len(table_rects)} 个表格区域，'
                        f'使用涂白回填模式 (段落={len(paragraphs)})'
                    )
                    translated = [''] * len(paragraphs)
                    with ThreadPoolExecutor(max_workers=min(len(paragraphs), TRANSLATE_THREAD)) as executor:
                        future_map = {
                            executor.submit(call_llm_translate, p['text'], lang_in, lang_out, prompt_tmpl): i
                            for i, p in enumerate(paragraphs)
                        }
                        for future in as_completed(future_map):
                            pos = future_map[future]
                            try:
                                translated[pos] = future.result()
                            except Exception as e:
                                logger.warning(f'任务 {task_id} 第 {idx} 页段落 {pos + 1} 翻译失败：{e}')
                                translated[pos] = paragraphs[pos]['text']
                    render_table_overlay_page(mono_doc, page, paragraphs, translated, table_rects)
                else:
                    # 非表格页：保持原有逻辑
                    use_layout = should_use_layout_mode(paragraphs)
                    logger.info(
                        f'任务 {task_id} 第 {idx} 页 OCR 段落={len(paragraphs)} '
                        f'avg_conf={sum(p["confidence"] for p in paragraphs) / len(paragraphs):.1f} '
                        f'mode={"layout" if use_layout else "readable"}'
                    )
                    if use_layout:
                        translated = [''] * len(paragraphs)
                        with ThreadPoolExecutor(max_workers=min(len(paragraphs), TRANSLATE_THREAD)) as executor:
                            future_map = {
                                executor.submit(call_llm_translate, p['text'], lang_in, lang_out, prompt_tmpl): i
                                for i, p in enumerate(paragraphs)
                            }
                            for future in as_completed(future_map):
                                pos = future_map[future]
                                try:
                                    translated[pos] = future.result()
                                except Exception as e:
                                    logger.warning(f'任务 {task_id} 第 {idx} 页段落 {pos + 1} 翻译失败：{e}')
                                    translated[pos] = paragraphs[pos]['text']
                        undersized = count_paragraphs_needing_shrink(paragraphs, translated, page_rect)
                        if undersized * 3 >= len(paragraphs):
                            logger.info(
                                f'任务 {task_id} 第 {idx} 页 {undersized}/{len(paragraphs)} 段译文超框，降级为可读模式'
                            )
                            full_translated = '\n\n'.join(t for t in translated if t)
                            render_readable_pages(mono_doc, full_translated, idx, total_pages, page_rect)
                        else:
                            render_layout_page(mono_doc, page_rect, paragraphs, translated, idx, total_pages)
                    else:
                        full_text = '\n\n'.join(p['text'] for p in paragraphs)
                        try:
                            translated = call_llm_translate(full_text, lang_in, lang_out, prompt_tmpl)
                        except Exception as e:
                            logger.warning(f'任务 {task_id} 第 {idx} 页整页翻译失败：{e}')
                            translated = OCR_FAILURE_TEXT
                        render_readable_pages(mono_doc, translated, idx, total_pages, page_rect)

            # dual：左右并排（左原文，右译文）
            mono_after = mono_doc.page_count
            if mono_after > mono_before:
                build_side_by_side_dual(dual_doc, src_doc, idx - 1, mono_doc, mono_before, mono_after)
            else:
                dual_doc.insert_pdf(src_doc, from_page=idx - 1, to_page=idx - 1)

            on_progress(idx, total_pages)
        mono_bytes = mono_doc.tobytes(garbage=3, deflate=True)
        dual_bytes = dual_doc.tobytes(garbage=3, deflate=True)
        return mono_bytes, dual_bytes
    finally:
        src_doc.close()
        mono_doc.close()
        dual_doc.close()
        shutil.rmtree(temp_dir, ignore_errors=True)


def translate_per_page_fallback(task_id, pdf_bytes, lang_in, lang_out, on_progress):
    """整本 translate_stream 全部失败后的兜底：拆页逐个跑 pdf2zh，单页失败就保留原页。

    返回 (mono_bytes, dual_bytes)，永远不抛异常。这样前端最差也是拿到一份"部分翻译 +
    剩余原页"的 PDF，不会看到 error 状态。
    """
    from pdf2zh import translate_stream as _ts
    from pdf2zh.doclayout import ModelInstance

    envs = {
        'OPENAILIKED_BASE_URL': LLM_BASE_URL,
        'OPENAILIKED_API_KEY': LLM_API_KEY,
        'OPENAILIKED_MODEL': LLM_MODEL,
    }
    prompt_tmpl = build_hunyuan_prompt(lang_in, lang_out)

    src_doc = fitz.open(stream=pdf_bytes, filetype='pdf')
    mono_doc = fitz.open()
    dual_doc = fitz.open()
    total = src_doc.page_count
    succeeded = 0
    try:
        for idx in range(total):
            mono_before = mono_doc.page_count
            single = fitz.open()
            single.insert_pdf(src_doc, from_page=idx, to_page=idx)
            single_bytes = single.tobytes()
            single.close()

            page_mono_bytes = None
            page_dual_bytes = None

            for skip_subset in (False, True):
                try:
                    page_mono_bytes, page_dual_bytes = _ts(
                        stream=single_bytes,
                        lang_in=lang_in,
                        lang_out=lang_out,
                        service='openailiked',
                        thread=TRANSLATE_THREAD,
                        model=ModelInstance.value,
                        envs=envs,
                        prompt=prompt_tmpl,
                        skip_subset_fonts=skip_subset,
                    )
                    break
                except Exception as e:
                    logger.warning(
                        f'任务 {task_id} 第 {idx + 1} 页兜底翻译失败 '
                        f'(skip_subset={skip_subset})：{e}'
                    )
                    page_mono_bytes = None
                    page_dual_bytes = None

            if page_mono_bytes:
                try:
                    with fitz.open(stream=page_mono_bytes, filetype='pdf') as pm:
                        mono_doc.insert_pdf(pm)
                    succeeded += 1
                except Exception as e:
                    logger.warning(
                        f'任务 {task_id} 第 {idx + 1} 页 mono 合并失败，回退原页：{e}'
                    )
                    mono_doc.insert_pdf(src_doc, from_page=idx, to_page=idx)
            else:
                # 单页 pdf2zh 彻底失败：尝试 readable fallback
                page = src_doc[idx]
                segments = extract_page_segments(page)
                if segments:
                    try:
                        batches = pack_segments_for_translation(segments)
                        full_text = ''
                        for batch in batches:
                            translated = call_llm_translate(batch, lang_in, lang_out, prompt_tmpl)
                            full_text += ('\n\n' if full_text else '') + translated
                        render_readable_pages_adaptive(mono_doc, full_text, page.rect, src_page=page)
                        succeeded += 1
                    except Exception as e2:
                        logger.warning(f'任务 {task_id} 第 {idx + 1} 页 readable fallback 也失败：{e2}')
                        mono_doc.insert_pdf(src_doc, from_page=idx, to_page=idx)
                else:
                    mono_doc.insert_pdf(src_doc, from_page=idx, to_page=idx)

            # dual：左右并排。从 mono_doc 取当前页对应的译文页
            mono_after = mono_doc.page_count
            mono_start_for_dual = mono_after - 1 if mono_after > 0 else 0
            if page_mono_bytes:
                # pdf2zh 成功：mono_doc 最后一页就是这一页的译文
                build_side_by_side_dual(dual_doc, src_doc, idx, mono_doc, mono_after - 1, mono_after)
            elif mono_after > mono_before:
                # readable fallback 成功：可能产生多页
                build_side_by_side_dual(dual_doc, src_doc, idx, mono_doc, mono_before, mono_after)
            else:
                # 完全失败：只放原页
                dual_doc.insert_pdf(src_doc, from_page=idx, to_page=idx)

            on_progress_simple(on_progress, idx + 1, total)

        try:
            mono_bytes = mono_doc.tobytes(garbage=3, deflate=True)
        except Exception as e:
            logger.warning(f'任务 {task_id} mono 写出失败，关闭压缩重试：{e}')
            mono_bytes = mono_doc.tobytes()
        try:
            dual_bytes = dual_doc.tobytes(garbage=3, deflate=True)
        except Exception as e:
            logger.warning(f'任务 {task_id} dual 写出失败，关闭压缩重试：{e}')
            dual_bytes = dual_doc.tobytes()

        logger.info(f'任务 {task_id} 兜底完成：成功 {succeeded}/{total} 页')
        return mono_bytes, dual_bytes
    finally:
        src_doc.close()
        mono_doc.close()
        dual_doc.close()


def on_progress_simple(on_progress, current, total):
    """把兜底分支的(current,total)适配成 pdf2zh callback 期望的 progress_bar 形态。"""
    class _Bar:
        pass
    bar = _Bar()
    bar.n = current
    bar.total = total
    try:
        on_progress(bar)
    except Exception:
        pass


def run_translation(task_id, pdf_bytes, lang_in, lang_out, pure_mode=False, enhanced_mode=False):
    """后台线程执行翻译"""
    try:
        with tasks_lock:
            tasks[task_id]['status'] = 'processing'

        try:
            scanned = is_scanned_pdf(pdf_bytes)
        except Exception as e:
            logger.warning(f'任务 {task_id} 文本层检测失败，按文本 PDF 处理：{e}')
            scanned = False

        # 蒙古语 PDF：仅当文本层确实不可用时才走 OCR
        # 之前无条件强制 OCR 会导致文本型 PDF 质量下降
        if lang_in == 'mn' and not scanned:
            if not _is_text_layer_usable(pdf_bytes):
                scanned = True
                logger.info(f'任务 {task_id} 蒙古语文本层不可用（乱码），走 OCR 分支')
            else:
                logger.info(f'任务 {task_id} 蒙古语文本层可用，走文本 PDF 路径')

        if scanned:
            logger.info(f'任务 {task_id} 判定为扫描件，走 OCR 分支（lang_in={lang_in} → lang_out={lang_out}）')

            def on_ocr_progress(current, total):
                _raise_if_cancelled(task_id)
                with tasks_lock:
                    tasks[task_id]['progress'] = {'current': current, 'total': total}

            try:
                mono_bytes, dual_bytes = ocr_translate_pdf(task_id, pdf_bytes, lang_in, lang_out, on_ocr_progress)
            except Exception as e:
                logger.warning(f'任务 {task_id} OCR 整体失败，回退为原文返回：{e}')
                mono_bytes = pdf_bytes
                dual_bytes = pdf_bytes

            pure_bytes = None
            if pure_mode:
                try:
                    pure_bytes = generate_pure_pdf(mono_bytes, lang_in, lang_out)
                    logger.info(f'任务 {task_id} OCR 纯净版生成完成')
                except Exception as e:
                    logger.warning(f'任务 {task_id} OCR 纯净版生成失败：{e}')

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
            persist_history(task_id, tasks[task_id].get('original_name'),
                            lang_in, lang_out, mono_bytes, dual_bytes,
                            owner=tasks[task_id].get('owner', ''))
            logger.info(f'任务 {task_id} OCR 翻译完成')
            return

        # 文本型 PDF：统一走 pdf2zh 原位替换；表格与参考文献由译后后处理补齐
        # （旧的 ratio>=0.4 全页改写路径会毁坏多栏/摘要版式，已废弃）
        table_page_ratio = _detect_table_ratio(pdf_bytes)
        logger.info(f'任务 {task_id} 文本型 PDF 表格页占比 {table_page_ratio:.0%}（仅记录）')

        # 非表格型文本 PDF → 走 pdf2zh 原位替换
        from pdf2zh import translate_stream
        from pdf2zh.doclayout import ModelInstance

        # 增强翻译：使用在线 DeepSeek-V3；普通模式：使用本地 vLLM
        if enhanced_mode:
            envs = {
                'OPENAILIKED_BASE_URL': ENHANCED_API_URL.rsplit('/chat/completions', 1)[0],
                'OPENAILIKED_API_KEY': ENHANCED_API_KEY,
                'OPENAILIKED_MODEL': ENHANCED_MODEL,
            }
            thread_count = ENHANCED_THREAD
        else:
            envs = {
                'OPENAILIKED_BASE_URL': LLM_BASE_URL,
                'OPENAILIKED_API_KEY': LLM_API_KEY,
                'OPENAILIKED_MODEL': LLM_MODEL,
            }
            thread_count = TRANSLATE_THREAD

        prompt_tmpl = build_hunyuan_prompt(lang_in, lang_out)

        # 文档级术语锁定：先一次性翻译高频术语表，再注入每段提示词，
        # 保证同文档内同一术语译法一致（训练见过 Terminology 块格式）
        if lang_in == 'en' and lang_out == 'zh':
            try:
                from table_rebuild import build_doc_glossary
                if enhanced_mode:
                    _gf = lambda t: call_enhanced_translate(t, lang_in, lang_out)
                    _gw = ENHANCED_THREAD
                else:
                    _gf = lambda t: call_llm_translate(t, lang_in, lang_out, prompt_tmpl)
                    _gw = TRANSLATE_THREAD
                _glossary = build_doc_glossary(pdf_bytes, _gf, workers=_gw)
                if _glossary:
                    prompt_tmpl = build_hunyuan_prompt(lang_in, lang_out, glossary=_glossary)
                    logger.info(f'任务 {task_id} 文档术语锁定 {len(_glossary)} 条')
            except Exception as e:
                logger.warning(f'任务 {task_id} 术语表构建失败，使用裸提示词: {e}')

        def on_progress(progress_bar):
            _raise_if_cancelled(task_id)
            with tasks_lock:
                tasks[task_id]['progress'] = {
                    'current': progress_bar.n,
                    'total': progress_bar.total,
                }

        def call_translate(stream_bytes, skip_subset=False):
            return translate_stream(
                stream=stream_bytes,
                lang_in=lang_in,
                lang_out=lang_out,
                service='openailiked',
                thread=thread_count,
                callback=on_progress,
                model=ModelInstance.value,
                envs=envs,
                prompt=prompt_tmpl,
                skip_subset_fonts=skip_subset,
            )

        def is_subset_fonts_error(err: Exception) -> bool:
            text = str(err)
            tb = traceback.format_exc()
            return (
                "bad 'value'" in text
                or 'subset_fonts' in text
                or 'subset_fonts' in tb
                or 'set_old_widths' in tb
            )

        def is_parse_error(err: Exception) -> bool:
            text = str(err)
            return 'cannot parse object' in text or 'mupdf' in text.lower()

        def call_readable_fallback(reason: str):
            logger.warning(f'任务 {task_id} {reason}，转入可读版重建')
            return translate_text_pdf_readable(task_id, pdf_bytes, lang_in, lang_out, on_progress_simple)

        def on_progress_simple(current, total):
            _raise_if_cancelled(task_id)
            with tasks_lock:
                tasks[task_id]['progress'] = {
                    'current': current,
                    'total': total,
                }

        try:
            mono_bytes, dual_bytes = call_translate(pdf_bytes)
        except Exception as e:
            # pymupdf 对部分 PDF 的 xref 解析很挑剔（典型错误：
            # `cannot parse object (X Y R)`），用 pikepdf 重写后再试一次。
            if is_parse_error(e):
                logger.warning(f'任务 {task_id} pymupdf 解析失败，尝试 pikepdf 重写：{e}')
                import io
                import pikepdf
                cleaned = io.BytesIO()
                with pikepdf.open(io.BytesIO(pdf_bytes)) as pdf:
                    pdf.save(cleaned, linearize=False)
                try:
                    mono_bytes, dual_bytes = call_translate(cleaned.getvalue())
                except Exception as e2:
                    if is_subset_fonts_error(e2):
                        logger.warning(
                            f'任务 {task_id} pikepdf 重写后仍命中 subset_fonts，关闭字体子集化重试：{e2}'
                        )
                        mono_bytes, dual_bytes = call_translate(cleaned.getvalue(), skip_subset=True)
                    else:
                        logger.warning(f'任务 {task_id} pikepdf 重写后仍失败，转入逐页兜底：{e2}')
                        mono_bytes, dual_bytes = translate_per_page_fallback(
                            task_id, pdf_bytes, lang_in, lang_out, on_progress
                        )
            elif is_subset_fonts_error(e):
                # pymupdf subset_fonts 在某些 PDF 的 /W 数组上抛 bad 'value'。
                # 翻译流程本身已经跑完，关掉字体子集化再写一次即可，输出体积稍大但内容正确。
                logger.warning(f'任务 {task_id} subset_fonts 失败，关闭字体子集化重试：{e}')
                mono_bytes, dual_bytes = call_translate(pdf_bytes, skip_subset=True)
            else:
                # 仍然失败：进入逐页兜底（坏页保留原页，不向前端抛错）
                logger.warning(f'任务 {task_id} 整本翻译失败，转入逐页兜底：{e}')
                mono_bytes, dual_bytes = translate_per_page_fallback(
                    task_id, pdf_bytes, lang_in, lang_out, on_progress
                )

        mono_ok, mono_reason = validate_translated_pdf(mono_bytes, pdf_bytes)
        if not mono_ok:
            mono_bytes, dual_bytes = call_readable_fallback(f'译后 PDF 质量校验失败（{mono_reason}）')
        else:
            # 修复 pdf2zh 弄坏的旋转文本层文字（坐标轴标签/水印）
            try:
                from figure_text import restore_rotated_text
                mono_bytes = restore_rotated_text(mono_bytes, pdf_bytes)
            except Exception as e:
                logger.warning(f'任务 {task_id} 旋转文字修复失败: {e}')
            # pdf2zh 成功且质量合格：重建 dual 为左右并排格式
            try:
                dual_bytes = rebuild_dual_side_by_side(pdf_bytes, mono_bytes)
            except Exception as e:
                logger.warning(f'任务 {task_id} 重建并排 dual 失败，使用 readable fallback：{e}')
                _, dual_bytes = translate_text_pdf_readable(
                    task_id, pdf_bytes, lang_in, lang_out, on_progress_simple
                )

        # 译后后处理：pdf2zh 不翻表格单元格、参考文献整块成段，在此统一补齐
        _raise_if_cancelled(task_id)
        try:
            from table_rebuild import post_process_mono
            from pdf2zh.doclayout import ModelInstance as _MI

            if enhanced_mode:
                _tf = lambda t: call_enhanced_translate(t, lang_in, lang_out)
            else:
                _tf = lambda t: call_llm_translate(t, lang_in, lang_out, prompt_tmpl)

            mono_bytes = post_process_mono(
                mono_bytes, pdf_bytes, _tf, _MI.value,
                workers=ENHANCED_THREAD if enhanced_mode else TRANSLATE_THREAD)
            try:
                dual_bytes = rebuild_dual_side_by_side(pdf_bytes, mono_bytes)
            except Exception as e:
                logger.warning(f'任务 {task_id} 后处理后重建 dual 失败：{e}')
        except Exception as e:
            logger.warning(f'任务 {task_id} 表格/参考文献后处理失败，保留 pdf2zh 输出：{e}')

        # 图内文字后处理：栅格图（折线/柱状/流程图）里的像素文字，检测→OCR→翻译→擦除回写
        _raise_if_cancelled(task_id)
        try:
            from figure_text import post_process_figures
            from pdf2zh.doclayout import ModelInstance as _MIF

            if enhanced_mode:
                _ft = lambda t: call_enhanced_translate(t, lang_in, lang_out)
            else:
                _ft = lambda t: call_llm_translate(t, lang_in, lang_out, prompt_tmpl)

            new_mono = post_process_figures(mono_bytes, pdf_bytes, _ft, _MIF.value)
            if new_mono is not mono_bytes:
                mono_bytes = new_mono
                try:
                    dual_bytes = rebuild_dual_side_by_side(pdf_bytes, mono_bytes)
                except Exception as e:
                    logger.warning(f'任务 {task_id} 图内文字后处理后重建 dual 失败：{e}')
        except Exception as e:
            logger.warning(f'任务 {task_id} 图内文字后处理失败，保留原输出：{e}')

        pure_bytes = None
        if pure_mode:
            try:
                pure_bytes = generate_pure_pdf(mono_bytes, lang_in, lang_out)
                logger.info(f'任务 {task_id} 纯净版生成完成')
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
        persist_history(task_id, tasks[task_id].get('original_name'),
                        lang_in, lang_out, mono_bytes, dual_bytes,
                        owner=tasks[task_id].get('owner', ''))
        logger.info(f'任务 {task_id} 翻译完成')

    except TaskCancelled:
        with tasks_lock:
            tasks[task_id].update({'status': 'cancelled', 'mono': None, 'dual': None, 'pure': None})
        logger.info(f'任务 {task_id} 已被用户取消')

    except Exception as e:
        traceback.print_exc()
        # 终极兜底：避免给前端弹错。把原 PDF 直接作为译文返回，
        # 让用户至少能下载到东西，避免"上传一次就失败"的体验。
        try:
            with tasks_lock:
                tasks[task_id].update({
                    'status': 'done',
                    'mono': pdf_bytes,
                    'dual': pdf_bytes,
                    'source_bytes': pdf_bytes,
                    'lang_in': lang_in,
                    'lang_out': lang_out,
                    'error': None,
                })
            logger.error(f'任务 {task_id} 全流程异常，回退为原文返回: {e}')
        except Exception as inner:
            with tasks_lock:
                tasks[task_id].update({
                    'status': 'error',
                    'error': str(e),
                })
            logger.error(f'任务 {task_id} 兜底也失败: {inner}')


# ===== HTTP 接口 =====

@app.route('/v1/upload', methods=['POST'])
def upload_file():
    """用户选中文件后立即调用，先把 PDF 落到服务器临时目录，
    返回 upload_id；翻译时只需带上 upload_id，省去翻译开始前的等待上传时间。
    """
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': '未上传文件'}), 400
    file = request.files['file']
    if not file.filename or not file.filename.lower().endswith('.pdf'):
        return jsonify({'success': False, 'error': '请上传 PDF 文件'}), 400

    upload_id = str(uuid.uuid4())
    path = os.path.join(TMP_UPLOAD_DIR, f'{upload_id}.pdf')
    file.save(path)

    with uploads_lock:
        uploads[upload_id] = {
            'path': path,
            'original_name': file.filename,
            'created_at': time.time(),
        }
    logger.info(f'文件已上传：upload_id={upload_id} name={file.filename} '
                f'size={os.path.getsize(path)}B')
    return jsonify({
        'success': True,
        'upload_id': upload_id,
        'filename': file.filename,
    })


@app.route('/v1/upload/<upload_id>', methods=['DELETE'])
def cancel_upload(upload_id):
    """主动放弃一个尚未触发翻译的上传文件。"""
    with uploads_lock:
        info = uploads.pop(upload_id, None)
    if info:
        try:
            os.remove(info['path'])
        except OSError:
            pass
        logger.info(f'已取消上传：{upload_id}')
    return jsonify({'success': True})


@app.route('/v1/upload/register', methods=['POST'])
def register_upload():
    """主服务（server.py）已经把文件直接写入 TMP_UPLOAD_DIR 后，
    通过本接口告知翻译服务文件已就位。避免大文件经过 server.py → translate_service.py
    的二次 HTTP 转发。

    body: {upload_id, original_name, path}
    """
    body = request.get_json(silent=True) or {}
    upload_id = body.get('upload_id')
    original_name = body.get('original_name') or ''
    path = body.get('path') or ''
    if not upload_id or not path:
        return jsonify({'success': False, 'error': '缺少 upload_id 或 path'}), 400
    # 安全：path 必须在 TMP_UPLOAD_DIR 之下，防止外部传任意路径
    real = os.path.realpath(path)
    if not real.startswith(os.path.realpath(TMP_UPLOAD_DIR) + os.sep):
        return jsonify({'success': False, 'error': '非法路径'}), 400
    if not os.path.isfile(real):
        return jsonify({'success': False, 'error': '文件不存在'}), 404
    with uploads_lock:
        uploads[upload_id] = {
            'path': real,
            'original_name': original_name,
            'created_at': time.time(),
        }
    logger.info(f'已登记上传（直写模式）：upload_id={upload_id} name={original_name} '
                f'size={os.path.getsize(real)}B')
    return jsonify({'success': True, 'upload_id': upload_id})


@app.route('/v1/translate', methods=['POST'])
def create_task():
    """创建翻译任务。两种调用方式：
    1) JSON: {"upload_id": "...", "lang_in": "...", "lang_out": "..."}（推荐，文件已预上传）
    2) multipart: file=<pdf> + form lang_in/lang_out（兼容旧路径）
    """
    upload_id = None
    original_name = None
    pdf_bytes = None
    lang_in = 'en'
    lang_out = 'zh'
    pure_mode = False
    enhanced_mode = False
    owner = ''

    if request.is_json:
        body = request.get_json(silent=True) or {}
        upload_id = body.get('upload_id')
        lang_in = body.get('lang_in', 'en')
        lang_out = body.get('lang_out', 'zh')
        pure_mode = body.get('pure_mode', False)
        enhanced_mode = body.get('enhanced_mode', False)
        owner = str(body.get('owner') or '')
        if not upload_id:
            return jsonify({'success': False, 'error': '缺少 upload_id'}), 400
        with uploads_lock:
            info = uploads.pop(upload_id, None)
        if not info:
            return jsonify({'success': False, 'error': '上传记录不存在或已过期'}), 404
        try:
            with open(info['path'], 'rb') as f:
                pdf_bytes = f.read()
        finally:
            try:
                os.remove(info['path'])
            except OSError:
                pass
        original_name = info['original_name']
    else:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': '未上传文件'}), 400
        file = request.files['file']
        if not file.filename or not file.filename.lower().endswith('.pdf'):
            return jsonify({'success': False, 'error': '请上传 PDF 文件'}), 400
        lang_in = request.form.get('lang_in', 'en')
        lang_out = request.form.get('lang_out', 'zh')
        pdf_bytes = file.read()
        original_name = file.filename

    task_id = str(uuid.uuid4())
    with tasks_lock:
        tasks[task_id] = {
            'status': 'pending',
            'progress': None,
            'error': None,
            'cancelled': False,
            'owner': owner,
            'mono': None,
            'dual': None,
            'pure': None,
            'pure_mode': pure_mode,
            'source_bytes': None,
            'lang_in': lang_in,
            'lang_out': lang_out,
            'original_name': original_name,
        }

    t = threading.Thread(target=run_translation, args=(task_id, pdf_bytes, lang_in, lang_out, pure_mode, enhanced_mode))
    t.daemon = True
    t.start()

    return jsonify({'success': True, 'task_id': task_id})


@app.route('/v1/translate/<task_id>/status', methods=['GET'])
def get_status(task_id):
    with tasks_lock:
        task = tasks.get(task_id)
    if not task:
        return jsonify({'success': False, 'error': '任务不存在'}), 404
    return jsonify({
        'success': True,
        'status': task['status'],
        'progress': task.get('progress'),
        'error': task.get('error'),
    })


@app.route('/v1/translate/<task_id>/cancel', methods=['POST'])
def cancel_task(task_id):
    """手动取消进行中的翻译任务。任务线程会在下一个进度检查点退出。"""
    with tasks_lock:
        task = tasks.get(task_id)
        if not task:
            return jsonify({'success': False, 'error': '任务不存在'}), 404
        if task['status'] in ('done', 'error', 'cancelled'):
            return jsonify({'success': True, 'status': task['status']})
        task['cancelled'] = True
    logger.info(f'任务 {task_id} 收到取消请求')
    return jsonify({'success': True, 'status': 'cancelling'})


def _serve_translated_pdf(task_id, kind, suffix):
    """优先内存任务，回退历史落盘文件；都没有则 404。"""
    stem = 'translated'
    data = None
    with tasks_lock:
        task = tasks.get(task_id)
    if task and task['status'] == 'done' and task.get(kind):
        data = task[kind]
        stem = safe_stem(task.get('original_name'))
    if data is None:
        data = _history_bytes(task_id, kind)
        if data is not None:
            for h in _load_history():
                if h.get('task_id') == task_id:
                    stem = safe_stem(h.get('filename'))
                    break
    if data is None:
        return jsonify({'success': False, 'error': '任务不存在或译文未保留'}), 404
    return send_file(
        io.BytesIO(data),
        mimetype='application/pdf',
        as_attachment=True,
        download_name=f'{stem}-{suffix}.pdf',
    )


@app.route('/v1/translate/<task_id>/mono', methods=['GET'])
def download_mono(task_id):
    return _serve_translated_pdf(task_id, 'mono', 'zh')


@app.route('/v1/translate/<task_id>/dual', methods=['GET'])
def download_dual(task_id):
    return _serve_translated_pdf(task_id, 'dual', 'dual')


@app.route('/v1/history', methods=['GET'])
def list_history():
    owner = request.args.get('owner', '')
    hist = [h for h in _load_history() if h.get('owner', '') == owner]
    return jsonify({'success': True, 'history': hist})


@app.route('/v1/translate/<task_id>/pure', methods=['GET'])
def download_pure(task_id):
    """纯净版 PDF：白底 + 纯翻译文字，翻译时预生成。"""
    with tasks_lock:
        task = tasks.get(task_id)
    if not task:
        return jsonify({'success': False, 'error': '任务不存在'}), 404
    if task['status'] != 'done':
        return jsonify({'success': False, 'error': '翻译尚未完成'}), 409

    pure_bytes = task.get('pure')
    if not pure_bytes:
        return jsonify({'success': False, 'error': '未生成纯净版，请勾选"同时生成纯净版"后重新翻译'}), 404

    stem = safe_stem(task.get('original_name'))
    return send_file(
        io.BytesIO(pure_bytes),
        mimetype='application/pdf',
        as_attachment=True,
        download_name=f'{stem}-pure.pdf',
    )


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


# ===== 启动 =====

if __name__ == '__main__':
    os.makedirs(TMP_UPLOAD_DIR, exist_ok=True)
    cleanup_orphan_uploads()
    init_model()
    logger.info(f'翻译微服务启动，端口 {PORT}')
    app.run(host='0.0.0.0', port=PORT, threaded=True)
