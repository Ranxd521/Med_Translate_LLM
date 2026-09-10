from flask import Flask, jsonify, request, send_from_directory, send_file
import io
import os
import sys
import uuid
import json
import threading
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
import requests as http_requests


# ================= 应用配置 =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, '..'))
STATIC_DIR = os.path.join(PROJECT_ROOT, 'static')
DEFAULT_HOST = '0.0.0.0'
DEFAULT_PORT = 5000

app = Flask(__name__, static_folder=None)
app.config['PROJECT_ROOT'] = PROJECT_ROOT
app.config['STATIC_DIR'] = STATIC_DIR
app.config['HOST'] = DEFAULT_HOST
app.config['PORT'] = int(os.environ.get('PORT', DEFAULT_PORT))
app.config['DEBUG'] = True
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB（PDF 上限；STT 在前端单独按 50MB 限制）

# ================= 用户认证 =================
USERS_FILE = os.path.join(BASE_DIR, 'users.json')
users_lock = threading.Lock()


def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {"users": {}, "sessions": {}}


def save_users(data):
    with open(USERS_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_current_user():
    """从请求Header中提取token并返回用户信息，无效则返回None"""
    auth = request.headers.get('Authorization', '')
    if not auth.startswith('Bearer '):
        return None
    token = auth[7:]
    data = load_users()
    session = data['sessions'].get(token)
    if not session:
        return None
    email = session['email']
    user = data['users'].get(email)
    if not user:
        return None
    return {'email': email, 'nickname': user['nickname']}


# ================= 业务辅助函数 =================
CHAT_LLM_BASE_URL = os.environ.get('LLM_BASE_URL', 'http://127.0.0.1:8000/v1')
CHAT_LLM_MODEL = os.environ.get('LLM_MODEL', 'hunyuan-mt-7b')

CHAT_SYSTEM_PROMPT = (
    '你是「医学云译」，一个专业的医学翻译助手，背后是 InfoMed 医学翻译大模型。'
    '用户会给你医学术语、句子或段落，请将其翻译成中文（若原文是中文则翻译成英文），'
    '直接给出译文；如用户询问译法或术语，给出标准译名并可附一句简短说明。不要输出无关内容。'
)


def _chat_infomed(message):
    """对话翻译走本地 InfoMed 模型（vLLM OpenAI 兼容接口）。"""
    resp = http_requests.post(
        f'{CHAT_LLM_BASE_URL}/chat/completions',
        json={
            'model': CHAT_LLM_MODEL,
            'messages': [
                {'role': 'system', 'content': CHAT_SYSTEM_PROMPT},
                {'role': 'user', 'content': message},
            ],
            'temperature': 0.2,
            'max_tokens': 1024,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()['choices'][0]['message']['content'].strip()


def build_chat_response(message):
    # 对话翻译：优先本地 InfoMed 模型，失败时回退到本地规则回复
    if message:
        try:
            reply = _chat_infomed(message)
            return {
                'success': True,
                'code': 200,
                'reply': reply,
            }
        except Exception as e:
            print(f"[InfoMed] 调用失败，回退本地回复: {e}")

    reply = generate_reply(message)
    return {
        'success': True,
        'code': 200,
        'reply': reply,
    }


def generate_reply(message):
    lower = message.lower()

    if '心肌梗死' in lower:
        return (
            '**心肌梗死**（Myocardial Infarction, MI）是冠状动脉急性、持续性缺血缺氧所引起的心肌坏死。\n\n'
            '- **常见英文术语**：acute myocardial infarction（AMI）、STEMI\n'
            '- **典型表现**：胸痛、胸闷，可放射至左肩、下颌，伴冷汗、恶心\n'
            '- **关键标志物**：肌钙蛋白（troponin）升高'
        )

    if 'informed consent' in lower or '知情同意' in lower:
        return (
            '**informed consent** 的标准中文译名为**知情同意**。\n\n'
            '指受试者/患者在充分知晓并理解研究或诊疗的目的、流程、风险与获益后，'
            '自愿作出参与或接受的决定，通常需签署知情同意书（ICF）。'
        )

    if '不良反应' in lower or '副作用' in lower:
        return (
            '**不良反应**与**副作用**的区别：\n\n'
            '- **副作用**：治疗剂量下与治疗目的无关的作用，通常轻微、可预期\n'
            '- **不良反应**：正常用法用量下出现的有害、非预期反应，范围更广，'
            '包括严重过敏反应、肝肾功能损害等'
        )

    if '随机对照' in lower or 'rct' in lower:
        return (
            '**随机对照试验**（RCT）是评价干预措施效果的黄金标准设计：\n\n'
            '1. 随机化 — 受试者随机分配至试验组或对照组\n'
            '2. 对照 — 设置安慰剂或标准治疗对照\n'
            '3. 盲法 — 单盲/双盲以减少偏倚\n'
            '4. 结局评估 — 预先定义主要/次要终点并统计学比较'
        )

    return (
        '感谢您的提问！关于"' + message + '"，这是一个很好的问题。\n'
        '我是医学云译AI助手，可以帮您解答关于**医学术语翻译**、**医学文献理解**、'
        '**基础医学知识**等方面的问题。请尝试问我更具体的医学相关问题。'
    )


# ================= 页面路由 =================
@app.route('/')
def index():
    return send_from_directory(app.config['PROJECT_ROOT'], 'index.html')


@app.route('/static/<path:filename>')
def static_files(filename):
    return send_from_directory(app.config['STATIC_DIR'], filename)


@app.route('/<path:filename>')
def root_files(filename):
    return send_from_directory(app.config['PROJECT_ROOT'], filename)


# ================= API 路由 =================
@app.route('/api/chat', methods=['POST'])
def chat():
    body = request.get_json(silent=True) or {}
    user_message = str(body.get('message', '')).strip()
    return jsonify(build_chat_response(user_message))


# ================= 认证 API =================
@app.route('/api/register', methods=['POST'])
def register():
    body = request.get_json(silent=True) or {}
    email = str(body.get('email', '')).strip().lower()
    nickname = str(body.get('nickname', '')).strip()
    password = str(body.get('password', ''))

    if not email or '@' not in email:
        return jsonify({'success': False, 'error': '请输入有效的邮箱地址'}), 400
    if not nickname:
        return jsonify({'success': False, 'error': '请输入昵称'}), 400
    if len(password) < 6:
        return jsonify({'success': False, 'error': '密码至少6位'}), 400

    with users_lock:
        data = load_users()
        if email in data['users']:
            return jsonify({'success': False, 'error': '该邮箱已注册'}), 409

        data['users'][email] = {
            'nickname': nickname,
            'password_hash': generate_password_hash(password),
            'created_at': datetime.now().isoformat(),
        }

        token = str(uuid.uuid4())
        data['sessions'][token] = {
            'email': email,
            'created_at': datetime.now().isoformat(),
        }
        save_users(data)

    return jsonify({
        'success': True,
        'token': token,
        'user': {'email': email, 'nickname': nickname},
    })


@app.route('/api/login', methods=['POST'])
def login():
    body = request.get_json(silent=True) or {}
    email = str(body.get('email', '')).strip().lower()
    password = str(body.get('password', ''))

    if not email or not password:
        return jsonify({'success': False, 'error': '请输入邮箱和密码'}), 400

    with users_lock:
        data = load_users()
        user = data['users'].get(email)
        if not user or not check_password_hash(user['password_hash'], password):
            return jsonify({'success': False, 'error': '邮箱或密码错误'}), 401

        token = str(uuid.uuid4())
        data['sessions'][token] = {
            'email': email,
            'created_at': datetime.now().isoformat(),
        }
        save_users(data)

    return jsonify({
        'success': True,
        'token': token,
        'user': {'email': email, 'nickname': user['nickname']},
    })


@app.route('/api/logout', methods=['POST'])
def logout():
    auth = request.headers.get('Authorization', '')
    if not auth.startswith('Bearer '):
        return jsonify({'success': True})
    token = auth[7:]

    with users_lock:
        data = load_users()
        if token in data['sessions']:
            del data['sessions'][token]
            save_users(data)

    return jsonify({'success': True})


@app.route('/api/user', methods=['GET'])
def get_user():
    user = get_current_user()
    if not user:
        return jsonify({'success': False, 'error': '未登录'}), 401
    return jsonify({'success': True, 'user': user})


# ================= PDF翻译 API ===============
# 通过 HTTP 转发到独立的翻译微服务 (translate_service.py :11009)

TRANSLATE_SERVICE_URL = 'http://127.0.0.1:11009'

# 与 translate_service.py 共享的临时上传目录（同进程组，挂同一磁盘）
# server.py 直接把上传写到这里，避免大文件经过两次进程间 HTTP 拷贝
TMP_UPLOAD_DIR = os.path.join(BASE_DIR, 'tmp_uploads')
os.makedirs(TMP_UPLOAD_DIR, exist_ok=True)


def _detect_pdf_language(pdf_path, max_pages=3):
    """从 PDF 前几页提取文本，通过字符集判断源语言。扫描件自动 OCR 第一页。"""
    try:
        import fitz
        doc = fitz.open(pdf_path)
        text = ''
        for i in range(min(max_pages, doc.page_count)):
            text += doc[i].get_text()

        # 扫描件：文本层为空，用 OCR 检测（优先第5页，小于5页用第1页）
        if not text.strip() and doc.page_count > 0:
            import subprocess, tempfile
            ocr_page_idx = 4 if doc.page_count >= 5 else 0
            pix = doc[ocr_page_idx].get_pixmap(dpi=150)
            tmp_img = os.path.join(TMP_UPLOAD_DIR, f'_detect_{os.getpid()}.png')
            pix.save(tmp_img)
            try:
                proc = subprocess.run(
                    ['tesseract', tmp_img, 'stdout', '-l', 'eng+rus+chi_sim', '--psm', '1'],
                    capture_output=True, text=True, check=False, timeout=15,
                )
                text = proc.stdout or ''
            except Exception:
                text = ''
            finally:
                try:
                    os.remove(tmp_img)
                except OSError:
                    pass

        doc.close()
    except Exception:
        return 'en'

    if not text.strip():
        return 'en'

    total = len(text)
    cjk = sum(1 for c in text if '一' <= c <= '鿿' or '㐀' <= c <= '䶿')
    jp = sum(1 for c in text if '぀' <= c <= 'ゟ' or '゠' <= c <= 'ヿ')
    ko = sum(1 for c in text if '가' <= c <= '힯')
    ru = sum(1 for c in text if 'Ѐ' <= c <= 'ӿ')
    ar = sum(1 for c in text if '؀' <= c <= 'ۿ')
    # Latin Extended (U+00C0-U+00FF)：旧 PDF 中西里尔/蒙古语常被编码到此范围
    latin_ext = sum(1 for c in text if 'À' <= c <= 'ÿ')

    if jp / total > 0.05:
        return 'ja'
    if ko / total > 0.05:
        return 'ko'
    if cjk / total > 0.15:
        return 'zh'
    if ru / total > 0.15:
        return 'ru'
    if ar / total > 0.10:
        return 'ar'
    # 高比例 Latin Extended 且几乎无标准 ASCII 字母词汇 → 可能是编码错误的西里尔文（蒙古语/俄语）
    if latin_ext / total > 0.45:
        return 'mn'

    return 'en'


@app.route('/api/detect-language', methods=['POST'])
def detect_language():
    """检测已上传 PDF 的源语言。"""
    body = request.get_json(silent=True) or {}
    upload_id = body.get('upload_id')
    if not upload_id:
        return jsonify({'success': False, 'error': '缺少 upload_id'}), 400
    pdf_path = os.path.join(TMP_UPLOAD_DIR, f'{upload_id}.pdf')
    if not os.path.isfile(pdf_path):
        return jsonify({'success': False, 'error': '文件不存在'}), 404
    lang = _detect_pdf_language(pdf_path)
    return jsonify({'success': True, 'lang': lang})


@app.route('/api/upload', methods=['POST'])
def upload_pdf():
    """选中文件后立即上传：直接写入共享 tmp_uploads，再向翻译服务登记 upload_id。"""
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': '未上传文件'}), 400
    file = request.files['file']
    if not file.filename or not file.filename.lower().endswith('.pdf'):
        return jsonify({'success': False, 'error': '请上传PDF文件'}), 400

    upload_id = str(uuid.uuid4())
    target = os.path.join(TMP_UPLOAD_DIR, f'{upload_id}.pdf')
    try:
        file.save(target)
    except Exception as e:
        return jsonify({'success': False, 'error': f'写入失败: {e}'}), 500

    # 向翻译服务登记
    try:
        resp = http_requests.post(
            f'{TRANSLATE_SERVICE_URL}/v1/upload/register',
            json={
                'upload_id': upload_id,
                'original_name': file.filename,
                'path': target,
            },
            timeout=10,
        )
        data = resp.json()
        if not data.get('success'):
            try:
                os.remove(target)
            except OSError:
                pass
            return jsonify(data), resp.status_code
    except http_requests.ConnectionError:
        try:
            os.remove(target)
        except OSError:
            pass
        return jsonify({'success': False, 'error': '翻译服务未启动'}), 503
    except Exception as e:
        try:
            os.remove(target)
        except OSError:
            pass
        return jsonify({'success': False, 'error': f'登记失败: {e}'}), 502

    return jsonify({
        'success': True,
        'upload_id': upload_id,
        'filename': file.filename,
    })


@app.route('/api/upload/<upload_id>', methods=['DELETE'])
def cancel_upload(upload_id):
    try:
        resp = http_requests.delete(
            f'{TRANSLATE_SERVICE_URL}/v1/upload/{upload_id}',
            timeout=10,
        )
        return jsonify(resp.json()), resp.status_code
    except http_requests.ConnectionError:
        return jsonify({'success': False, 'error': '翻译服务不可用'}), 503


@app.route('/api/translate', methods=['POST'])
def translate_pdf():
    """触发翻译。优先使用 JSON {upload_id, lang_in, lang_out}（文件已预上传）；
    向后兼容 multipart 直接带 file 的旧路径。"""
    if request.is_json:
        body = request.get_json(silent=True) or {}
        upload_id = body.get('upload_id')
        if not upload_id:
            return jsonify({'success': False, 'error': '缺少 upload_id'}), 400
        user = get_current_user()
        try:
            resp = http_requests.post(
                f'{TRANSLATE_SERVICE_URL}/v1/translate',
                json={
                    'upload_id': upload_id,
                    'lang_in': body.get('lang_in', 'en'),
                    'lang_out': body.get('lang_out', 'zh'),
                    'pure_mode': body.get('pure_mode', False),
                    'enhanced_mode': body.get('enhanced_mode', False),
                    'owner': user['email'] if user else '',
                },
                timeout=30,
            )
            data = resp.json()
            if not data.get('success'):
                return jsonify(data), resp.status_code
            return jsonify({'success': True, 'task_id': data['task_id']})
        except http_requests.ConnectionError:
            return jsonify({'success': False, 'error': '翻译服务未启动，请联系管理员'}), 503
        except Exception as e:
            return jsonify({'success': False, 'error': f'翻译服务调用失败: {e}'}), 502

    # 兼容旧 multipart 模式
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': '未上传文件'}), 400

    file = request.files['file']
    if not file.filename or not file.filename.lower().endswith('.pdf'):
        return jsonify({'success': False, 'error': '请上传PDF文件'}), 400

    lang_in = request.form.get('lang_in', 'en')
    lang_out = request.form.get('lang_out', 'zh')

    try:
        resp = http_requests.post(
            f'{TRANSLATE_SERVICE_URL}/v1/translate',
            files={'file': (file.filename, file.stream, 'application/pdf')},
            data={'lang_in': lang_in, 'lang_out': lang_out},
            timeout=120,
        )
        data = resp.json()
        if not data.get('success'):
            return jsonify({'success': False, 'error': data.get('error', '翻译服务异常')}), 502
        return jsonify({'success': True, 'task_id': data['task_id']})
    except http_requests.ConnectionError:
        return jsonify({'success': False, 'error': '翻译服务未启动，请联系管理员'}), 503
    except Exception as e:
        return jsonify({'success': False, 'error': f'翻译服务调用失败: {e}'}), 502


@app.route('/api/translate/<task_id>/status', methods=['GET'])
def translate_status(task_id):
    try:
        resp = http_requests.get(
            f'{TRANSLATE_SERVICE_URL}/v1/translate/{task_id}/status',
            timeout=10,
        )
        return jsonify(resp.json()), resp.status_code
    except http_requests.ConnectionError:
        return jsonify({'success': False, 'error': '翻译服务不可用'}), 503


@app.route('/api/translate/<task_id>/cancel', methods=['POST'])
def translate_cancel(task_id):
    try:
        resp = http_requests.post(
            f'{TRANSLATE_SERVICE_URL}/v1/translate/{task_id}/cancel',
            timeout=10,
        )
        return jsonify(resp.json()), resp.status_code
    except http_requests.ConnectionError:
        return jsonify({'success': False, 'error': '翻译服务不可用'}), 503


@app.route('/api/history', methods=['GET'])
def translate_history():
    user = get_current_user()
    if not user:
        return jsonify({'success': True, 'history': [], 'need_login': True})
    try:
        resp = http_requests.get(
            f'{TRANSLATE_SERVICE_URL}/v1/history',
            params={'owner': user['email']},
            timeout=10,
        )
        return jsonify(resp.json()), resp.status_code
    except http_requests.ConnectionError:
        return jsonify({'success': False, 'error': '翻译服务不可用'}), 503


def _proxy_download(task_id, kind):
    """把翻译微服务返回的 PDF 流和 Content-Disposition 透传给浏览器。"""
    try:
        resp = http_requests.get(
            f'{TRANSLATE_SERVICE_URL}/v1/translate/{task_id}/{kind}',
            timeout=60,
            stream=False,
        )
    except http_requests.ConnectionError:
        return jsonify({'success': False, 'error': '翻译服务不可用'}), 503
    if resp.status_code != 200:
        try:
            return jsonify(resp.json()), resp.status_code
        except ValueError:
            return resp.content, resp.status_code
    headers = {
        'Content-Type': resp.headers.get('Content-Type', 'application/pdf'),
    }
    cd = resp.headers.get('Content-Disposition')
    if cd:
        headers['Content-Disposition'] = cd
    return resp.content, 200, headers


@app.route('/api/translate/<task_id>/mono', methods=['GET'])
def translate_download_mono(task_id):
    return _proxy_download(task_id, 'mono')


@app.route('/api/translate/<task_id>/dual', methods=['GET'])
def translate_download_dual(task_id):
    return _proxy_download(task_id, 'dual')


# ================= 语音转文字 API =================
TRANSCRIPTIONS_DIR = os.path.join(PROJECT_ROOT, 'transcriptions')
os.makedirs(TRANSCRIPTIONS_DIR, exist_ok=True)

# 启动时检测 STT 环境
sys.path.insert(0, BASE_DIR)
stt_config = {"available": False, "device": None, "model_size": None, "compute_type": None, "reason": ""}


def _detect_stt_environment():
    """检测语音转文字功能的可用性，按优先级选择运行模式"""
    try:
        from faster_whisper import WhisperModel  # noqa: F401
    except ImportError as e:
        return {
            "available": False, "device": None,
            "model_size": None, "compute_type": None,
            "reason": f"依赖未安装: {e}",
        }

    # 检查 CUDA 是否可用
    cuda_available = False
    try:
        import ctranslate2
        cuda_available = "cuda" in ctranslate2.get_supported_compute_types("cuda")
    except Exception:
        pass

    if cuda_available:
        return {
            "available": True, "device": "cuda",
            "model_size": "large-v3", "compute_type": "float16",
            "reason": "GPU (CUDA)",
        }
    else:
        return {
            "available": True, "device": "cpu",
            "model_size": "small", "compute_type": "int8",
            "reason": "CPU (int8)",
        }


stt_config = _detect_stt_environment()
print(f"[STT] 环境检测: available={stt_config['available']}, device={stt_config['device']}, "
      f"model={stt_config['model_size']}, reason={stt_config['reason']}")

# 延迟加载模型（首次转写时）
whisper_model = None
whisper_model_lock = threading.Lock()


def get_whisper_model():
    """延迟加载 whisper 模型，使用检测到的配置"""
    global whisper_model
    if whisper_model is None:
        with whisper_model_lock:
            if whisper_model is None:
                from faster_whisper import WhisperModel
                whisper_model = WhisperModel(
                    stt_config['model_size'],
                    device=stt_config['device'],
                    compute_type=stt_config['compute_type'],
                )
    return whisper_model

transcription_tasks = {}
transcription_lock = threading.Lock()

ALLOWED_AUDIO_EXTENSIONS = {'.mp3', '.wav', '.flac', '.m4a', '.mp4', '.avi', '.mkv', '.webm', '.ogg', '.wma'}


def format_ts_plain(seconds):
    """格式化时间戳为 HH:MM:SS.mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def format_ts_srt(seconds):
    """格式化时间戳为 SRT 格式 HH:MM:SS,mmm"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def run_transcription(task_id, file_path, language):
    """在后台线程中执行语音转文字"""
    try:
        with transcription_lock:
            transcription_tasks[task_id]['status'] = 'processing'

        lang = language if language != 'auto' else None
        model = get_whisper_model()

        segments_gen, info = model.transcribe(
            file_path,
            beam_size=5,
            language=lang,
            vad_filter=True,
            word_timestamps=True,
        )

        duration = info.duration if info.duration else 0
        segments_list = []
        full_text_lines = []
        srt_lines = []

        for i, segment in enumerate(segments_gen, start=1):
            seg_text = segment.text.strip()
            segments_list.append({
                'id': i,
                'start': round(segment.start, 2),
                'end': round(segment.end, 2),
                'text': seg_text,
            })

            full_text_lines.append(
                f"[{format_ts_plain(segment.start)} --> {format_ts_plain(segment.end)}] {seg_text}"
            )

            srt_lines.append(str(i))
            srt_lines.append(f"{format_ts_srt(segment.start)} --> {format_ts_srt(segment.end)}")
            srt_lines.append(seg_text)
            srt_lines.append('')

            # 更新进度
            if duration > 0:
                progress = min(int((segment.end / duration) * 100), 99)
            else:
                progress = min(i * 5, 99)
            with transcription_lock:
                transcription_tasks[task_id]['progress'] = progress

        # 写入输出文件
        txt_path = os.path.join(TRANSCRIPTIONS_DIR, f'{task_id}.txt')
        srt_path = os.path.join(TRANSCRIPTIONS_DIR, f'{task_id}.srt')

        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(full_text_lines))

        with open(srt_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(srt_lines))

        with transcription_lock:
            transcription_tasks[task_id].update({
                'status': 'done',
                'progress': 100,
                'txt_path': txt_path,
                'srt_path': srt_path,
                'segments': segments_list,
                'language': info.language,
                'duration': duration,
            })
    except Exception as e:
        with transcription_lock:
            transcription_tasks[task_id].update({
                'status': 'error',
                'error': str(e),
            })


@app.route('/api/stt/config', methods=['GET'])
def stt_get_config():
    """返回语音转文字功能的可用状态"""
    return jsonify(stt_config)


@app.route('/api/transcribe', methods=['POST'])
def transcribe_audio():
    if not stt_config['available']:
        return jsonify({'success': False, 'error': '语音转文字功能不可用: ' + stt_config['reason']}), 503

    if 'file' not in request.files:
        return jsonify({'success': False, 'error': '未上传文件'}), 400

    file = request.files['file']
    if not file.filename:
        return jsonify({'success': False, 'error': '未选择文件'}), 400

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        return jsonify({'success': False, 'error': '不支持的文件格式'}), 400

    language = request.form.get('language', 'auto')
    task_id = str(uuid.uuid4())

    upload_path = os.path.join(TRANSCRIPTIONS_DIR, f'{task_id}_input{ext}')
    file.save(upload_path)

    with transcription_lock:
        transcription_tasks[task_id] = {
            'status': 'pending',
            'progress': 0,
            'error': None,
            'txt_path': None,
            'srt_path': None,
            'segments': None,
            'language': None,
            'duration': None,
        }

    t = threading.Thread(target=run_transcription, args=(task_id, upload_path, language))
    t.daemon = True
    t.start()

    return jsonify({'success': True, 'task_id': task_id})


@app.route('/api/transcribe/<task_id>/status', methods=['GET'])
def transcribe_status(task_id):
    with transcription_lock:
        task = transcription_tasks.get(task_id)
    if not task:
        return jsonify({'success': False, 'error': '任务不存在'}), 404
    return jsonify({
        'success': True,
        'status': task['status'],
        'progress': task.get('progress', 0),
        'error': task.get('error'),
        'language': task.get('language'),
        'duration': task.get('duration'),
        'segments': task.get('segments') if task['status'] == 'done' else None,
    })


@app.route('/api/transcribe/<task_id>/txt', methods=['GET'])
def transcribe_download_txt(task_id):
    with transcription_lock:
        task = transcription_tasks.get(task_id)
    if not task:
        return jsonify({'success': False, 'error': '任务不存在'}), 404
    if task['status'] != 'done':
        return jsonify({'success': False, 'error': '转写尚未完成'}), 409
    return send_file(task['txt_path'], as_attachment=True, download_name='transcription.txt')


@app.route('/api/transcribe/<task_id>/srt', methods=['GET'])
def transcribe_download_srt(task_id):
    with transcription_lock:
        task = transcription_tasks.get(task_id)
    if not task:
        return jsonify({'success': False, 'error': '任务不存在'}), 404
    if task['status'] != 'done':
        return jsonify({'success': False, 'error': '转写尚未完成'}), 409
    return send_file(task['srt_path'], as_attachment=True, download_name='transcription.srt')


# ================= 启动入口 =================
def main():
    host = app.config['HOST']
    port = app.config['PORT']
    debug = app.config['DEBUG']
    app.run(host=host, port=port, debug=debug)


if __name__ == '__main__':
    main()
