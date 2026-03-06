import os
import sys
import re
import unicodedata
import traceback
from datetime import datetime
import time
import uuid

_app_root = os.path.dirname(os.path.abspath(__file__))
_src_path = os.path.join(_app_root, 'src')
if _src_path not in sys.path:
    sys.path.insert(0, _src_path)

from flask import Flask, render_template, request, jsonify, redirect

try:
    import pyttsx3
    HAVE_PYTTSX3 = True
except Exception:
    pyttsx3 = None
    HAVE_PYTTSX3 = False

_template_dir = os.path.join(_app_root, 'web', 'templates')
_static_dir = os.path.join(_app_root, 'web', 'static')
app = Flask(__name__, template_folder=_template_dir, static_folder=_static_dir)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'dev-secret')

print("正在初始化 LangChain 对话系统...")
chat_system = None

_conversations_cache = {}
_cache_ttl_seconds = int(os.environ.get('CONV_CACHE_TTL', '5'))

try:
    try:
        print("[DEBUG] 正在导入 langchain_chat...")
        from langchain_chat import LangChainChatSystem as _LCCS
        print("[DEBUG] 正在导入 apikey...")
        from apikey import qwen_api_key as _qk, qwen_api_base_url as _qa
        LangChainChatSystem = _LCCS
        qwen_api_key = _qk
        qwen_api_base_url = _qa
        print("[DEBUG] 正在初始化 LangChainChatSystem...")
        chat_system = LangChainChatSystem(
            model_name="Qwen/Qwen3-8B",
            api_key=qwen_api_key,
            api_base_url=qwen_api_base_url
        )
        print("✅ LangChain 系统初始化成功！")
    except Exception as e:
        print(f"❌ LangChain 系统初始化失败: {e}")
        traceback.print_exc()
        chat_system = None
except Exception as e:
    print(f"❌ 外层异常: {e}")
    traceback.print_exc()
    chat_system = None


def _stop_server_tts_if_any():
    try:
        import langchain_chat
        try:
            if hasattr(langchain_chat, 'stop_current_tts'):
                langchain_chat.stop_current_tts()
        except Exception:
            pass
    except Exception:
        pass
@app.route('/')
def index():
    voices = []
    try:
        import json
        voices_file = os.path.join(_app_root, 'web', 'static', 'voices', 'voices.json')
        if os.path.exists(voices_file):
            with open(voices_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, dict):
                    voices = data.get('voices', []) or []
    except Exception:
        voices = []
    return render_template('landing.html', voices=voices)


@app.route('/chat')
def chat_page():
    uid, uname = _get_session_user()
    if not uid:
        return redirect('/login')
    return render_template('index.html')
@app.route('/api/voices', methods=['GET'])
def api_voices():
    try:
        import json
        voices_file = os.path.join(_app_root, 'web', 'static', 'voices', 'voices.json')
        if os.path.exists(voices_file):
            with open(voices_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return jsonify({'success': True, 'voices': data.get('voices', [])})
    except Exception:
        pass
    return jsonify({'success': True, 'voices': []})
def synthesize_tts_to_wav(text: str, voice_param: str = None) -> str:
    if not text:
        return ""
    # 不在项目目录创建或写入音频文件；如果需要音频请使用内存方式（gTTS 写入 BytesIO）
    # 保持接口兼容但不返回项目内路径。
    if not HAVE_PYTTSX3:
        return ""
    try:
        # 避免将文件写到磁盘（项目目录）。当前实现不产生文件 URL。
        return ""
    except Exception:
        return ""
@app.route('/logout')
def logout():
    _stop_server_tts_if_any()
    try:
        from flask import session
        session.clear()
    except Exception:
        pass
    return render_template('landing.html')


def _ensure_data_dir():
    d = os.path.join(_app_root, 'data')
    try:
        os.makedirs(d, exist_ok=True)
    except Exception:
        pass
    return d


def _load_json_file(fname):
    try:
        import json
        if os.path.exists(fname):
            with open(fname, 'r', encoding='utf-8') as f:
                return json.load(f)
    except Exception:
        pass
    return {}


def _save_json_file(fname, obj):
    try:
        import json
        with open(fname, 'w', encoding='utf-8') as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        return True
    except Exception:
        return False


def _ensure_tts_dir():
    d = os.path.join(_app_root, 'web', 'static', 'tts')
    try:
        os.makedirs(d, exist_ok=True)
    except Exception:
        pass
    return d


def remove_emojis_and_symbols(s: str) -> str:
    if not s:
        return s
    try:
        s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(s))
    except Exception:
        s = str(s)
    out_chars = []
    for ch in s:
        o = ord(ch)
        if (0x1F300 <= o <= 0x1F6FF) or (0x1F600 <= o <= 0x1F64F) or (0x1F680 <= o <= 0x1F6FF) or (0x1F900 <= o <= 0x1F9FF) or (0x1F1E6 <= o <= 0x1F1FF):
            continue
        if o in (0xFE0F, 0x200D):
            continue
        try:
            cat = unicodedata.category(ch)
            if cat.startswith('So') or cat.startswith('Sk') or cat.startswith('Sm') or cat.startswith('Sc'):
                continue
        except Exception:
            pass
        out_chars.append(ch)
    cleaned = ''.join(out_chars)
    try:
        cleaned = re.sub(r"[\*`~_>#\-\+=\|\\/\[\]\{\}\^%$@&]+", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
    except Exception:
        pass
    return cleaned


@app.route('/game', methods=['GET'])
def game_page():
    return render_template('game.html')


@app.route('/login', methods=['GET'])
def login_page():
    return render_template('login.html')


@app.route('/login', methods=['POST'])
def do_login():
    try:
        from flask import session
        data = request.form or request.json or {}
        username = data.get('username') if isinstance(data, dict) else None
        password = data.get('password') if isinstance(data, dict) else None
        if not username:
            return jsonify({'success': False, 'error': '请输入用户名'}), 400
        user_id = None
        user_display = username
        try:
            if chat_system is not None and getattr(chat_system, 'db_manager', None) is not None:
                dbm = chat_system.db_manager
                conn = dbm._get_connection()
                cursor = conn.cursor()
                tried = []
                for tbl in ('users', 'user', 'auth_user'):
                    try:
                        cursor.execute("SELECT * FROM %s WHERE username = %%s LIMIT 1" % tbl, (username,))
                        row = cursor.fetchone()
                        if row:
                            cols = [c[0] for c in cursor.description] if getattr(cursor, 'description', None) else []
                            rowd = dict(zip(cols, row)) if cols else {}
                            if 'id' in rowd:
                                user_id = int(rowd.get('id') or rowd.get('user_id') or 0)
                            elif 'user_id' in rowd:
                                user_id = int(rowd.get('user_id'))
                            else:
                                user_id = None
                            user_display = rowd.get('username') or rowd.get('name') or username
                            pwd_cols = [k for k in rowd.keys() if 'password' in k.lower() or k.lower() in ('passwd','pwd')]
                            if pwd_cols:
                                if not password:
                                    cursor.close(); conn.close()
                                    return jsonify({'success': False, 'error': '请输入密码'}), 400
                                stored = rowd.get(pwd_cols[0])
                                if stored is None or str(stored) != str(password):
                                    cursor.close(); conn.close()
                                    return jsonify({'success': False, 'error': '用户名或密码错误'}), 401
                            try:
                                if 'role_type' in rowd:
                                    rt = int(rowd.get('role_type') or 0)
                                    if rt != 1:
                                        cursor.close(); conn.close()
                                        return jsonify({'success': False, 'error': '仅允许普通用户登录'}), 403
                            except Exception:
                                pass
                            break
                    except Exception:
                        tried.append(tbl)
                        continue
                try:
                    cursor.close(); conn.close()
                except Exception:
                    pass
        except Exception:
            user_id = None

        if user_id is None:
            print(f"[DEBUG] 数据库查询失败或用户不存在，尝试本地 users.json: {username}")
            data_dir = _ensure_data_dir()
            users_file = os.path.join(data_dir, 'users.json')
            users_data = _load_json_file(users_file) or {}
            if username in users_data:
                user_id = users_data[username]
                user_display = username
                print(f"[DEBUG] 从 users.json 中找到用户: {username} (id={user_id})")
            else:
                print(f"[DEBUG] 用户在 users.json 中不存在: {username}")
                return jsonify({'success': False, 'error': '用户名或密码错误'}), 401

        session['username'] = user_display
        session['user_id'] = int(user_id)
        return jsonify({'success': True, 'username': user_display, 'user_id': user_id})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/register', methods=['POST'])
def do_register():
    try:
        data = request.form or request.json or {}
        username = data.get('username') if isinstance(data, dict) else None
        password = data.get('password') if isinstance(data, dict) else None
        if not username:
            return jsonify({'success': False, 'error': '请输入用户名'}), 400
        if not password:
            return jsonify({'success': False, 'error': '请输入密码'}), 400
        if len(password) < 6:
            return jsonify({'success': False, 'error': '密码至少6位'}), 400
        try:
            if chat_system is not None and getattr(chat_system, 'db_manager', None) is not None:
                dbm = chat_system.db_manager
                conn = dbm._get_connection()
                cursor = conn.cursor()
                try:
                    cursor.execute('''
                        CREATE TABLE IF NOT EXISTS users (
                            id INT AUTO_INCREMENT PRIMARY KEY,
                            username VARCHAR(255) NOT NULL UNIQUE,
                            password VARCHAR(255),
                            role_type INT DEFAULT 1,
                            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                        ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                    ''')
                    conn.commit()
                    cursor.execute('SELECT id FROM users WHERE username = %s LIMIT 1', (username,))
                    if cursor.fetchone():
                        try:
                            cursor.close(); conn.close()
                        except Exception:
                            pass
                        return jsonify({'success': False, 'error': '用户名已存在'}), 409
                    cursor.execute('INSERT INTO users (username, password, role_type) VALUES (%s, %s, %s)', (username, password, 1))
                    conn.commit()
                    try:
                        cursor.close(); conn.close()
                    except Exception:
                        pass
                    return jsonify({'success': True, 'message': '注册成功'})
                except Exception:
                    try:
                        conn.rollback()
                    except Exception:
                        pass
                    try:
                        cursor.close(); conn.close()
                    except Exception:
                        pass
                    raise
        except Exception:
            return jsonify({'success': False, 'error': '数据库不可用，无法注册'}), 503
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


def _get_session_user():
    try:
        from flask import session
        uid = session.get('user_id')
        uname = session.get('username')
        if uid:
            return int(uid), uname
    except Exception:
        pass
    return None, None


def _ensure_conv_owners_table(dbm):
    try:
        conn = dbm._get_connection()
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversation_owners (
                id INT AUTO_INCREMENT PRIMARY KEY,
                conversation_id VARCHAR(255) NOT NULL,
                user_id INT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE KEY uq_conv (conversation_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
        ''')
        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
    finally:
        try:
            cursor.close()
            conn.close()
        except Exception:
            pass


def _get_owner_db(dbm, conversation_id):
    try:
        conn = dbm._get_connection()
        cursor = conn.cursor()
        cursor.execute('SELECT user_id FROM conversation_owners WHERE conversation_id = %s LIMIT 1', (conversation_id,))
        row = cursor.fetchone()
        try:
            cursor.close()
            conn.close()
        except Exception:
            pass
        if row:
            return int(row[0])
    except Exception:
        pass
    return None


def _set_owner_db(dbm, conversation_id, user_id):
    try:
        _ensure_conv_owners_table(dbm)
        conn = dbm._get_connection()
        cursor = conn.cursor()
        cursor.execute('REPLACE INTO conversation_owners (conversation_id, user_id, created_at) VALUES (%s, %s, NOW())', (conversation_id, int(user_id)))
        conn.commit()
        try:
            cursor.close()
            conn.close()
        except Exception:
            pass
        return True
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
    return False


@app.route('/api/whoami', methods=['GET'])
def api_whoami():
    uid, uname = _get_session_user()
    if not uid:
        return jsonify({'logged_in': False}), 200
    return jsonify({'logged_in': True, 'user_id': int(uid), 'username': uname}), 200
@app.route('/api/chat', methods=['POST'])
def chat():
    try:
        try:
            logs_dir = os.path.join(_app_root, 'logs')
            os.makedirs(logs_dir, exist_ok=True)
            with open(os.path.join(logs_dir, 'chat_debug.log'), 'a', encoding='utf-8') as lf:
                lf.write('\n=== /api/chat start %s ===\n' % datetime.now().isoformat())
                try:
                    lf.write(f"remote_addr: {request.remote_addr}\n")
                except Exception:
                    lf.write("remote_addr: unknown\n")
                try:
                    lf.write(f"session_user: {_get_session_user()}\n")
                except Exception:
                    lf.write("session_user: unknown\n")
                try:
                    lf.write(f"request.json: {repr(request.json)}\n")
                except Exception:
                    lf.write("request.json: [unserializable]\n")
        except Exception:
            pass
        data = request.json
        cur_user_id, cur_username = _get_session_user()
        if not cur_user_id:
            return jsonify({'success': False, 'error': '请先登录'}), 401
        _stop_server_tts_if_any()
        query = data.get('query', '').strip()
        conversation_id = data.get('conversation_id', None)
        user_id = cur_user_id
        if not query:
            return jsonify({
                'success': False,
                'error': '请输入问题'
            }), 400
        if chat_system is None:
            response_text = f"（测试模式）已收到: {query}"
            result = {'conversation_id': conversation_id or str(uuid.uuid4()), 'metadata': {}}
            if result.get('conversation_id'):
                data_dir = _ensure_data_dir()
                owners_path = os.path.join(data_dir, 'conv_owners.json')
                owners = _load_json_file(owners_path) or {}
                owners[result['conversation_id']] = int(user_id)
                _save_json_file(owners_path, owners)
        else:
            result = chat_system.chat(
                query=query,
                conversation_id=conversation_id,
                user_id=user_id
            )
            response_text = result.get('response', '')
            error_detected = False
            err_msg = None
            try:
                if isinstance(result, dict) and result.get('error'):
                    error_detected = True
                    err_msg = str(result.get('error'))
                elif isinstance(response_text, str) and response_text.startswith('执行时出错'):
                    error_detected = True
                    err_msg = response_text
                elif isinstance(response_text, str) and ('Connection error' in response_text or 'connection error' in response_text):
                    error_detected = True
                    err_msg = response_text
            except Exception:
                error_detected = False
            if error_detected:
                print(f"⚠️ chat_system 返回错误响应: {err_msg}")
                return jsonify({'success': False, 'error': err_msg, 'conversation_id': result.get('conversation_id', '')}), 500
        try:
            response_text = remove_emojis_and_symbols(response_text or '')
        except Exception:
            response_text = response_text or ''
        voice_param = None
        try:
            voice_param = data.get('voice_param')

        except Exception:
            voice_param = None
        audio_url = ""
        if isinstance(result, dict) and result.get('audio_url'):
            audio_url = result.get('audio_url')
        else:
            try:
                import langchain_chat
                audio_url = ""
                try:
                    if hasattr(langchain_chat, 'synthesize_to_wav_file'):
                        try:
                            out = langchain_chat.synthesize_to_wav_file(response_text, voice_param, None, debug=False)
                            if isinstance(out, str) and out:
                                audio_url = out
                        except Exception:
                            pass
                except Exception:
                    pass
                if not audio_url:
                    try:
                        audio_url = synthesize_tts_to_wav(response_text, voice_param=voice_param)
                    except Exception:
                        audio_url = ""
                if not audio_url:
                    try:
                        from gtts import gTTS
                        from io import BytesIO
                        import base64
                        buf = BytesIO()
                        gTTS(response_text, lang='zh').write_to_fp(buf)
                        buf.seek(0)
                        b64 = base64.b64encode(buf.read()).decode('ascii')
                        audio_url = "data:audio/mpeg;base64," + b64
                    except Exception:
                        audio_url = ""
            except Exception:
                try:
                    audio_url = synthesize_tts_to_wav(response_text, voice_param=voice_param)
                except Exception:
                    audio_url = ""
        return jsonify({
            'success': True,
            'response': response_text,
            'conversation_id': result.get('conversation_id', ''),
            'metadata': result.get('metadata', {}),
            'audio_url': audio_url
        })
    except Exception as e:
        print(f"❌ 处理对话请求时出错: {e}")
        traceback.print_exc()
        try:
            logs_dir = os.path.join(_app_root, 'logs')
            os.makedirs(logs_dir, exist_ok=True)
            with open(os.path.join(logs_dir, 'chat_debug.log'), 'a', encoding='utf-8') as lf:
                lf.write('\nException:\n')
                import traceback as _tb
                lf.write(_tb.format_exc())
                lf.write('\n')
        except Exception:
            pass
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500
@app.route('/api/history', methods=['GET'])
def get_history():
    try:
        conversation_id = request.args.get('conversation_id', None)
        _stop_server_tts_if_any()
        cur_user_id, cur_username = _get_session_user()
        if not cur_user_id:
            return jsonify({'success': False, 'error': '请先登录'}), 401
        if chat_system is None:
            return jsonify({
                'success': False,
                'error': '对话系统未初始化'
            }), 500
        history = None
        try:
            if hasattr(chat_system, 'get_conversation_history'):
                history = chat_system.get_conversation_history(
                    conversation_id=conversation_id,
                    limit=20
                )
            else:
                history = None
        except Exception:
            history = None

        if history is None:
            dbm = getattr(chat_system, 'db_manager', None)
            if dbm is None:
                return jsonify({'success': False, 'error': '对话系统或数据库管理器不可用'}), 500
            owner = None
            try:
                owner = _get_owner_db(dbm, conversation_id)
            except Exception:
                owner = None
            if owner is None:
                data_dir = _ensure_data_dir()
                owners_path = os.path.join(data_dir, 'conv_owners.json')
                owners = _load_json_file(owners_path) or {}
                owner = owners.get(conversation_id)
            if owner is not None and int(owner) != int(cur_user_id):
                return jsonify({'success': False, 'error': '无权访问该会话'}), 403
            try:
                conn = dbm._get_connection()
                cursor = conn.cursor()
            except Exception as e:
                return jsonify({'success': False, 'error': f'无法获取数据库连接: {e}'}), 500

            try:
                if dbm.table_exists('dialogue_record'):
                    try:
                        cursor.execute('SELECT 1 FROM dialogue_record WHERE dialogue_id = %s AND user_id = %s LIMIT 1', (conversation_id, cur_user_id))
                        owner_row = cursor.fetchone()
                        if not owner_row:
                            return jsonify({'success': False, 'error': '无权访问该会话'}), 403
                    except Exception:
                        pass

                    cursor.execute('''
                        SELECT user_id, content, msg_type, send_time
                        FROM dialogue_record
                        WHERE dialogue_id = %s
                        ORDER BY send_time ASC
                    ''', (conversation_id,))
                    rows = cursor.fetchall()
                    history = []
                    i = 0
                    while i < len(rows):
                        row = rows[i]
                        if row[2] == 1:
                            user_content = row[1]
                            user_time = row[3]
                            ai_content = None
                            ai_time = None
                            j = i + 1
                            while j < len(rows):
                                if rows[j][2] == 3:
                                    ai_content = rows[j][1]
                                    ai_time = rows[j][3]
                                    break
                                j += 1
                            history.append({
                                'query': user_content,
                                'response': ai_content or '',
                                'created_at': str(ai_time or user_time) if (ai_time or user_time) else None,
                                'metadata': {}
                            })
                            i = j + 1 if j < len(rows) else i + 1
                        else:
                            i += 1
                elif dbm.table_exists('alumni_dialogue_msg'):
                    try:
                        cursor.execute('SELECT id FROM alumni_dialogue WHERE conversation_id = %s LIMIT 1', (conversation_id,))
                        row = cursor.fetchone()
                        if not row:
                            history = []
                        else:
                            dialogue_id = row[0]
                            cursor.execute('''
                                SELECT content, is_ai, send_time
                                FROM alumni_dialogue_msg
                                WHERE dialogue_id = %s
                                ORDER BY send_time ASC
                            ''', (dialogue_id,))
                            rows = cursor.fetchall()
                            history = []
                            i = 0
                            while i < len(rows) - 1:
                                if rows[i][1] == 0:
                                    user_content = rows[i][0]
                                    ai_content = None
                                    ai_time = None
                                    for j in range(i+1, len(rows)):
                                        if rows[j][1] == 1:
                                            ai_content = rows[j][0]
                                            ai_time = rows[j][2]
                                            i = j + 1
                                            break
                                    if ai_content:
                                        history.append({'query': user_content, 'response': ai_content, 'created_at': str(ai_time), 'metadata': {}})
                                    else:
                                        i += 1
                                else:
                                    i += 1
                    except Exception:
                        history = []
                else:
                    history = []
            except Exception as e:
                print(f"❌ 回退数据库查询对话历史出错: {e}")
                history = []
            finally:
                try:
                    cursor.close()
                    conn.close()
                except Exception:
                    pass
        return jsonify({
            'success': True,
            'history': history
        })
    except Exception as e:
        print(f"❌ 获取对话历史时出错: {e}")
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500
@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'success': True,
        'status': 'running',
        'system_ready': chat_system is not None
    })
@app.route('/api/conversations/new', methods=['POST'])
def new_conversation():
    try:
        # 只有登录用户才能创建并拥有会话
        user_id, username = _get_session_user()
        if not user_id:
            return jsonify({'success': False, 'error': '请先登录'}), 401
        # [修改点5] 新建对话前中断当前 TTS，避免“旧对话的语音”残留
        _stop_server_tts_if_any()
        conv_id = str(uuid.uuid4())
        # 优先写入数据库中的 conversation_owners 表
        try:
            # 仍保留对旧式 dialogue_id 表的兼容写入（便于历史/record 系统使用）
            if chat_system is not None and getattr(chat_system, 'db_manager', None) is not None:
                dbm = chat_system.db_manager
                inserted_into_dialogue_id = False
                try:
                    if getattr(dbm, 'table_exists', None) and dbm.table_exists('dialogue_id'):
                        try:
                            conn2 = dbm._get_connection()
                            cur2 = conn2.cursor()
                            try:
                                cur2.execute('INSERT IGNORE INTO dialogue_id (dialogue_id) VALUES (%s)', (conv_id,))
                                conn2.commit()
                                inserted_into_dialogue_id = True
                            except Exception:
                                try:
                                    conn2.rollback()
                                except Exception:
                                    pass
                        finally:
                            try:
                                cur2.close()
                                conn2.close()
                            except Exception:
                                pass
                except Exception:
                    pass
                # 控制台输出：告知保存位置
                try:
                    if inserted_into_dialogue_id:
                        print(f"[new_conversation] conversation_id={conv_id} 已写入表 dialogue_id (兼容 dialogue_record)")
                    else:
                        print(f"[new_conversation] conversation_id={conv_id} 未写入 dialogue_id，已记录到本地映射 conv_owners.json")
                except Exception:
                    pass
            # 将拥有者信息仍写入本地映射文件，避免对话丢失权限信息
            data_dir = _ensure_data_dir()
            owners_path = os.path.join(data_dir, 'conv_owners.json')
            owners = _load_json_file(owners_path) or {}
            owners[conv_id] = int(user_id)
            _save_json_file(owners_path, owners)
        except Exception:
            data_dir = _ensure_data_dir()
            owners_path = os.path.join(data_dir, 'conv_owners.json')
            owners = _load_json_file(owners_path) or {}
            owners[conv_id] = int(user_id)
            _save_json_file(owners_path, owners)
        return jsonify({'success': True, 'conversation_id': conv_id})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500
@app.route('/api/conversations', methods=['GET'])
def list_conversations():
    try:
        start_ts = time.time()
        # [修改点6] 用户查询对话记录列表时，同样中断后端 TTS
        _stop_server_tts_if_any()
        # 简单缓存：短时间内同一用户重复请求使用缓存，减轻数据库压力
        try:
            cur_user_id_cache, _ = _get_session_user()
            if cur_user_id_cache:
                cache_key = f"convos:{cur_user_id_cache}"
                cached = _conversations_cache.get(cache_key)
                if cached and (time.time() - cached.get('ts', 0) < _cache_ttl_seconds):
                    return jsonify({'success': True, 'conversations': cached.get('data', [])})
        except Exception as e:
            traceback.print_exc()
        if chat_system is None:
            return jsonify({'success': False, 'error': '对话系统未初始化'}), 500
        dbm = getattr(chat_system, 'db_manager', None)
        if dbm is None:
            return jsonify({'success': False, 'error': '数据库管理器不可用'}), 500
        try:
            conn = dbm._get_connection()
            cursor = conn.cursor()
        except Exception as e:
            traceback.print_exc()
            return jsonify({'success': False, 'error': f'无法获取数据库连接: {e}'}), 500
        convo_list = []
        try:
            # 如果使用现有表结构（alumni_dialogue / alumni_dialogue_msg），先确认表是否存在
            if getattr(dbm, 'use_existing_tables', False):
                dialogue_table = getattr(dbm, 'dialogue_table', 'alumni_dialogue')
                dialogue_msg_table = getattr(dbm, 'dialogue_msg_table', 'alumni_dialogue_msg')
                try:
                    has_dialogue = False
                    try:
                        has_dialogue = dbm.table_exists(dialogue_table) and dbm.table_exists(dialogue_msg_table)
                    except Exception:
                        has_dialogue = False
                    # 如果配置为使用现有表但表不存在，尝试回退到默认的 conversations 表
                    if not has_dialogue:
                        fallback_exists = False
                        try:
                            fallback_exists = dbm.table_exists('conversations')
                        except Exception:
                            fallback_exists = False
                        if not fallback_exists:
                            # 如果没有 conversations 表，尝试使用 dialogue_id/dialogue_record 对
                            try:
                                if dbm.table_exists('dialogue_id') and dbm.table_exists('dialogue_record'):
                                    # 将 use_existing 打开以进入现有表查询分支，后续分支会检测 dialogue_id/dialogue_record
                                    use_existing = True
                                else:
                                    return jsonify({'success': False, 'error': f"数据库中未找到表: {dialogue_table} 或 {dialogue_msg_table}，且未找到 'conversations'、'dialogue_id'/'dialogue_record' 表。请检查数据库配置。"}), 500
                            except Exception:
                                return jsonify({'success': False, 'error': f"数据库中未找到表: {dialogue_table} 或 {dialogue_msg_table}，且未找到 'conversations'、'dialogue_id'/'dialogue_record' 表。请检查数据库配置。"}), 500
                        else:
                            # 回退到 conversations 查询
                            use_existing = False
                    else:
                        use_existing = True
                except Exception:
                    use_existing = False

                if use_existing:
                    # 支持两类现有表结构：alumni_dialogue + alumni_dialogue_msg 或 dialogue_id + dialogue_record
                    # 当表支持 user_id 字段时，按当前登录用户过滤
                    cur_user_id, cur_username = _get_session_user()
                    if not cur_user_id:
                        return jsonify({'success': False, 'error': '请先登录'}), 401
                    try:
                        # 优先使用 alumni_dialogue 风格表（由 dbm.dialogue_table / dialogue_msg_table 指定）
                        if dbm.table_exists(dialogue_table) and dbm.table_exists(dialogue_msg_table):
                            try:
                                # alumni_dialogue 表通常包含 user_id 字段
                                cursor.execute(f'''
                                    SELECT t.conversation_id,
                                        (SELECT content FROM {dialogue_msg_table} WHERE dialogue_id = t.id AND role = 'user' ORDER BY created_at DESC LIMIT 1) AS last_query,
                                        (SELECT content FROM {dialogue_msg_table} WHERE dialogue_id = t.id AND role = 'assistant' ORDER BY created_at DESC LIMIT 1) AS last_response,
                                        (SELECT MAX(created_at) FROM {dialogue_msg_table} WHERE dialogue_id = t.id) AS last_time
                                    FROM {dialogue_table} t
                                    WHERE t.user_id = %s
                                    ORDER BY last_time DESC
                                    LIMIT 100
                                ''', (cur_user_id,))
                                rows = cursor.fetchall()
                                for r in rows:
                                    convo_list.append({
                                        'conversation_id': r[0],
                                        'last_query': r[1],
                                        'last_response': r[2],
                                        'last_time': str(r[3]) if r[3] is not None else None
                                    })
                            except Exception as e:
                                print(f"⚠️ /api/conversations (alumni tables) 查询失败: {e}")
                        # 回退到 dialogue_id / dialogue_record 表结构
                        elif dbm.table_exists('dialogue_id') and dbm.table_exists('dialogue_record'):
                            try:
                                # msg_type: 1=用户消息, 2=系统消息, 3=AI消息
                                # dialogue_id 表可能不包含 user_id；尝试通过 dialogue_record 的 user_id 进行过滤
                                cursor.execute('''
                                    SELECT di.dialogue_id,
                                        (SELECT content FROM dialogue_record dr WHERE dr.dialogue_id = di.dialogue_id AND dr.msg_type = 1 ORDER BY dr.send_time DESC LIMIT 1) AS last_query,
                                        (SELECT content FROM dialogue_record dr WHERE dr.dialogue_id = di.dialogue_id AND dr.msg_type = 3 ORDER BY dr.send_time DESC LIMIT 1) AS last_response,
                                        (SELECT MAX(send_time) FROM dialogue_record dr WHERE dr.dialogue_id = di.dialogue_id) AS last_time
                                    FROM dialogue_id di
                                    WHERE EXISTS (SELECT 1 FROM dialogue_record dr2 WHERE dr2.dialogue_id = di.dialogue_id AND dr2.user_id = %s LIMIT 1)
                                    ORDER BY last_time DESC
                                    LIMIT 100
                                ''', (cur_user_id,))
                                rows = cursor.fetchall()
                                for r in rows:
                                    convo_list.append({
                                        'conversation_id': r[0],
                                        'last_query': r[1],
                                        'last_response': r[2],
                                        'last_time': str(r[3]) if r[3] is not None else None
                                    })
                            except Exception as e:
                                print(f"⚠️ /api/conversations (dialogue_id/dialogue_record) 查询失败: {e}")
                        else:
                            print("⚠️ 未找到匹配的现有表结构，跳过现有表查询")
                    except Exception as e:
                        print(f"⚠️ 检查现有表结构时出错: {e}")
                else:
                    try:
                        # conversations 表没有 user_id 字段，使用本地 mapping 文件过滤
                        data_dir = _ensure_data_dir()
                        owners_path = os.path.join(data_dir, 'conv_owners.json')
                        owners = _load_json_file(owners_path) or {}
                        cur_user_id, cur_username = _get_session_user()
                        if not cur_user_id:
                            return jsonify({'success': False, 'error': '请先登录'}), 401
                        cursor.execute('''
                            SELECT t.conversation_id, t.query, t.response, t.created_at
                            FROM conversations t
                            INNER JOIN (
                                SELECT conversation_id, MAX(created_at) AS maxt
                                FROM conversations
                                GROUP BY conversation_id
                            ) m ON t.conversation_id = m.conversation_id AND t.created_at = m.maxt
                            ORDER BY t.created_at DESC
                                LIMIT 100
                        ''')
                        rows = cursor.fetchall()
                    except Exception as e:
                        print(f"⚠️ /api/conversations 查询失败: {e}")
                        rows = []
                    for r in rows:
                        cid = r[0]
                        owner = owners.get(cid)
                        if owner is None:
                            # 未在本地 mapping 中找到，跳过
                            continue
                        if int(owner) != int(cur_user_id):
                            continue
                        convo_list.append({
                            'conversation_id': cid,
                            'last_query': r[1],
                            'last_response': r[2],
                            'last_time': str(r[3]) if r[3] is not None else None
                        })
            else:
                try:
                    # 非 use_existing 分支：尝试使用 conversation_owners 表过滤
                    cur_user_id, cur_username = _get_session_user()
                    if not cur_user_id:
                        return jsonify({'success': False, 'error': '请先登录'}), 401
                    if dbm.table_exists('conversation_owners'):
                        cursor.execute('''
                            SELECT t.conversation_id, t.query, t.response, t.created_at
                            FROM conversations t
                            INNER JOIN (
                                SELECT conversation_id, MAX(created_at) AS maxt
                                FROM conversations
                                GROUP BY conversation_id
                            ) m ON t.conversation_id = m.conversation_id AND t.created_at = m.maxt
                            INNER JOIN conversation_owners o ON o.conversation_id = t.conversation_id
                            WHERE o.user_id = %s
                            ORDER BY t.created_at DESC
                            LIMIT 100
                        ''', (cur_user_id,))
                        rows = cursor.fetchall()
                    else:
                        cursor.execute('''
                            SELECT t.conversation_id, t.query, t.response, t.created_at
                            FROM conversations t
                            INNER JOIN (
                                SELECT conversation_id, MAX(created_at) AS maxt
                                FROM conversations
                                GROUP BY conversation_id
                            ) m ON t.conversation_id = m.conversation_id AND t.created_at = m.maxt
                            ORDER BY t.created_at DESC
                            LIMIT 100
                        ''')
                        rows = cursor.fetchall()
                except Exception as e:
                    print(f"⚠️ /api/conversations 查询失败: {e}")
                    rows = []
                for r in rows:
                    convo_list.append({
                        'conversation_id': r[0],
                        'last_query': r[1],
                        'last_response': r[2],
                        'last_time': str(r[3]) if r[3] is not None else None
                    })
        finally:
            try:
                cursor.close()
                conn.close()
            except Exception:
                pass
        # 缓存结果（按当前登录用户）
        try:
            cur_user_id_store, _ = _get_session_user()
            if cur_user_id_store:
                cache_key = f"convos:{cur_user_id_store}"
                _conversations_cache[cache_key] = {'ts': time.time(), 'data': convo_list}
        except Exception:
            pass
        # 尝试读取本地保存的会话标题映射（conv_titles.json），以显示自定义会话名
        try:
            data_dir = _ensure_data_dir()
            titles_path = os.path.join(data_dir, 'conv_titles.json')
            titles = _load_json_file(titles_path) or {}
            for conv in convo_list:
                cid = conv.get('conversation_id')
                if cid and cid in titles:
                    conv['title'] = titles.get(cid)
                else:
                    conv['title'] = None
        except Exception:
            pass

        # 缓存结果（按当前登录用户）
        try:
            cur_user_id_store, _ = _get_session_user()
            if cur_user_id_store:
                cache_key = f"convos:{cur_user_id_store}"
                _conversations_cache[cache_key] = {'ts': time.time(), 'data': convo_list}
        except Exception:
            pass

        print(f"/api/conversations processed in {time.time()-start_ts:.3f}s")
        # 返回会话列表
        resp = jsonify({'success': True, 'conversations': convo_list})

        return resp
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/conversations/rename', methods=['POST'])
def rename_conversation():
    try:
        _stop_server_tts_if_any()
        cur_user_id, _ = _get_session_user()
        if not cur_user_id:
            return jsonify({'success': False, 'error': '请先登录'}), 401
        data = request.json or {}
        conv_id = data.get('conversation_id')
        title = (data.get('title') or '').strip()
        if not conv_id:
            return jsonify({'success': False, 'error': '缺少 conversation_id'}), 400
        # 权限检查：优先通过数据库验证（dialogue_record 等），否则回退到 local owners
        owner_ok = False
        try:
            dbm = getattr(chat_system, 'db_manager', None)
            if dbm and getattr(dbm, 'table_exists', None) and dbm.table_exists('dialogue_record'):
                conn = dbm._get_connection(); cursor = conn.cursor()
                try:
                    cursor.execute('SELECT 1 FROM dialogue_record WHERE dialogue_id = %s AND user_id = %s LIMIT 1', (conv_id, cur_user_id))
                    if cursor.fetchone(): owner_ok = True
                except Exception:
                    pass
                finally:
                    try: cursor.close(); conn.close()
                    except Exception: pass
        except Exception:
            pass
        if not owner_ok:
            d = _ensure_data_dir(); owners_path = os.path.join(d, 'conv_owners.json'); owners = _load_json_file(owners_path) or {}
            if owners.get(conv_id) and int(owners.get(conv_id)) == int(cur_user_id): owner_ok = True
        if not owner_ok:
            return jsonify({'success': False, 'error': '无权操作该会话'}), 403
        # 保存标题映射
        try:
            d = _ensure_data_dir(); titles_path = os.path.join(d, 'conv_titles.json'); titles = _load_json_file(titles_path) or {}
            if title:
                titles[conv_id] = title
            else:
                if conv_id in titles: del titles[conv_id]
            _save_json_file(titles_path, titles)
            # 清缓存
            try:
                cache_key = f"convos:{cur_user_id}"
                if cache_key in _conversations_cache: del _conversations_cache[cache_key]
            except Exception:
                pass
            return jsonify({'success': True})
        except Exception as e:
            return jsonify({'success': False, 'error': str(e)}), 500
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/conversations/delete', methods=['POST'])
def delete_conversation():
    try:
        _stop_server_tts_if_any()
        cur_user_id, _ = _get_session_user()
        if not cur_user_id:
            return jsonify({'success': False, 'error': '请先登录'}), 401
        data = request.json or {}
        conv_id = data.get('conversation_id')
        if not conv_id:
            return jsonify({'success': False, 'error': '缺少 conversation_id'}), 400
        # 权限检查
        owner_ok = False
        try:
            dbm = getattr(chat_system, 'db_manager', None)
            if dbm and getattr(dbm, 'table_exists', None) and dbm.table_exists('dialogue_record'):
                conn = dbm._get_connection(); cursor = conn.cursor()
                try:
                    cursor.execute('SELECT 1 FROM dialogue_record WHERE dialogue_id = %s AND user_id = %s LIMIT 1', (conv_id, cur_user_id))
                    if cursor.fetchone(): owner_ok = True
                except Exception:
                    pass
                finally:
                    try: cursor.close(); conn.close()
                    except Exception: pass
        except Exception:
            pass
        if not owner_ok:
            d = _ensure_data_dir(); owners_path = os.path.join(d, 'conv_owners.json'); owners = _load_json_file(owners_path) or {}
            if owners.get(conv_id) and int(owners.get(conv_id)) == int(cur_user_id): owner_ok = True
        if not owner_ok:
            return jsonify({'success': False, 'error': '无权删除该会话'}), 403
        # 执行删除操作（尝试多种表结构）并在删除前备份到本地文件，支持撤销恢复
        errors = []
        backup_saved = False
        try:
            import json as _json
            dbm = getattr(chat_system, 'db_manager', None)
            backup_entries = []
            local_backup = {}
            if dbm is not None:
                conn = dbm._get_connection(); cursor = conn.cursor()
                try:
                    # 备份 dialogue_record
                    try:
                        if getattr(dbm, 'table_exists', None) and dbm.table_exists('dialogue_record'):
                            cursor.execute('SELECT * FROM dialogue_record WHERE dialogue_id = %s', (conv_id,))
                            rows = cursor.fetchall(); cols = [c[0] for c in cursor.description] if getattr(cursor, 'description', None) else []
                            if rows:
                                backup_entries.append({'table':'dialogue_record','cols':cols,'rows':[list(map(lambda x: (None if x is None else str(x)), row)) for row in rows]})
                    except Exception:
                        pass
                    # 备份 dialogue_id
                    try:
                        if getattr(dbm, 'table_exists', None) and dbm.table_exists('dialogue_id'):
                            cursor.execute('SELECT * FROM dialogue_id WHERE dialogue_id = %s', (conv_id,))
                            rows = cursor.fetchall(); cols = [c[0] for c in cursor.description] if getattr(cursor, 'description', None) else []
                            if rows:
                                backup_entries.append({'table':'dialogue_id','cols':cols,'rows':[list(map(lambda x: (None if x is None else str(x)), row)) for row in rows]})
                    except Exception:
                        pass
                    # 备份 conversations
                    try:
                        if getattr(dbm, 'table_exists', None) and dbm.table_exists('conversations'):
                            cursor.execute('SELECT * FROM conversations WHERE conversation_id = %s', (conv_id,))
                            rows = cursor.fetchall(); cols = [c[0] for c in cursor.description] if getattr(cursor, 'description', None) else []
                            if rows:
                                backup_entries.append({'table':'conversations','cols':cols,'rows':[list(map(lambda x: (None if x is None else str(x)), row)) for row in rows]})
                    except Exception:
                        pass
                    # 读取本地映射与标题
                    try:
                        d = _ensure_data_dir(); owners_path = os.path.join(d, 'conv_owners.json'); titles_path = os.path.join(d, 'conv_titles.json')
                        owners = _load_json_file(owners_path) or {}
                        titles = _load_json_file(titles_path) or {}
                        if conv_id in owners: local_backup['owner'] = owners.get(conv_id)
                        if conv_id in titles: local_backup['title'] = titles.get(conv_id)
                    except Exception:
                        pass

                    # 保存备份文件（如果有备份内容或本地映射）
                    try:
                        if backup_entries or local_backup:
                            d = _ensure_data_dir(); del_dir = os.path.join(d, 'deleted_conversations'); os.makedirs(del_dir, exist_ok=True)
                            bk = {'conv_id': conv_id, 'backup': backup_entries, 'local': local_backup, 'deleted_by': int(cur_user_id), 'deleted_at': datetime.now().isoformat()}
                            bk_file = os.path.join(del_dir, conv_id + '.json')
                            with open(bk_file, 'w', encoding='utf-8') as bf:
                                _json.dump(bk, bf, ensure_ascii=False, indent=2)
                            backup_saved = True
                    except Exception:
                        pass

                    # 真正删除数据
                    try:
                        if getattr(dbm, 'table_exists', None) and dbm.table_exists('dialogue_record'):
                            try:
                                cursor.execute('DELETE FROM dialogue_record WHERE dialogue_id = %s', (conv_id,))
                            except Exception as e:
                                errors.append(str(e))
                        if getattr(dbm, 'table_exists', None) and dbm.table_exists('dialogue_id'):
                            try:
                                cursor.execute('DELETE FROM dialogue_id WHERE dialogue_id = %s', (conv_id,))
                            except Exception as e:
                                errors.append(str(e))
                        if getattr(dbm, 'table_exists', None) and dbm.table_exists('conversations'):
                            try:
                                cursor.execute('DELETE FROM conversations WHERE conversation_id = %s', (conv_id,))
                            except Exception as e:
                                errors.append(str(e))
                        try:
                            if getattr(dbm, 'table_exists', None) and dbm.table_exists('conversation_owners'):
                                cursor.execute('DELETE FROM conversation_owners WHERE conversation_id = %s', (conv_id,))
                        except Exception:
                            pass
                    except Exception:
                        pass

                    try:
                        conn.commit()
                    except Exception:
                        try: conn.rollback()
                        except Exception: pass
                finally:
                    try: cursor.close(); conn.close()
                    except Exception: pass
        except Exception:
            pass
        # 本地映射与标题也删除
        try:
            d = _ensure_data_dir(); owners_path = os.path.join(d, 'conv_owners.json'); owners = _load_json_file(owners_path) or {}
            if conv_id in owners: del owners[conv_id]; _save_json_file(owners_path, owners)
            titles_path = os.path.join(d, 'conv_titles.json'); titles = _load_json_file(titles_path) or {}
            if conv_id in titles: del titles[conv_id]; _save_json_file(titles_path, titles)
        except Exception:
            pass
        # 清缓存
        try:
            cache_key = f"convos:{cur_user_id}"
            if cache_key in _conversations_cache: del _conversations_cache[cache_key]
        except Exception:
            pass
        if errors:
            return jsonify({'success': False, 'error': ';'.join(errors), 'backup_saved': backup_saved}), 500
        return jsonify({'success': True, 'backup_saved': backup_saved})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False,'error': str(e)}), 500


@app.route('/api/conversations/restore', methods=['POST'])
def restore_conversation():
    try:
        _stop_server_tts_if_any()
        cur_user_id, _ = _get_session_user()
        if not cur_user_id:
            return jsonify({'success': False, 'error': '请先登录'}), 401
        data = request.json or {}
        conv_id = data.get('conversation_id')
        if not conv_id:
            return jsonify({'success': False, 'error': '缺少 conversation_id'}), 400
        # 查找备份文件
        try:
            d = _ensure_data_dir(); del_dir = os.path.join(d, 'deleted_conversations'); bk_file = os.path.join(del_dir, conv_id + '.json')
            if not os.path.exists(bk_file):
                return jsonify({'success': False, 'error': '未找到删除备份'}), 404
            with open(bk_file, 'r', encoding='utf-8') as bf:
                import json as _json
                bk = _json.load(bf)
        except Exception as e:
            return jsonify({'success': False, 'error': f'读取备份失败: {e}'}), 500
        # 权限检查：仅允许创建者/删除者还原
        deleted_by = bk.get('deleted_by')
        if deleted_by and int(deleted_by) != int(cur_user_id):
            return jsonify({'success': False, 'error': '无权还原该会话'}), 403
        restored = False
        errors = []
        try:
            dbm = getattr(chat_system, 'db_manager', None)
            if dbm is not None:
                conn = dbm._get_connection(); cursor = conn.cursor()
                try:
                    for entry in bk.get('backup', []):
                        table = entry.get('table')
                        cols = entry.get('cols') or []
                        for row in entry.get('rows', []):
                            # 将字符串 'None' 或 Python None 处理为 None
                            vals = [None if v is None or (isinstance(v, str) and v.lower() == 'none') else v for v in row]
                            try:
                                placeholders = ','.join(['%s'] * len(cols))
                                colnames = ','.join([f'`{c}`' for c in cols])
                                q = f"INSERT INTO {table} ({colnames}) VALUES ({placeholders})"
                                cursor.execute(q, tuple(vals))
                            except Exception as e:
                                # 尝试忽略重复或主键冲突错误
                                try:
                                    conn.rollback()
                                except Exception:
                                    pass
                                errors.append(f"{table}: {str(e)}")
                    try:
                        conn.commit(); restored = True
                    except Exception:
                        try: conn.rollback()
                        except Exception: pass
                finally:
                    try: cursor.close(); conn.close()
                    except Exception: pass
        except Exception:
            pass
        # 恢复本地映射
        try:
            local = bk.get('local', {}) or {}
            d = _ensure_data_dir(); owners_path = os.path.join(d, 'conv_owners.json'); titles_path = os.path.join(d, 'conv_titles.json')
            owners = _load_json_file(owners_path) or {}
            titles = _load_json_file(titles_path) or {}
            if 'owner' in local: owners[conv_id] = local.get('owner'); _save_json_file(owners_path, owners)
            if 'title' in local: titles[conv_id] = local.get('title'); _save_json_file(titles_path, titles)
        except Exception as e:
            errors.append(f'本地映射还原失败: {e}')
        # 如果成功，删除备份文件
        try:
            if restored and os.path.exists(bk_file): os.remove(bk_file)
        except Exception:
            pass
        # 清缓存
        try:
            cache_key = f"convos:{cur_user_id}"
            if cache_key in _conversations_cache: del _conversations_cache[cache_key]
        except Exception:
            pass
        if errors:
            return jsonify({'success': False, 'restored': restored, 'errors': errors}), 500
        return jsonify({'success': True, 'restored': restored})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/conversations/dialogue', methods=['GET'])
def list_conversations_dialogue_pair():
    try:
        # [修改点7] 使用 dialogue_id/dialogue_record 风格查询会话列表时，也先中断 TTS
        _stop_server_tts_if_any()
        if chat_system is None:
            return jsonify({'success': False, 'error': '对话系统未初始化'}), 500
        dbm = getattr(chat_system, 'db_manager', None)
        if dbm is None:
            return jsonify({'success': False, 'error': '数据库管理器不可用'}), 500
        # 直接查询 dialogue_id 与 dialogue_record
        try:
            conn = dbm._get_connection()
            cursor = conn.cursor()
        except Exception as e:
            return jsonify({'success': False, 'error': f'无法获取数据库连接: {e}'}), 500

        # 仅允许登录用户查看并按用户过滤
        cur_user_id, cur_username = _get_session_user()
        if not cur_user_id:
            return jsonify({'success': False, 'error': '请先登录'}), 401
        # 确认表存在
        try:
            if not (dbm.table_exists('dialogue_id') and dbm.table_exists('dialogue_record')):
                return jsonify({'success': False, 'error': "表 dialogue_id 或 dialogue_record 不存在"}), 500
        except Exception as e:
            cursor.close()
            conn.close()
            return jsonify({'success': False, 'error': f'检查表存在性时出错: {e}'}), 500

        convo_list = []
        try:
            cursor.execute('''
                SELECT di.dialogue_id,
                    (SELECT content FROM dialogue_record dr WHERE dr.dialogue_id = di.dialogue_id AND dr.msg_type = 1 ORDER BY dr.send_time DESC LIMIT 1) AS last_query,
                    (SELECT content FROM dialogue_record dr WHERE dr.dialogue_id = di.dialogue_id AND dr.msg_type = 3 ORDER BY dr.send_time DESC LIMIT 1) AS last_response,
                    (SELECT MAX(send_time) FROM dialogue_record dr WHERE dr.dialogue_id = di.dialogue_id) AS last_time
                FROM dialogue_id di
                WHERE EXISTS (SELECT 1 FROM dialogue_record dr2 WHERE dr2.dialogue_id = di.dialogue_id AND dr2.user_id = %s LIMIT 1)
                ORDER BY last_time DESC
                LIMIT 100
            ''', (cur_user_id,))
            rows = cursor.fetchall()
            for r in rows:
                convo_list.append({
                    'conversation_id': r[0],
                    'last_query': r[1],
                    'last_response': r[2],
                    'last_time': str(r[3]) if r[3] is not None else None
                })
        except Exception as e:
            print(f"⚠️ /api/conversations/dialogue 查询失败: {e}")
            return jsonify({'success': False, 'error': str(e)}), 500
        finally:
            try:
                cursor.close()
                conn.close()
            except Exception:
                pass

        # 附加本地保存的标题（若存在）
        try:
            data_dir = _ensure_data_dir(); titles_path = os.path.join(data_dir, 'conv_titles.json'); titles = _load_json_file(titles_path) or {}
            for conv in convo_list:
                cid = conv.get('conversation_id')
                conv['title'] = titles.get(cid)
        except Exception:
            pass
        return jsonify({'success': True, 'conversations': convo_list})
    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False,'error': str(e)}), 500
if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🌐 LangChain对话系统Web应用")
    print("=" * 60)
    print("访问地址: http://127.0.0.1:5000")
    print("=" * 60 + "\n")
    app.run(debug=True, use_reloader=False, host='0.0.0.0', port=5000)
    print("=" * 60 + "\n")
    app.run(debug=True, use_reloader=False, host='0.0.0.0', port=5000)

