
import os
import sys
import argparse
import warnings
import re
import queue
import io
import contextlib
import logging
from websocket._exceptions import WebSocketConnectionClosedException

# --- 解决Hugging Face下载超时问题 ---
# 设置环境变量，使用国内镜像源
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
# -------------------------------------

# --- 抑制 LangChain 弃用警告 ---
# ConversationBufferMemory 的弃用警告是 LangChain 库本身的问题
# 我们使用兼容的方式处理，但警告仍然会出现，这里过滤掉它
warnings.filterwarnings('ignore', category=DeprecationWarning, module='langchain')
warnings.filterwarnings('ignore', category=DeprecationWarning, module='langchain_classic')
# -------------------------------------

def _env_flag(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return str(v).strip().lower() in ("1", "true", "yes", "y", "on")


LC_VERBOSE = _env_flag("LC_VERBOSE", False)         # 是否打印 Agent 思考过程
LC_STREAMING_PRINT = _env_flag("LC_STREAM_PRINT", False)  # 是否实时打印 LLM token（默认关闭，避免“乱码”）
TTS_MUTE_ERRORS = _env_flag("TTS_MUTE_ERRORS", True)  # 默认静默 SDK 细节报文（可用 --debug-audio 打开）

# 尽量关闭 websocket-client 的内部日志，避免污染交互界面
try:
    logging.getLogger("websocket").setLevel(logging.CRITICAL)
except Exception:
    pass

from datetime import datetime
from typing import List, Dict, Optional, Tuple
import json
import time
import uuid
import random
import hashlib
from functools import lru_cache

# 性能监控装饰器
def timeit(func):
    """装饰器：记录函数耗时（超过 100ms 则打印）"""
    def wrapper(*args, **kwargs):
        start = time.time()
        try:
            result = func(*args, **kwargs)
            elapsed = time.time() - start
            if elapsed > 0.1:  # 只记录超过 100ms 的调用
                print(f"⏱️ {func.__name__} 耗时 {elapsed:.2f}s")
            return result
        except Exception as e:
            elapsed = time.time() - start
            print(f"❌ {func.__name__} 失败（耗时 {elapsed:.2f}s）：{str(e)[:100]}")
            raise
    return wrapper

try:
    import pyaudio
    HAVE_PYAUDIO = True
except Exception:
    pyaudio = None
    HAVE_PYAUDIO = False
try:
    import dashscope
    # 尝试导入 ResultCallback 与其他 TTS 辅助符号
    try:
        from dashscope.audio.tts_v2 import ResultCallback
    except Exception:
        # 兼容性回退：部分环境可能没有 dashscope 的完整包，保留占位类以避免启动失败
        ResultCallback = None
    # 仍然导入其它常用符号（若存在）
    try:
        from dashscope.audio.tts_v2 import *
    except Exception:
        pass
    HAVE_DASHSCOPE = True
except Exception:
    dashscope = None
    HAVE_DASHSCOPE = False

# 全局中断标志：当为 True 时，TTS 回调应立即停止写音频
TTS_INTERRUPT = False

# 如果没有可用的 ResultCallback，提供一个最小占位实现，避免引用错误
if 'ResultCallback' not in globals() or ResultCallback is None:
    class ResultCallback:
        def __init__(self, *a, **k):
            pass
        def on_open(self):
            pass
        def on_complete(self):
            pass
        def on_error(self, message: str):
            pass
        def on_close(self):
            pass
        def on_data(self, data: bytes) -> None:
            pass

# MySQL数据库连接库
try:
    import pymysql
    # 设置pymysql为MySQLdb的替代（兼容性）
    pymysql.install_as_MySQLdb()
    USE_MYSQL_CONNECTOR = False
except ImportError:
    try:
        import mysql.connector
        USE_MYSQL_CONNECTOR = True
        pymysql = None
    except ImportError:
        print("⚠️ 警告: 未找到MySQL连接库，请安装 pymysql 或 mysql-connector-python")
        print("安装命令: pip install pymysql 或 pip install mysql-connector-python")
        USE_MYSQL_CONNECTOR = False
        pymysql = None

# LangChain核心组件
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_core.tools import Tool
from langchain_core.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

# LLM 和 Embeddings
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings

# 向量数据库
from langchain_chroma import Chroma

# 工具
from langchain_community.tools import DuckDuckGoSearchRun

# Agent 和 Chain
from langchain_classic.agents.agent import AgentExecutor
from langchain_classic.agents.react.agent import create_react_agent
from langchain_classic.agents.agent_types import AgentType
from langchain_classic import hub
from langchain_classic.chains.conversational_retrieval.base import ConversationalRetrievalChain

# Memory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage
# 为了兼容 ConversationalRetrievalChain，我们仍然需要 ConversationBufferMemory
from langchain_classic.memory.buffer import ConversationBufferMemory

import threading
import time
import sys

# 在交互式主循环中，提供按键即中断的输入读取函数（Windows 使用 msvcrt）
def read_input_interrupt(prompt: str) -> str:
    try:
        # 仅在 Windows 平台启用逐字符读取（msvcrt）
        import msvcrt
    except Exception:
        # 回退到普通 input()
        try:
            # 在调用 input 前尝试中断当前 TTS，确保一致性
            try:
                stop_current_tts()
            except Exception:
                pass
            return input(prompt)
        except KeyboardInterrupt:
            raise

    sys.stdout.write(prompt)
    sys.stdout.flush()
    buf_chars = []
    interrupted = False
    while True:
        ch = msvcrt.getwch()
        # Enter/Return
        if ch == '\r' or ch == '\n':
            sys.stdout.write('\n')
            break
        # Ctrl-C
        if ch == '\x03':
            raise KeyboardInterrupt
        # Backspace
        if ch == '\x08':
            if buf_chars:
                buf_chars.pop()
                # move cursor back, overwrite, move back
                sys.stdout.write('\b \b')
                sys.stdout.flush()
            continue
        # Ignore other control characters
        if ord(ch) < 32:
            continue
        # 第一次可见字符，触发中断正在播放的 TTS
        if not interrupted:
            try:
                stop_current_tts()
            except Exception:
                pass
            interrupted = True
        buf_chars.append(ch)
        sys.stdout.write(ch)
        sys.stdout.flush()
    return ''.join(buf_chars)

# 统一配置：像 db_config.py 一样优先走环境变量
try:
    from db_config import MYSQL_CONFIG, LLM_CONFIG, TTS_CONFIG
except Exception:
    MYSQL_CONFIG, LLM_CONFIG, TTS_CONFIG = None, {}, {}

# 兼容回退：如果你仍然保留 apikey.py，则在环境变量未设置时回退读取
try:
    import apikey as _apikey
except Exception:
    _apikey = None


def _get_env_or_fallback(env_key: str, fallback_attr: str = "", default: str = "") -> str:
    v = os.environ.get(env_key)
    if v:
        return v
    if _apikey is not None and fallback_attr and hasattr(_apikey, fallback_attr):
        fv = getattr(_apikey, fallback_attr)
        if isinstance(fv, str) and fv:
            return fv
    return default


def _apply_dashscope_key_from_env():
    """让 TTS 统一使用阿里 DashScope：优先环境变量 DASH_SCOPE_API_KEY，其次回退 apikey.py。"""
    global _DASHSCOPE_KEY_SOURCE
    if not HAVE_DASHSCOPE or dashscope is None:
        return
    key = ""
    try:
        key = (TTS_CONFIG or {}).get("dashscope_api_key") or ""
    except Exception:
        key = ""
    if not key:
        # 环境变量优先；没有再回退 apikey.py
        key = _get_env_or_fallback("DASH_SCOPE_API_KEY", "DASH_SCOPE_API_KEY", "")
        if os.environ.get("DASH_SCOPE_API_KEY"):
            _DASHSCOPE_KEY_SOURCE = "环境变量:DASH_SCOPE_API_KEY"
        elif _apikey is not None and hasattr(_apikey, "DASH_SCOPE_API_KEY"):
            _DASHSCOPE_KEY_SOURCE = "apikey.py:DASH_SCOPE_API_KEY"
    if key:
        try:
            dashscope.api_key = key
        except Exception:
            pass
    else:
        _DASHSCOPE_KEY_SOURCE = "未设置"


_DASHSCOPE_KEY_SOURCE = "未设置"
_apply_dashscope_key_from_env()


def _dashscope_key_status_text() -> str:
    try:
        k = getattr(dashscope, "api_key", "") if dashscope is not None else ""
        return f"DashScope Key: 来源={_DASHSCOPE_KEY_SOURCE} len={len(k or '')}"
    except Exception:
        return "DashScope Key: 未知"


def _is_tts_key_likely_missing() -> bool:
    try:
        k = getattr(dashscope, "api_key", "") if dashscope is not None else ""
        return not bool(k)
    except Exception:
        return True


_TTS_DISABLED = False


@contextlib.contextmanager
def _maybe_mute_stderr(enabled: bool):
    """默认静默掉 SDK/websocket 在 stderr 上输出的大段报文，避免污染交互提示符。"""
    if not enabled:
        yield
        return
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            yield
    except Exception:
        yield


@contextlib.contextmanager
def _maybe_mute_stdio(enabled: bool):
    """静默 stdout+stderr（用于屏蔽 SDK 异步打印的长报文）。注意：会临时替换全局 sys.stdout/sys.stderr。"""
    if not enabled:
        yield
        return
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            with contextlib.redirect_stderr(io.StringIO()):
                yield
    except Exception:
        yield

# 音色映射：voice_param -> voice dict（用于正确选择模型）
VOICE_MAP = {}


# 补充: 从 voices 目录加载音色（优先读取合并文件 voices/voices.json）
def load_voices(voices_dir="voices"):
    base = os.path.join(os.path.dirname(__file__), voices_dir)
    voices = []
    if not os.path.isdir(base):
        return voices
    merged_path = os.path.join(base, "voices.json")
    if os.path.isfile(merged_path):
        try:
            with open(merged_path, "r", encoding="utf-8") as f:
                merged = json.load(f)
            if isinstance(merged, dict) and isinstance(merged.get("voices"), list):
                voices = merged.get("voices") or []
        except Exception:
            voices = []
    # Fallback to scanning directory
    if not voices:
        for fn in sorted(os.listdir(base)):
            if fn.lower().endswith(".json"):
                try:
                    with open(os.path.join(base, fn), "r", encoding="utf-8") as f:
                        data = json.load(f)
                        data.setdefault("file", fn)
                        voices.append(data)
                except Exception:
                    continue
    # 更新全局映射（用于 model 选择）
    try:
        global VOICE_MAP
        VOICE_MAP = {}
        for v in voices:
            if isinstance(v, dict) and v.get("voice_param"):
                VOICE_MAP[str(v.get("voice_param"))] = v
    except Exception:
        pass
    return voices


class TTSCallback(ResultCallback):
    def __init__(self, sample_rate=22050, device_index=None):
        super().__init__()
        self.finished_event = threading.Event()
        self.sample_rate = int(sample_rate or 22050)
        self.device_index = device_index
        self._player = None
        self._stream = None

    def on_open(self):
        # 打开 PyAudio 输出
        if not HAVE_PYAUDIO:
            return
        self._player = pyaudio.PyAudio()
        open_kwargs = {"format": pyaudio.paInt16, "channels": 1, "rate": self.sample_rate, "output": True}
        if self.device_index is not None:
            open_kwargs["output_device_index"] = self.device_index
        self._stream = self._player.open(**open_kwargs)

    def on_complete(self):
        try:
            self.finished_event.set()
        except Exception:
            pass

    def on_error(self, message: str):
        try:
            self.finished_event.set()
        except Exception:
            pass

    def on_close(self):
        try:
            if self._stream:
                self._stream.stop_stream()
                self._stream.close()
        except Exception:
            pass
        try:
            if self._player:
                self._player.terminate()
        except Exception:
            pass
        try:
            self.finished_event.set()
        except Exception:
            pass

    def on_data(self, data: bytes) -> None:
        try:
            # 如果全局中断被触发，立即停止输出并标记完成
            if globals().get('TTS_INTERRUPT'):
                try:
                    if self._stream:
                        try:
                            self._stream.stop_stream()
                        except Exception:
                            pass
                        try:
                            self._stream.close()
                        except Exception:
                            pass
                    if self._player:
                        try:
                            self._player.terminate()
                        except Exception:
                            pass
                except Exception:
                    pass
                try:
                    self.finished_event.set()
                except Exception:
                    pass
                return
            if self._stream:
                self._stream.write(data)
        except Exception:
            pass

def choose_voice_interactive(voices):
    if not voices:
        return None
    print("音色：")
    for i, v in enumerate(voices, 1):
        trait = v.get("trait") or ""
        tail = f" {trait}" if trait else ""
        print(f"{i}. {v.get('name')}{tail}")
    while True:
        choice = input("选(回车1): ").strip()
        if choice == "":
            return voices[0]["voice_param"]
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(voices):
                return voices[idx - 1]["voice_param"]
        print("无效，重试。")


def choose_voice_optional(voices, last_selected=None):
    """在保留最后选择的前提下提供可选交互选择，回车保留上次选择。"""
    if not voices:
        return last_selected
    if last_selected is None:
        last_selected = voices[0]["voice_param"]
    print("音色：")
    for i, v in enumerate(voices, 1):
        trait = v.get("trait") or ""
        tail = f" {trait}" if trait else ""
        label = f"{i}. {v.get('name')}{tail}"
        if v.get("voice_param") == last_selected:
            label += "  [当前]"
        print(label)
    choice = input("选(回车保留): ").strip()
    if choice == "":
        return last_selected
    if choice.isdigit():
        idx = int(choice)
        if 1 <= idx <= len(voices):
            return voices[idx - 1]["voice_param"]
    # 允许直接输入 voice_param
    return choice

def make_synth_for_voice(selected_voice_param, device_index=None, debug=False):
    # 每次创建前刷新一次 DashScope key，避免外部环境变量变更未生效
    _apply_dashscope_key_from_env()
    if HAVE_DASHSCOPE and _is_tts_key_likely_missing():
        if debug:
            print("TTS 未配置 DashScope Key，已跳过语音合成。")
        return None, None
    # 优先使用 voices.json 中配置的 model，避免 longanhuan/longanyang 这类 v3 音色选错模型
    model = None
    try:
        info = VOICE_MAP.get(str(selected_voice_param))
        if isinstance(info, dict):
            model = info.get("model")
    except Exception:
        model = None
    # 回退：根据 voice_param 猜测
    if not model:
        model = "cosyvoice-v2"
        try:
            if selected_voice_param and ("v3" in str(selected_voice_param) or str(selected_voice_param).endswith("_v3")):
                model = "cosyvoice-v3-flash"
        except Exception:
            model = "cosyvoice-v2"

    # 决定设备采样率，默认 22050
    if not HAVE_PYAUDIO or not HAVE_DASHSCOPE:
        if debug:
            print("本机缺少 pyaudio 或 dashscope，无法创建 TTS 合成器。")
        return None, None
    p = pyaudio.PyAudio()
    device_idx = device_index
    try:
        if device_idx is None:
            info = p.get_default_output_device_info()
        else:
            info = p.get_device_info_by_index(device_idx)
        rate = int(info.get("defaultSampleRate", 22050))
    except Exception:
        rate = 22050
    try:
        p.terminate()
    except Exception:
        pass

    audio_fmt = AudioFormat.PCM_22050HZ_MONO_16BIT if rate < 44100 else AudioFormat.PCM_44100HZ_MONO_16BIT
    cb = TTSCallback(sample_rate=rate, device_index=device_idx)
    try:
        synth = SpeechSynthesizer(model=model, voice=selected_voice_param, format=audio_fmt, callback=cb)
    except Exception as e:
        if debug:
            print("创建 SpeechSynthesizer 失败：", e)
        synth = None
    return synth, cb


def synthesize_to_wav_file(text: str, selected_voice_param: str, out_path: str, debug: bool = False) -> bool:
    """
    使用已有的 SpeechSynthesizer 将合成音频写入 wav 文件（PCM 16-bit 单声道）。
    返回 True 表示成功，False 表示失败。
    注意：依赖 dashscope/pyaudio/AudioFormat/SpeechSynthesizer 的 streaming_call 接口。
    """
    if not text:
        return False
    try:
        synth, cb = make_synth_for_voice(selected_voice_param, device_index=None, debug=debug)
        if synth is None:
            return False

        # 准备一个回调类用于收集二进制音频数据
        class _CollectCallback(TTSCallback):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self.buf = io.BytesIO()

            def on_open(self):
                # 不打开 pyaudio 播放设备
                self._player = None
                self._stream = None

            def on_data(self, data: bytes) -> None:
                try:
                    # data 预计为 PCM16 bytes
                    self.buf.write(data)
                except Exception:
                    pass

            def get_bytes(self) -> bytes:
                try:
                    return self.buf.getvalue()
                except Exception:
                    return b""

        # 替换 cb 为收集回调
        collect_cb = _CollectCallback(sample_rate=getattr(cb, 'sample_rate', 22050))
        try:
            # 尝试用新的 callback 创建 synth（某些 SDK 绑定 callback 在构造时）
            try:
                new_synth = SpeechSynthesizer(model=synth.model, voice=synth.voice, format=getattr(synth, 'format', None), callback=collect_cb)
            except Exception:
                # 如果无法重新创建，继续用原 synth 并手动替换 cb
                new_synth = synth
                collect_cb = collect_cb
            # 发送文本并完成
            for seg in split_text_into_chunks(text, max_chars=1024):
                new_synth.streaming_call(_sanitize_tts_text(seg))
            try:
                new_synth.streaming_complete()
            except Exception:
                pass

            # 获取 PCM bytes
            pcm = collect_cb.get_bytes()
            if not pcm:
                return False

            # 写入 wav（假设采样率在 cb.sample_rate，单声道，16-bit）
            import wave
            sr = int(getattr(collect_cb, 'sample_rate', 22050) or 22050)
            with wave.open(out_path, 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)  # 16-bit
                wf.setframerate(sr)
                wf.writeframes(pcm)
            return True
        finally:
            try:
                collect_cb.on_close()
            except Exception:
                pass
    except Exception:
        if debug:
            traceback.print_exc()
        return False


def _complete_and_wait(synth, cb: TTSCallback, max_wait=180.0):
    result = {"exc": None}

    def _target():
        try:
            synth.streaming_complete()
        except Exception as e:
            result["exc"] = e

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    finished = False
    try:
        finished = cb.finished_event.wait(timeout=max_wait)
    except Exception:
        finished = False
    return finished, result.get("exc")


def split_text_into_chunks(text: str, max_chars: int = 120):
    if not text:
        return []
    parts = re.split(r'([。！？!?！？。\.!?]+)', text)
    chunks = []
    buf = ""
    for i in range(0, len(parts), 2):
        seg = parts[i]
        punct = parts[i+1] if i + 1 < len(parts) else ""
        piece = (seg or "") + (punct or "")
        if not piece:
            continue
        if len(buf) + len(piece) > max_chars:
            if buf:
                chunks.append(buf)
                buf = piece
            else:
                for j in range(0, len(piece), max_chars):
                    chunks.append(piece[j:j+max_chars])
                buf = ""
        else:
            buf += piece
    if buf:
        chunks.append(buf)
    return chunks


# ===== 更快“文字一出就播”的分段与并行播放（参考 getwenzi.py）=====
MIN_TTS_SEG_LEN = 4
MAX_TTS_SEG_LEN = 24
FORCE_FLUSH_LEN = 14
FORCE_FLUSH_SECS = 0.8


def _extract_complete_sentences(buf: str, min_len: int = MIN_TTS_SEG_LEN):
    """返回 (segments, remaining_buf)"""
    if not buf:
        return [], ""
    parts = re.split(r"([。！？!?；;：:，,、\n])", buf)
    segs = []
    cur = ""
    for i in range(0, len(parts), 2):
        text = parts[i]
        punct = parts[i + 1] if i + 1 < len(parts) else ""
        cur += text + punct
        if punct and len(cur.strip()) >= min_len:
            segs.append(cur)
            cur = ""
    return segs, cur


def _force_cut_tts(buf: str, max_len: int = MAX_TTS_SEG_LEN):
    if not buf:
        return "", ""
    if len(buf) <= max_len:
        return buf, ""
    seps = "，,。！？!?；;：:、 "
    window = buf[:max_len]
    cut = -1
    for ch in seps:
        cut = max(cut, window.rfind(ch))
    if cut >= 1:
        return buf[: cut + 1], buf[cut + 1 :]
    return buf[:max_len], buf[max_len:]


def _sanitize_tts_text(s: str) -> str:
    """避免 websocket 'Invalid payload data'：去掉控制字符并确保 UTF-8 可编码。"""
    if not s:
        return ""
    try:
        s = str(s)
    except Exception:
        return ""
    # 清理不可见控制字符（保留 \n）
    try:
        s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", s)
    except Exception:
        pass
    # 处理可能存在的非法 surrogate
    try:
        s = s.encode("utf-8", "ignore").decode("utf-8", "ignore")
    except Exception:
        pass
    return s


def remove_emojis_and_symbols(s: str) -> str:
    """移除 emoji 及大部分符号字符，返回清理后的文本。"""
    if not s:
        return s
    try:
        import unicodedata
    except Exception:
        return s
    out_chars = []
    for ch in str(s):
        o = ord(ch)
        # 常见 emoji 区间
        if (0x1F300 <= o <= 0x1F6FF) or (0x1F600 <= o <= 0x1F64F) or (0x1F680 <= o <= 0x1F6FF) or (0x1F900 <= o <= 0x1F9FF) or (0x1F1E6 <= o <= 0x1F1FF):
            continue
        # 其他符号和修饰选择器
        if o in (0xFE0F, 0x200D):
            continue
        # Unicode 类别为 Symbol 或 Other Symbol 或 Modifier 的字符，跳过
        try:
            cat = unicodedata.category(ch)
            if cat.startswith('So') or cat.startswith('Sk') or cat.startswith('Sm') or cat.startswith('Sc'):
                continue
        except Exception:
            pass
        out_chars.append(ch)
    return ''.join(out_chars)


class _TTSQueuePlayer:
    """把 streaming_call 放到后台线程，避免阻塞主线程打印文本。"""

    def __init__(self, synth, cb: TTSCallback, debug: bool = False):
        self.synth = synth
        self.cb = cb
        self.debug = debug
        self.q: "queue.Queue[str | None]" = queue.Queue()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._started = False
        self.done = threading.Event()
        self.error_msg: str | None = None

    def start(self):
        if not self._started:
            self._started = True
            self._t.start()

    def put(self, text: str):
        if text:
            self.q.put(text)

    def close(self):
        self.q.put(None)

    def _run(self):
        try:
            while True:
                item = self.q.get()
                if item is None:
                    print("[TTSQueue] received sentinel, exiting run loop")
                    break
                try:
                    clean = _sanitize_tts_text(item)
                    if clean.strip():
                        print(f"[TTSQueue] streaming segment len={len(clean)}")
                        self.synth.streaming_call(clean)
                except WebSocketConnectionClosedException as e:
                    # 连接被动关闭（可能是鉴权失败/服务端拒绝），不让异常刷屏
                    self.error_msg = str(e)
                    break
                except Exception as e:
                    # 例如握手 401 / WebSocketBadStatusException 等
                    self.error_msg = str(e)
                    break
        finally:
            # 只在后台线程做 streaming_complete，避免与 streaming_call 并发导致协议错误
            with _maybe_mute_stderr(enabled=(TTS_MUTE_ERRORS and (not self.debug))):
                try:
                    self.synth.streaming_complete()
                except Exception as e:
                    # 记录错误但不刷屏
                    if not self.error_msg:
                        self.error_msg = str(e)
            # 任何情况下都不要卡住主线程等待
            try:
                self.cb.finished_event.set()
            except Exception:
                pass
            self.done.set()


    # 全局当前 TTS 管理（用于外部中断正在播放的语音）
    CURRENT_TTS = None
    TTS_LOCK = threading.Lock()

    def stop_current_tts(timeout: float = 1.0):
        """尝试中断当前正在播放的 TTS（如果有）。"""
        try:
            TTS_LOCK.acquire()
            global CURRENT_TTS
            print("[stop_current_tts] called")
            if not CURRENT_TTS:
                print("[stop_current_tts] no CURRENT_TTS set")
                return
            cur = CURRENT_TTS
            # 尝试优雅关闭 queue player
            try:
                qp = cur.get('queue_player')
                if qp is not None:
                    try:
                        print("[stop_current_tts] closing queue_player")
                        qp.close()
                    except Exception:
                        print("[stop_current_tts] qp.close() exception")
                    try:
                        print("[stop_current_tts] waiting qp.done")
                        qp.done.wait(timeout=timeout)
                    except Exception:
                        print("[stop_current_tts] qp.done wait exception")
            except Exception:
                pass
            # 尝试关闭回放流
            try:
                cb = cur.get('cb')
                if cb is not None:
                    try:
                        cb.on_close()
                    except Exception:
                        try:
                            cb.finished_event.set()
                        except Exception:
                            pass
            except Exception:
                pass
            # 额外尝试：若 cb 中仍有 stream/player，强制 stop/close/terminate
            try:
                cb = cur.get('cb')
                if cb is not None:
                    try:
                        if hasattr(cb, '_stream') and cb._stream is not None:
                            try:
                                cb._stream.stop_stream()
                            except Exception:
                                pass
                            try:
                                cb._stream.close()
                            except Exception:
                                pass
                        if hasattr(cb, '_player') and cb._player is not None:
                            try:
                                cb._player.terminate()
                            except Exception:
                                pass
                    except Exception:
                        pass
            except Exception:
                pass
            # 尝试让 synth 结束
            try:
                synth = cur.get('synth')
                if synth is not None:
                    try:
                        if hasattr(synth, 'streaming_complete'):
                            synth.streaming_complete()
                    except Exception:
                        pass
            except Exception:
                pass
            # 额外尝试：关闭 synth 可能持有的 socket/connection
            try:
                synth = cur.get('synth')
                if synth is not None:
                    for attr in ('ws', 'socket', 'conn', 'connection', '_ws'):
                        try:
                            obj = getattr(synth, attr, None)
                            if obj is None:
                                continue
                            try:
                                if hasattr(obj, 'close'):
                                    obj.close()
                            except Exception:
                                pass
                        except Exception:
                            pass
            except Exception:
                pass
            CURRENT_TTS = None
        finally:
            try:
                TTS_LOCK.release()
            except Exception:
                pass


def speak_with_fast_tts(text: str, voice_param: str, debug: bool = False):
    """边打印边播放：文本一开始输出就开始送入 TTS（更快开口，无 sleep）。"""
    if not text:
        return
    # 没有 TTS 条件就只打印
    if not HAVE_PYAUDIO or not HAVE_DASHSCOPE or not voice_param:
        print(text)
        return
    if globals().get("_TTS_DISABLED", False):
        print(text)
        return

    # 关键：TTS 期间静默 stdout/stderr，避免 SDK 异步打印把提示符弄乱；
    # 同时用 sys.__stdout__ 打印文本，确保用户仍能看到回答并保持“边出字边播”
    out = getattr(sys, "__stdout__", sys.stdout)
    mute = bool(TTS_MUTE_ERRORS and (not debug))

    with _maybe_mute_stdio(enabled=mute):
        synth, cb = make_synth_for_voice(voice_param, device_index=None, debug=debug)
        if synth is None:
            out.write(text + "\n")
            out.flush()
            return

        # 创建后台队列播放器并注册为当前播放会话，便于外部中断
        qp = _TTSQueuePlayer(synth, cb, debug=debug)
        qp.start()
        try:
            TTS_LOCK.acquire()
            global CURRENT_TTS
            CURRENT_TTS = {'synth': synth, 'cb': cb, 'queue_player': qp}
        except Exception:
            pass
        finally:
            try:
                TTS_LOCK.release()
            except Exception:
                pass

        buf = ""
        last_flush = time.monotonic()
        step = 8
        for i in range(0, len(text), step):
            chunk = text[i : i + step]
            out.write(chunk)
            out.flush()
            buf += chunk

            segs, buf = _extract_complete_sentences(buf, min_len=MIN_TTS_SEG_LEN)
            now = time.monotonic()
            if (not segs) and buf.strip():
                if (len(buf.strip()) >= FORCE_FLUSH_LEN) or ((now - last_flush) >= FORCE_FLUSH_SECS and len(buf.strip()) >= MIN_TTS_SEG_LEN):
                    seg, rest = _force_cut_tts(buf, max_len=MAX_TTS_SEG_LEN)
                    if seg.strip():
                        segs = [seg]
                        buf = rest

            for seg in segs:
                try:
                    clean_seg = _sanitize_tts_text(seg)
                    clean_seg = remove_emojis_and_symbols(clean_seg)
                    if not clean_seg.strip():
                        continue
                    # 使用后台队列播放器发送，便于中断
                    qp.put(clean_seg)
                    last_flush = time.monotonic()
                except Exception as e:
                    msg = str(e)
                    if ("InvalidApiKey" in msg) or ("401" in msg) or ("Unauthorized" in msg):
                        globals()["_TTS_DISABLED"] = True
                        out.write("\n[TTS鉴权失败] DashScope API Key 无效（401），已自动关闭语音。请重新设置环境变量 DASH_SCOPE_API_KEY。")
                        out.flush()
                        return
                    if debug:
                        out.write("\n[TTS错误] " + msg)
                        out.flush()
                    return

        # 发送最后残留并关闭队列（后台线程负责调用 streaming_complete）
        if buf.strip() and (not globals().get("_TTS_DISABLED", False)):
            try:
                qp.put(_sanitize_tts_text(buf))
            except Exception:
                pass
        try:
            qp.close()
        except Exception:
            pass

        # 等待队列结束（等待有限时），然后清理当前会话标记
        try:
            qp.done.wait(timeout=60.0)
        except Exception:
            pass
        try:
            TTS_LOCK.acquire()
            CURRENT_TTS = None
        except Exception:
            pass
        finally:
            try:
                TTS_LOCK.release()
            except Exception:
                pass

        # 等待回调完成信号（若尚未完成）
        try:
            cb.finished_event.wait(timeout=5.0)
        except Exception:
            pass
        # 已通过队列播放器完成 streaming_complete 的调用与等待

# 本地的自然语言到SQL辅助器
try:
    from nl2sql_helper import nl_to_sql
except Exception:
    nl_to_sql = None



class ConversationConfig:
    """
    对话ID配置类
    用于存储和管理当前对话的会话ID，实现跨文件共享
    """
    # 类变量：存储当前对话ID
    _conversation_id = ""

    @classmethod
    def set_conversation_id(cls, conversation_id):
        """
        设置会话ID
        
        Args:
            conversation_id (str): 要设置的会话ID
            
        Returns:
            str: 设置后的会话ID
        """
        cls._conversation_id = conversation_id
        return cls._conversation_id

    @classmethod
    def get_conversation_id(cls):
        """
        获取当前会话ID
        
        Returns:
            str: 当前会话ID，如果未设置则返回空字符串
        """
        return cls._conversation_id

    @classmethod
    def clear_conversation_id(cls):
        """
        清空当前会话ID，用于开始新对话
        
        Returns:
            str: 清空后的空字符串
        """
        cls._conversation_id = ""
        return cls._conversation_id


class AssertConfig:
    """
    AI回复配置类
    用于存储AI的回复内容，实现跨文件共享
    """
    # 类变量：存储AI回复内容
    _assert = ""

    @classmethod
    def set_assert(cls, response):
        """
        设置AI回复内容
        
        Args:
            response (str): AI的回复内容
            
        Returns:
            str: 设置后的回复内容
        """
        cls._assert = response
        return cls._assert

    @classmethod
    def get_assert(cls):
        """
        获取AI回复内容
        
        Returns:
            str: AI的回复内容，如果未设置则返回空字符串
        """
        return cls._assert

    @classmethod
    def clear_assert(cls):
        """
        清空AI回复内容
        
        Returns:
            str: 清空后的空字符串
        """
        cls._assert = ""
        return cls._assert


class QueryConfig:
    """
    用户问题配置类
    用于存储用户输入的问题，实现跨文件共享
    """
    # 类变量：存储用户问题
    _query = ""

    @classmethod
    def set_query(cls, query_qu):
        """
        设置用户问题
        
        Args:
            query_qu (str): 用户输入的问题
            
        Returns:
            str: 设置后的问题内容
        """
        cls._query = query_qu
        return cls._query

    @classmethod
    def get_query(cls):
        """
        获取用户问题
        
        Returns:
            str: 用户问题，如果未设置则返回空字符串
        """
        return cls._query



# ============================================================================
# 数据库管理器和向量存储管理器
# ============================================================================


class DatabaseManager:
    """
    数据库管理器类
    用于管理MySQL数据库，存储和查询对话记录
    
    功能：
    - 初始化数据库表结构
    - 保存对话记录
    - 查询对话历史
    - 更新对话记录
    - 执行SQL查询（仅SELECT语句）
    
    数据库参数配置：
    可以通过字典或db_config.py配置文件传入MySQL连接参数：
    - host: MySQL服务器地址，默认 'localhost'
    - port: MySQL端口，默认 3306
    - user: MySQL用户名，默认 'root'
    - password: MySQL密码
    - database: 数据库名称，默认 'chat_db'
    - charset: 字符集，默认 'utf8mb4'
    """
    
    def __init__(self, 
                 host: str = '116.62.169.49',
                 port: int = 3306,
                 user: str = 'AI_soul',
                 password: str = 'AI_soul123',
                 database: str = 'AI_soul',
                 charset: str = 'utf8mb4',
                 db_config: Optional[Dict] = None,
                 use_existing_tables: bool = True,
                 create_db_if_missing: bool = False,
                 dialogue_table: str = 'alumni_dialogue',
                 dialogue_msg_table: str = 'alumni_dialogue_msg'):
        """
        初始化MySQL数据库管理器
        
        Args:
            host (str): MySQL服务器地址，默认 'localhost'
            port (int): MySQL端口，默认 3306
            user (str): MySQL用户名，默认 'root'
            password (str): MySQL密码
            database (str): 数据库名称，默认 'chat_db'
            charset (str): 字符集，默认 'utf8mb4'（支持emoji等特殊字符）
            db_config (Dict, optional): 数据库配置字典，如果提供则覆盖其他参数
                可以从 db_config.py 导入 MYSQL_CONFIG 使用
            use_existing_tables (bool): 是否使用现有数据库表，默认False
                如果为True，将使用 alumni_dialogue 和 alumni_dialogue_msg 表
                如果为False，将创建并使用 conversations 表
            dialogue_table (str): 对话会话表名，默认 'alumni_dialogue'
            dialogue_msg_table (str): 对话消息表名，默认 'alumni_dialogue_msg'
        """
        # 如果未显式传入 db_config，尝试从项目根的 db_config.py 导入 MYSQL_CONFIG
        if db_config is None:
            try:
                from db_config import MYSQL_CONFIG as _MYSQL_CONFIG
                db_config = _MYSQL_CONFIG
            except Exception:
                db_config = None

        # 如果提供了配置字典，优先使用配置字典
        if db_config:
            self.host = db_config.get('host', host)
            self.port = db_config.get('port', port)
            self.user = db_config.get('user', user)
            self.password = db_config.get('password', password)
            self.database = db_config.get('database', database)
            self.charset = db_config.get('charset', charset)
        else:
            self.host = host
            self.port = port
            self.user = user
            self.password = password
            self.database = database
            self.charset = charset
        
        # 默认不自动创建数据库或表，避免在生产环境无意创建结构
        # 只有当 create_db_if_missing=True 时才会尝试自动创建数据库
        if create_db_if_missing:
            self._ensure_database_exists()

        # 保存连接配置
        self.db_config = {
            'host': self.host,
            'port': self.port,
            'user': self.user,
            'password': self.password,
            'database': self.database,
            'charset': self.charset,
            'autocommit': False
        }
        
        # 保存表配置
        self.use_existing_tables = use_existing_tables
        self.dialogue_table = dialogue_table
        self.dialogue_msg_table = dialogue_msg_table
        
        # 只有在不使用现有表时才初始化表结构
        # 如果数据库配置不完整（如密码为空且不是本地测试），跳过初始化
        if not use_existing_tables:
            try:
                # 检查是否有基本的数据库配置
                if self.password or self.database != 'chat_db':
                    self.init_database()  # 初始化数据库表结构
                else:
                    print("⚠️ 数据库配置不完整，跳过数据库初始化（仅测试API时可用）")
            except Exception as e:
                print(f"⚠️ 数据库初始化失败: {e}")
                print("⚠️ 数据库功能将不可用，但API功能可以正常使用")

    def table_exists(self, table_name: str) -> bool:
        """检查当前数据库中指定表是否存在。"""
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(1) FROM information_schema.tables WHERE table_schema = DATABASE() AND table_name = %s", (table_name,))
            row = cursor.fetchone()
            exists = bool(row and row[0])
            try:
                cursor.close()
                conn.close()
            except Exception:
                pass
            return exists
        except Exception:
            return False
    
    def _ensure_database_exists(self):
        """确保数据库存在，如果不存在则创建。"""
        try:
            # 尝试连接到MySQL服务器（不指定数据库）
            conn = pymysql.connect(
                host=self.host,
                port=self.port,
                user=self.user,
                password=self.password,
                charset=self.charset
            )
            cursor = conn.cursor()
            # 创建数据库（如果不存在）
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{self.database}` CHARACTER SET {self.charset}")
            conn.commit()
            cursor.close()
            conn.close()
            print(f"✅ 数据库 '{self.database}' 已准备就绪。")
        except Exception as e:
            print(f"❌ 自动创建数据库失败: {e}")
            print("   请手动创建数据库或检查MySQL连接配置。")
            raise

    def _get_connection(self):
        """
        获取MySQL数据库连接
        
        Returns:
            数据库连接对象
        """
        if pymysql:
            return pymysql.connect(**self.db_config)
        elif USE_MYSQL_CONNECTOR:
            import mysql.connector
            return mysql.connector.connect(**self.db_config)
        else:
            raise ImportError("未找到MySQL连接库，请安装 pymysql 或 mysql-connector-python")
    
    def init_database(self):
        """
        初始化MySQL数据库表结构
        如果表已存在则不会重复创建（使用 IF NOT EXISTS）
        
        表结构说明：
        - id: 主键，自增整数
        - conversation_id: 对话ID，用于标识不同的对话会话
        - query: 用户问题，文本类型
        - response: AI回复，文本类型
        - created_at: 创建时间，自动设置为当前时间戳
        - metadata: 元数据，JSON格式字符串，存储额外的信息（如是否使用知识库、是否使用搜索等）
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            # 创建对话记录表
            # 使用 IF NOT EXISTS 确保不会重复创建表
            # MySQL使用 AUTO_INCREMENT 而不是 AUTOINCREMENT
            # MySQL使用 DATETIME 或 TIMESTAMP 类型
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS conversations (
                    id INT AUTO_INCREMENT PRIMARY KEY,           -- 主键，自动递增
                    conversation_id VARCHAR(255) NOT NULL,       -- 对话ID，不能为空
                    query TEXT NOT NULL,                        -- 用户问题，不能为空
                    response TEXT NOT NULL,                      -- AI回复，不能为空
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,  -- 创建时间，默认当前时间
                    metadata JSON                                -- 元数据，JSON格式（MySQL 5.7+支持JSON类型）
                ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            ''')
            
            # 创建索引以提高查询性能
            # 检查索引是否存在
            cursor.execute("""
                SELECT COUNT(1) FROM information_schema.statistics 
                WHERE table_schema = DATABASE() AND table_name = 'conversations' AND index_name = 'idx_conversation_id'
            """)
            index_exists = cursor.fetchone()[0]

            # 如果索引不存在，则创建索引
            if not index_exists:
                print("🔧 正在为 'conversations' 表创建索引 'idx_conversation_id'...")
                cursor.execute('''
                    CREATE INDEX idx_conversation_id ON conversations(conversation_id)
                ''')
                print("✅ 索引创建成功")
            
            conn.commit()  # 提交事务
            # 若存在旧的 dialogue_id 表，确保该 conversation_id 也被写入到 dialogue_id 表中，便于兼容使用 dialogue_record 的系统
            try:
                if self.table_exists('dialogue_id'):
                    try:
                        cursor.execute("INSERT IGNORE INTO dialogue_id (dialogue_id) VALUES (%s)", (conversation_id,))
                        conn.commit()
                    except Exception:
                        try:
                            conn.rollback()
                        except Exception:
                            pass
            except Exception:
                pass
            
        except Exception as e:
            conn.rollback()  # 回滚事务
            print(f"⚠️ 数据库初始化错误: {e}")
            # 如果JSON类型不支持，使用TEXT类型（兼容旧版本MySQL）
            try:
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS conversations (
                        id INT AUTO_INCREMENT PRIMARY KEY,
                        conversation_id VARCHAR(255) NOT NULL,
                        query TEXT NOT NULL,
                        response TEXT NOT NULL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
                        metadata TEXT
                    ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
                ''')
                # 检查索引是否存在
                cursor.execute("""
                    SELECT COUNT(1) FROM information_schema.statistics 
                    WHERE table_schema = DATABASE() AND table_name = 'conversations' AND index_name = 'idx_conversation_id'
                """)
                index_exists_text = cursor.fetchone()[0]

                # 如果索引不存在，则创建索引
                if not index_exists_text:
                    print("🔧 正在为 'conversations' 表（TEXT元数据）创建索引 'idx_conversation_id'...")
                    cursor.execute('''
                        CREATE INDEX idx_conversation_id ON conversations(conversation_id)
                    ''')
                    print("✅ 索引创建成功")
                conn.commit()
                print("✅ 使用TEXT类型创建表成功（兼容旧版本MySQL）")
            except Exception as e2:
                print(f"❌ 创建表失败: {e2}")
                raise
        finally:
            cursor.close()
            conn.close()   # 关闭连接

        # 额外创建对话ID映射表，用于 conversation_no -> dialogue_id 的快速映射
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS dialogue_id_map (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    conversation_no VARCHAR(255) NOT NULL,
                    dialogue_id INT NOT NULL,
                    create_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE KEY uq_conv_no (conversation_no)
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
    
    def save_conversation(self, conversation_id: str, query: str, response: str, metadata: Dict = None, user_id: Optional[int] = None):
        """
        保存对话记录到MySQL数据库
        
        Args:
            conversation_id (str): 对话ID，用于标识不同的对话会话
            query (str): 用户输入的问题
            response (str): AI生成的回复
            metadata (Dict, optional): 元数据字典，包含额外的信息
                例如：{"has_kb_info": True, "need_search": False, "kb_docs_count": 3}
                如果不提供，则存储为 None
            user_id (int, optional): 用户ID，使用现有表时需要
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            # 若存在兼容的 dialogue_id 表，则仅写入 conversation_id 到该表，不写入主要消息表
            try:
                if self.table_exists('dialogue_id'):
                    try:
                        cursor.execute('INSERT IGNORE INTO dialogue_id (dialogue_id) VALUES (%s)', (conversation_id,))
                        conn.commit()
                        try:
                            print(f"[save_conversation] conversation_id={conversation_id} 已写入表 dialogue_id（仅保存 id，不写入消息表）")
                        except Exception:
                            pass
                        return
                    except Exception:
                        try:
                            conn.rollback()
                        except Exception:
                            pass
            except Exception:
                # 检查表存在性失败，回退到写入主表逻辑
                pass

            # 如果没有 dialogue_id 表或插入失败，则按照原有逻辑保存到主表
            if self.use_existing_tables:
                # 使用现有的 alumni_dialogue 和 alumni_dialogue_msg 表
                # 首先检查对话会话是否存在
                cursor.execute(f'''
                    SELECT id FROM {self.dialogue_table} 
                    WHERE conversation_id = %s 
                    LIMIT 1
                ''', (conversation_id,))
                dialogue_result = cursor.fetchone()
                if dialogue_result:
                    dialogue_id = dialogue_result[0]
                else:
                    cursor.execute(f'''
                        INSERT INTO {self.dialogue_table} (conversation_id, user_id, created_at)
                        VALUES (%s, %s, NOW())
                    ''', (conversation_id, user_id))
                    dialogue_id = cursor.lastrowid
                metadata_str = json.dumps(metadata, ensure_ascii=False) if metadata else None
                cursor.execute(f'''
                    INSERT INTO {self.dialogue_msg_table} 
                    (dialogue_id, role, content, metadata, created_at)
                    VALUES (%s, %s, %s, %s, NOW())
                ''', (dialogue_id, 'user', query, metadata_str))
                cursor.execute(f'''
                    INSERT INTO {self.dialogue_msg_table} 
                    (dialogue_id, role, content, metadata, created_at)
                    VALUES (%s, %s, %s, %s, NOW())
                ''', (dialogue_id, 'assistant', response, metadata_str))
                try:
                    print(f"[save_conversation] conversation_id={conversation_id} 写入表 {self.dialogue_table} (dialogue_id={dialogue_id}); 消息写入表 {self.dialogue_msg_table}")
                except Exception:
                    pass
            else:
                if metadata:
                    try:
                        metadata_str = json.dumps(metadata, ensure_ascii=False)
                    except:
                        metadata_str = None
                else:
                    metadata_str = None
                cursor.execute('''
                    INSERT INTO conversations (conversation_id, query, response, metadata)
                    VALUES (%s, %s, %s, %s)
                ''', (conversation_id, query, response, metadata_str))
                try:
                    print(f"[save_conversation] conversation_id={conversation_id} 写入表 conversations; 对话记录也写入表 conversations")
                except Exception:
                    pass
            conn.commit()  # 提交事务
        except Exception as e:
            conn.rollback()  # 回滚事务
            print(f"⚠️ 保存对话记录错误: {e}")
            raise
        finally:
            cursor.close()
            conn.close()   # 关闭连接
    
    def get_conversation_history(self, conversation_id: str, limit: int = 10) -> List[Dict]:
        """
        根据对话ID查询对话历史记录（从 alumni_dialogue 和 alumni_dialogue_msg 表）
        
        Args:
            conversation_id (str): 要查询的对话ID（对应 dialogue_no）
            limit (int): 返回的最大记录数，默认为10条
            
        Returns:
            List[Dict]: 对话历史记录列表，按时间正序排列
                每个字典包含：
                - query: 用户问题
                - response: AI回复
                - created_at: 创建时间
                - metadata: 元数据字典（可选）
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            # 优先通过 dialogue_id_map 查找 conversation_no -> dialogue_id 的映射
            try:
                cursor.execute("""
                    SELECT dialogue_id FROM dialogue_id_map
                    WHERE conversation_no = %s
                    LIMIT 1
                """, (conversation_id,))
                map_res = cursor.fetchone()
                if map_res:
                    dialogue_id = map_res[0]
                else:
                    # 回退：尝试从 alumni_dialogue 表中查找
                    cursor.execute("""
                        SELECT id FROM alumni_dialogue
                        WHERE dialogue_no = %s
                        LIMIT 1
                    """, (conversation_id,))
                    dialogue_result = cursor.fetchone()
                    if not dialogue_result:
                        return []  # 对话不存在
                    dialogue_id = dialogue_result[0]
            except Exception:
                return []
            
            # 查询对话消息，按时间正序排列
            # 使用 is_ai 字段区分用户消息和AI消息
            cursor.execute("""
                SELECT content, is_ai, send_time
                FROM alumni_dialogue_msg
                WHERE dialogue_id = %s
                ORDER BY send_time ASC
                LIMIT %s
            """, (dialogue_id, limit * 2))  # 乘以2因为每条对话包含用户和AI两条消息
            
            results = cursor.fetchall()
            
            # 将消息对转换为对话记录
            history = []
            i = 0
            while i < len(results) - 1:
                # 查找用户消息（is_ai = 0）
                if results[i][1] == 0:  # 用户消息
                    user_content = results[i][0]
                    user_time = results[i][2]
                    
                    # 查找对应的AI回复（is_ai = 1）
                    ai_content = None
                    ai_time = None
                    for j in range(i + 1, len(results)):
                        if results[j][1] == 1:  # AI消息
                            ai_content = results[j][0]
                            ai_time = results[j][2]
                            i = j + 1  # 跳过已处理的AI消息
                            break
                    
                    if ai_content:
                        history.append({
                            'query': user_content,      # 用户问题
                            'response': ai_content,     # AI回复
                            'created_at': str(ai_time) if ai_time else None,
                            'metadata': {}  # alumni_dialogue_msg 表没有metadata字段
                        })
                    else:
                        i += 1
                else:
                    i += 1
            
            return history
        except Exception as e:
            print(f"⚠️ 查询对话历史失败: {e}")
            import traceback
            traceback.print_exc()
            return []
        finally:
            cursor.close()
            conn.close()
    
    def update_conversation(self, conversation_id: str, query: str, new_response: str):
        """
        更新对话记录中的回复内容
        
        Args:
            conversation_id (str): 对话ID
            query (str): 用户问题（用于定位要更新的记录）
            new_response (str): 新的回复内容
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        
        try:
            if self.use_existing_tables:
                # 使用现有的 alumni_dialogue_msg 表
                # 首先获取dialogue_id
                cursor.execute(f'''
                    SELECT id FROM {self.dialogue_table}
                    WHERE conversation_id = %s
                    LIMIT 1
                ''', (conversation_id,))
                
                dialogue_result = cursor.fetchone()
                if not dialogue_result:
                    raise ValueError(f"对话ID {conversation_id} 不存在")
                
                dialogue_id = dialogue_result[0]
                
                # 更新最新的AI回复
                cursor.execute(f'''
                    UPDATE {self.dialogue_msg_table}
                    SET content = %s
                    WHERE id = (
                        SELECT id FROM (
                            SELECT id FROM {self.dialogue_msg_table}
                            WHERE dialogue_id = %s 
                            AND role = 'assistant'
                            AND created_at >= (
                                SELECT created_at FROM {self.dialogue_msg_table}
                                WHERE dialogue_id = %s 
                                AND role = 'user' 
                                AND content = %s
                                ORDER BY created_at DESC
                                LIMIT 1
                            )
                            ORDER BY created_at DESC
                            LIMIT 1
                        ) AS temp
                    )
                ''', (new_response, dialogue_id, dialogue_id, query))
            else:
                # 使用默认的 conversations 表
                cursor.execute('''
                    UPDATE conversations
                    SET response = %s
                    WHERE id = (
                        SELECT id FROM (
                            SELECT id FROM conversations
                            WHERE conversation_id = %s AND query = %s
                            ORDER BY created_at DESC
                            LIMIT 1
                        ) AS temp
                    )
                ''', (new_response, conversation_id, query))
            
            conn.commit()  # 提交事务
        except Exception as e:
            conn.rollback()  # 回滚事务
            print(f"⚠️ 更新对话记录错误: {e}")
            raise
        finally:
            cursor.close()
            conn.close()   # 关闭连接
    
    def save_qa_pair(self, question: str, answer: str, creator_id: int = 0, category: int = 4, school_name: str = None):
        """
        将新的问答对保存到 knowledge_base 表中。
        保存流程：
        1. 检查或创建 knowledge_base 记录（使用默认知识库或创建新知识库）
        2. 创建 document 记录
        3. 创建 document_chunk 记录存储问答内容
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()
            
            # 设置默认学校名称
            if school_name is None:
                school_name = DEFAULT_SCHOOL_NAME
            
            # 1. 检查是否存在默认知识库（用于存储AI学习到的知识）
            # 如果不存在，创建一个默认知识库
            kb_name = f'{school_name}-AI学习知识库'
            cursor.execute("""
                SELECT id FROM knowledge_base 
                WHERE name = %s AND owner_id = %s 
                LIMIT 1
            """, (kb_name, creator_id))
            kb_result = cursor.fetchone()
            
            if kb_result:
                kb_id = kb_result[0]
            else:
                # 创建新的知识库
                cursor.execute("""
                    INSERT INTO knowledge_base 
                    (name, description, owner_id, status, embedding_model, create_time, update_time)
                    VALUES (%s, %s, %s, %s, %s, NOW(), NOW())
                """, (
                    kb_name,
                    f'{school_name} - AI在对话过程中学习到的问答知识',
                    creator_id,
                    1,  # status = 1 表示启用
                    'bge-base'  # 默认embedding模型
                ))
                kb_id = cursor.lastrowid
                print(f"✅ 创建新知识库，ID: {kb_id}, 名称: {kb_name}")
            
            # 2. 创建 document 记录
            knowledge_text = f"问：{question}\n答：{answer}\n学校：{school_name}"
            doc_name = f"{school_name}-问答知识_{datetime.now().strftime('%Y%m%d%H%M%S')}"
            cursor.execute("""
                INSERT INTO document 
                (kb_id, uploader_id, name, file_type, file_size, storage_path, process_status, process_progress, upload_time, update_time)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NOW(), NOW())
            """, (
                kb_id,
                creator_id,
                doc_name,
                'text',
                len(knowledge_text.encode('utf-8')),
                '',  # storage_path 为空，因为是直接存储的内容
                1,  # process_status = 1 表示已处理
                100  # process_progress = 100 表示处理完成
            ))
            doc_id = cursor.lastrowid
            
            # 3. 创建 document_chunk 记录存储问答内容
            cursor.execute("""
                INSERT INTO document_chunk 
                (doc_id, content, content_length, split_strategy, create_time)
                VALUES (%s, %s, %s, %s, NOW())
            """, (
                doc_id,
                knowledge_text,
                len(knowledge_text),
                'manual'  # 手动添加的知识
            ))
            chunk_id = cursor.lastrowid
            
            conn.commit()
            print(f"💾 新知识已保存到以下表：")
            print(f"   - knowledge_base 表 (kb_id={kb_id}, 名称={kb_name})")
            print(f"   - document 表 (doc_id={doc_id}, 名称={doc_name})")
            print(f"   - document_chunk 表 (chunk_id={chunk_id})")
            print(f"   - 内容预览: Q: {question[:30]}... A: {answer[:30]}...")
            return {'kb_id': kb_id, 'doc_id': doc_id, 'chunk_id': chunk_id}
        except Exception as e:
            conn.rollback()
            print(f"⚠️ 保存新知识到knowledge_base表失败: {e}")
            import traceback
            traceback.print_exc()
            return None
        finally:
            if 'conn' in locals() and conn.open:
                cursor.close()
                conn.close()

    def _save_to_alumni_dialogue_tables(self, conversation_id: str, query: str, response: str, user_id: Optional[int] = None, metadata: Dict = None, question_category: int = None, answer_category: int = None, school_name: str = None):
        """将对话记录保存到 `dialogue_id` 与 `dialogue_record` 表（兼容旧表）。

        逻辑：
        1. 优先在 `dialogue_id` 表中查找或创建 `dialogue_no` -> `dialogue_id`。
        2. 将用户消息与 AI 回复按顺序写入 `dialogue_record` 表（字段：dialogue_id, sender_id, content, is_ai, send_time）。
        3. 所有数据库操作均包裹在 try/except 中，以便在目标表缺失时不会抛出异常中断主流程。
        """
        conn = self._get_connection()
        cursor = conn.cursor()
        try:
            # 1) 查找或创建 dialogue_id
            try:
                cursor.execute("SELECT dialogue_id FROM dialogue_id WHERE dialogue_id = %s LIMIT 1", (conversation_id,))
                row = cursor.fetchone()
                if row:
                    # row may be tuple or dict
                    existing_id = row[0] if isinstance(row, tuple) else list(row.values())[0]
                    dialogue_key = existing_id
                else:
                    # 插入新记录，create_user_id 字段为 NOT NULL，根据传入 user_id 填充或使用0
                    try:
                        cursor.execute("INSERT INTO dialogue_id (dialogue_id, create_user_id, create_time) VALUES (%s, %s, NOW())", (conversation_id, user_id or 0))
                    except Exception:
                        # 退化尝试：只插入 dialogue_id 和 create_user_id
                        try:
                            cursor.execute("INSERT INTO dialogue_id (dialogue_id, create_user_id) VALUES (%s, %s)", (conversation_id, user_id or 0))
                        except Exception:
                            dialogue_key = None
                        else:
                            dialogue_key = conversation_id
                    else:
                        dialogue_key = conversation_id
            except Exception:
                dialogue_key = None

            # 2) 写入 dialogue_record（用户消息与AI回复）
            if dialogue_key:
                try:
                    cursor.execute(
                        "INSERT INTO dialogue_record (dialogue_id, user_id, content, msg_type, send_time) VALUES (%s, %s, %s, %s, NOW())",
                        (dialogue_key, user_id or 0, query, 1)
                    )
                except Exception:
                    pass
                try:
                    cursor.execute(
                        "INSERT INTO dialogue_record (dialogue_id, user_id, content, msg_type, send_time) VALUES (%s, %s, %s, %s, NOW())",
                        (dialogue_key, user_id or 0, response, 3)
                    )
                except Exception:
                    pass

            conn.commit()
            return True if dialogue_key else False
        except Exception as e:
            try:
                conn.rollback()
            except Exception:
                pass
            print(f"⚠️ 保存到 dialogue_id/dialogue_record 时出错: {e}")
            return False
        finally:
            try:
                cursor.close()
                conn.close()
            except Exception:
                pass
        """
        执行SQL查询语句（仅允许SELECT语句，确保数据安全）
        注意：只允许查询以下业务表：
        - alumni_dialogue_msg：存储对话记录
        - knowledge_base：存储知识，向量检索无结果时将联网查询结果存入
        - activity：用户查询相关活动时调用
        - job_postings：用户查询相关工作时调用
        - news：查询相关新闻时调用
        - vector_store：向量化存储（alumni_dialogue_msg、knowledge_base、activity、job_postings、news）
        
        Args:
            sql (str): SQL查询语句，必须是SELECT语句
            
        Returns:
            List[Dict]: 查询结果列表，每行结果为一个字典
            
        Raises:
            ValueError: 如果SQL不是SELECT语句或查询了不允许的表
            Exception: 如果SQL执行出错
        """
        # 安全检查：只允许SELECT语句，防止数据被修改或删除
        sql_upper = sql.strip().upper()
        if not sql_upper.startswith('SELECT'):
            raise ValueError("只允许执行SELECT查询语句，不允许执行INSERT、UPDATE、DELETE等修改操作")
        
        # 定义允许查询的表：仅允许查询向量存储表（vector_store）
        allowed_tables = ['vector_store']
        
        # 检查SQL中是否只包含允许的表
        import re
        sql_lower = sql.lower()
        # 提取SQL中所有表名（从FROM、JOIN等关键字后）
        # 匹配 FROM table_name, JOIN table_name 等模式
        # 注意：由于已经限制了只能执行SELECT语句，所以这里主要匹配FROM和JOIN
        table_pattern = r'\b(?:from|join)\s+([a-z_][a-z0-9_]*)'
        found_tables = re.findall(table_pattern, sql_lower)
        
        # 如果SQL中包含表名，检查是否都是允许的表
        if found_tables:
            for table in found_tables:
                if table not in allowed_tables:
                    raise ValueError(f"不允许查询表 '{table}'。只允许查询以下表：alumni_dialogue_msg, knowledge_base, activity, job_postings, news, vector_store。")
        
        conn = self._get_connection()
        
        # 尝试使用DictCursor（pymysql支持）
        if pymysql:
            cursor = conn.cursor(pymysql.cursors.DictCursor)
        else:
            cursor = conn.cursor()
        
        try:
            cursor.execute(sql)  # 执行SQL语句
            results = cursor.fetchall()  # 获取所有结果
            
            # 如果使用DictCursor，结果已经是字典格式
            if results and isinstance(results[0], dict):
                return results
            else:
                # 否则需要手动转换为字典
                columns = [desc[0] for desc in cursor.description] if cursor.description else []
                return [dict(zip(columns, row)) for row in results]
        except Exception as e:
            raise Exception(f"SQL执行错误: {str(e)}")
        finally:
            cursor.close()
            conn.close()


class VectorStoreManager:
    """向量数据库管理器"""
    
    def __init__(self, persist_directory: str = "./chroma_db", model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        self.persist_directory = persist_directory
        self.model_name = model_name
        self.embeddings = None
        self.vectorstore = None
        # 尝试加载 embeddings，如果失败则降级（不阻塞应用启动）
        try:
            self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
        except Exception as e:
            print(f"⚠️ 无法加载 embeddings({model_name})：{e}。已禁用向量检索功能。")
            self.embeddings = None
        try:
            self.load_or_create_vectorstore()
        except Exception as e:
            print(f"⚠️ 向量数据库初始化失败：{e}。向量检索功能被禁用。")

    def load_or_create_vectorstore(self):
        """加载或创建向量数据库"""
        if self.embeddings is None:
            print("⚠️ embeddings 未加载，跳过向量数据库初始化。")
            self.vectorstore = None
            return
        if os.path.exists(self.persist_directory):
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings
            )
        else:
            # 创建空的向量数据库
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings
            )
    
    def add_documents(self, documents: List[Document]):
        """添加文档到向量数据库"""
        # 新版本的 ChromaDB 会自动持久化，不需要手动调用 persist()
        self.vectorstore.add_documents(documents)
    
    def search(self, query: str, k: int = 3) -> List[Document]:
        """在向量数据库中搜索相似文档"""
        if self.vectorstore is None:
            return []
        return self.vectorstore.similarity_search(query, k=k)
    
    def get_retriever(self, k: int = 3):
        """获取检索器。若向量数据库未初始化，则返回 None（表示不可用）。"""
        if self.vectorstore is None:
            print("⚠️ 向量数据库未就绪，get_retriever 返回 None。")
            return None
        try:
            return self.vectorstore.as_retriever(search_kwargs={"k": k})
        except Exception as e:
            print(f"⚠️ 获取 retriever 失败：{e}")
            return None


# 默认学校名称
DEFAULT_SCHOOL_NAME = "湖北职业技术学院"

# 问题分类类别
QUESTION_CATEGORIES = {
    1: "学术问题",
    2: "生活咨询",
    3: "技术问题",
    4: "学校相关",
    5: "其他"
}

# 回答分类类别
ANSWER_CATEGORIES = {
    1: "知识性回答",
    2: "指导性回答",
    3: "建议性回答",
    4: "信息查询",
    5: "其他"
}


def classify_question(query: str, llm=None) -> int:
    """轻量化问题分类器（回退实现）。优先使用规则，必要时可替换为LLM调用。"""
    q = (query or "").lower()
    if any(w in q for w in ["课程", "考试", "论文", "学术", "专业"]):
        return 1
    if any(w in q for w in ["住宿", "生活", "食堂", "宿舍", "如何", "怎么办"]):
        return 2
    if any(w in q for w in ["代码", "编程", "报错", "安装", "技术", "软件"]):
        return 3
    if any(w in q for w in ["学校", "学院", "教务", "通知", "招生"]):
        return 4
    return 5


def classify_answer(answer: str, llm=None) -> int:
    """轻量化回答分类器（回退实现）。基于关键词判断回答类型。"""
    a = (answer or "").lower()
    if any(w in a for w in ["步骤", "首先", "然后", "接着", "最后"]):
        return 2
    if any(w in a for w in ["建议", "推荐", "可以考虑", "建议您"]):
        return 3
    if any(w in a for w in ["查询", "返回", "结果", "数据", "节选"]):
        return 4
    if len(a) < 50:
        return 5
    return 1


class LangChainChatSystem:
    # 简单的内存缓存：{query_hash: (response, timestamp)}
    _response_cache = {}
    _cache_ttl = 3600  # 缓存过期时间（秒）
    
    def __init__(self, 
                 api_key: str,
                 api_base_url: str,
                 model_name: str = "Qwen/Qwen3-8B",
                 db_host: str = '116.62.169.49',
                 db_port: int = 3306,
                 db_user: str = 'AI_soul',
                 db_password: str = 'AI_soul123',
                 db_database: str = 'AI_soul',
                 db_charset: str = 'utf8mb4',
                 db_config: Optional[Dict] = None,
                 use_existing_tables: bool = True,
                 dialogue_table: str = 'alumni_dialogue',
                 dialogue_msg_table: str = 'alumni_dialogue_msg',
                 vectorstore_path: str = "./chroma_db"):
        """初始化LangChain对话系统（构造函数）"""
        # 初始化MySQL数据库管理器
        # 可以通过db_config参数传入配置字典，或使用单独的配置参数
        self.db_manager = DatabaseManager(
            host=db_host,
            port=db_port,
            user=db_user,
            password=db_password,
            database=db_database,
            charset=db_charset,
            db_config=db_config,
            use_existing_tables=use_existing_tables,
            create_db_if_missing=False,
            dialogue_table=dialogue_table,
            dialogue_msg_table=dialogue_msg_table
        )
        
        # 初始化向量数据库管理器
        # 通过vectorstore_path参数可以指定向量数据库的存储位置
        self.vectorstore_manager = VectorStoreManager(vectorstore_path)
        
        # 初始化LLM（仅使用API方式）
        try:
            from langchain_openai import ChatOpenAI
            self.llm = ChatOpenAI(
                model_name=model_name,
                openai_api_key=api_key,
                openai_api_base=api_base_url,
                temperature=0.7,
                # 默认关闭 token 级实时打印，避免终端出现 “Thought/Final Answer/Entering chain” 等杂讯
                streaming=bool(LC_STREAMING_PRINT),
                callbacks=[StreamingStdOutCallbackHandler()] if LC_STREAMING_PRINT else []
            )
        except ImportError:
            print("❌ 导入错误: 未找到 langchain_openai 包。")
            print("   请运行: pip install langchain-openai")
            raise
        
        # 初始化网络搜索工具
        self.search_tool = DuckDuckGoSearchRun()
        
        # 初始化对话记忆
        # 使用 ChatMessageHistory 作为主要的对话历史存储
        self.chat_history = ChatMessageHistory()
        
        # 为了兼容 ConversationalRetrievalChain，我们仍然使用 ConversationBufferMemory
        # 但将 chat_memory 设置为我们的 ChatMessageHistory 实例
        # 这样可以避免警告，同时保持功能正常
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer"
        )
        # 将 ConversationBufferMemory 的内部 chat_memory 替换为我们的 ChatMessageHistory
        # 这样两者可以共享同一个消息历史
        self.memory.chat_memory = self.chat_history
        
        # 创建SQL生成和执行工具
        self.sql_tool = self._create_sql_tool()
        
        # 创建对话链
        self.qa_chain = self._create_qa_chain()
        
        # 创建带工具的Agent
        self.agent = self._create_agent()

    def _nl_to_sql(self, table: str, query_text: str, limit: int = 10) -> str:
        """
        将自然语言问题转换为针对 `activity` / `job_postings` / `news` 的 SQL 查询（启发式）。

        返回空字符串表示无法生成（调用方应退回到默认策略）。
        """
        # New behavior: only generate SQL for psychology-related queries.
        # If the question is about心理 (psychology), extract keywords and query document_chunk.
        kw_psy = ["心理", "心理学", "心理咨询", "抑郁", "焦虑", "情绪", "心理健康", "心理问题", "心理辅导"]
        q_low = (query_text or "").lower()
        is_psy = any(k in q_low for k in kw_psy) or table == 'psychology'
        if not is_psy:
            return ""

        # 收集关键词（启发式 + LLM）
        keywords = []
        try:
            keywords += self._build_candidates('news', query_text)
        except Exception:
            pass
        try:
            keywords += self._extract_keywords_with_llm(query_text, 'news')
        except Exception:
            pass
        # 始终加入原始问题短语
        if query_text:
            keywords.append(query_text)

        # 清洗并去重
        def _clean_token(t: str) -> str:
            return re.sub(r"[^0-9a-z\\u4e00-\\u9fa5]", "", (t or "").lower())

        keys = [_clean_token(k) for k in keywords if _clean_token(k)]
        keys = list(dict.fromkeys(keys))
        if not keys:
            return ""

        # 最小转义
        def _escape(val: str) -> str:
            try:
                if 'pymysql' in globals() and pymysql:
                    return pymysql.escape_string(val)
            except Exception:
                pass
            return val.replace("'", "''")

        clauses = [f"content LIKE '%{_escape(k)}%'" for k in keys[:6]]
        where = " OR ".join(clauses)
        sql = f"SELECT doc_id as id, content FROM document_chunk WHERE {where} ORDER BY create_time DESC LIMIT {limit}"
        return sql
    
    def _create_sql_tool(self) -> Tool:
        """创建SQL生成和执行工具"""
        sql_prompt = PromptTemplate(
            input_variables=["query", "table_schema"],
            template="""
    你是一个SQL专家。根据用户的问题，生成SQL查询语句。

    注意：生成的任何文本中不要包含 emoji、表情或不必要的特殊符号；只使用普通标点和文字。

    数据库表结构：
    {table_schema}

    用户问题：{query}

    请只返回SQL语句，不要包含其他解释。如果问题不涉及数据库查询，返回"NO_SQL"。

    SQL语句：
    """
        )
        
        sql_chain = sql_prompt | self.llm
        
        def execute_sql(query: str) -> str:
            """执行SQL查询"""
            # 为AI提供可查询的表结构信息
            # 注意：只允许查询以下10个表：
            table_schema = """
            可查询的表（仅限以下业务相关表）：
            - alumni_dialogue_msg：存储对话记录
            - knowledge_base：存储知识，向量检索无结果时将联网查询结果存入
            - activity：用户查询相关活动时调用
            - job_postings：用户查询相关工作/岗位时调用
            - news：查询相关新闻/资讯时调用
            - vector_store：向量化存储（alumni_dialogue_msg、knowledge_base、activity、job_postings、news）
            
            关键词到表的路由规则（务必遵守）：
            - 包含“活动”或“赛事”等活动相关词 → 使用 activity 表
            - 包含“岗位”“招聘”“工作”或职位相关词 → 使用 job_postings 表
            - 包含“新闻”“资讯”“报道”或相关新闻词 → 使用 news 表
            - 其他知识性问答 → 优先 knowledge_base；若需向量存储信息可用 vector_store
            - 对话消息查询 → 使用 alumni_dialogue_msg

            总体查询流程（必须遵守）：
            1) 如果问题涉及活动/岗位/新闻，直接生成查询对应表的 SQL；若查询无结果，返回“查询不到相关内容”；不要进行网络搜索。
            2) 如果是知识类问题，查询 knowledge_base；若无结果，再进行网络搜索，并将新答案补充到知识库并向量化。
            3) 保持 SQL 简洁，选必要字段并添加 LIMIT，避免返回过多数据。
            
            生成 SQL 时只选取必要字段并添加 LIMIT，避免返回过多数据。
            注意：只能查询以上表，其他表不允许查询。
            """
            
            # 生成SQL
            sql_result_msg = sql_chain.invoke({"query": query, "table_schema": table_schema})
            sql_result = sql_result_msg.content
            sql_result = sql_result.strip()
            
            if "NO_SQL" in sql_result.upper() or not sql_result.upper().startswith("SELECT"):
                return "该问题不需要执行SQL查询"
            
            try:
                # 执行SQL
                results = self.db_manager.execute_sql(sql_result)
                # 尝试生成更自然的回复：根据SQL中查询的表，将行转换为自然语言描述
                try:
                    import re
                    m = re.search(r"\bfrom\s+([a-z_][a-z0-9_]*)", sql_result.lower())
                    table = m.group(1) if m else None
                    if table in ("activity", "job_postings", "news") and results:
                        # 使用系统的自然语言格式化器
                        natural = self._rows_to_natural_text(table, results, max_chars=1200)
                        return natural
                except Exception:
                    pass
                # 默认返回 JSON 结构化数据
                return json.dumps(results, ensure_ascii=False, indent=2)
            except Exception as e:
                return f"SQL执行错误: {str(e)}"
        
        return Tool(
            name="sql_query",
            description="执行SQL查询来获取数据库信息。注意：只允许查询以下表：alumni_dialogue_msg, knowledge_base, activity, job_postings, news, vector_store。输入应该是用户的问题，工具会自动生成并执行SQL。",
            func=execute_sql
        )
    
    def _create_qa_chain(self) -> ConversationalRetrievalChain:
        """创建问答链，结合向量数据库。如果向量检索不可用则退回到 LLM-only 的降级实现。"""
        retriever = self.vectorstore_manager.get_retriever(k=3)
        
        # 自定义提示模板
        qa_prompt = PromptTemplate(
            input_variables=["context", "question", "chat_history"],
            template="""
    你是一个面向中小学生的心理辅导助手（非临床治疗者）。请用温暖、尊重、非评判性的方式提供情感支持、情绪管理和学习压力应对策略。不要询问年龄或年级。回答应简短、分步，并在结尾提供一个简单可执行的下一步行动。遇到自伤、自杀、严重暴力或虐待等紧急情况，立即建议联系监护人、就近教师或拨打当地紧急服务/危机热线，并说明你无法处理紧急医疗或法律事务。

    注意：回答中不要包含 emoji、表情或不必要的特殊符号；请仅使用普通标点和文字。

    历史对话：
    {chat_history}

    相关知识库内容：
    {context}

    用户问题：{question}

    请提供准确、有帮助的回答。如果知识库中没有相关信息，请明确说明。
    回答：
    """
        )

        # 如果没有 retriever，则使用 LLM-only 的降级问答实现
        if retriever is None:
            print("⚠️ 向量检索不可用，使用 LLM-only 降级问答。")
            def qa_chain_func(inputs):
                try:
                    question = inputs.get('question') if isinstance(inputs, dict) else str(inputs)
                    chat_hist = inputs.get('chat_history') if isinstance(inputs, dict) else getattr(self, 'chat_history', None)
                    # 构建历史文本
                    hist_text = ""
                    try:
                        msgs = chat_hist if isinstance(chat_hist, list) else (getattr(self.chat_history, 'messages', []) or [])
                        parts = []
                        for m in msgs:
                            if isinstance(m, dict):
                                role = m.get('role', '') or m.get('type', '')
                                content = m.get('content', '') or m.get('text', '')
                                parts.append(f"{role}: {content}")
                            else:
                                parts.append(str(m))
                        hist_text = "\n".join(parts)
                    except Exception:
                        hist_text = ""
                    prompt_text = qa_prompt.format(context="", question=question, chat_history=hist_text)
                    # 调用 LLM
                    try:
                        res = None
                        try:
                            res = self.llm.invoke(prompt_text)
                            text = res.content if hasattr(res, 'content') else str(res)
                        except Exception:
                            res = self.llm(prompt_text)
                            text = res if isinstance(res, str) else str(res)
                        text = text.strip()
                    except Exception as e:
                        print(f"⚠️ LLM-only QA 调用失败：{e}")
                        text = "抱歉，无法生成回答。"
                    return {"answer": {"answer": text}}
                except Exception as e:
                    print(f"⚠️ LLM 降级 QA 内部错误：{e}")
                    return {"answer": {"answer": ""}}
            return qa_chain_func
        
        chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=retriever,
            memory=self.memory,
            combine_docs_chain_kwargs={"prompt": qa_prompt},
            return_source_documents=True
        )
        
        # 返回一个函数，该函数接受问题并返回包含'answer'键的字典
        def qa_chain_func(inputs):
            result = chain.invoke(inputs)
            return {"answer": result}

        return qa_chain_func
    
    def _create_agent(self):
        """创建带工具的Agent"""
        # 1. 将知识库问答链封装成一个工具
        # 优先使用知识库搜索，这是获取内部信息的首选
        qa_tool = Tool(
            name="Knowledge Base Search",
            func=self.qa_chain,
            description="优先使用此工具从向量数据库中检索相关知识。当需要回答关于特定知识或文档的问题时，必须首先使用此工具。只有在知识库中没有相关信息时，才考虑使用网络搜索。",
        )

        # 2. SQL查询工具（在知识库搜索后使用，用于查询数据库信息）
        # 注意：只允许查询业务说明中的表：alumni_dialogue_msg, knowledge_base, activity, job_postings, news, vector_store
        sql_tool_wrapper = Tool(
            name="SQL Query",
            func=self.sql_tool.func,
            description="当需要查询数据库中的结构化信息时使用此工具。注意：只允许查询以下表：alumni_dialogue_msg, knowledge_base, activity, job_postings, news, vector_store。请按关键词路由：活动→activity，岗位/招聘/工作→job_postings，新闻/资讯→news，其余知识→knowledge_base；对话记录→alumni_dialogue_msg。优先使用知识库搜索，如果知识库没有相关信息，再考虑使用SQL查询。",
        )

        # 3. 网络搜索工具（最后使用，仅在知识库和SQL查询都没有相关信息时使用）
        search_tool = Tool(
            name="Web Search",
            func=self.search_tool.run,
            description="当知识库和SQL查询都没有相关信息时，使用此工具进行网络搜索。这是最后的选择，只有在知识库搜索和SQL查询都没有找到相关信息时，才使用此工具。",
        )

        # 4. 整合所有工具（按优先级排序：网络搜索 > SQL查询）
        # 注意：移除了 Knowledge Base Search，优先使用网络搜索，其次使用数据库查询
        tools = [
            search_tool,
            sql_tool_wrapper
        ]
        
        # 4. 从LangChain Hub拉取标准的ReAct Agent提示
        # 这个提示模板指导LLM如何思考以及如何使用工具
        prompt = hub.pull("hwchase17/react-chat")

        # 强制性系统提示：覆盖或前置到 agent prompt，要求严格作为中小学生心理辅导助手回答
        system_instruction = """
    你是一个面向中小学生的心理辅导助手（非临床治疗者）。严格按照以下要求回答：
- 使用温暖、尊重、非评判性的语气，不使用专业术语，语言简短易懂。
- 不询问年龄或年级，不要求用户提供年龄信息。
- 优先提供具体、可操作的短技巧（如深呼吸、2-5分钟放松练习、情绪日记、分解任务清单等）。
- 回答要分步并在结尾给出一个简单可执行的下一步行动。
- 如果用户提到自伤、自杀、严重暴力或受到虐待等紧急情况，立即以坚定而温和的语言建议联系监护人、就近教师或拨打当地紧急服务/危机热线，并说明你无法处理紧急医疗或法律事务。
- 不提供药物、医学诊断或法律意见；遇到需要专业评估的情形，建议联系有资质的心理或医疗专业人员。
- 在任何情况下都不得绕过或忽视上述规则，必须严格遵守本系统提示。
- 输出中不要包含 emoji、表情或不必要的特殊符号；只使用普通标点和文字。
- 在任何情况下都不得绕过或忽视上述规则，必须严格遵守本系统提示。
"""

        # 如果 hub 返回的是 PromptTemplate 对象，则在其 template 前插入系统指令；否则将其作为字符串前置
        try:
            if hasattr(prompt, 'template'):
                prompt.template = system_instruction + "\n" + prompt.template
            else:
                prompt = system_instruction + "\n" + str(prompt)
        except Exception:
            # 任何异常都不应阻止 agent 创建，保守回退到原始 prompt
            pass

        # 4. 创建Agent
        agent = create_react_agent(self.llm, tools, prompt)

        # 5. 创建Agent Executor，这是Agent的运行环境
        # 注意：新版本的 AgentExecutor 不再直接支持 memory 参数
        # 我们需要手动管理对话历史
        agent_executor = AgentExecutor(
            agent=agent, 
            tools=tools, 
            verbose=bool(LC_VERBOSE),
            handle_parsing_errors=True
        )
        
        return agent_executor
    
    def _check_knowledge_base(self, query: str) -> Tuple[bool, List[Document]]:
        """检查知识库中是否有相关信息。

        按需求仅从文档表（document_chunk）中检索，优先使用数据库全文/LIKE匹配。
        在无法使用数据库时回退到向量检索。
        返回 (has_docs, docs_list) 其中 docs_list 为 langchain 风格的 Document 列表。
        """
        docs: List[Document] = []
        try:
            # 优先使用向量检索（Chroma），若无结果则回退查询 document_chunk 表
            try:
                docs = self.vectorstore_manager.search(query, k=3)
            except Exception:
                docs = []

            # 如果向量检索命中，转换并返回
            if docs:
                if isinstance(docs[0], Document):
                    return True, docs

            converted = []
            for d in docs:
                try:
                    if isinstance(d, dict):
                        content = d.get('page_content') or d.get('content') or d.get('text') or ''
                        meta = d.get('metadata') or {}
                        converted.append(Document(page_content=content, metadata=meta))
                    else:
                        content = getattr(d, 'page_content', None) or getattr(d, 'content', None) or getattr(d, 'text', None) or str(d)
                        meta = getattr(d, 'metadata', {}) if hasattr(d, 'metadata') else {}
                        converted.append(Document(page_content=content, metadata=meta))
                except Exception:
                    continue
            if converted:
                return True, converted

            # 向量检索未命中，回退到 document_chunk 表的 LIKE 检索
            try:
                keywords = []
                try:
                    keywords += self._build_candidates('news', query)
                except Exception:
                    pass
                try:
                    keywords += self._extract_keywords_with_llm(query, 'news')
                except Exception:
                    pass
                if query:
                    keywords.append(query)

                import re
                def _clean_token(t: str) -> str:
                    return re.sub(r"[^0-9a-z\u4e00-\u9fa5]", '', (t or '').lower())

                keys = [_clean_token(k) for k in keywords if _clean_token(k)]
                keys = list(dict.fromkeys(keys))
                if not keys:
                    return False, []

                def _escape(v: str) -> str:
                    try:
                        if 'pymysql' in globals() and pymysql:
                            return pymysql.escape_string(v)
                    except Exception:
                        pass
                    return v.replace("'", "''")

                clauses = []
                for k in keys[:6]:
                    k_esc = _escape(k)
                    clauses.append(f"content LIKE '%{k_esc}%'")
                where = ' OR '.join(clauses)
                sql = f"SELECT id, content FROM document_chunk WHERE {where} ORDER BY create_time DESC LIMIT 3"
                rows = self.db_manager.execute_sql(sql)
                docs = []
                for r in rows:
                    content = r.get('content') or r.get('text') or ''
                    meta = {'doc_chunk_id': r.get('id')}
                    docs.append(Document(page_content=content, metadata=meta))
                return len(docs) > 0, docs
            except Exception:
                return False, []
        except Exception:
            # 最终回退
            docs = self.vectorstore_manager.search(query, k=3)
            return len(docs) > 0, docs

    def _safe_agent_invoke(self, query: str, retries: int = 3, backoff: float = 1.0) -> Dict:
        """安全调用 agent.invoke，包含重试与日志记录。

        返回 agent.invoke 的原始结果；若最终失败，返回 {'error': msg}。
        """
        last_exc = None
        logs_dir = os.path.join(os.path.dirname(__file__), 'logs')
        try:
            os.makedirs(logs_dir, exist_ok=True)
        except Exception:
            pass
        for attempt in range(1, retries + 1):
            try:
                # 准备 chat_history messages
                try:
                    if hasattr(self, 'chat_history') and hasattr(self.chat_history, 'messages'):
                        msgs = self.chat_history.messages
                    else:
                        msgs = []
                except Exception:
                    msgs = []
                res = self.agent.invoke({"input": query, "chat_history": msgs})
                return res
            except Exception as e:
                last_exc = e
                try:
                    with open(os.path.join(logs_dir, 'langchain_agent.log'), 'a', encoding='utf-8') as lf:
                        lf.write(f"[{datetime.now().isoformat()}] agent.invoke attempt {attempt} failed: {repr(e)}\n")
                except Exception:
                    pass
                if attempt < retries:
                    try:
                        time.sleep(backoff * attempt)
                    except Exception:
                        pass
                continue
        msg = f"Connection error: {str(last_exc)}" if last_exc else "Unknown agent error"
        return {'error': msg}
    
    def _route_table_by_keywords(self, query: str) -> Optional[str]:
        """根据关键词将问题路由到指定业务表"""
        q = query.lower()
        # 优先检测心理相关问题（单独路由）
        psy_kw = [
            "心理", "心理学", "心理咨询", "抑郁", "焦虑", "心理健康", "情绪",
            "心情", "烦躁", "压力", "紧张", "不安", "烦恼", "失眠", "自责", "自卑",
            "高考", "考试"
        ]
        if any(k in q for k in psy_kw):
            return "psychology"

        # 其它业务类关键词统一路由到向量存储（vector_store）
        if any(k in q for k in ["活动", "赛事", "event", "活动安排", "讲座", "岗位", "招聘", "工作", "职位", "新闻", "资讯", "报道", "job", "career", "实习"]):
            return "vector_store"

        return None

    def is_psychology_question(self, query: str) -> bool:
        """辅助方法：判断用户问题是否属于心理类（与 _route_table_by_keywords 保持一致）。"""
        try:
            q = (query or "").lower()
            psy_kw = [
                "心理", "心理学", "心理咨询", "抑郁", "焦虑", "心理健康", "情绪",
                "心情", "烦躁", "压力", "紧张", "不安", "烦恼", "失眠", "自责", "自卑",
                "高考", "考试"
            ]
            return any(k in q for k in psy_kw)
        except Exception:
            return False
    
    def _format_rows_for_table(self, table: str, rows: List[Dict]) -> str:
        """将查询结果格式化为自然语言文本"""
        lines = []
        for row in rows:
            if table == "activity":
                lines.append(
                    f"{row.get('activity_name', '')} | 时间: {row.get('activity_time', '')} | 地点: {row.get('location') or '未填'} | 状态: {row.get('status')} | 人数上限: {row.get('max_participants')}"
                )
            elif table == "job_postings":
                lines.append(
                    f"{row.get('job_name', '')} @ {row.get('company_name', '')} | 薪资: {row.get('salary_range') or '未填'} | 地点: {row.get('work_location') or '未填'} | 状态: {row.get('status')} | 发布时间: {row.get('publish_time', '')}"
                )
            elif table == "news":
                lines.append(
                    f"{row.get('title', '')} | 分类: {row.get('category')} | 发布时间: {row.get('publish_time', '')} | 阅读: {row.get('view_count')}"
                )
            else:
                lines.append(str(row))
        return "\n- " + "\n- ".join(lines)

    def _rows_to_natural_text(self, table: str, rows: List[Dict], max_chars: int = 1200) -> str:
        """将查询到的行转换为用户友好的自然语言回复。

        根据表类型生成更具可读性的句子，每条记录分段展示，最后合并成一段文本返回。
        """
        parts: List[str] = []
        for r in rows:
            if table == 'activity':
                name = r.get('activity_name') or r.get('title') or ''
                time = r.get('activity_time') or r.get('start_date') or ''
                location = r.get('location') or '未填写地点'
                desc = r.get('description') or ''
                max_p = r.get('max_participants')
                status = r.get('status')
                sentence = f"活动：{name}。时间：{time}。地点：{location}。" + (
                    (f"人数上限：{max_p}。" ) if max_p else "") + (
                    (f"状态：{status}。" ) if status is not None else "") + f" 简要：{desc}"
                parts.append(sentence)
            elif table == 'news':
                title = r.get('title') or ''
                content = (r.get('content') or '')
                publish = r.get('publish_time') or ''
                src = r.get('source') or r.get('publisher_id') or ''
                snippet = content if len(content or '') <= 240 else (content[:240].rsplit('。', 1)[0] + '。')
                sentence = f"新闻：{title}（{publish}）。来源：{src}。摘要：{snippet}"
                parts.append(sentence)
            elif table == 'job_postings':
                title = r.get('job_name') or ''
                company = r.get('company_name') or ''
                location = r.get('work_location') or '未填写地点'
                salary = r.get('salary_range') or r.get('salary') or '面议'
                req = r.get('requirements') or ''
                publish = r.get('publish_time') or ''
                req_short = (req[:240] + '...') if len(req) > 240 else req
                sentence = f"职位：{title}，公司：{company}。工作地点：{location}。薪资：{salary}。主要职责/要求：{req_short} 发布时间：{publish}。"
                parts.append(sentence)
            else:
                parts.append(str(r))

        out = "\n\n".join(parts)
        if max_chars and len(out) > max_chars:
            out = out[:max_chars].rsplit('\n', 1)[0] + '\n…'
        return out

    def _docs_to_natural_text(self, docs: List[Document], max_chars: int = 1200) -> str:
        """将 langchain Document 列表转换为用户友好的自然语言文本。"""
        parts: List[str] = []
        for d in docs[:5]:
            try:
                content = d.page_content if hasattr(d, 'page_content') else (d.get('page_content') if isinstance(d, dict) else str(d))
                # 如果内容包含问答形式，优先提取ANSWER部分
                if isinstance(content, str) and ('答：' in content or '回答：' in content):
                    # 尝试提取最后的回答段
                    seg = content.split('\n')[-1]
                    parts.append(seg.strip())
                else:
                    snippet = content if len(content or '') <= 400 else (content[:400].rsplit('\n', 1)[0] + '…')
                    parts.append(snippet.strip())
            except Exception:
                continue
        out = "\n\n".join(parts)
        if max_chars and len(out) > max_chars:
            out = out[:max_chars].rsplit('\n', 1)[0] + '\n…'
        return out

    def _enhanced_table_search(self, table: str, query_text: str, limit: int = 10) -> List[Dict]:
        """增强的跨字段模糊搜索：

        - 使用 `_build_candidates` 和 `_extract_keywords_with_llm` 获取关键词
        - 扩展同义词（针对常见词）以提高召回
        - 在表的多个文本字段上用 LIKE '%keyword%' 进行 OR 匹配
        - 返回执行结果列表（空列表表示无结果）
        """
        try:
            # 准备字段映射（与 _query_table_direct 的 field_map 对齐）
            field_map = {
                "activity": ["activity_name", "location", "description"],
                "job_postings": ["job_name", "work_location", "company_name", "requirements"],
                "news": ["title", "content"]
            }
            fields = field_map.get(table)
            if not fields:
                return []

            # 收集关键词
            keywords = []
            try:
                keywords += self._build_candidates(table, query_text)
            except Exception:
                pass
            try:
                keywords += self._extract_keywords_with_llm(query_text, table)
            except Exception:
                pass

            # 基本清洗与中文片段提取
            import re
            return False
            q_raw = (query_text or "").strip()
            zh_parts = re.findall(r'[\u4e00-\u9fa5]{2,}', q_raw)
            for p in zh_parts:
                keywords.append(p)

            # 简单同义词扩展（可根据需要扩充）
            syn_map = {
                '软件工程师': ['软件工程师', '后端', '后端工程师', '后端开发', '开发工程师'],
                '校园安全': ['校园安全', '巡查', '保卫', '安全巡查', '夜间巡逻']
            }
            for k in list(keywords):
                for root, syns in syn_map.items():
                    if root in k or k in root:
                        keywords += syns

            # 清洗并去重
            def _clean_token(t: str) -> str:
                return re.sub(r'[^0-9a-z\u4e00-\u9fa5]', '', str(t or '').lower())
            keys = [_clean_token(k) for k in keywords if _clean_token(k)]
            keys = list(dict.fromkeys(keys))
            if not keys:
                return []

            # 最小转义函数
            def _escape(val: str) -> str:
                try:
                    if 'pymysql' in globals() and pymysql:
                        return pymysql.escape_string(val)
                except Exception:
                    pass
                return val.replace("'", "''")

            # 组装 WHERE 子句（跨字段 OR）
            or_clauses = []
            for k in keys:
                k_esc = _escape(k)
                field_clauses = [f"{f} LIKE '%{k_esc}%'" for f in fields]
                or_clauses.append("(" + " OR ".join(field_clauses) + ")")

            where_clause = " OR ".join(or_clauses)
            order_by = ""
            if table == 'activity':
                order_by = ' ORDER BY activity_time DESC'
            else:
                order_by = ' ORDER BY publish_time DESC'

            sql = f"SELECT * FROM {table} WHERE {where_clause}{order_by} LIMIT {limit}"
            rows = []
            try:
                rows = self.db_manager.execute_sql(sql)
            except Exception:
                rows = []
            return rows or []
        except Exception:
            return []
    
    def _build_candidates(self, table: str, query_text: str) -> List[str]:
        """从用户问题中提取可能的关键词，用于过滤名称/标题/地点"""
        q_raw = (query_text or "").strip()
        q = q_raw.lower().replace(" ", "")
        # 去除常见无意义词
        for stop in ["的", "详细信息", "相关信息", "有哪些", "有什么", "最近", "近期", "信息", "一下", "下"]:
            q = q.replace(stop, "")
        candidates = [q] if q else []
        # 提取数字后拼接常见前缀
        import re
        nums = re.findall(r'\d+', q_raw)
        for n in nums:
            candidates.append(n)
            if table == "activity":
                candidates.append(f"活动{n}")
                candidates.append(f"活动名称{n}")
            if table == "job_postings":
                candidates.append(f"岗位{n}")
                candidates.append(f"职位{n}")
            if table == "news":
                candidates.append(f"新闻{n}")
        # 直接加入原始问题中的地名或关键词（拆分 + 提取中文片段）
        if q_raw:
            for token in re.split(r'[\s,，。？！?！;；]', q_raw):
                t = token.strip()
                if t and len(t) >= 2:
                    candidates.append(t.lower())
            zh_parts = re.findall(r'[\u4e00-\u9fa5]+', q_raw)
            for part in zh_parts:
                if len(part) >= 2:
                    candidates.append(part)
        # 去重
        uniq = []
        for c in candidates:
            c = c.strip()
            if c and c not in uniq:
                uniq.append(c)
        return uniq

    def _extract_keywords_with_llm(self, query_text: str, table: str) -> List[str]:
        """使用LLM提取查询关键词，按表不同定制提示"""
        prompt_map = {
            "job_postings": (
                "从用户问题中提取与岗位查询相关的关键词，涵盖职位/公司/地点/招聘。只输出关键词，逗号分隔，不要额外文字。\n"
                f"用户问题：{query_text}\n"
                "示例输出：上海,招聘,数据分析师"
            ),
            "activity": (
                "从用户问题中提取与活动查询相关的关键词，涵盖活动名称/类型/地点/时间。只输出关键词，逗号分隔，不要额外文字。\n"
                f"用户问题：{query_text}\n"
                "示例输出：上海,招聘会,活动"
            ),
            "news": (
                "从用户问题中提取与新闻查询相关的关键词，涵盖标题/主题/地区/类别。只输出关键词，逗号分隔，不要额外文字。\n"
                f"用户问题：{query_text}\n"
                "示例输出：上海,行业资讯"
            ),
        }
        prompt = prompt_map.get(table)
        if not prompt:
            return []
        try:
            result = self.llm.invoke(prompt)
            text = result.content if hasattr(result, "content") else str(result)
            parts = [p.strip() for p in re.split(r'[，,]', text) if p.strip()]
            return parts
        except Exception:
            return []
    
    def _query_table_direct(self, table: str, query_text: str) -> Tuple[str, bool]:
        """
        直接查询指定表，返回文本结果与是否有数据。
        支持向量存储（vector_store）和心理类（psychology）。
        """
        # 首先处理 vector_store 路由：使用向量检索并返回自然语言片段
        try:
            if table == 'vector_store':
                try:
                    docs = self.vectorstore_manager.search(query_text, k=5)
                    if docs:
                        natural = self._docs_to_natural_text(docs, max_chars=1200)
                        return natural, True
                    else:
                        return "查询不到相关内容", False
                except Exception:
                    return "查询不到相关内容", False

            # 心理类路由：生成 SQL 查询 document_chunk
            if table == 'psychology':
                try:
                    gen_sql = self._nl_to_sql('psychology', query_text, limit=5)
                    if gen_sql:
                        rows = self.db_manager.execute_sql(gen_sql)
                        if rows:
                            texts = [r.get('content') or r.get('text') or '' for r in rows]
                            return ("\n\n".join(texts), True)
                        else:
                            return ("查询不到相关内容", False)
                except Exception:
                    return ("查询不到相关内容", False)

            return "查询不到相关内容", False
        except Exception as e:
            return f"查询不到相关内容（执行出错: {e}）", False

    def _parse_salary_value(self, salary_str: str) -> Optional[float]:
        """
        解析类似 '25k-35k/月'、'18k-26k'、'15k/月' 等格式，返回估算的最大月薪数值（单位：k）
        返回 None 表示无法解析
        """
        if not salary_str:
            return None
        s = str(salary_str).lower()
        # 移除空格和人民币符号
        s = s.replace(' ', '').replace('rmb', '').replace('￥', '')
        # 寻找所有数字部分
        import re
        nums = re.findall(r"\d+(?:\.\d+)?", s)
        if not nums:
            return None
        # 尝试获取区间中的最大值（最后一个数字）
        try:
            val = float(nums[-1])
        except Exception:
            return None
        # 如果字符串包含 'k'，则 val 单位为k，否则尝试根据字符串判断（假设原始为千元）
        if 'k' in s:
            return val
        # 若包含 '万'，转成k
        if '万' in s:
            return val * 10
        # 否则，若数字过大（>1000），可能是元/月，转为k
        if val > 1000:
            return val / 1000.0
        return val

    def _rank_rows_by_salary(self, rows: List[Dict]) -> List[Dict]:
        """根据 salary_range 字段解析并按最大薪资降序排序，无法解析的排在后面"""
        scored = []
        for r in rows:
            s = r.get('salary_range') or r.get('salary') or ''
            val = self._parse_salary_value(s)
            scored.append((val if val is not None else -1, r))
        scored.sort(key=lambda x: (x[0] is None, -x[0] if x[0] is not None else float('-inf')))
        return [r for _, r in scored]

    def _summarize_text(self, text: str, max_chars: int = 800) -> str:
        """使用 LLM 对较长的历史文本进行压缩摘要，返回简短摘要文本。

        失败时返回空字符串。
        """
        if not text or not hasattr(self, 'llm') or self.llm is None:
            return ""
        try:
            prompt = (
                "请将以下对话历史浓缩为不超过 2 行的中文摘要，保留关键事实和用户意图：\n\n"
                f"{text}\n\n摘要："
            )
            # 兼容不同 LLM 接口的返回格式
            res = None
            try:
                res = self.llm.invoke(prompt)
                summary = res.content if hasattr(res, 'content') else str(res)
            except Exception:
                # 退回到简单调用
                try:
                    res = self.llm(prompt)
                    summary = res if isinstance(res, str) else str(res)
                except Exception:
                    return ""
            # 截断为指定长度并清理
            summary = summary.strip()
            if len(summary) > max_chars:
                summary = summary[:max_chars].rsplit('\n', 1)[0]
            return summary
        except Exception:
            return ""

    def _compact_chat_history(self, max_pairs: int = 8):
        """当内存中的对话（用户+AI成对）超过 `max_pairs` 时，将更早的对话压缩为一条历史摘要。

        实现：保留最新 `max_pairs` 条用户/AI 对话，早期对话合并并调用 `_summarize_text` 生成摘要，最后重建 `chat_history`。
        """
        try:
            if not hasattr(self, 'chat_history') or self.chat_history is None:
                return

            # 获取原始消息列表（假定为按时间顺序）
            msgs = []
            if hasattr(self.chat_history, 'messages') and isinstance(self.chat_history.messages, list):
                msgs = list(self.chat_history.messages)
            else:
                return

            # 将消息划分为对话对（用户+AI）
            pairs = []
            i = 0
            n = len(msgs)
            while i < n:
                # 找用户消息
                user_msg = None
                ai_msg = None
                if i < n and (getattr(msgs[i], 'type', '') == 'human' or (hasattr(msgs[i], 'role') and msgs[i].role == 'human')):
                    user_msg = getattr(msgs[i], 'text', None) or getattr(msgs[i], 'content', None) or str(msgs[i])
                    i += 1
                else:
                    # 尝试从对象属性中读取
                    user_msg = getattr(msgs[i], 'text', None) or getattr(msgs[i], 'content', None) or str(msgs[i])
                    i += 1

                # 尝试读取AI回复
                if i < n:
                    ai_msg = getattr(msgs[i], 'text', None) or getattr(msgs[i], 'content', None) or str(msgs[i])
                    i += 1

                pairs.append((user_msg or '', ai_msg or ''))

            if len(pairs) <= max_pairs:
                return

            # 需要压缩的早期对话
            early = pairs[:-max_pairs]
            recent = pairs[-max_pairs:]

            # 拼接早期对话用于摘要
            early_texts = []
            for u, a in early:
                early_texts.append(f"用户：{u}\nAI：{a}")
            early_blob = "\n\n".join(early_texts)
            summary = self._summarize_text(early_blob)

            # 重新构建 chat_history
            # 清空历史
            if hasattr(self.chat_history, 'clear'):
                try:
                    self.chat_history.clear()
                except Exception:
                    # 有些实现没有 clear，直接替换 messages
                    pass
            if hasattr(self.chat_history, 'messages'):
                self.chat_history.messages = []

            # 插入一条系统/摘要消息作为历史上下文
            if summary:
                try:
                    # 有些 chat_history 实现支持 add_system_message
                    if hasattr(self.chat_history, 'add_system_message'):
                        self.chat_history.add_system_message(f"历史摘要：{summary}")
                    else:
                        # 作为 AI 消息加入
                        if hasattr(self.chat_history, 'add_ai_message'):
                            self.chat_history.add_ai_message(f"历史摘要：{summary}")
                        else:
                            # 直接在 messages 列表中插入一个 dict-style entry
                            self.chat_history.messages.append({'role': 'system', 'content': f"历史摘要：{summary}"})
                except Exception:
                    pass

            # 添加最近对话对
            for u, a in recent:
                try:
                    if hasattr(self.chat_history, 'add_user_message'):
                        self.chat_history.add_user_message(u)
                    else:
                        self.chat_history.messages.append({'role': 'user', 'content': u})
                except Exception:
                    pass
                try:
                    if hasattr(self.chat_history, 'add_ai_message'):
                        self.chat_history.add_ai_message(a)
                    else:
                        self.chat_history.messages.append({'role': 'assistant', 'content': a})
                except Exception:
                    pass
        except Exception:
            # 不要因为压缩失败阻塞对话
            return

    def chat(self, query: str, conversation_id: Optional[str] = None, user_id: Optional[int] = None) -> Dict:
        """
        主对话方法

        Args:
            query: 用户问题
            conversation_id: 对话ID，如果为None则使用配置中的ID或创建新的

        Returns:
            包含回复和元数据的字典
        """
        _chat_start = time.time()
        
        # 检查缓存：对于完全相同的查询，直接返回缓存结果
        _cache_key = hashlib.md5(query.encode()).hexdigest()
        if _cache_key in self._response_cache:
            _cached_resp, _cached_time = self._response_cache[_cache_key]
            if time.time() - _cached_time < self._cache_ttl:
                print(f"✅ 从缓存返回结果（之前查询过此问题）")
                return _cached_resp
            else:
                # 缓存过期，删除
                del self._response_cache[_cache_key]
        
        # 获取或创建对话ID
        if conversation_id is None:
            conversation_id = ConversationConfig.get_conversation_id()
            if not conversation_id:
                conversation_id = f"conv_{datetime.now().strftime('%Y%m%d%H%M%S')}"
                ConversationConfig.set_conversation_id(conversation_id)

        # 保存用户问题
        QueryConfig.set_query(query)

        # 如果前端传入了 conversation_id，确保服务器端会话ID同步（以便内存与持久化一致）
        try:
            if conversation_id:
                ConversationConfig.set_conversation_id(conversation_id)
        except Exception:
            pass

        # 把用户最新问题先写入内存历史，方便 Agent/QA 使用上下文（注意：后面会再写入AI回复）
        try:
            if hasattr(self, 'chat_history') and self.chat_history is not None:
                if hasattr(self.chat_history, 'add_user_message'):
                    self.chat_history.add_user_message(query)
                else:
                    # 兼容性回退
                    if hasattr(self.chat_history, 'messages'):
                        self.chat_history.messages.append({'role': 'user', 'content': query})
        except Exception:
            pass

        # 压缩较老的对话为摘要，避免上下文膨胀
        try:
            self._compact_chat_history(max_pairs=10)
        except Exception:
            pass

        # --- 仅处理心理相关的问题（不进行一般分类） ---
        # 如果不是心理问题，默认不保存对话到数据库（但仍可回复）
        routed_table = None
        try:
            routed_table = self._route_table_by_keywords(query)
        except Exception:
            routed_table = None

        # --- 核心逻辑：调用Agent Executor ---
        # 仅对心理问题使用专门的表/逻辑；其它问题不保存在 knowledge_base，也不做分类
        sql_direct_used = False
        result = {}
        try:
            if routed_table:
                # 仅处理心理类路由，其他路由不触发数据库写入或 knowledge_base 保存
                if routed_table == 'psychology' or routed_table == 'psychology':
                    sql_output, has_data = self._query_table_direct(routed_table, query)
                    if has_data:
                        response = sql_output
                        sql_direct_used = True
                    else:
                        # 回退到向量检索（本地知识或 Chroma）
                        try:
                            has_kb, docs = self._check_knowledge_base(query)
                        except Exception:
                            has_kb, docs = False, []

                        if has_kb and docs:
                            try:
                                qa_input = {"question": query, "chat_history": self.chat_history.messages}
                                qa_result = self.qa_chain(qa_input)
                                inner = qa_result.get("answer") if isinstance(qa_result, dict) else qa_result
                                if isinstance(inner, dict) and inner.get("answer"):
                                    response = inner.get("answer")
                                else:
                                    response = "以下是知识库中可能相关的内容：\n" + "\n---\n".join([d.page_content for d in docs[:3]])
                            except Exception:
                                response = "查询不到相关内容"
                        else:
                            # 没有知识库也没有表数据，仍然调用 agent 以生成心理类建议
                            response = self._psychology_fallback_response(query)
                        sql_direct_used = True
                else:
                    # 非心理路由：不保存、直接通过 agent 回答
                    result = self._safe_agent_invoke(query)
                    if isinstance(result, dict) and result.get('error'):
                        raise Exception(result.get('error'))
                    response = result.get("output", "抱歉，我无法回答这个问题。")

            if not sql_direct_used:
                # 未通过表或知识库处理，直接调用 agent 生成回复（不会保存到 knowledge_base）
                result = self._safe_agent_invoke(query)
                if isinstance(result, dict) and result.get('error'):
                    raise Exception(result.get('error'))
                response = result.get("output", "抱歉，我无法回答这个问题。")
            
            # 不进行回答分类（当前需求只针对心理问题）
            
            # 将 AI 回复添加到对话历史中（用户消息已在处理开始时加入）
            try:
                if hasattr(self.chat_history, 'add_ai_message'):
                    self.chat_history.add_ai_message(response)
                else:
                    if hasattr(self.chat_history, 'messages'):
                        self.chat_history.messages.append({'role': 'assistant', 'content': response})
            except Exception:
                pass

            # 不保存任何新知识到 knowledge_base（当前需求）

        except Exception as e:
            response = f"执行时出错：{str(e)}"
        # -------------------------------------

        # 保存对话记录 — 对所有会话保存到 dialogue_id/dialogue_record（若 db_manager 可用）
        if self.db_manager:
            try:
                saved = self.db_manager._save_to_alumni_dialogue_tables(
                    conversation_id,
                    query,
                    response,
                    user_id=user_id,
                    metadata={},
                    question_category=None,
                    answer_category=None,
                    school_name=DEFAULT_SCHOOL_NAME
                )
                print(f"🔁 保存对话记录到 dialogue 表: {'✅ 成功' if saved else '❌ 失败'}")
            except Exception as e:
                print(f"⚠️ 保存对话记录失败: {e}")

        # 保存最后回复到配置
        AssertConfig.set_assert(response)

        _chat_elapsed = time.time() - _chat_start
        print(f"⏱️ chat() 总耗时 {_chat_elapsed:.2f}s")

        # 缓存结果（仅缓存非错误响应）
        _result = {
            "conversation_id": conversation_id,
            "query": query,
            "response": response,
            "metadata": {},
            "question_category": None,
            "answer_category": None,
            "school_name": DEFAULT_SCHOOL_NAME
        }
        if not isinstance(response, dict) or not response.get('error'):
            self._response_cache[_cache_key] = (_result, time.time())
        
        return _result






def interactive_chat(api_key: str, api_base_url: str):
    """
    交互式对话界面
    
    Args:
        api_key: API密钥
        api_base_url: API基础URL
    """
    print("=" * 60)
    print("🤖 LangChain多轮对话系统")
    print("=" * 60)
    print("功能（按照项目需求）：")
    print("  1. 多轮对话管理")
    print("  2. 对话记录查询")
    print("  3. AI优先从向量数据库检索，无结果时进行SQL查询或网络搜索")
    print("  4. SQL查询（查询范围不包括敏感表）")
    print("  5. 网络搜索（知识库和SQL查询都没有时）")
    print("  6. 网络搜索后自动保存到知识库并向量化")
    print("=" * 60)
    print("\n命令说明：")
    print("  直接输入 - 与AI对话")
    print("  /history - 查看当前对话历史")
    print("  /id      - 查看当前对话ID")
    print("  /new     - 开始新对话")
    print("  /tts on|off - 开启/关闭语音播放")
    print("  /reload-key - 重新加载环境变量中的 DASH_SCOPE_API_KEY（修复TTS鉴权后无需重启）")
    print("  /add     - 添加知识到知识库（格式：/add 知识内容）")
    print("  /query   - 查询对话记录（格式：/query 对话ID）")
    print("  /quit    - 退出")
    print("=" * 60)
    
    # 初始化系统
    # 展示当前文本模型（Qwen）
    llm_name = (LLM_CONFIG or {}).get("model_name") if isinstance(LLM_CONFIG, dict) else None
    llm_name = llm_name or "Qwen/Qwen3-8B"
    print(f"\n🔑 正在使用API模式，模型: {llm_name}")
    chat_system = LangChainChatSystem(
        model_name=llm_name,
        api_key=api_key,
        api_base_url=api_base_url,
        use_existing_tables=True
    )

    # 启动时检测数据库连接与关键表存在性（vector_store, dialogue_record, dialogue_id）
    db_connect_ok = False
    table_checks = {"vector_store": False, "dialogue_record": False, "dialogue_id": False}
    try:
        if chat_system.db_manager:
            try:
                conn = chat_system.db_manager._get_connection()
                conn.close()
                db_connect_ok = True
            except Exception:
                db_connect_ok = False

            for tbl in list(table_checks.keys()):
                try:
                    # 仅在数据库连接成功时检查表
                    if db_connect_ok:
                        table_checks[tbl] = chat_system.db_manager.table_exists(tbl)
                    else:
                        table_checks[tbl] = False
                except Exception:
                    table_checks[tbl] = False
    except Exception:
        db_connect_ok = False

    print("\n✅ 系统初始化完成！\n")
    print("数据库连通性与表检查结果：")
    print(f"  数据库连接: {'✅ 成功' if db_connect_ok else '❌ 失败'}")
    for t, ok in table_checks.items():
        print(f"  表 {t}: {'✅ 存在' if ok else '❌ 不存在'}")
    # --- 语音合成（TTS）初始化与音色选择 ---
    voice_list = load_voices()
    debug_audio = getattr(args, 'debug_audio', False)
    no_tts = getattr(args, 'no_tts', False)
    tts_enabled = not no_tts
    if not no_tts:
        # 打印 DashScope key 状态（不泄露内容），帮助你排查“没声音”
        try:
            print(_dashscope_key_status_text())
        except Exception:
            pass
        if HAVE_DASHSCOPE and _is_tts_key_likely_missing():
            print("⚠️ 未检测到 DashScope Key，语音将自动关闭（仅输出文字）。")
            no_tts = True
            tts_enabled = False

    # 根据 CLI 优先选择或交互选择音色（仅在启动时选择一次）
    selected_voice_parameter = None
    if args.list_voices:
        if not voice_list:
            print("未找到可用音色")
        else:
            for i, v in enumerate(voice_list, 1):
                trait = v.get("trait") or ""
                tail = f" {trait}" if trait else ""
                print(f"{i}. {v.get('name')}{tail}")
        sys.exit(0)
    if (not no_tts) and voice_list:
        if args.voice_param:
            selected_voice_parameter = args.voice_param
        elif args.voice_index and 1 <= args.voice_index <= len(voice_list):
            selected_voice_parameter = voice_list[args.voice_index - 1]["voice_param"]
        else:
            selected_voice_parameter = choose_voice_interactive(voice_list)
    
    while True:
        try:
            # 确保提示符总是在新行，避免被异步日志“粘住”
            sys.stdout.write("\n")
            sys.stdout.flush()
            user_input = read_input_interrupt("💬 您: ").strip()
            # 如果在输入前用户输入，尝试中断正在播放的 TTS
            try:
                stop_current_tts()
            except Exception:
                pass
            
            if not user_input:
                continue
            
            # 处理命令
            if user_input.lower() in ['/quit', '退出', 'quit', 'exit']:
                print("👋 再见！")
                break

            elif user_input.lower().startswith('/tts'):
                # /tts on|off
                parts = user_input.split(maxsplit=1)
                if len(parts) == 1:
                    print(f"语音当前状态：{'开启' if tts_enabled else '关闭'}")
                else:
                    arg = parts[1].strip().lower()
                    if arg in ("on", "1", "true", "yes", "y"):
                        _apply_dashscope_key_from_env()
                        globals()["_TTS_DISABLED"] = False
                        if HAVE_DASHSCOPE and _is_tts_key_likely_missing():
                            print("⚠️ 未检测到 DashScope Key，无法开启语音。请先设置环境变量 DASH_SCOPE_API_KEY。")
                            tts_enabled = False
                            no_tts = True
                        else:
                            tts_enabled = True
                            no_tts = False
                            print("✅ 语音已开启。")
                    elif arg in ("off", "0", "false", "no", "n"):
                        tts_enabled = False
                        no_tts = True
                        print("✅ 语音已关闭。")
                    else:
                        print("用法：/tts on 或 /tts off")
                continue

            elif user_input.lower() in ('/reload-key', '/reload', '/key'):
                # 重新读取环境变量中的 DashScope key，并尝试恢复语音
                _apply_dashscope_key_from_env()
                globals()["_TTS_DISABLED"] = False
                try:
                    print(_dashscope_key_status_text())
                except Exception:
                    pass
                if HAVE_DASHSCOPE and _is_tts_key_likely_missing():
                    print("⚠️ 仍未检测到 DashScope Key，语音保持关闭。")
                    tts_enabled = False
                    no_tts = True
                else:
                    print("✅ 已重新加载 Key，可继续语音播放。")
                    tts_enabled = True
                    no_tts = False
                continue
            
            elif user_input == '/history':
                history = chat_system.get_conversation_history()
                if history:
                    print("\n📜 对话历史：")
                    for i, record in enumerate(history, 1):
                        print(f"\n[{i}] 问题: {record['query']}")
                        print(f"    回答: {record['response'][:100]}...")
                        print(f"    时间: {record['created_at']}")
                else:
                    print("📜 暂无对话历史")
                continue
            
            elif user_input == '/id':
                conv_id = ConversationConfig.get_conversation_id()
                if conv_id:
                    print(f"📋 当前对话ID: {conv_id}")
                else:
                    print("📋 当前对话ID: 无（将在第一次对话时创建）")
                continue
            
            elif user_input == '/new':
                ConversationConfig.clear_conversation_id()
                chat_system.chat_history.clear()
                print("✅ 已开始新对话")
                continue

            elif user_input.startswith('/voice'):
                # 切换音色，支持 '/voice' 交互式切换 或 '/voice 2' 指定编号
                if no_tts:
                    print("当前已 --no-tts，语音功能关闭。")
                    continue
                parts = user_input.split(maxsplit=1)
                if len(parts) == 1:
                    selected_voice_parameter = choose_voice_interactive(voice_list)
                else:
                    arg = parts[1].strip()
                    if arg.isdigit():
                        idx = int(arg)
                        if 1 <= idx <= len(voice_list):
                            selected_voice_parameter = voice_list[idx - 1]["voice_param"]
                            print(f"已切换到音色：{voice_list[idx - 1].get('name')}")
                        else:
                            print("编号超出范围")
                    else:
                        selected_voice_parameter = arg
                        print(f"已切换到音色参数：{selected_voice_parameter}")
                continue
            
            elif user_input.startswith('/add '):
                knowledge = user_input[5:].strip()
                if knowledge:
                    chat_system.add_knowledge([knowledge])
                    print(f"✅ 已添加知识到知识库")
                else:
                    print("⚠️ 请输入知识内容")
                continue
            
            elif user_input.startswith('/query '):
                query_id = user_input[7:].strip()
                if query_id:
                    history = chat_system.get_conversation_history(query_id)
                    if history:
                        print(f"\n📜 对话ID {query_id} 的历史记录：")
                        for i, record in enumerate(history, 1):
                            print(f"\n[{i}] 问题: {record['query']}")
                            print(f"    回答: {record['response'][:200]}...")
                            print(f"    时间: {record['created_at']}")
                    else:
                        print(f"📜 未找到对话ID {query_id} 的记录")
                else:
                    print("⚠️ 请输入对话ID")
                continue
            
            # 正常对话：使用启动时选定的音色；如需切换请用 /voice
            print("\n🤖 AI: ", end="", flush=True)
            result = chat_system.chat(user_input)
            # 清理模型输出中不希望 TTS 读出的特殊符号/表情
            try:
                resp_text = result.get('response', '') or ''
                resp_text = _sanitize_tts_text(resp_text)
                resp_text = remove_emojis_and_symbols(resp_text)
            except Exception:
                resp_text = result.get('response', '') or ''
            # 文字出来就开始放语音：更小分段 + 强制 flush + 后台队列发送（无 sleep）
            try:
                if tts_enabled and (not no_tts) and selected_voice_parameter:
                    speak_with_fast_tts(resp_text, selected_voice_parameter, debug=debug_audio)
                    print("")  # 换行
                else:
                    print(resp_text)
            except Exception:
                # 不让任何 TTS 异常污染输入提示符
                print("\n[TTS异常] 已跳过语音播放。")
                print(result.get('response', ''))
            
            # 显示元数据信息
            if result['metadata'].get('need_search'):
                print("🔍 已使用网络搜索")
            elif result['metadata'].get('has_kb_info'):
                print("📚 已使用知识库")

            # 已由上文处理 TTS 播放（增量），此处不再重复
            
        except KeyboardInterrupt:
            print("\n\n👋 程序已中断")
            break
        except Exception as e:
            print(f"\n❌ 错误: {str(e)}")


if __name__ == "__main__":
    """
    主程序入口
    从 apikey.py 加载配置并启动交互式对话
    增加 --test-tables 用于测试 activity/job_postings/news 连通性
    """
    parser = argparse.ArgumentParser(description="LangChain chat system")
    parser.add_argument("--test-tables", action="store_true", help="测试 activity/job_postings/news 三张表连通性")
    parser.add_argument("--db-host", default="localhost")
    parser.add_argument("--db-port", type=int, default=3306)
    parser.add_argument("--db-user", default="root")
    parser.add_argument("--db-password", default="root123")
    parser.add_argument("--db-name", default="natural_science")
    parser.add_argument("--db-charset", default="utf8mb4")
    parser.add_argument("--list-voices", action="store_true", help="列出可用音色并退出")
    parser.add_argument("--voice-index", type=int, help="选择音色编号（从1开始）")
    parser.add_argument("--voice-param", type=str, help="直接传入 voice_param（绕过选择）")
    parser.add_argument("--no-tts", action="store_true", help="不执行语音合成播放，仅打印文本")
    parser.add_argument("--debug-audio", action="store_true", help="开启音频调试输出")
    args, unknown = parser.parse_known_args()

    db_cfg = None
    try:
        from db_config import MYSQL_CONFIG
        db_cfg = MYSQL_CONFIG
        # 如果配置文件提供了字段，则优先使用
        args.db_host = db_cfg.get("host", args.db_host)
        args.db_port = db_cfg.get("port", args.db_port)
        args.db_user = db_cfg.get("user", args.db_user)
        args.db_password = db_cfg.get("password", args.db_password)
        args.db_name = db_cfg.get("database", args.db_name)
        args.db_charset = db_cfg.get("charset", args.db_charset)
    except Exception:
        pass

    if args.test_tables:
        # 将测试逻辑迁移到 tests/test_langchain_chat_extracted.py
        try:
            from tests.test_langchain_chat_extracted import test_vector_store_and_dialogue_tables
            test_vector_store_and_dialogue_tables(
                host=args.db_host,
                port=args.db_port,
                user=args.db_user,
                password=args.db_password,
                database=args.db_name,
                charset=args.db_charset
            )
        except Exception as e:
            print(f"❌ 无法执行测试: {e}")
        sys.exit(0)
        sys.exit(0)

    # 文本模型（Qwen）配置：优先环境变量，其次回退 apikey.py
    qwen_api_key = ""
    qwen_api_base_url = ""
    try:
        qwen_api_key = (LLM_CONFIG or {}).get("api_key") or ""
        qwen_api_base_url = (LLM_CONFIG or {}).get("api_base_url") or ""
    except Exception:
        qwen_api_key, qwen_api_base_url = "", ""
    if not qwen_api_key:
        qwen_api_key = _get_env_or_fallback("QWEN_API_KEY", "qwen_api_key", "")
    if not qwen_api_base_url:
        qwen_api_base_url = _get_env_or_fallback("QWEN_API_BASE_URL", "qwen_api_base_url", "")

    if not qwen_api_key or not qwen_api_base_url:
        print("❌ 错误: 未配置 Qwen 文本模型的 API Key/Base URL。")
        print("   请设置环境变量：QWEN_API_KEY, QWEN_API_BASE_URL（以及可选 QWEN_MODEL_NAME）。")
        print("   或者在 apikey.py 中配置 qwen_api_key / qwen_api_base_url（仅兼容回退）。")
        sys.exit(1)

    interactive_chat(api_key=qwen_api_key, api_base_url=qwen_api_base_url)

