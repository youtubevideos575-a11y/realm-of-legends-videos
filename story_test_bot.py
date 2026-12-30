import os
import re
import sys
import json
import math
import time
import signal
import base64
import shutil
import asyncio
import traceback
import subprocess
from concurrent.futures import ThreadPoolExecutor

import requests
import numpy as np
import soundfile as sf
import gdown
import edge_tts
from faster_whisper import WhisperModel
from PIL import Image, ImageDraw, ImageFont
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# ================= CONFIG =================
RUN_START_TS = time.time()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
CF_ACCOUNT_ID = os.environ.get("CF_ACCOUNT_ID", "").strip()
CF_API_TOKEN = os.environ.get("CF_API_TOKEN", "").strip()
TOKEN_JSON_2 = os.environ.get("TOKEN_JSON_2", "").strip()
GLOSSARY_EXTRA_JSON = os.environ.get("GLOSSARY_EXTRA_JSON", "").strip()

UPLOAD_TO_YOUTUBE = os.environ.get("UPLOAD_TO_YOUTUBE", "0").strip() == "1"
INPUT_URL = os.environ.get("INPUT", "").strip()
TARGET_LANG = os.environ.get("LANGUAGE", "en").strip().lower()
SRC_LANG = os.environ.get("SRC_LANG", "zh").strip().lower()

_raw_start_part = os.environ.get("START_PART", "1").strip()
START_PART = max(1, int(_raw_start_part)) if _raw_start_part.isdigit() else 1
MAX_PARTS_PER_RUN = 1  # Har run mein 1 part (safe finish)

PART_MINUTES = max(10, min(120, int(os.environ.get("PART_MINUTES", "30").strip() or "30")))
PART_SEC = PART_MINUTES * 60

MAX_ATEMPO = float(os.environ.get("MAX_ATEMPO", "1.45"))
TTS_CONCURRENCY = max(1, min(6, int(os.environ.get("TTS_CONCURRENCY", "4"))))
TTS_TIMEOUT_SEC = max(10, min(60, int(os.environ.get("TTS_TIMEOUT_SEC", "20"))))
TTS_RETRIES = max(1, min(3, int(os.environ.get("TTS_RETRIES", "2"))))
CMD_TIMEOUT_SEC = max(120, int(os.environ.get("CMD_TIMEOUT_SEC", "1800")))
MAX_RUNTIME_MIN = max(30, int(os.environ.get("MAX_RUNTIME_MIN", "325")))
DEADLINE_TS = RUN_START_TS + MAX_RUNTIME_MIN * 60

USE_SEPARATOR = os.environ.get("USE_SEPARATOR", "1").strip() == "1"
# STRICT RULE: Raw Chinese spoken dialogue is NEVER mixed back in; background exists ONLY when Demucs removes vocals!
# Original singing/music spans are restored smoothly ONLY when KEEP_ORIGINAL_SINGING="1" and Demucs succeeded.
KEEP_ORIG_AUDIO = USE_SEPARATOR
KEEP_ORIGINAL_SINGING = os.environ.get("KEEP_ORIGINAL_SINGING", "1").strip() == "1"
USE_PITCH_GUARD = os.environ.get("USE_PITCH_GUARD", "1").strip() == "1"
USE_INTRO_OUTRO = os.environ.get("USE_INTRO_OUTRO", "0").strip() == "1"
USE_AUTO_DUCKING = os.environ.get("USE_AUTO_DUCKING", "1").strip() == "1"
DEMUCS_MODEL = os.environ.get("DEMUCS_MODEL", "htdemucs").strip()
DEMUCS_CHUNK_SEC = 300  # 5-min chunks: low RAM/disk + live progress + deadline check
BG_VOLUME = float(os.environ.get("BG_VOLUME", "0.45")) if USE_SEPARATOR else 0.0
DUB_VOLUME = float(os.environ.get("DUB_VOLUME", "1.65"))
# Default 1 so raw untranslated Chinese text is NEVER read aloud by Edge-TTS!
SKIP_UNTRANSLATED_TTS = os.environ.get("SKIP_UNTRANSLATED_TTS", "1").strip() == "1"

WORK_DIR = "work_dub"
OUTPUT_DIR = os.path.join(WORK_DIR, "output")

WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL", "small").strip()
WHISPER_BEAM_SIZE = max(1, min(5, int(os.environ.get("WHISPER_BEAM_SIZE", "5"))))
# Default 1: word_timestamps=True locks dialogue to exact mouth movement / scene!
WORD_TIMESTAMPS = os.environ.get("WORD_TIMESTAMPS", "1").strip() == "1"
WHISPER_MODEL = None
DETECTED_SRC_LANG = "zh" if SRC_LANG == "zh" else "auto"

VOICE_MAP = {
    "en": "en-US-ChristopherNeural",
    "hi": "hi-IN-MadhurNeural",
}
VOICE = VOICE_MAP.get(TARGET_LANG, "en-US-ChristopherNeural")

# Multi-voice role casting (female/male/elder/young/narrator)
VOICE_CAST = {
    "en": {
        "male_lead":    os.environ.get("VOICE_EN_MALE_LEAD", "en-US-AndrewNeural"),
        "male_other":   os.environ.get("VOICE_EN_MALE_OTHER", "en-US-BrianNeural"),
        "male_elder":   os.environ.get("VOICE_EN_MALE_ELDER", "en-US-ChristopherNeural"),
        "female_lead":  os.environ.get("VOICE_EN_FEMALE_LEAD", "en-US-AvaNeural"),
        "female_other": os.environ.get("VOICE_EN_FEMALE_OTHER", "en-US-AriaNeural"),
        "female_young": os.environ.get("VOICE_EN_FEMALE_YOUNG", "en-US-EmmaNeural"),
        "narrator":     os.environ.get("VOICE_EN_NARRATOR", "en-US-GuyNeural"),
    },
    "hi": {
        "male_lead":    os.environ.get("VOICE_HI_MALE_LEAD", "hi-IN-MadhurNeural"),
        "male_other":   os.environ.get("VOICE_HI_MALE_OTHER", "hi-IN-MadhurNeural"),
        "male_elder":   os.environ.get("VOICE_HI_MALE_ELDER", "hi-IN-MadhurNeural"),
        "female_lead":  os.environ.get("VOICE_HI_FEMALE_LEAD", "hi-IN-SwaraNeural"),
        "female_other": os.environ.get("VOICE_HI_FEMALE_OTHER", "hi-IN-SwaraNeural"),
        "female_young": os.environ.get("VOICE_HI_FEMALE_YOUNG", "hi-IN-SwaraNeural"),
        "narrator":     os.environ.get("VOICE_HI_NARRATOR", "hi-IN-MadhurNeural"),
    },
}
ROLE_PROSODY = {
    "male_lead":    ("+0%", "+0Hz"),
    "male_other":   ("+2%", "-4Hz"),
    "male_elder":   ("-4%", "-14Hz"),
    "female_lead":  ("+0%", "+0Hz"),
    "female_other": ("+2%", "+5Hz"),
    "female_young": ("+3%", "+14Hz"),
    "narrator":     ("+0%", "-2Hz"),
}
VALID_ROLES = set(VOICE_CAST["en"].keys())

_env_gemini_models = os.environ.get("GEMINI_MODELS", "gemini-2.5-flash,gemini-2.5-flash-lite").strip()
GEMINI_MODELS = [m.strip() for m in _env_gemini_models.split(",") if m.strip()]

# Fast Batch & Circuit-Breaker Config (prevents 429 & hang loops)
TRANSLATE_BATCH_SIZE = max(10, min(40, int(os.environ.get("TRANSLATE_BATCH_SIZE", "30"))))
TRANSLATE_LINE_RETRIES = max(1, min(2, int(os.environ.get("TRANSLATE_LINE_RETRIES", "1"))))
MAX_SINGLE_AI_PER_BATCH = 6
AI_TIMEOUT_SEC = 35
FALLBACK_TIMEOUT_SEC = 12

PROVIDER_STATE = {
    "gemini": {"cooldown_until": 0.0, "consec_429": 0, "consec_err": 0, "circuit_open": False, "last_error": ""},
    "groq": {"cooldown_until": 0.0, "consec_429": 0, "consec_err": 0, "circuit_open": False, "last_error": ""},
    "openrouter": {"cooldown_until": 0.0, "consec_429": 0, "consec_err": 0, "circuit_open": False, "last_error": ""},
    "cloudflare": {"cooldown_until": 0.0, "consec_429": 0, "consec_err": 0, "circuit_open": False, "last_error": ""},
    "google_tx": {"cooldown_until": 0.0, "consec_429": 0, "consec_err": 0, "circuit_open": False, "last_error": ""},
    "mymemory": {"cooldown_until": 0.0, "consec_429": 0, "consec_err": 0, "circuit_open": False, "last_error": ""},
}
TRANSLATION_CACHE = {}
QA_STATS = {"number_mismatches": 0, "singing_spans": 0, "role_pitch_overrides": 0}

RUN_STATUS = {"stage": "init", "detail": ""}

# Optional Intro/Outro copy (off by default via USE_INTRO_OUTRO="0")
FIXED_INTRO_TITLE = "AI DUBBED DISCLAIMER"
FIXED_INTRO_SUB = "Like, Subscribe & Comment your feedback\nif any improvement is needed!"
FIXED_INTRO_VOICE_EN = (
    "This video is AI dubbed. Please like, subscribe, and leave a comment "
    "if any improvement can be made."
)
FIXED_INTRO_VOICE_HI = (
    "यह वीडियो एआई से डब किया गया है। कृपया लाइक और सब्सक्राइब करें, "
    "और कमेंट में बताएं कि इसमें और क्या बेहतर किया जा सकता है।"
)

FIXED_OUTRO_TITLE = "THANKS FOR WATCHING"
FIXED_OUTRO_SUB = "Like, Subscribe & Comment\nyour suggestions for improvements!"
FIXED_OUTRO_VOICE_EN = (
    "Thanks for watching. Like, subscribe, and leave a comment "
    "with any improvements."
)
FIXED_OUTRO_VOICE_HI = (
    "देखने के लिए शुक्रिया। लाइक और सब्सक्राइब करें और कमेंट में अपने सुझाव लिखें।"
)

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
PURE_NUM_RE = re.compile(r"^[\d\s.,!?:;\-]+$")
SPEAKABLE_RE = re.compile(r"[a-zA-Z0-9\u0900-\u097F]")
GLOSSARY_KEYWORDS = (
    "长老", "宗", "门", "派", "家", "师", "叔", "哥", "姐", "弟", "妹",
    "小", "老", "坊", "殿", "房", "院", "丹", "草", "佩", "气", "管事",
    "化名", "毒", "机油", "煤气", "减压",
    "公主", "皇上", "皇后", "太后", "母后", "父王", "王爷", "本王",
    "公子", "少爷", "小姐", "丫鬟", "陛下", "娘娘", "万", "亿", "两",
)

# Chinese large-number consistency validator (catches 十万=100,000 becoming 10,000, 一万五千=15,000, etc.)
_CN_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000}
CN_LARGE_NUM_RE = re.compile(r"([零〇一二两三四五六七八九十百千万亿\d\.]+[万亿][零〇一二两三四五六七八九十百千万亿\d\.]*)")
_EN_SCALE = {"k": 1_000, "thousand": 1_000, "m": 1_000_000, "million": 1_000_000, "b": 1_000_000_000, "billion": 1_000_000_000}
_EN_WORD_NUM = {
    "a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15,
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}


def parse_cn_number(s):
    s = (s or "").strip()
    if not s:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return float(s)
    m_dec = re.fullmatch(r"(\d+(?:\.\d+)?)(万|亿)", s)
    if m_dec:
        return float(m_dec.group(1)) * (10_000.0 if m_dec.group(2) == "万" else 100_000_000.0)
    total = section = num = 0
    seen = False
    for ch in s:
        if ch in _CN_DIGIT:
            num = _CN_DIGIT[ch]
            seen = True
        elif ch in _CN_UNIT:
            u = _CN_UNIT[ch]
            if num == 0 and (not seen or ch == "十"):
                num = 1
            section += num * u
            num = 0
            seen = True
        elif ch == "万":
            section = (section + num) if (section or num) else 1
            total += section * 10_000
            section = num = 0
            seen = True
        elif ch == "亿":
            section = (section + num) if (section or num) else 1
            total += section * 100_000_000
            section = num = 0
            seen = True
        else:
            return None
    return float(total + section + num) if seen else None


def extract_large_en_numbers(text):
    vals = []
    t = (text or "").lower().replace(",", "")
    for m in re.finditer(r"\b(\d+(?:\.\d+)?)\s*(k|m|b|billion|million|thousand)?\b", t):
        v = float(m.group(1))
        mult = _EN_SCALE.get(m.group(2) or "", 1)
        if v * mult >= 1000:
            vals.append(v * mult)
    for m in re.finditer(
        r"\b(?:(a|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|"
        r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)\s+)?(hundred\s+)?"
        r"(thousand|million|billion)\b",
        t,
    ):
        w_num, has_hundred, scale_w = m.group(1), m.group(2), m.group(3)
        if not w_num and not has_hundred:
            continue
        base = _EN_WORD_NUM[w_num] if w_num else 1
        if has_hundred:
            base *= 100
        vals.append(float(base * _EN_SCALE[scale_w]))
    return vals


def check_number_consistency(src_zh, trans_text):
    if TARGET_LANG != "en":
        return ""
    for m in CN_LARGE_NUM_RE.finditer(src_zh or ""):
        raw = m.group(1).rstrip(".")
        if raw.endswith("两"):
            raw = raw[:-1]
        expected = parse_cn_number(raw)
        if expected and expected >= 10_000:
            found = extract_large_en_numbers(trans_text)
            if not found:
                return f"Missing {raw} ({expected:,.0f})"
            if not any(abs(x - expected) / max(expected, 1.0) < 0.05 for x in found):
                return f"Mismatch {raw} (expected {expected:,.0f}, got {found})"
    return ""


def set_status(stage, detail=""):
    RUN_STATUS["stage"] = stage
    RUN_STATUS["detail"] = detail


def check_deadline(stage_label=""):
    if time.time() >= DEADLINE_TS:
        elapsed = (time.time() - RUN_START_TS) / 60.0
        raise TimeoutError(
            f"Soft time limit reached ({elapsed:.1f}/{MAX_RUNTIME_MIN} min) during "
            f"{stage_label or RUN_STATUS['stage']}. Saved checkpoints uploaded to Artifacts."
        )


def has_cjk(text):
    return bool(CJK_RE.search(text or ""))


def _norm_text(s):
    return re.sub(r"[^a-z0-9\u0900-\u097f\u3400-\u4dbf\u4e00-\u9fff]+", "", (s or "").lower()).strip()


def max_words_for_dur(dur):
    rate = 2.6 if TARGET_LANG == "en" else 2.3
    return max(2, int(round(max(0.5, float(dur)) * rate)))


def _parse_retry_after(resp):
    try:
        ra = (resp.headers.get("Retry-After") or "").strip()
        if ra.isdigit():
            return min(float(ra), 45.0)
    except Exception:
        pass
    return 0.0


def _provider_has_credentials(name):
    if name == "gemini":
        return bool(GEMINI_API_KEY)
    if name == "groq":
        return bool(GROQ_API_KEY)
    if name == "openrouter":
        return bool(OPENROUTER_API_KEY)
    if name == "cloudflare":
        return bool(CF_ACCOUNT_ID and CF_API_TOKEN)
    if name in ("google_tx", "mymemory"):
        return True
    return False


def _provider_ready(name):
    if not _provider_has_credentials(name):
        return False
    st = PROVIDER_STATE[name]
    return (not st["circuit_open"]) and (time.time() >= st["cooldown_until"])


def _mark_provider_ok(name):
    st = PROVIDER_STATE[name]
    st["consec_429"] = 0
    st["consec_err"] = 0


def _mark_provider_fail(name, err_msg, status_code=None, retry_after=0.0):
    st = PROVIDER_STATE[name]
    st["last_error"] = err_msg

    if status_code in (401, 403):
        st["circuit_open"] = True
        print(f"[Circuit Open] {name}: {err_msg} (check API key/permissions)")
        return
    if status_code == 404 and name != "google_tx":
        st["circuit_open"] = True
        print(f"[Circuit Open] {name}: {err_msg} (endpoint/model not found)")
        return

    if status_code == 429:
        st["consec_429"] += 1
        max_429 = 2
        if st["consec_429"] >= max_429:
            st["circuit_open"] = True
            print(f"[Circuit Open] {name}: Repeated HTTP 429 ({err_msg}). Disabling for rest of run.")
            return
        cool = max(12.0 * st["consec_429"], min(retry_after, 45.0))
        st["cooldown_until"] = time.time() + cool
        print(f"[Cooldown] {name}: HTTP 429 -> pausing {int(cool)}s ({st['consec_429']}/{max_429})")
        return

    st["consec_err"] += 1
    if st["consec_err"] >= 3:
        st["circuit_open"] = True
        print(f"[Circuit Open] {name}: Repeated errors ({err_msg}). Disabling for rest of run.")
        return
    st["cooldown_until"] = time.time() + 8.0
    print(f"[Cooldown] {name}: {err_msg} -> pausing 8s ({st['consec_err']}/3)")


def any_ai_ready():
    return any(_provider_ready(p) for p in ("gemini", "groq", "openrouter", "cloudflare"))


def gemini_available():
    return _provider_ready("gemini")


def save_failure_diagnostics(stage, exc, detail=""):
    os.makedirs(WORK_DIR, exist_ok=True)
    tb = traceback.format_exc()
    elapsed_min = (time.time() - RUN_START_TS) / 60.0
    report = {
        "stage": stage,
        "detail": detail or RUN_STATUS.get("detail", ""),
        "elapsed_minutes": round(elapsed_min, 2),
        "target_lang": TARGET_LANG,
        "src_lang": SRC_LANG,
        "whisper_model": WHISPER_MODEL_SIZE,
        "whisper_beam_size": WHISPER_BEAM_SIZE,
        "word_timestamps": WORD_TIMESTAMPS,
        "part_minutes": PART_MINUTES,
        "start_part": START_PART,
        "use_separator": USE_SEPARATOR,
        "keep_orig_audio": KEEP_ORIG_AUDIO,
        "keep_original_singing": KEEP_ORIGINAL_SINGING,
        "use_pitch_guard": USE_PITCH_GUARD,
        "skip_untranslated_tts": SKIP_UNTRANSLATED_TTS,
        "qa_stats": QA_STATS,
        "provider_state": PROVIDER_STATE,
        "error": str(exc),
        "traceback_tail": tb[-3500:],
    }
    report_path = os.path.join(WORK_DIR, "failure_report.json")
    summary_path = os.path.join(WORK_DIR, "failure_summary.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"Stage: {stage} ({report['detail']})\n")
        f.write(f"Elapsed: {elapsed_min:.1f} min / limit {MAX_RUNTIME_MIN} min\n")
        f.write(f"Part: {START_PART} ({PART_MINUTES} min) | Src: {SRC_LANG} -> Target: {TARGET_LANG}\n")
        f.write(
            f"Whisper: {WHISPER_MODEL_SIZE} (beam={WHISPER_BEAM_SIZE}, word_ts={WORD_TIMESTAMPS}) | "
            f"Separator: {USE_SEPARATOR} | PitchGuard: {USE_PITCH_GUARD} | "
            f"KeepSinging: {KEEP_ORIGINAL_SINGING} | SkipUntranslated: {SKIP_UNTRANSLATED_TTS}\n"
        )
        f.write(f"QA Stats: {json.dumps(QA_STATS, ensure_ascii=False)}\n")
        f.write(f"Provider State: {json.dumps(PROVIDER_STATE, ensure_ascii=False)}\n")
        f.write(f"Error: {exc}\n\n")
        f.write(tb[-2500:])


def _handle_termination_signal(signum, _frame):
    save_failure_diagnostics(
        RUN_STATUS.get("stage", "unknown"),
        RuntimeError(f"Terminated by Signal {signum} (cancelled or timeout reached)."),
        detail=RUN_STATUS.get("detail", ""),
    )
    sys.exit(128 + signum)


def run_cmd(cmd, timeout=CMD_TIMEOUT_SEC):
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Command timed out after {timeout}s: {' '.join(cmd[:6])}...")
    if res.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{res.stderr[-1500:]}")
    return res.stdout


def get_duration(file_path):
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]
    return float(run_cmd(cmd, timeout=60).strip())


def get_stream_start_time(file_path, stream_sel):
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", stream_sel,
        "-show_entries", "stream=start_time",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]
    try:
        lines = [ln.strip() for ln in run_cmd(cmd, timeout=30).splitlines() if ln.strip()]
        if lines and lines[0].upper() != "N/A":
            return float(lines[0])
    except Exception:
        pass
    return 0.0


def get_stream_duration(file_path, stream_sel):
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", stream_sel,
        "-show_entries", "stream=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]
    try:
        lines = [ln.strip() for ln in run_cmd(cmd, timeout=30).splitlines() if ln.strip()]
        if lines and lines[0].upper() != "N/A":
            d = float(lines[0])
            if d > 0.1:
                return d
    except Exception:
        pass
    return 0.0


def has_audio_stream(video_path):
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a",
        "-show_entries", "stream=index",
        "-of", "csv=p=0",
        video_path,
    ]
    try:
        return bool(run_cmd(cmd, timeout=30).strip())
    except Exception:
        return False


def build_sync_audio_filter(av_offset, target_dur, sr=44100, channels=2):
    """Align extracted audio sample 0 strictly to video frame 0 (eliminates -c copy PTS drift)."""
    ch_layout = "mono" if channels == 1 else "stereo"
    parts = [f"aresample={sr}:async=1", f"aformat=channel_layouts={ch_layout}"]
    if av_offset > 0.015:
        delay_ms = int(round(av_offset * 1000.0))
        parts.append(f"adelay={delay_ms}:all=1")
    elif av_offset < -0.015:
        parts.append(f"atrim=start={-av_offset:.4f},asetpts=PTS-STARTPTS")
    if target_dur and target_dur > 0.1:
        parts.append(f"apad=whole_dur={target_dur:.4f},atrim=0:{target_dur:.4f},asetpts=PTS-STARTPTS")
    return ",".join(parts)


def separate_audio_with_demucs(part_mp4, part_dir, av_offset=0.0, target_dur=0.0):
    """Split audio into clean BGM/Fighting (no_vocals) + pure Chinese speech (vocals).

    Returns (bg_instrumental_wav, vocals_16k_wav, vocals_44k_wav).
    vocals_44k_wav is kept only when KEEP_ORIGINAL_SINGING=1 so singing spans
    can be smoothly restored without leaking spoken Chinese dialogue.
    Uses direct Python Demucs API (loads model ONCE, bypasses torchaudio codec issues)
    with CLI fallback.
    """
    chunk_dir = os.path.join(part_dir, "demucs_chunks")
    if os.path.exists(chunk_dir):
        shutil.rmtree(chunk_dir, ignore_errors=True)
    os.makedirs(chunk_dir, exist_ok=True)
    chunk_pattern = os.path.join(chunk_dir, "in_%03d.wav")

    sync_af = build_sync_audio_filter(av_offset, target_dur, sr=44100, channels=2)
    print(
        f"Extracting video-synced audio (av_offset={av_offset:+.3f}s) into "
        f"{DEMUCS_CHUNK_SEC // 60}-min chunks for Demucs..."
    )
    run_cmd([
        "ffmpeg", "-y", "-i", part_mp4,
        "-vn", "-af", sync_af,
        "-ac", "2", "-ar", "44100",
        "-f", "segment", "-segment_time", str(DEMUCS_CHUNK_SEC),
        "-reset_timestamps", "1",
        chunk_pattern,
    ], timeout=300)

    chunks = sorted(
        os.path.join(chunk_dir, f) for f in os.listdir(chunk_dir)
        if f.startswith("in_") and f.endswith(".wav")
    )
    if not chunks:
        raise RuntimeError("No audio chunks produced for Demucs.")

    clean_bg_wav = os.path.join(part_dir, "bg_instrumental.wav")
    voc_44k_wav = os.path.join(part_dir, "orig_vocals_44k.wav")
    voc_16k_wav = os.path.join(part_dir, "orig_vocals_16k.wav")

    jobs = max(1, os.cpu_count() or 2)
    use_python_api = False
    model = None
    torch_mod = None
    apply_model_fn = None
    v_idx = None

    try:
        import torch as _torch
        from demucs.pretrained import get_model as _get_model
        from demucs.apply import apply_model as _apply_model

        _torch.set_num_threads(jobs)
        print(f"[Demucs] Loading {DEMUCS_MODEL} ONCE in Python (CPU threads={jobs}, overlap=0.1)...")
        model = _get_model(DEMUCS_MODEL)
        model.cpu()
        model.eval()
        v_idx = model.sources.index("vocals")
        torch_mod = _torch
        apply_model_fn = _apply_model
        use_python_api = True
    except Exception as e:
        print(f"[Demucs API Warning] Falling back to Demucs CLI ({e})")

    try:
        with (
            sf.SoundFile(clean_bg_wav, mode="w", samplerate=44100, channels=2, subtype="PCM_16") as bg_out,
            sf.SoundFile(voc_44k_wav, mode="w", samplerate=44100, channels=1, subtype="PCM_16") as voc_out,
        ):
            for idx, ch_wav in enumerate(chunks, 1):
                check_deadline(f"demucs chunk {idx}/{len(chunks)}")
                set_status("demucs", f"chunk {idx}/{len(chunks)}")
                t0 = time.time()

                if use_python_api:
                    print(f"[Demucs] Separating chunk {idx}/{len(chunks)} (removes Chinese voices, keeps fighting/BGM)...")
                    audio, _sr = sf.read(ch_wav, dtype="float32", always_2d=True)
                    if audio.shape[1] == 1:
                        audio = np.repeat(audio, 2, axis=1)
                    elif audio.shape[1] > 2:
                        audio = audio[:, :2]
                    orig_samples = audio.shape[0]
                    wav_t = torch_mod.from_numpy(np.ascontiguousarray(audio.T, dtype=np.float32))
                    ref = wav_t.mean(0)
                    ref_mean = ref.mean()
                    ref_std = ref.std().clamp(min=1e-8)
                    wav_in = ((wav_t - ref_mean) / ref_std).unsqueeze(0)

                    with torch_mod.no_grad():
                        sources = apply_model_fn(
                            model,
                            wav_in,
                            device="cpu",
                            shifts=0,
                            split=True,
                            overlap=0.1,
                            progress=False,
                        )[0]
                    sources = sources * ref_std + (ref_mean / sources.shape[0])
                    voc_t = sources[v_idx]
                    no_voc_t = sources.sum(dim=0) - voc_t

                    no_voc_np = np.clip(no_voc_t.cpu().numpy().T[:orig_samples], -0.99, 0.99)
                    voc_mono_np = np.clip(voc_t.mean(dim=0).cpu().numpy()[:orig_samples], -0.99, 0.99)
                    bg_out.write(no_voc_np)
                    voc_out.write(voc_mono_np)
                else:
                    sep_out = os.path.join(chunk_dir, f"sep_{idx:03d}")
                    os.makedirs(sep_out, exist_ok=True)
                    print(f"[Demucs CLI] Separating chunk {idx}/{len(chunks)} (threads={jobs}, shifts=0, overlap=0.1)...")
                    run_cmd([
                        "demucs",
                        "-n", DEMUCS_MODEL,
                        "--two-stems", "vocals",
                        "--shifts", "0",
                        "--overlap", "0.1",
                        "-j", str(jobs),
                        "-o", sep_out,
                        ch_wav,
                    ], timeout=1500)

                    no_voc_path, voc_path = "", ""
                    for root, _, files in os.walk(sep_out):
                        if "no_vocals.wav" in files:
                            no_voc_path = os.path.join(root, "no_vocals.wav")
                        if "vocals.wav" in files:
                            voc_path = os.path.join(root, "vocals.wav")
                    if not no_voc_path or not voc_path:
                        raise RuntimeError(f"Demucs stems missing for chunk {idx}.")

                    no_voc_np, _ = sf.read(no_voc_path, dtype="float32", always_2d=True)
                    voc_np, _ = sf.read(voc_path, dtype="float32", always_2d=True)
                    bg_out.write(np.clip(no_voc_np[:, :2], -0.99, 0.99))
                    voc_out.write(np.clip(voc_np.mean(axis=1), -0.99, 0.99))
                    shutil.rmtree(sep_out, ignore_errors=True)

                if os.path.exists(ch_wav):
                    os.remove(ch_wav)
                print(f"[Demucs] Chunk {idx}/{len(chunks)} done in {(time.time() - t0) / 60:.1f} min")
    finally:
        shutil.rmtree(chunk_dir, ignore_errors=True)

    run_cmd([
        "ffmpeg", "-y", "-i", voc_44k_wav,
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        voc_16k_wav,
    ], timeout=180)
    if not KEEP_ORIGINAL_SINGING and os.path.exists(voc_44k_wav):
        os.remove(voc_44k_wav)
        voc_44k_wav = ""
    return clean_bg_wav, voc_16k_wav, voc_44k_wav


# ================= PITCH GUARD & SINGING DETECTION =================
def estimate_pitch_hz(audio_16k, sr, start_s, end_s):
    i0 = max(0, int(start_s * sr))
    i1 = min(len(audio_16k), int(end_s * sr))
    if i1 - i0 < int(sr * 0.2):
        return None
    seg = audio_16k[i0:i1]
    win_len = int(0.04 * sr)
    hop = int(0.02 * sr)
    min_lag = max(1, int(sr / 360.0))
    max_lag = int(sr / 75.0)
    f0s = []
    for p in range(0, len(seg) - win_len, hop):
        frame = seg[p:p + win_len]
        if float(np.sqrt(np.mean(frame * frame))) < 0.015:
            continue
        frame = frame - np.mean(frame)
        corr = np.correlate(frame, frame, mode="full")[win_len - 1:]
        if corr[0] <= 1e-8 or max_lag >= len(corr):
            continue
        peak_idx = int(np.argmax(corr[min_lag:max_lag])) + min_lag
        if corr[peak_idx] / corr[0] > 0.45:
            f0s.append(sr / float(peak_idx))
    return float(np.median(f0s)) if len(f0s) >= 3 else None


def attach_pitch_hints(segments, vocals_16k_wav):
    if not USE_PITCH_GUARD or not segments or not vocals_16k_wav or not os.path.exists(vocals_16k_wav):
        return segments
    try:
        audio, sr = sf.read(vocals_16k_wav, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        tagged = 0
        for s in segments:
            f0 = estimate_pitch_hz(audio, sr, float(s["start"]), float(s["end"]))
            s["f0"] = round(f0, 1) if f0 is not None else None
            if f0 is None:
                s["pitch_hint"] = "unknown"
            elif f0 >= 190.0:
                s["pitch_hint"] = f"likely_female ({f0:.0f}Hz)"
                tagged += 1
            elif f0 <= 150.0:
                s["pitch_hint"] = f"likely_male ({f0:.0f}Hz)"
                tagged += 1
            else:
                s["pitch_hint"] = f"ambiguous ({f0:.0f}Hz)"
        print(f"[Pitch Guard] Estimated F0 hints for {tagged}/{len(segments)} clear-pitch lines.")
    except Exception as e:
        print(f"[Pitch Guard Warning] Skipped ({e})")
    return segments


def reconcile_role_with_pitch(role, f0):
    role_clean = str(role or "").strip()
    has_ai_role = role_clean in VALID_ROLES
    if not has_ai_role:
        if USE_PITCH_GUARD and f0 is not None and f0 >= 185.0:
            role_clean = "female_lead"
        else:
            role_clean = "male_lead"
    if not USE_PITCH_GUARD or f0 is None:
        return role_clean
    if role_clean.startswith("male") and f0 >= 220.0:
        QA_STATS["role_pitch_overrides"] += 1
        return "female_other" if role_clean == "male_other" else "female_lead"
    if role_clean.startswith("female") and 75.0 <= f0 <= 140.0:
        QA_STATS["role_pitch_overrides"] += 1
        return "male_other" if role_clean == "female_other" else "male_lead"
    return role_clean


def detect_untranscribed_singing_gaps(vocals_16k_wav, segments, total_dur, min_gap_sec=7.0):
    if not KEEP_ORIGINAL_SINGING or not vocals_16k_wav or not os.path.exists(vocals_16k_wav):
        return []
    try:
        audio, sr = sf.read(vocals_16k_wav, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        gaps = []
        cur = 0.0
        for s in sorted(segments, key=lambda x: x["start"]):
            if float(s["start"]) - cur >= min_gap_sec:
                gaps.append((cur, float(s["start"])))
            cur = max(cur, float(s["end"]))
        if total_dur - cur >= min_gap_sec:
            gaps.append((cur, total_dur))

        spans = []
        for g0, g1 in gaps:
            a, b = int(g0 * sr), min(len(audio), int(g1 * sr))
            if b - a < sr:
                continue
            chunk = audio[a:b]
            step = max(1, sr // 2)
            n_f = len(chunk) // step
            if n_f < 8:
                continue
            rms = np.array([float(np.sqrt(np.mean(chunk[i * step:(i + 1) * step] ** 2))) for i in range(n_f)])
            active_ratio = float(np.mean(rms > 0.028))
            if active_ratio >= 0.50:
                spans.append((round(g0, 2), round(g1, 2)))
                print(f"[Singing Guard] Detected singing/vocal gap {g0:.1f}s -> {g1:.1f}s (active={active_ratio:.0%}) — keeping original song!")
        return spans
    except Exception as e:
        print(f"[Singing Guard Warning] Skipped ({e})")
        return []


def merge_time_spans(spans, merge_gap=0.5):
    valid = sorted([(max(0.0, float(a)), float(b)) for a, b in (spans or []) if float(b) > float(a) + 0.1])
    if not valid:
        return []
    merged = [valid[0]]
    for a, b in valid[1:]:
        pa, pb = merged[-1]
        if a <= pb + merge_gap:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def blend_singing_spans_into_mix(mixed_wav, bg_wav, voc_44k_wav, singing_spans, fade_sec=0.40):
    """Stream-blend original song audio (bg + voc_44k) smoothly over singing spans ONLY."""
    spans = merge_time_spans(singing_spans)
    if not spans or not os.path.exists(mixed_wav) or not os.path.exists(bg_wav) or not os.path.exists(voc_44k_wav):
        return False

    tmp_out = mixed_wav + ".sing.wav"
    chunk_frames = 44100 * 10  # 10s chunks -> tiny RAM footprint!
    with (
        sf.SoundFile(mixed_wav, "r") as f_mix,
        sf.SoundFile(bg_wav, "r") as f_bg,
        sf.SoundFile(voc_44k_wav, "r") as f_voc,
        sf.SoundFile(tmp_out, "w", samplerate=f_mix.samplerate, channels=2, subtype="PCM_16") as f_out,
    ):
        sr = f_mix.samplerate
        pos = 0
        while True:
            mix_blk = f_mix.read(chunk_frames, dtype="float32", always_2d=True)
            if len(mix_blk) == 0:
                break
            n = len(mix_blk)
            t0 = pos / float(sr)
            t1 = (pos + n) / float(sr)

            bg_blk = f_bg.read(n, dtype="float32", always_2d=True)
            voc_blk = f_voc.read(n, dtype="float32", always_2d=True)

            active = [(sa, sb) for sa, sb in spans if (sa - fade_sec) < t1 and (sb + fade_sec) > t0]
            if not active:
                f_out.write(mix_blk[:, :2])
                pos += n
                continue

            if len(bg_blk) < n:
                bg_blk = np.pad(bg_blk, ((0, n - len(bg_blk)), (0, 0)))
            if len(voc_blk) < n:
                voc_blk = np.pad(voc_blk, ((0, n - len(voc_blk)), (0, 0)))
            if bg_blk.shape[1] == 1:
                bg_blk = np.repeat(bg_blk, 2, axis=1)
            voc_st = np.repeat(voc_blk[:, :1], 2, axis=1)
            orig_song = np.clip(bg_blk[:, :2] + voc_st, -0.98, 0.98)

            times = (pos + np.arange(n, dtype=np.float32)) / float(sr)
            alpha = np.zeros(n, dtype=np.float32)
            for sa, sb in active:
                ramp_in = np.clip((times - (sa - fade_sec)) / max(fade_sec, 0.05), 0.0, 1.0)
                ramp_out = np.clip(((sb + fade_sec) - times) / max(fade_sec, 0.05), 0.0, 1.0)
                w = np.minimum(ramp_in, ramp_out)
                w = 0.5 - 0.5 * np.cos(np.pi * w)
                alpha = np.maximum(alpha, w.astype(np.float32))

            a2 = alpha[:, None]
            out_blk = mix_blk[:, :2] * (1.0 - a2) + orig_song * a2
            f_out.write(np.clip(out_blk, -0.98, 0.98))
            pos += n

    shutil.move(tmp_out, mixed_wav)
    print(f"[Singing Guard] Smoothly restored original stereo audio over {len(spans)} singing span(s).")
    return True


def get_whisper_model():
    global WHISPER_MODEL
    if WHISPER_MODEL is None:
        threads = max(1, os.cpu_count() or 4)
        print(f"Loading faster-whisper model: {WHISPER_MODEL_SIZE} (CPU, int8, threads={threads})...")
        WHISPER_MODEL = WhisperModel(
            WHISPER_MODEL_SIZE,
            device="cpu",
            compute_type="int8",
            cpu_threads=threads,
        )
    return WHISPER_MODEL


def extract_drive_id(url):
    for p in [r"/file/d/([a-zA-Z0-9_-]+)", r"id=([a-zA-Z0-9_-]+)", r"/d/([a-zA-Z0-9_-]+)"]:
        m = re.search(p, url)
        if m:
            return m.group(1)
    return None


def download_video(url, out_path):
    print(f"Downloading video from: {url}")
    file_id = extract_drive_id(url)
    for attempt in range(3):
        try:
            if os.path.exists(out_path):
                os.remove(out_path)
            if file_id:
                gdown.download(id=file_id, output=out_path, quiet=False)
            else:
                gdown.download(url, output=out_path, quiet=False, fuzzy=True)
            if os.path.exists(out_path) and os.path.getsize(out_path) >= 10000:
                dur = get_duration(out_path)
                if dur > 1.0:
                    size_mb = os.path.getsize(out_path) / (1024 * 1024)
                    print(f"Download verified: {size_mb:.1f} MB, {dur / 60:.1f} min")
                    return
                raise RuntimeError("Downloaded file has invalid duration (maybe Drive HTML error page).")
        except Exception as e:
            print(f"[Download Warning] attempt {attempt + 1}/3: {e}")
        time.sleep(3 * (attempt + 1))
    raise RuntimeError("Video download failed or file is invalid (check Google Drive share link = Anyone with link).")


def call_gemini_rest(parts, timeout=AI_TIMEOUT_SEC):
    if not _provider_ready("gemini"):
        return ""

    last_err = ""
    hit_429 = False
    retry_after_sec = 0.0
    only_404 = True

    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"}
        payload = {"contents": [{"parts": parts}]}

        try:
            r = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if r.status_code == 200:
                _mark_provider_ok("gemini")
                data = r.json()
                cands = data.get("candidates", [])
                if not cands:
                    return ""
                resp_parts = cands[0].get("content", {}).get("parts", [])
                return resp_parts[0].get("text", "") if resp_parts else ""

            if r.status_code in (401, 403):
                _mark_provider_fail("gemini", f"{model} HTTP {r.status_code}", status_code=r.status_code)
                return ""

            if r.status_code == 429:
                only_404 = False
                hit_429 = True
                retry_after_sec = max(retry_after_sec, _parse_retry_after(r))
                last_err = f"{model} HTTP 429"
                continue

            if r.status_code == 404:
                last_err = f"{model} HTTP 404"
                continue

            only_404 = False
            last_err = f"{model} HTTP {r.status_code}"
        except Exception as e:
            only_404 = False
            last_err = f"{model} Exception: {e}"

    if hit_429:
        _mark_provider_fail("gemini", last_err, status_code=429, retry_after=retry_after_sec)
    elif only_404:
        _mark_provider_fail("gemini", last_err, status_code=404)
    else:
        _mark_provider_fail("gemini", last_err or "Gemini empty/failed")
    return ""


def _parse_json_obj(raw_text):
    if not raw_text:
        return {}
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE).strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
                return parsed if isinstance(parsed, dict) else {}
            except Exception:
                return {}
    return {}


def _parse_json_id_map(raw_text):
    """Returns {int_id: {"text": str, "role": str, "is_singing": bool}}.
    Backward-compatible with plain {"0": "text"} or [{"id": 0, "text": "..."}].
    """
    if not raw_text:
        return {}
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE).strip()
    parsed = None
    try:
        parsed = json.loads(cleaned)
    except Exception:
        m = re.search(r"\[.*\]", cleaned, flags=re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                parsed = None
        if parsed is None:
            m2 = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if m2:
                try:
                    parsed = json.loads(m2.group(0))
                except Exception:
                    return {}

    out = {}
    if isinstance(parsed, dict):
        for list_key in ("translations", "items", "data", "results"):
            if isinstance(parsed.get(list_key), list):
                parsed = parsed[list_key]
                break
        else:
            for k, v in parsed.items():
                if not str(k).isdigit():
                    continue
                if isinstance(v, str):
                    out[int(k)] = {"text": v.strip(), "role": "", "is_singing": False}
                elif isinstance(v, dict) and "text" in v:
                    out[int(k)] = {
                        "text": str(v.get("text", "")).strip(),
                        "role": str(v.get("role", "")).strip(),
                        "is_singing": bool(v.get("is_singing", False)),
                    }
            return out

    if isinstance(parsed, list):
        for row in parsed:
            if isinstance(row, dict) and "id" in row and "text" in row:
                try:
                    out[int(row["id"])] = {
                        "text": str(row.get("text", "")).strip(),
                        "role": str(row.get("role", "")).strip(),
                        "is_singing": bool(row.get("is_singing", False)),
                    }
                except Exception:
                    continue
    return out


def _call_openai_compat(provider_name, url, api_key, model, prompt, timeout=AI_TIMEOUT_SEC):
    if not _provider_ready(provider_name):
        return ""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "temperature": 0.15,
        "messages": [{"role": "user", "content": prompt}],
    }
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if r.status_code != 200:
            _mark_provider_fail(
                provider_name,
                f"{model} HTTP {r.status_code}",
                status_code=r.status_code,
                retry_after=_parse_retry_after(r),
            )
            return ""
        _mark_provider_ok(provider_name)
        data = r.json()
        choices = data.get("choices", [])
        if not choices:
            return ""
        return (choices[0].get("message", {}).get("content") or "").strip()
    except Exception as e:
        _mark_provider_fail(provider_name, f"{model} Exception: {e}")
        return ""


def _call_cloudflare_ai(prompt, timeout=AI_TIMEOUT_SEC):
    if not _provider_ready("cloudflare"):
        return ""
    url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/@cf/meta/llama-3.1-8b-instruct"
    headers = {
        "Authorization": f"Bearer {CF_API_TOKEN}",
        "Content-Type": "application/json",
    }
    try:
        r = requests.post(url, headers=headers, json={"prompt": prompt}, timeout=timeout)
        if r.status_code != 200:
            _mark_provider_fail(
                "cloudflare",
                f"CF AI HTTP {r.status_code}",
                status_code=r.status_code,
                retry_after=_parse_retry_after(r),
            )
            return ""
        _mark_provider_ok("cloudflare")
        res = r.json().get("result", {})
        return (res.get("response") or "").strip()
    except Exception as e:
        _mark_provider_fail("cloudflare", f"CF AI Exception: {e}")
        return ""


def _get_ai_providers(prompt, timeout=AI_TIMEOUT_SEC):
    providers = []
    if _provider_ready("gemini"):
        providers.append(("gemini", lambda: call_gemini_rest([{"text": prompt}], timeout=timeout)))
    if _provider_ready("groq"):
        providers.append((
            "groq",
            lambda: _call_openai_compat(
                "groq",
                "https://api.groq.com/openai/v1/chat/completions",
                GROQ_API_KEY,
                "llama-3.3-70b-versatile",
                prompt,
                timeout=timeout,
            ),
        ))
    if _provider_ready("openrouter"):
        providers.append((
            "openrouter",
            lambda: _call_openai_compat(
                "openrouter",
                "https://openrouter.ai/api/v1/chat/completions",
                OPENROUTER_API_KEY,
                "meta-llama/llama-3.3-70b-instruct:free",
                prompt,
                timeout=timeout,
            ),
        ))
    if _provider_ready("cloudflare"):
        providers.append(("cloudflare", lambda: _call_cloudflare_ai(prompt, timeout=timeout)))
    return providers


def call_multi_ai_text(prompt, timeout=AI_TIMEOUT_SEC):
    for name, fn in _get_ai_providers(prompt, timeout=timeout):
        raw = (fn() or "").strip()
        if raw:
            return raw, name
    return "", "none"


def build_story_glossary(segments):
    glossary = {"characters": {}, "character_roles": {}, "terms": {}}
    if not segments:
        return glossary

    if GLOSSARY_EXTRA_JSON:
        extra = _parse_json_obj(GLOSSARY_EXTRA_JSON)
        if isinstance(extra.get("characters"), dict):
            glossary["characters"].update({str(k): str(v) for k, v in extra["characters"].items()})
        if isinstance(extra.get("character_roles"), dict):
            glossary["character_roles"].update({str(k): str(v) for k, v in extra["character_roles"].items()})
        if isinstance(extra.get("terms"), dict):
            glossary["terms"].update({str(k): str(v) for k, v in extra["terms"].items()})
        for k, v in extra.items():
            if k not in ("characters", "character_roles", "terms") and isinstance(v, str):
                glossary["terms"][str(k)] = v

    if not any_ai_ready():
        print("[Glossary] No AI provider ready; using overrides only.")
        return glossary

    picked_indices = []
    seen_idx = set()
    for i, s in enumerate(segments):
        txt = s.get("src_text") or ""
        if any(k in txt for k in GLOSSARY_KEYWORDS):
            picked_indices.append(i)
            seen_idx.add(i)

    step = max(1, len(segments) // 140)
    for i in range(0, len(segments), step):
        if i not in seen_idx:
            picked_indices.append(i)
            seen_idx.add(i)

    picked_indices.sort()
    if len(picked_indices) > 200:
        stride = len(picked_indices) / 200.0
        picked_indices = [picked_indices[int(k * stride)] for k in range(200)]

    sampled = [segments[i]["src_text"] for i in picked_indices if segments[i].get("src_text")]
    sample_text = "\n".join(sampled)[:9000]
    lang_name = "English" if TARGET_LANG == "en" else "simple everyday spoken Hindi (Devanagari)"

    prompt = f"""
Analyze this video transcript excerpt and build a strictly consistent translation glossary in {lang_name}.
Extract:
1. "characters": every recurring person, sibling, elder, sect, family, clan, or title with ONE fixed spelling across the entire story:
   - e.g. "李长老": "Elder Li" (NEVER "Elderly"!), "张长老": "Elder Zhang", "小雅": "Xiao Ya", "陈默": "Chen Mo", "老田": "Old Tian", "罗家": "Luo family".
2. "character_roles": voice role for each character name from:
   male_lead, male_other, male_elder, female_lead, female_other, female_young, narrator.
3. "terms": key cultivation, drama, cooking, or equipment terms that must be translated accurately and consistently:
   - e.g. "内门": "Inner Sect", "外门": "Outer Sect", "丹房": "Alchemy Hall", "废药园": "Waste Herb Garden", "敛气佩": "Qi-concealing pendant", "炼气": "Qi Refining", "凝气草": "Qi-Condensing Grass", "化名": "alias", "风声太紧": "things are too hot", "木秀于林，风必摧之": "tall trees catch the wind", "机油": "engine oil", "减压阀"/"压煤气": "gas regulator", "火小了": "the fire is low".

Transcript excerpt:
{sample_text}

Return STRICT JSON object ONLY:
{{"characters": {{"原文": "Fixed Name"}}, "character_roles": {{"原文": "male_lead|female_lead|..."}}, "terms": {{"原文": "accurate term"}}}}
"""
    raw, provider = call_multi_ai_text(prompt, timeout=45)
    if raw:
        parsed = _parse_json_obj(raw)
        if isinstance(parsed.get("characters"), dict):
            for k, v in parsed["characters"].items():
                sk, sv = str(k).strip(), str(v).strip()
                if sk and sv and sk not in glossary["characters"]:
                    glossary["characters"][sk] = sv
        if isinstance(parsed.get("character_roles"), dict):
            for k, v in parsed["character_roles"].items():
                sk, sv = str(k).strip(), str(v).strip()
                if sk and sv in VALID_ROLES and sk not in glossary["character_roles"]:
                    glossary["character_roles"][sk] = sv
        if isinstance(parsed.get("terms"), dict):
            for k, v in parsed["terms"].items():
                sk, sv = str(k).strip(), str(v).strip()
                if sk and sv and sk not in glossary["terms"]:
                    glossary["terms"][sk] = sv
        print(
            f"[Glossary OK] {provider}: "
            f"{len(glossary['characters'])} characters, "
            f"{len(glossary['character_roles'])} voice roles, "
            f"{len(glossary['terms'])} terms locked."
        )
    else:
        print("[Glossary Warning] AI unavailable; continuing with fast translation.")
    return glossary


def format_glossary_block(glossary, batch_texts=None):
    if not glossary:
        return "None."
    chars = glossary.get("characters") or {}
    roles = glossary.get("character_roles") or {}
    terms = glossary.get("terms") or {}
    joined = "\n".join(batch_texts or [])

    def pick(d, limit, with_role=False):
        matched, others = [], []
        for k, v in d.items():
            tag = f" ({roles[k]})" if (with_role and k in roles) else ""
            entry = f"{k}={v}{tag}"
            if joined and k in joined:
                matched.append(entry)
            else:
                others.append(entry)
        return matched + others[:max(0, limit - len(matched))]

    lines = []
    c_list = pick(chars, 35, with_role=True)
    t_list = pick(terms, 35)
    if c_list:
        lines.append("Locked names: " + "; ".join(c_list))
    if t_list:
        lines.append("Locked terms: " + "; ".join(t_list))
    return "\n".join(lines) if lines else "None."


def get_translation_rules():
    if TARGET_LANG == "hi":
        return (
            "1. Use simple, natural everyday spoken Hindi (NOT heavy/pure Sanskritized Hindi).\n"
            "2. Keep Chinese currency consistently as 'युआन' (yuan). NEVER convert to dollars, bucks, or cents. Convert Chinese numbers accurately: 一万=10 हजार, 十万=1 लाख, 一百万=10 लाख, 两=टेल/ताएल.\n"
            "3. Keep ALL character names, elder titles, and sect/family names strictly identical to the glossary throughout the whole video.\n"
            "4. Translate meaning and idioms accurately from context: e.g. 丹房=कीमिया कक्ष/पिल रूम, 内门=इनर सेक्ट, 化名=नकली नाम, 风声太紧=माहौल बहुत गर्म है, 机油=इंजन ऑयल, 火小了=आग धीमी है, 减压阀/压煤气=गैस रेगुलेटर, 腥味 on meat=कच्चे मीट की गंध.\n"
            "5. Never repeat a previous line's translation for a different source line. Match pronouns (he/she/I/you) accurately.\n"
            "6. OBEY max_words strictly so every dubbed line finishes cleanly inside its scene before the next cut."
        )
    return (
        "1. Use short, natural, punchy spoken English suitable for drama/anime/donghua dubbing (NO literal Chinglish; use 'father' rather than 'daddy' in historical scenes).\n"
        "2. Keep Chinese currency consistently as 'yuan'. NEVER convert yuan/kuai into dollars, bucks, USD, or cents. Convert ALL Chinese numbers accurately: 一万=10,000, 十万=100,000, 五百万=5 million, 五十亿=5 billion, 两=taels (NEVER leave raw pinyin units like 'Wan Liang'!).\n"
        "3. Keep ALL character names, elder titles, and sect/family names strictly locked to the glossary throughout the whole video (e.g. 李长老='Elder Li' NEVER 'Elderly', 张长老='Elder Zhang', 小雅='Xiao Ya' NEVER 'Sharp'/'Xiao Ying', 老田='Old Tian', 罗家='Luo family'). NEVER invent extra names.\n"
        "4. Translate exact real-world meaning & idioms from context: e.g. 内门='Inner Sect' (NEVER 'intersect'), 丹房='Alchemy Hall' (NEVER 'prescription'), 化名='alias' (NEVER 'flower name'), 风声太紧='things are too hot' (NEVER 'Tai Chi'), 木秀于林风必摧之='tall trees catch the wind', 凑够钱了='gathered enough money', 哥活下去='Brother, live on!', 哼='Hmph.', 机油='engine oil' (NOT soy sauce), 火小了='the fire is low', 减压阀/压煤气='gas regulator', 腥味 on meat='gamey/raw smell'.\n"
        "5. Never repeat a previous line's translation for a different source line. Preserve accurate pronouns (I/you/he/she) and clean grammar (e.g. 'Who dares...', 'threat' not 'thread').\n"
        "6. OBEY max_words strictly so every dubbed line finishes cleanly inside its scene before the next cut."
    )


def enforce_translation_rules(src, text):
    out = re.sub(r"\s+", " ", (text or "")).strip()
    if not out:
        return ""
    src_s = src or ""
    src_has_yuan = bool(re.search(r"(元|块|钱)", src_s))
    src_has_small_unit = bool(re.search(r"[角毛分]", src_s))
    if src_has_yuan:
        if TARGET_LANG == "en":
            out = re.sub(r"\$\s*(\d+(?:\.\d+)?)", r"\1 yuan", out)
            out = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:dollars?|bucks?|usd)\b", r"\1 yuan", out, flags=re.IGNORECASE)
            out = re.sub(r"\b(?:dollars?|bucks?)\b", "yuan", out, flags=re.IGNORECASE)
            if not src_has_small_unit:
                out = re.sub(r"\b(\d+(?:\.\d+)?)\s*cents?\b", r"\1 yuan", out, flags=re.IGNORECASE)
                out = re.sub(r"\bcents?\b", "yuan", out, flags=re.IGNORECASE)
        elif TARGET_LANG == "hi":
            out = re.sub(r"\$\s*(\d+(?:\.\d+)?)", r"\1 युआन", out)
            out = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:dollars?|bucks?|usd)\b", r"\1 युआन", out, flags=re.IGNORECASE)
            out = re.sub(r"डॉलर", "युआन", out)
            if not src_has_small_unit:
                out = re.sub(r"सेंट", "युआन", out)
    if TARGET_LANG == "en":
        if "李长老" in src_s:
            out = re.sub(r"\belderly\b", "Elder Li", out, flags=re.IGNORECASE)
        if "内门" in src_s:
            out = re.sub(r"\bintersect\b", "Inner Sect", out, flags=re.IGNORECASE)
        if "丹房" in src_s:
            out = re.sub(r"\b(?:the\s+)?prescription\b", "the Alchemy Hall", out, flags=re.IGNORECASE)
        if any(k in src_s for k in ("隐患", "威胁", "放过")):
            out = re.sub(r"\bthread\b", "threat", out, flags=re.IGNORECASE)
        out = re.sub(r"\b([b-hj-zB-HJ-Z])[\s-]+(?=\1[a-z]{2,}\b)", "", out)
    return re.sub(r"\s+", " ", out).strip()


def _gt_http_one(txt, src_lang, target):
    url = "https://translate.googleapis.com/translate_a/single"
    params = {"client": "gtx", "sl": src_lang, "tl": target, "dt": "t", "q": txt}
    try:
        r = requests.get(
            url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=FALLBACK_TIMEOUT_SEC
        )
        if r.status_code != 200:
            return "", f"HTTP {r.status_code}", r.status_code
        data = r.json()
        if not isinstance(data, list) or not data or not isinstance(data[0], list):
            return "", "Invalid JSON", None
        translated = "".join(str(part[0]) for part in data[0] if isinstance(part, list) and part and part[0])
        return translated.strip(), "", 200
    except Exception as e:
        return "", str(e), None


def _mm_http_one(txt, src_lang, target):
    url = "https://api.mymemory.translated.net/get"
    params = {"q": txt, "langpair": f"{src_lang}|{target}"}
    try:
        r = requests.get(url, params=params, timeout=FALLBACK_TIMEOUT_SEC)
        if r.status_code != 200:
            return "", f"HTTP {r.status_code}", r.status_code
        data = r.json()
        resp_status = int(data.get("responseStatus", 200) or 200)
        out = (data.get("responseData", {}).get("translatedText") or "").strip()
        if resp_status == 429 or "USED ALL AVAILABLE" in out.upper() or "MYMEMORY WARNING" in out.upper():
            return "", "MyMemory quota exhausted", 429
        return out, "", resp_status
    except Exception as e:
        return "", str(e), None


def _pack_chunks_by_chars(lines, max_lines=10, max_chars=750):
    chunks, cur, cur_len = [], [], 0
    for ln in lines:
        clean = re.sub(r"\s+", " ", ln).strip()
        add_len = len(clean) + 1
        if cur and (len(cur) >= max_lines or cur_len + add_len > max_chars):
            chunks.append(cur)
            cur, cur_len = [], 0
        cur.append(clean)
        cur_len += add_len
    if cur:
        chunks.append(cur)
    return chunks


def translate_fallback_batch(src_texts):
    results = {}
    unique, seen = [], set()
    for t in src_texts:
        tt = (t or "").strip()
        if not tt or tt in seen:
            continue
        seen.add(tt)
        if tt in TRANSLATION_CACHE and not has_cjk(TRANSLATION_CACHE[tt]):
            results[tt] = TRANSLATION_CACHE[tt]
        else:
            unique.append(tt)

    if not unique:
        return results

    target = "en" if TARGET_LANG == "en" else "hi"
    src_lang = "zh-CN" if DETECTED_SRC_LANG.startswith("zh") else ("auto" if DETECTED_SRC_LANG in ("", "auto") else DETECTED_SRC_LANG)

    if _provider_ready("google_tx"):
        for chunk in _pack_chunks_by_chars(unique, max_lines=10, max_chars=750):
            if not _provider_ready("google_tx"):
                break
            out, err, code = _gt_http_one("\n".join(chunk), src_lang, target)
            if err:
                _mark_provider_fail("google_tx", f"GoogleTx: {err[:120]}", status_code=code)
                if code == 429:
                    break
                continue
            _mark_provider_ok("google_tx")
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            if len(lines) == len(chunk):
                for src, tr in zip(chunk, lines):
                    cleaned = enforce_translation_rules(src, tr)
                    if cleaned and not has_cjk(cleaned):
                        results[src] = cleaned
                        TRANSLATION_CACHE[src] = cleaned

        missed = [t for t in unique if t not in results]
        for w_start in range(0, len(missed), 4):
            if not _provider_ready("google_tx"):
                break
            wave = missed[w_start:w_start + 4]
            with ThreadPoolExecutor(max_workers=len(wave)) as ex:
                futs = [(src, ex.submit(_gt_http_one, src, src_lang, target)) for src in wave]
                for src, fut in futs:
                    out, err, code = fut.result()
                    if err:
                        _mark_provider_fail("google_tx", f"GoogleTx: {err[:120]}", status_code=code)
                        continue
                    cleaned = enforce_translation_rules(src, out)
                    if cleaned and not has_cjk(cleaned):
                        _mark_provider_ok("google_tx")
                        results[src] = cleaned
                        TRANSLATION_CACHE[src] = cleaned

    still_missed = [t for t in unique if t not in results]
    if still_missed and _provider_ready("mymemory"):
        mm_src = "zh-CN" if DETECTED_SRC_LANG.startswith("zh") else DETECTED_SRC_LANG
        mm_tgt = "en-US" if target == "en" else "hi-IN"
        for w_start in range(0, len(still_missed), 2):
            if not _provider_ready("mymemory"):
                break
            wave = still_missed[w_start:w_start + 2]
            with ThreadPoolExecutor(max_workers=len(wave)) as ex:
                futs = [(src, ex.submit(_mm_http_one, src[:450], mm_src, mm_tgt)) for src in wave]
                for src, fut in futs:
                    out, err, code = fut.result()
                    if err:
                        if code == 429:
                            PROVIDER_STATE["mymemory"]["circuit_open"] = True
                            PROVIDER_STATE["mymemory"]["last_error"] = err[:120]
                            print("[Circuit Open] mymemory: free quota exhausted.")
                        else:
                            _mark_provider_fail("mymemory", f"MyMemory: {err[:120]}")
                        continue
                    cleaned = enforce_translation_rules(src, out)
                    if cleaned and not has_cjk(cleaned):
                        _mark_provider_ok("mymemory")
                        results[src] = cleaned
                        TRANSLATION_CACHE[src] = cleaned

    return results


def translate_single_line_with_retry(
    src_text, dur, glossary, prev_src="", prev_dub="", next_src="", forbidden_text="", num_hint=""
):
    if not forbidden_text and not num_hint and src_text in TRANSLATION_CACHE:
        cached = TRANSLATION_CACHE[src_text]
        if not has_cjk(cached):
            return cached, "cache"

    if not any_ai_ready():
        return "", "none"

    lang_name = "English" if TARGET_LANG == "en" else "simple everyday spoken Hindi"
    max_words = max_words_for_dur(dur)
    extra_guard = ""
    if forbidden_text:
        extra_guard += (
            f'\nCRITICAL: Do NOT repeat or copy this previous line: "{forbidden_text}". '
            f"Translate ONLY the CURRENT line accurately."
        )
    if num_hint:
        extra_guard += f"\nCRITICAL NUMBER CHECK: {num_hint}. Fix the number accurately!"

    prompt = (
        f"Translate the CURRENT dialogue line into ONE short, natural {lang_name} dub line "
        f"(must fit in {dur:.1f}s, MAXIMUM {max_words} words).\n"
        f"{get_translation_rules()}\n\n"
        f"Glossary:\n{format_glossary_block(glossary, [prev_src, src_text, next_src])}\n\n"
        f"Context (do NOT translate these, use for meaning only):\n"
        f"- Previous line: {prev_src or '(none)'} -> {prev_dub or '(none)'}\n"
        f"- Next line: {next_src or '(none)'}\n"
        f"{extra_guard}\n\n"
        f"CURRENT line to translate:\n{src_text}\n\n"
        f"Return ONLY the single translated line (no quotes, no explanation):"
    )

    for _ in range(TRANSLATE_LINE_RETRIES):
        if not any_ai_ready():
            break
        raw, provider = call_multi_ai_text(prompt, timeout=20)
        if raw:
            line = raw.splitlines()[0].strip().strip('"').strip("'")
            line = enforce_translation_rules(src_text, line)
            if line and not has_cjk(line):
                if forbidden_text and _norm_text(line) == _norm_text(forbidden_text):
                    continue
                return line, provider
    return "", "failed"


def split_long_segment(seg, max_dur=9.0):
    dur = float(seg["end"]) - float(seg["start"])
    txt = (seg.get("src_text") or "").strip()
    if dur <= max_dur or len(txt) < 12:
        return [seg]
    parts = [p.strip() for p in re.split(r"(?<=[。！？.!?;；])", txt) if p.strip()]
    if len(parts) <= 1:
        parts = [p.strip() for p in re.split(r"(?<=[，,])", txt) if p.strip()]
    if len(parts) <= 1:
        return [seg]
    total_chars = sum(len(p) for p in parts)
    if total_chars == 0:
        return [seg]
    out, cur_t = [], float(seg["start"])
    for idx, p in enumerate(parts):
        frac = len(p) / total_chars
        en_t = float(seg["end"]) if idx == len(parts) - 1 else min(float(seg["end"]), cur_t + dur * frac)
        if en_t > cur_t + 0.15:
            out.append({"start": round(cur_t, 3), "end": round(en_t, 3), "src_text": p})
            cur_t = en_t
    return out or [seg]


def refine_segment_from_words(seg, max_seg_dur=9.0, pause_split_sec=0.45):
    """Tight word-level timing lock with stretched-first-word clamp (prevents early voice!)."""
    words = list(getattr(seg, "words", None) or [])
    if not words:
        txt = (seg.text or "").strip()
        if not txt:
            return []
        return split_long_segment({
            "start": round(float(seg.start), 3),
            "end": round(float(seg.end), 3),
            "src_text": txt,
        })

    groups = []
    cur_words = []
    for w in words:
        w_text = (w.word or "").strip()
        if not w_text:
            continue
        if cur_words:
            prev_w = cur_words[-1]
            gap = float(w.start) - float(prev_w.end)
            cur_dur = float(w.end) - float(cur_words[0].start)
            prev_txt = (prev_w.word or "").strip()
            ends_sentence = any(prev_txt.endswith(p) for p in ("。", "！", "？", ".", "!", "?", "；", ";"))
            if (gap >= pause_split_sec) or (ends_sentence and cur_dur >= 1.2) or (cur_dur >= max_seg_dur and gap >= 0.15):
                groups.append(cur_words)
                cur_words = []
        cur_words.append(w)
    if cur_words:
        groups.append(cur_words)

    refined = []
    for g in groups:
        raw_join = "".join(w.word for w in g).strip()
        if not raw_join:
            continue
        st = max(0.0, float(g[0].start))
        en = max(st + 0.15, float(g[-1].end))

        # Clamp abnormally stretched first word (Whisper often smears w0 backward across silence/music)
        w0_txt = re.sub(r"\s+", "", (g[0].word or "").strip())
        w0_dur = float(g[0].end) - float(g[0].start)
        max_w0_dur = min(1.20, max(0.55, 0.40 * max(1, len(w0_txt)) + 0.25))
        if len(g) >= 2 and w0_dur > max_w0_dur + 0.15:
            st = max(st, float(g[0].end) - max_w0_dur)

        # Clamp abnormally stretched last word too
        wl_txt = re.sub(r"\s+", "", (g[-1].word or "").strip())
        wl_dur = float(g[-1].end) - float(g[-1].start)
        max_wl_dur = min(1.40, max(0.60, 0.45 * max(1, len(wl_txt)) + 0.30))
        if len(g) >= 2 and wl_dur > max_wl_dur + 0.25:
            en = min(en, float(g[-1].start) + max_wl_dur)

        en = max(st + 0.15, en)
        refined.append({
            "start": round(st, 3),
            "end": round(en, 3),
            "src_text": re.sub(r"\s+", " ", raw_join).strip(),
        })
    return refined


def snap_segments_to_vocal_onset(segments, vocals_wav):
    """Snap Whisper timestamps strictly to real speech onset on Demucs-isolated vocals."""
    if not segments or not vocals_wav or not os.path.exists(vocals_wav):
        return segments
    try:
        audio, sr = sf.read(vocals_wav, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        frame_len = max(1, int(sr * 0.02))  # 20ms frames
        total_len = len(audio)
        snapped_count = 0
        total_shift_ms = 0.0

        for seg in segments:
            s_idx = max(0, int(round(float(seg["start"]) * sr)))
            e_idx = min(total_len, int(round(float(seg["end"]) * sr)))
            if e_idx - s_idx < frame_len * 4:
                continue
            clip = audio[s_idx:e_idx]
            n_frames = len(clip) // frame_len
            if n_frames < 4:
                continue
            frames = clip[:n_frames * frame_len].reshape(n_frames, frame_len)
            rms = np.sqrt(np.mean(frames * frames, axis=1))
            peak = float(np.max(rms))
            if peak < 0.008:
                continue
            thr = max(0.008, peak * 0.08)
            active = np.where(rms >= thr)[0]
            if len(active) == 0:
                continue

            first_k = int(active[0])
            last_k = int(active[-1])
            orig_st = float(seg["start"])
            orig_en = float(seg["end"])
            new_st = orig_st
            new_en = orig_en

            # Advance start ONLY when >= 60ms of silence sits before real speech (keep 20ms cushion)
            if first_k >= 3:
                cand_st = orig_st + max(0.0, (first_k - 1) * 0.02)
                if orig_en - cand_st >= 0.15:
                    new_st = cand_st

            # Trim excessive silence (> 200ms) at tail
            tail_silent = n_frames - 1 - last_k
            if tail_silent >= 10:
                cand_en = orig_st + min(n_frames * 0.02, (last_k + 3) * 0.02)
                if cand_en - new_st >= 0.15:
                    new_en = cand_en

            if new_st > orig_st + 0.02 or new_en < orig_en - 0.05:
                seg["start"] = round(new_st, 3)
                seg["end"] = round(new_en, 3)
                snapped_count += 1
                total_shift_ms += (new_st - orig_st) * 1000.0

        avg_ms = (total_shift_ms / snapped_count) if snapped_count else 0.0
        print(f"[Onset Snap] Tightened {snapped_count}/{len(segments)} lines to real vocal onset (avg +{avg_ms:.0f}ms).")
    except Exception as e:
        print(f"[Onset Snap Warning] Skipped ({e})")
    return segments


def _ends_sentence(text):
    t = (text or "").rstrip()
    return bool(t) and t[-1] in "。！？.?!；;"


def merge_short_segments(segments, max_gap=0.40, min_dur=0.90, max_merged_dur=9.0):
    if not segments:
        return []
    merged = [dict(segments[0])]
    for cur in segments[1:]:
        prev = merged[-1]
        gap = float(cur["start"]) - float(prev["end"])
        prev_dur = float(prev["end"]) - float(prev["start"])
        cur_dur = float(cur["end"]) - float(cur["start"])
        total_dur = float(cur["end"]) - float(prev["start"])
        incomplete_prev = (not _ends_sentence(prev["src_text"])) and (gap <= max_gap)
        if gap <= max_gap and total_dur <= max_merged_dur and (prev_dur < min_dur or cur_dur < min_dur or incomplete_prev):
            sep = "" if (has_cjk(prev["src_text"]) and has_cjk(cur["src_text"])) else " "
            prev["end"] = cur["end"]
            prev["src_text"] = (prev["src_text"] + sep + cur["src_text"]).strip()
        else:
            merged.append(dict(cur))
    return merged


def transcribe_with_whisper(audio_wav, total_dur, is_isolated_vocals=False):
    global DETECTED_SRC_LANG
    model = get_whisper_model()
    lang_arg = None if SRC_LANG == "auto" else SRC_LANG
    init_prompt = "以下是清晰的普通话对白，请准确识别人名、称呼和标点符号。" if SRC_LANG == "zh" else None

    print(
        f"Transcribing with faster-whisper ({WHISPER_MODEL_SIZE}, task=transcribe, "
        f"beam={WHISPER_BEAM_SIZE}, best_of=1, temp=0.0, vad=True, "
        f"word_ts={WORD_TIMESTAMPS}, vocals_only={is_isolated_vocals})..."
    )

    def _run_transcribe(use_vad):
        kwargs = {
            "language": lang_arg,
            "task": "transcribe",  # STRICT: never use Whisper translate mode!
            "beam_size": WHISPER_BEAM_SIZE,
            "best_of": 1,
            "temperature": 0.0,
            "vad_filter": use_vad,
            "word_timestamps": WORD_TIMESTAMPS,
            "condition_on_previous_text": False,
            "no_speech_threshold": 0.6,
            "log_prob_threshold": -1.0,
            "compression_ratio_threshold": 2.2,
            "initial_prompt": init_prompt,
        }
        if use_vad:
            kwargs["vad_parameters"] = {"min_silence_duration_ms": 400, "speech_pad_ms": 60}
        return model.transcribe(audio_wav, **kwargs)

    try:
        segments, info = _run_transcribe(use_vad=True)
    except Exception as e:
        print(f"[Whisper VAD Warning] Retrying with vad_filter=False ({e})")
        segments, info = _run_transcribe(use_vad=False)

    DETECTED_SRC_LANG = (info.language or "zh").strip().lower()
    print(f"Detected language: {DETECTED_SRC_LANG} ({info.language_probability:.2f})")

    results = []
    last_norm = ""
    last_end = -10.0
    dropped_hallucinations = 0
    next_log_t = 300.0
    total_min = max(0.1, total_dur / 60.0)

    for seg in segments:
        check_deadline("whisper transcription")
        if seg.end >= next_log_t:
            pct = min(100.0, (seg.end / max(1.0, total_dur)) * 100.0)
            msg = f"{seg.end / 60:.1f}/{total_min:.1f} min ({pct:.0f}%) | {len(results)} lines"
            set_status("whisper", msg)
            print(f"[Whisper Progress] {msg}")
            next_log_t = seg.end + 300.0

        no_sp = float(getattr(seg, "no_speech_prob", 0.0))
        avg_lp = float(getattr(seg, "avg_logprob", 0.0))
        raw_txt = (getattr(seg, "text", "") or "").strip()
        seg_dur = max(0.0, float(seg.end) - float(seg.start))

        if not raw_txt:
            continue
        if no_sp > 0.70 and avg_lp < -0.95:
            dropped_hallucinations += 1
            continue
        if PURE_NUM_RE.match(raw_txt) and seg_dur < 1.2 and avg_lp < -0.5:
            dropped_hallucinations += 1
            continue

        pieces = refine_segment_from_words(seg)
        for p in pieces:
            txt = p["src_text"]
            norm = _norm_text(txt)
            if not norm:
                continue
            if norm == last_norm and (p["start"] - last_end) < 0.6:
                continue
            last_norm = norm
            last_end = p["end"]
            results.append(p)

    if is_isolated_vocals:
        results = snap_segments_to_vocal_onset(results, audio_wav)

    before_merge = len(results)
    results = merge_short_segments(results)
    print(
        f"Detected {len(results)} speech segments (merged from {before_merge}, "
        f"dropped {dropped_hallucinations} noise/hallucinations)."
    )
    return results


def translate_batch_multi_ai(batch_segments, glossary, prev_context):
    if not any_ai_ready():
        return {}, "none"

    lang_name = "English" if TARGET_LANG == "en" else "simple everyday spoken Hindi"
    items = [
        {
            "id": i,
            "dur": round(max(0.4, s["end"] - s["start"]), 2),
            "max_words": max_words_for_dur(s["end"] - s["start"]),
            "pitch_hint": s.get("pitch_hint", "unknown"),
            "text": s["src_text"],
        }
        for i, s in enumerate(batch_segments)
    ]
    ctx_lines = "\n".join(
        f"- [{c.get('role', '?')}] {c['src_text']} => {c['text']}" for c in prev_context[-4:]
    ) or "(start of video)"
    batch_texts = [s["src_text"] for s in batch_segments]

    prompt = f"""
You are a professional drama/donghua dubbing translator translating into {lang_name}.
Follow these rules strictly:
{get_translation_rules()}
7. Assign "role" for each line using context, kinship terms (公主/母后/表姐/小姐/丫鬟=female; 本王/父王/老夫=male_elder; 公子/少爷=male), AND "pitch_hint":
   male_lead, male_other, male_elder, female_lead, female_other, female_young, narrator.
8. Set "is_singing": true ONLY when a character is singing song lyrics (NOT normal dialogue).

Locked Story Glossary:
{format_glossary_block(glossary, batch_texts)}

Previous context (do NOT include these in output, use for continuity/pronouns only):
{ctx_lines}

Input JSON (translate EVERY item accurately with its EXACT matching "id", staying within "max_words"):
{json.dumps(items, ensure_ascii=False)}

Return STRICT JSON array ONLY with the SAME "id" values:
[{{"id": 0, "text": "Short natural line", "role": "male_lead", "is_singing": false}}]
"""

    for name, fn in _get_ai_providers(prompt, timeout=AI_TIMEOUT_SEC):
        raw = fn()
        if not raw:
            continue
        mapping = _parse_json_id_map(raw)
        if mapping:
            print(f"[Translate OK] {name} ({len(mapping)}/{len(batch_segments)} lines)")
            return mapping, name
    return {}, "none"


def translate_all_segments(segments, glossary, batch_size=TRANSLATE_BATCH_SIZE, checkpoint_path=None):
    translated = []
    total = len(segments)
    ai_count = 0
    fallback_count = 0
    raw_kept = 0
    dedup_fixed = 0
    sing_count = 0

    for batch_num, start_idx in enumerate(range(0, total, batch_size), 1):
        check_deadline("translation")
        batch = segments[start_idx:start_idx + batch_size]
        set_status("translation", f"{start_idx}/{total} lines")
        uncached_texts = [
            s["src_text"] for s in batch
            if s.get("src_text") and (s["src_text"] not in TRANSLATION_CACHE or has_cjk(TRANSLATION_CACHE[s["src_text"]]))
        ]

        mapping = {}
        provider_used = "cache"
        ai_hits = 0
        if uncached_texts and any_ai_ready():
            print(f"Translating {start_idx + 1}-{start_idx + len(batch)}/{total} via Multi-AI...")
            mapping, provider_used = translate_batch_multi_ai(batch, glossary, translated[-4:])
            for local_i, seg in enumerate(batch):
                row = mapping.get(local_i) or {}
                if isinstance(row, dict):
                    cand_check = enforce_translation_rules(seg["src_text"], row.get("text", ""))
                    if row.get("is_singing") or (cand_check and not has_cjk(cand_check)):
                        ai_hits += 1

        fb_map = {}
        if uncached_texts and ai_hits == 0:
            print(f"Translating {start_idx + 1}-{start_idx + len(batch)}/{total} via fast HTTP fallback...")
            fb_map = translate_fallback_batch(uncached_texts)
            provider_used = "backup"

        single_ai_used = 0
        extra_fb_needed = []
        batch_resolved = []

        for local_i, seg in enumerate(batch):
            global_i = start_idx + local_i
            src = (seg.get("src_text") or "").strip()
            if not src:
                continue

            f0 = seg.get("f0")
            ai_row = mapping.get(local_i) if isinstance(mapping.get(local_i), dict) else {}
            raw_role = ai_row.get("role", "") if ai_row else ""
            is_sing = bool(ai_row.get("is_singing", False)) if (ai_row and KEEP_ORIGINAL_SINGING) else False
            final_role = reconcile_role_with_pitch(raw_role, f0)

            prev_seg = batch_resolved[-1] if batch_resolved else (translated[-1] if translated else None)
            prev_src = prev_seg["src_text"] if prev_seg else ""
            prev_out = prev_seg["text"] if prev_seg else ""
            next_src = segments[global_i + 1]["src_text"] if global_i + 1 < total else ""
            dur = max(0.4, float(seg["end"]) - float(seg["start"]))

            if is_sing:
                sing_count += 1
                batch_resolved.append({
                    "start": seg["start"], "end": seg["end"], "src_text": src,
                    "text": enforce_translation_rules(src, ai_row.get("text", "")),
                    "role": final_role, "f0": f0, "is_singing": True, "source": provider_used,
                })
                continue

            if src in TRANSLATION_CACHE and not has_cjk(TRANSLATION_CACHE[src]):
                out_text = enforce_translation_rules(src, TRANSLATION_CACHE[src])
                src_tag = "backup" if src in fb_map else "cache"
                if src in fb_map:
                    fallback_count += 1
                batch_resolved.append({
                    "start": seg["start"], "end": seg["end"], "src_text": src,
                    "text": out_text, "role": final_role, "f0": f0, "is_singing": False, "source": src_tag,
                })
                continue

            cand = enforce_translation_rules(src, ai_row.get("text", "") if ai_row else "")
            if (not cand or has_cjk(cand)) and src in fb_map:
                cand = enforce_translation_rules(src, fb_map[src])
                if cand and not has_cjk(cand):
                    TRANSLATION_CACHE[src] = cand
                    fallback_count += 1
                    batch_resolved.append({
                        "start": seg["start"], "end": seg["end"], "src_text": src,
                        "text": cand, "role": final_role, "f0": f0, "is_singing": False, "source": "backup",
                    })
                    continue

            num_err = check_number_consistency(src, cand) if (cand and not has_cjk(cand)) else ""
            is_bad = (not cand) or has_cjk(cand) or bool(num_err)
            is_dup = (
                not is_bad
                and bool(prev_out)
                and len(_norm_text(cand)) > 10
                and _norm_text(cand) == _norm_text(prev_out)
                and _norm_text(src) != _norm_text(prev_src)
            )

            if not is_bad and not is_dup:
                TRANSLATION_CACHE[src] = cand
                ai_count += 1
                batch_resolved.append({
                    "start": seg["start"], "end": seg["end"], "src_text": src,
                    "text": cand, "role": final_role, "f0": f0, "is_singing": False, "source": provider_used,
                })
            elif ai_hits > 0 and single_ai_used < MAX_SINGLE_AI_PER_BATCH and any_ai_ready():
                single_ai_used += 1
                if num_err:
                    QA_STATS["number_mismatches"] += 1
                    print(f"[Number Guard] Line {global_i + 1}: {num_err} -> retrying")
                elif is_dup:
                    dedup_fixed += 1
                    print(f"[Dup Guard] Re-translating line {global_i + 1}")
                forbidden = prev_out if is_dup else ""
                retried_text, source = translate_single_line_with_retry(
                    src, dur, glossary,
                    prev_src=prev_src, prev_dub=prev_out, next_src=next_src,
                    forbidden_text=forbidden, num_hint=num_err,
                )
                retried_text = enforce_translation_rules(src, retried_text)
                if retried_text and not has_cjk(retried_text):
                    if not (is_dup and _norm_text(retried_text) == _norm_text(prev_out)):
                        TRANSLATION_CACHE[src] = retried_text
                    ai_count += 1
                    batch_resolved.append({
                        "start": seg["start"], "end": seg["end"], "src_text": src,
                        "text": retried_text, "role": final_role, "f0": f0, "is_singing": False, "source": source,
                    })
                elif cand and not has_cjk(cand):
                    batch_resolved.append({
                        "start": seg["start"], "end": seg["end"], "src_text": src,
                        "text": cand, "role": final_role, "f0": f0, "is_singing": False, "source": provider_used,
                    })
                else:
                    extra_fb_needed.append(len(batch_resolved))
                    batch_resolved.append({
                        "start": seg["start"], "end": seg["end"], "src_text": src,
                        "text": "", "role": final_role, "f0": f0, "is_singing": False, "source": "pending",
                    })
            elif cand and not has_cjk(cand) and num_err:
                QA_STATS["number_mismatches"] += 1
                print(f"[Number Guard Warn] Line {global_i + 1}: {num_err}")
                batch_resolved.append({
                    "start": seg["start"], "end": seg["end"], "src_text": src,
                    "text": cand, "role": final_role, "f0": f0, "is_singing": False, "source": provider_used,
                })
            else:
                extra_fb_needed.append(len(batch_resolved))
                batch_resolved.append({
                    "start": seg["start"], "end": seg["end"], "src_text": src,
                    "text": "", "role": final_role, "f0": f0, "is_singing": False, "source": "pending",
                })

        if extra_fb_needed:
            pending_texts = [batch_resolved[idx]["src_text"] for idx in extra_fb_needed]
            extra_map = translate_fallback_batch(pending_texts)
            for idx in extra_fb_needed:
                src = batch_resolved[idx]["src_text"]
                tr = enforce_translation_rules(src, extra_map.get(src, ""))
                if tr and not has_cjk(tr):
                    TRANSLATION_CACHE[src] = tr
                    batch_resolved[idx]["text"] = tr
                    batch_resolved[idx]["source"] = "backup"
                    fallback_count += 1
                else:
                    raw_kept += 1
                    batch_resolved[idx]["text"] = "" if SKIP_UNTRANSLATED_TTS else src
                    batch_resolved[idx]["source"] = "raw"

        translated.extend(batch_resolved)
        if checkpoint_path and (batch_num % 5 == 0):
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(translated, f, ensure_ascii=False, indent=2)
        if provider_used == "gemini" and gemini_available():
            time.sleep(0.25)

    print(
        f"Translated {len(translated)}/{total} lines "
        f"(Multi-AI: {ai_count}, Backup: {fallback_count}, Singing: {sing_count}, "
        f"Dup-fixed: {dedup_fixed}, Num-flagged: {QA_STATS['number_mismatches']}, "
        f"Pitch-overrides: {QA_STATS['role_pitch_overrides']}, Raw kept: {raw_kept})."
    )

    if total > 0 and raw_kept > total * 0.5:
        raise RuntimeError(
            f"Translation failed for most lines (Raw kept: {raw_kept}/{total}). "
            f"Check provider keys/quotas in failure_summary.txt."
        )
    return translated


def format_ts(sec):
    m = int(sec // 60)
    s = int(sec % 60)
    return f"{m:02d}:{s:02d}"


def write_qa_report(translated_segs, glossary, singing_spans, out_path):
    voice_table = VOICE_CAST.get(TARGET_LANG, VOICE_CAST["en"])
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(
            f"=== QA REPORT ({TARGET_LANG.upper()}) | Lines={len(translated_segs)} | "
            f"SingingSpans={len(singing_spans)} | NumFlagged={QA_STATS['number_mismatches']} | "
            f"PitchOverrides={QA_STATS['role_pitch_overrides']} ===\n"
        )
        if singing_spans:
            f.write(f"Singing spans restored: {singing_spans}\n")
        f.write(f"Glossary chars={len(glossary.get('characters', {}))}, terms={len(glossary.get('terms', {}))}\n\n")
        for s in translated_segs:
            role = s.get("role", "male_lead")
            voice = "ORIGINAL_SONG" if (KEEP_ORIGINAL_SINGING and s.get("is_singing")) else voice_table.get(role, VOICE)
            f.write(
                f"[{format_ts(s['start'])}->{format_ts(s['end'])}] ({role} | {voice} | f0={s.get('f0')} | {s.get('source', '?')}) "
                f"SRC: {s.get('src_text', '')} || DUB: {s.get('text', '')}\n"
            )


def build_chapters(translated_segs, total_dur):
    if not translated_segs:
        return "00:00 Story Begins"
    step = max(300, int(total_dur // 6))
    lines = ["00:00 Introduction & Opening"]
    for t in range(step, int(total_dur) - 60, step):
        snippet = ""
        for seg in translated_segs:
            if seg["start"] >= t and not seg.get("is_singing"):
                words = (seg.get("text") or "").split()[:6]
                snippet = " ".join(words).strip(".,!?")
                break
        label = snippet.title() if len(snippet) > 6 else f"Chapter {len(lines) + 1}"
        lines.append(f"{format_ts(t)} {label}")
    return "\n".join(lines)


def generate_metadata_with_gemini(part_num, total_parts, sample_script, chapters_text):
    lang_name = "English" if TARGET_LANG == "en" else "Hindi"
    part_tag = f" | Part {part_num}" if total_parts > 1 else ""
    fallback_data = {
        "title": f"Everyone Mocked Him—Until He Proved Them All Wrong{part_tag}",
        "summary_hook": (
            "Underestimated and mocked by everyone around him, the main character rises up with skill and heart to turn everything around!\n\n"
            f"Watch this full episode dubbed in clear {lang_name} with immersive sound effects."
        ),
        "tags": [
            "dubbed drama", "chinese drama", "donghua", f"{lang_name.lower()} dubbed",
            "story recap", "full episode", "overpowered mc", "anime story", "full dubbed",
        ],
        "hook": "THEY REGRETTED IT",
        "thumb_prompt": (
            "Masterpiece 3D CGI key art thumbnail, Unreal Engine 5 render, 8k. "
            "On the right side: a confident charismatic young male hero in dramatic rim lighting with vivid background energy. "
            "On the left side: dark moody atmospheric smoke space for bold text. Sharp focus, no text, no watermark."
        ),
    }

    if not gemini_available():
        data = fallback_data
    else:
        prompt = f"""
You are a top viral YouTube strategist for dubbed Chinese Drama & 3D Donghua channels.
Read this {lang_name} story excerpt (Part {part_num} of {total_parts}):
---
{sample_script[:3000]}
---
Return STRICT JSON ONLY (no markdown fences) with these exact keys:
{{
  "title": "ONE-LINE high-CTR viral YouTube title (max 85 chars) accurately reflecting this story + '{part_tag}' at the end.",
  "summary_hook": "2 punchy paragraphs summarizing the real plot, conflict, and climax of this episode.",
  "tags": ["chinese drama", "donghua", "{lang_name.lower()} dubbed", "full dubbed", "story", "full episode", "viral story", "new episode 2026"],
  "hook": "2-3 WORD VIRAL THUMBNAIL TEXT IN ALL CAPS matching this episode",
  "thumb_prompt": "Masterpiece cinematic 8k key art thumbnail matching this story's main characters and conflict on the RIGHT side, with dark moody space on the LEFT third for bold text. Sharp focus, cinematic rim lighting, no text, no letters, no watermark."
}}
"""
        try:
            raw = call_gemini_rest([{"text": prompt}], timeout=40).strip()
            parsed = _parse_json_obj(raw)
            data = {**fallback_data, **parsed} if parsed else fallback_data
        except Exception as e:
            print(f"[Metadata Warning] Using viral fallback: {e}")
            data = fallback_data

    full_desc = (
        f"{data.get('summary_hook', '')}\n\n"
        f"⏱️ CHAPTERS:\n{chapters_text}\n\n"
        f"🔔 Subscribe for daily full-length dubbed episodes!\n"
        f"📌 Note: This episode features AI-assisted {lang_name} voice dubbing.\n\n"
        f"#Dubbed #FullEpisode #ChineseDrama #Donghua #Story"
    )
    data["description"] = full_desc
    return data


def generate_ai_thumbnail_bg(prompt, out_path):
    if not (CF_ACCOUNT_ID and CF_API_TOKEN and prompt) or PROVIDER_STATE["cloudflare"]["circuit_open"]:
        return False
    url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    headers = {"Authorization": f"Bearer {CF_API_TOKEN}", "Content-Type": "application/json"}
    try:
        r = requests.post(url, headers=headers, json={"prompt": prompt, "steps": 8}, timeout=45)
        if r.status_code == 200:
            img_b64 = r.json().get("result", {}).get("image")
            if img_b64:
                with open(out_path, "wb") as f:
                    f.write(base64.b64decode(img_b64))
                print("High-CTR AI thumbnail background generated!")
                return True
        else:
            print(f"[Thumb AI Skipped] HTTP {r.status_code} — using video frame fallback.")
    except Exception as e:
        print(f"[Thumb AI Warning] {e}")
    return False


def make_thumbnail(video_path, hook_text, thumb_prompt, out_jpg):
    bg_path = out_jpg + ".bg.png"
    used_ai = generate_ai_thumbnail_bg(thumb_prompt, bg_path)
    if used_ai and os.path.exists(bg_path):
        img = Image.open(bg_path).convert("RGB").resize((1280, 720))
    else:
        frame_jpg = out_jpg + ".frame.jpg"
        dur = get_duration(video_path)
        seek_t = min(max(dur * 0.25, 5.0), max(dur - 5.0, 0.0))
        run_cmd(["ffmpeg", "-y", "-ss", str(seek_t), "-i", video_path, "-frames:v", "1", "-q:v", "2", frame_jpg], timeout=60)
        img = Image.open(frame_jpg).convert("RGB").resize((1280, 720))
        if os.path.exists(frame_jpg):
            os.remove(frame_jpg)

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    for x in range(0, 560):
        odraw.line([(x, 0), (x, 720)], fill=(0, 0, 0, int(195 * (1 - x / 560.0))))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img)

    draw.rectangle([(48, 48), (330, 102)], fill=(220, 20, 20))
    badge_font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    b_font = ImageFont.truetype(badge_font_path, 30) if os.path.exists(badge_font_path) else ImageFont.load_default()
    draw.text((64, 58), "FULL DUBBED", font=b_font, fill=(255, 255, 255))

    words = (hook_text or "FULL STORY").upper().strip().split()
    if len(words) >= 3:
        lines = [" ".join(words[:len(words) // 2]), " ".join(words[len(words) // 2:])]
    elif len(words) == 2:
        lines = [words[0], words[1]]
    else:
        lines = [words[0]] if words else ["FULL", "STORY"]

    font_size = 112 if len(lines) == 2 else 125
    font = ImageFont.truetype(badge_font_path, font_size) if os.path.exists(badge_font_path) else ImageFont.load_default()

    start_y = 180 if len(lines) == 2 else 250
    colors = [(255, 230, 0), (255, 255, 255)]
    for idx, ln in enumerate(lines):
        y = start_y + idx * (font_size + 22)
        draw.text((54, y + 8), ln, font=font, fill=(0, 0, 0), stroke_width=10, stroke_fill=(0, 0, 0))
        draw.text((48, y), ln, font=font, fill=colors[idx % 2], stroke_width=7, stroke_fill=(0, 0, 0))

    img.save(out_jpg, "JPEG", quality=95)
    if os.path.exists(bg_path):
        os.remove(bg_path)


def clean_tts_text(text):
    if not text:
        return ""
    out = text
    if TARGET_LANG == "en":
        out = re.sub(r"\bh+m+p+h+\b", "Hmm.", out, flags=re.IGNORECASE)
        out = re.sub(r"\btsk\b", "Tch.", out, flags=re.IGNORECASE)
        out = re.sub(r"\bElder\s+Li\b", "Elder Lee", out, flags=re.IGNORECASE)
        out = re.sub(r"\b[Qq]i\b", "Chi", out)
        pattern = r"[^a-zA-Z0-9.,!?'\"\-\s]"
    else:
        pattern = r"[^\u0900-\u097F\u0964\u0965a-zA-Z0-9.,!?'\"\-\s]"
    return re.sub(r"\s+", " ", re.sub(pattern, " ", out)).strip()


HEAD_TAIL_TRIM_AF = (
    "silenceremove=start_periods=1:start_threshold=-42dB:start_silence=0.04,"
    "areverse,"
    "silenceremove=start_periods=1:start_threshold=-42dB:start_silence=0.04,"
    "areverse"
)


def build_atempo_filter(speed):
    parts = []
    rem = float(speed)
    while rem > 2.0:
        parts.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        parts.append("atempo=0.5")
        rem /= 0.5
    parts.append(f"atempo={rem:.4f}")
    return ",".join(parts)


def _decode_mp3_to_pcm(raw_mp3, sr_target=24000, af=None, max_dur=None):
    cmd = ["ffmpeg", "-v", "error", "-i", raw_mp3]
    if af:
        cmd.extend(["-af", af])
    if max_dur is not None:
        cmd.extend(["-t", f"{max_dur:.3f}"])
    cmd.extend(["-ar", str(sr_target), "-ac", "1", "-f", "f32le", "pipe:1"])
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
    if res.returncode != 0 or not res.stdout:
        return None
    n_bytes = len(res.stdout) - (len(res.stdout) % 4)
    if n_bytes <= 0:
        return None
    return np.frombuffer(res.stdout[:n_bytes], dtype=np.float32).copy()


async def tts_one(text, out_mp3, role=None):
    clean = clean_tts_text(text)
    if not clean or not SPEAKABLE_RE.search(clean):
        return False
    voice_table = VOICE_CAST.get(TARGET_LANG, VOICE_CAST["en"])
    voice = voice_table.get(role, VOICE) if role else VOICE
    rate, pitch = ROLE_PROSODY.get(role, ("+0%", "+0Hz")) if role else ("+0%", "+0Hz")
    for attempt in range(TTS_RETRIES):
        try:
            try:
                comm = edge_tts.Communicate(clean, voice, rate=rate, pitch=pitch)
                await asyncio.wait_for(comm.save(out_mp3), timeout=TTS_TIMEOUT_SEC)
            except Exception:
                comm = edge_tts.Communicate(clean, voice)
                await asyncio.wait_for(comm.save(out_mp3), timeout=TTS_TIMEOUT_SEC)
            if os.path.exists(out_mp3) and os.path.getsize(out_mp3) >= 400:
                return True
        except asyncio.TimeoutError:
            print(f"[TTS Timeout] >{TTS_TIMEOUT_SEC}s attempt {attempt + 1}/{TTS_RETRIES}")
        except Exception as e:
            print(f"[TTS Warning] attempt {attempt + 1}/{TTS_RETRIES}: {e}")
        if os.path.exists(out_mp3):
            try:
                os.remove(out_mp3)
            except OSError:
                pass
        await asyncio.sleep(0.6 * (attempt + 1))
    return False


async def _tts_batch_async(segments, temp_dir, concurrency=TTS_CONCURRENCY):
    sem = asyncio.Semaphore(concurrency)
    results = {}
    done = 0
    ok_count = 0
    consec_fail = 0
    abort_tts = False
    total = len(segments)

    async def worker(idx, seg):
        nonlocal done, ok_count, consec_fail, abort_tts
        if abort_tts:
            results[idx] = ""
            return
        text = seg.get("text", "")
        if (KEEP_ORIGINAL_SINGING and seg.get("is_singing")) or not text or not SPEAKABLE_RE.search(clean_tts_text(text)):
            results[idx] = ""
            done += 1
            if done % 100 == 0 or done == total:
                msg = f"{done}/{total} lines ready (OK: {ok_count})"
                set_status("tts", msg)
                print(f"[TTS Progress] {msg}")
            return
        raw_mp3 = os.path.join(temp_dir, f"s_{idx:05d}.mp3")
        async with sem:
            if abort_tts or time.time() >= DEADLINE_TS:
                results[idx] = ""
                return
            ok = await tts_one(text, raw_mp3, role=seg.get("role"))
        results[idx] = raw_mp3 if ok else ""
        done += 1
        if ok:
            ok_count += 1
            consec_fail = 0
        else:
            consec_fail += 1
            if consec_fail >= 30:
                abort_tts = True
                print(f"[TTS Abort] {consec_fail} consecutive failures detected (IP block/network issue).")
        if done % 100 == 0 or done == total:
            msg = f"{done}/{total} lines ready (OK: {ok_count})"
            set_status("tts", msg)
            print(f"[TTS Progress] {msg}")

    for start_i in range(0, total, 100):
        check_deadline("edge-tts generation")
        if abort_tts:
            break
        chunk = segments[start_i:start_i + 100]
        await asyncio.gather(*(worker(start_i + k, seg) for k, seg in enumerate(chunk)))
    return results


def _fit_one_clip(args):
    j, seg, raw_mp3, next_start, total_dur, sr_target = args
    if not raw_mp3 or not os.path.exists(raw_mp3):
        return j, 0, None

    start_t = max(0.0, float(seg["start"]))
    end_t = min(float(seg["end"]), total_dur)
    try:
        if start_t >= total_dur - 0.08 or end_t <= start_t + 0.08:
            return j, 0, None

        raw_slot_dur = max(0.18, end_t - start_t)
        if next_start is not None:
            allowed_until_next = next_start - start_t - 0.06
            if allowed_until_next <= 0.15:
                max_slot_dur = max(0.12, min(raw_slot_dur, total_dur - start_t - 0.05))
            else:
                # Borrow up to 1.0s of trailing gap before accelerating speech
                max_slot_dur = min(raw_slot_dur + 1.0, allowed_until_next)
                max_slot_dur = max(0.15, min(max_slot_dur, total_dur - start_t - 0.05))
        else:
            max_slot_dur = max(0.18, total_dur - start_t - 0.10)

        # Trim ONLY leading/trailing dead air — preserves natural internal comma pauses!
        clip = _decode_mp3_to_pcm(raw_mp3, sr_target=sr_target, af=HEAD_TAIL_TRIM_AF)
        if clip is None or len(clip) == 0:
            clip = _decode_mp3_to_pcm(raw_mp3, sr_target=sr_target)
        if clip is None or len(clip) == 0:
            return j, 0, None

        tts_dur = len(clip) / float(sr_target)
        if tts_dur <= 0.08:
            return j, 0, None

        rms_check = float(np.sqrt(np.mean(clip * clip)))
        if rms_check < 0.002:
            return j, 0, None

        if tts_dur > max_slot_dur:
            ratio = min(tts_dur / max_slot_dur, MAX_ATEMPO)
            fade_st = max(0.0, max_slot_dur - 0.04)
            af = f"{HEAD_TAIL_TRIM_AF},{build_atempo_filter(ratio)},afade=t=out:st={fade_st:.3f}:d=0.04"
            fitted = _decode_mp3_to_pcm(raw_mp3, sr_target=sr_target, af=af, max_dur=max_slot_dur)
            if fitted is not None and len(fitted) > 0:
                clip = fitted

        rms = float(np.sqrt(np.mean(clip * clip)))
        peak = float(np.max(np.abs(clip)))
        if rms > 0.004 and peak > 1e-4:
            gain = min(0.14 / rms, 0.90 / peak, 2.5)
            clip = clip * gain

        start_sample = max(0, int(round(start_t * sr_target)))
        return j, start_sample, clip
    except Exception as e:
        print(f"[Audio Place Warning] seg {j}: {e}")
        return j, 0, None
    finally:
        if os.path.exists(raw_mp3):
            try:
                os.remove(raw_mp3)
            except OSError:
                pass


def build_synced_audio_track(segments, total_dur, out_wav, temp_dir):
    sr_target = 24000
    total_samples = max(1, int(math.ceil(total_dur * sr_target)))
    timeline = np.zeros(total_samples, dtype=np.float32)

    if not segments:
        sf.write(out_wav, timeline, sr_target, subtype="PCM_16")
        return

    segments = sorted(segments, key=lambda x: x["start"])
    print(f"Generating {len(segments)} Edge-TTS multi-voice lines (concurrency={TTS_CONCURRENCY}, timeout={TTS_TIMEOUT_SEC}s)...")
    mp3_map = asyncio.run(_tts_batch_async(segments, temp_dir, concurrency=TTS_CONCURRENCY))

    num_segs = len(segments)
    tts_ok_count = 0
    tts_fail_count = 0
    workers = max(2, os.cpu_count() or 2)

    batch_sz = 100
    for b_start in range(0, num_segs, batch_sz):
        check_deadline("audio timeline assembly")
        tasks = []
        for j in range(b_start, min(b_start + batch_sz, num_segs)):
            next_start = float(segments[j + 1]["start"]) if j + 1 < num_segs else None
            tasks.append((j, segments[j], mp3_map.get(j, ""), next_start, total_dur, sr_target))

        with ThreadPoolExecutor(max_workers=workers) as ex:
            for _j, start_sample, clip in ex.map(_fit_one_clip, tasks):
                if clip is None or len(clip) == 0:
                    tts_fail_count += 1
                    continue
                end_sample = min(total_samples, start_sample + len(clip))
                if end_sample > start_sample:
                    timeline[start_sample:end_sample] += clip[:end_sample - start_sample]
                    tts_ok_count += 1
                else:
                    tts_fail_count += 1

    np.clip(timeline, -0.98, 0.98, out=timeline)
    sf.write(out_wav, timeline, sr_target, subtype="PCM_16")
    print(f"[TTS Summary] OK: {tts_ok_count}, Failed/Skipped: {tts_fail_count}")
    if num_segs >= 10 and tts_ok_count == 0:
        raise RuntimeError("Edge-TTS failed for ALL lines (possible IP block or network outage).")


def build_fixed_blue_background(width, height, out_png):
    img = Image.new("RGB", (width, height), (10, 18, 38))
    draw = ImageDraw.Draw(img)
    for y in range(height):
        t = y / max(1, height - 1)
        r = int(10 + 16 * t)
        g = int(18 + 36 * t)
        b = int(38 + 78 * t)
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    cx, cy = width // 2, int(height * 0.48)
    rx, ry = int(width * 0.36), int(height * 0.34)
    for step in range(6, 0, -1):
        alpha = int(14 * step)
        gdraw.ellipse(
            [(cx - rx * step // 6, cy - ry * step // 6), (cx + rx * step // 6, cy + ry * step // 6)],
            fill=(30, 110, 235, alpha),
        )
    img = Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB")
    img.save(out_png, "PNG")


def draw_pill_badge(draw, x, y, w, h, fill_rgb, border_rgb, label, font):
    radius = max(12, h // 2)
    draw.rounded_rectangle([(x, y), (x + w, y + h)], radius=radius, fill=fill_rgb, outline=border_rgb, width=3)
    bbox = draw.textbbox((0, 0), label, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((x + (w - tw) // 2, y + (h - th) // 2 - 2), label, font=font, fill=(255, 255, 255))


def create_card_clip(title_text, sub_text, voice_text, width, height, out_mp4, part_footer=""):
    card_img, voice_mp3 = out_mp4 + ".png", out_mp4 + ".mp3"
    build_fixed_blue_background(width, height, card_img)

    img = Image.open(card_img).convert("RGB")
    draw = ImageDraw.Draw(img)

    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    f_title = ImageFont.truetype(font_path, max(34, int(height * 0.068))) if os.path.exists(font_path) else ImageFont.load_default()
    f_sub = ImageFont.truetype(font_path, max(22, int(height * 0.04))) if os.path.exists(font_path) else ImageFont.load_default()
    f_pill = ImageFont.truetype(font_path, max(20, int(height * 0.034))) if os.path.exists(font_path) else ImageFont.load_default()

    pad = max(24, int(min(width, height) * 0.04))
    draw.rounded_rectangle([(pad, pad), (width - pad, height - pad)], radius=24, outline=(96, 165, 250), width=4)

    bbox1 = draw.textbbox((0, 0), title_text, font=f_title)
    draw.text(((width - (bbox1[2] - bbox1[0])) // 2, int(height * 0.16)), title_text, font=f_title, fill=(255, 220, 0), stroke_width=4, stroke_fill=(0, 0, 0))

    y = int(height * 0.30)
    for ln in sub_text.splitlines():
        bbox2 = draw.textbbox((0, 0), ln, font=f_sub)
        draw.text(((width - (bbox2[2] - bbox2[0])) // 2, y), ln, font=f_sub, fill=(241, 245, 249), stroke_width=2, stroke_fill=(0, 0, 0))
        y += (bbox2[3] - bbox2[1]) + 14

    pill_h = max(52, int(height * 0.085))
    pill_w = max(170, int(width * 0.21))
    gap = max(20, int(width * 0.03))
    total_w = pill_w * 3 + gap * 2
    start_x = (width - total_w) // 2
    pill_y = int(height * 0.56)

    draw_pill_badge(draw, start_x, pill_y, pill_w, pill_h, (37, 99, 235), (147, 197, 253), "LIKE", f_pill)
    draw_pill_badge(draw, start_x + pill_w + gap, pill_y, pill_w, pill_h, (220, 38, 38), (254, 202, 202), "SUBSCRIBE", f_pill)
    draw_pill_badge(draw, start_x + (pill_w + gap) * 2, pill_y, pill_w, pill_h, (15, 118, 110), (153, 246, 228), "COMMENT", f_pill)

    if part_footer:
        bbox3 = draw.textbbox((0, 0), part_footer, font=f_sub)
        draw.text(
            ((width - (bbox3[2] - bbox3[0])) // 2, int(height * 0.76)),
            part_footer,
            font=f_sub,
            fill=(253, 224, 71),
            stroke_width=3,
            stroke_fill=(0, 0, 0),
        )

    img.save(card_img, "PNG")

    ok = asyncio.run(tts_one(voice_text, voice_mp3))
    if ok and os.path.exists(voice_mp3):
        dur = max(4.0, get_duration(voice_mp3) + 0.6)
        run_cmd([
            "ffmpeg", "-y", "-loop", "1", "-t", f"{dur:.3f}",
            "-i", card_img, "-i", voice_mp3,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            "-shortest", out_mp4,
        ], timeout=120)
    else:
        run_cmd([
            "ffmpeg", "-y", "-loop", "1", "-t", "4.0",
            "-i", card_img, "-f", "lavfi", "-t", "4.0", "-i", "anullsrc=r=44100:cl=stereo",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4,
        ], timeout=120)
    for f in (card_img, voice_mp3):
        if os.path.exists(f):
            os.remove(f)


def get_video_resolution(video_path):
    out = run_cmd([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", video_path,
    ], timeout=60).strip()
    w, h = out.split("x")
    return int(w), int(h)


def attach_intro_outro(main_mp4, part_num, total_parts, work_dir, out_final_mp4):
    if not USE_INTRO_OUTRO:
        return main_mp4

    w, h = get_video_resolution(main_mp4)
    intro_mp4 = os.path.join(work_dir, f"intro_{part_num}.mp4")
    outro_mp4 = os.path.join(work_dir, f"outro_{part_num}.mp4")

    if TARGET_LANG == "hi":
        intro_voice = FIXED_INTRO_VOICE_HI
        outro_base_voice = FIXED_OUTRO_VOICE_HI
    else:
        intro_voice = FIXED_INTRO_VOICE_EN
        outro_base_voice = FIXED_OUTRO_VOICE_EN

    create_card_clip(FIXED_INTRO_TITLE, FIXED_INTRO_SUB, intro_voice, w, h, intro_mp4, part_footer="")

    if part_num < total_parts:
        outro_voice = (
            f"{outro_base_voice} अगला पार्ट {part_num + 1} जल्द आएगा।"
            if TARGET_LANG == "hi"
            else f"{outro_base_voice} Part {part_num + 1} is coming soon."
        )
        outro_footer = f"NEXT: PART {part_num + 1} COMING SOON"
    else:
        outro_voice = (
            f"{outro_base_voice} कहानी यहीं खत्म होती है।"
            if TARGET_LANG == "hi"
            else f"{outro_base_voice} Story finale."
        )
        outro_footer = "FINALE — MORE STORIES COMING SOON"

    create_card_clip(FIXED_OUTRO_TITLE, FIXED_OUTRO_SUB, outro_voice, w, h, outro_mp4, part_footer=outro_footer)

    run_cmd([
        "ffmpeg", "-y", "-i", intro_mp4, "-i", main_mp4, "-i", outro_mp4,
        "-filter_complex",
        "[0:v]setsar=1[v0];[1:v]setsar=1[v1];[2:v]setsar=1[v2];"
        "[0:a]aresample=44100,aformat=channel_layouts=stereo[a0];"
        "[1:a]aresample=44100,aformat=channel_layouts=stereo[a1];"
        "[2:a]aresample=44100,aformat=channel_layouts=stereo[a2];"
        "[v0][a0][v1][a1][v2][a2]concat=n=3:v=1:a=1[outv][outa]",
        "-map", "[outv]", "-map", "[outa]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out_final_mp4,
    ], timeout=CMD_TIMEOUT_SEC)
    for f in (intro_mp4, outro_mp4):
        if os.path.exists(f):
            os.remove(f)
    return out_final_mp4


def get_youtube_client():
    if not TOKEN_JSON_2:
        return None
    try:
        creds = Credentials.from_authorized_user_info(json.loads(TOKEN_JSON_2))
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
        return build("youtube", "v3", credentials=creds)
    except Exception as e:
        print(f"[YouTube Auth Skipped] Token invalid/expired ({e}). Video will still be saved in GitHub Artifacts.")
        return None


def upload_to_youtube(youtube, video_path, thumb_path, meta):
    if youtube is None:
        print("[YouTube Upload Skipped] Download dubbed MP4 & thumbnail from GitHub Artifacts.")
        return
    try:
        lang_code = "en" if TARGET_LANG == "en" else "hi"
        body = {
            "snippet": {
                "title": meta["title"][:98],
                "description": meta["description"][:4900],
                "tags": meta.get("tags", [])[:20],
                "categoryId": "24",
                "defaultLanguage": lang_code,
                "defaultAudioLanguage": lang_code,
            },
            "status": {
                "privacyStatus": "private",
                "embeddable": True,
                "publicStatsViewable": True,
                "selfDeclaredMadeForKids": False,
                "containsSyntheticMedia": True,
            },
        }
        media = MediaFileUpload(video_path, chunksize=5 * 1024 * 1024, resumable=True)
        req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
        resp, retry = None, 0
        while resp is None:
            try:
                status, resp = req.next_chunk()
                if status:
                    print(f"Upload progress: {int(status.progress() * 100)}%")
                    retry = 0
            except Exception as e:
                retry += 1
                if retry > 5:
                    raise RuntimeError(f"Upload failed after 5 retries: {e}")
                time.sleep(10 * retry)
        vid_id = resp["id"]
        print(f"Uploaded video ID: https://youtu.be/{vid_id}")
        if os.path.exists(thumb_path):
            try:
                youtube.thumbnails().set(
                    videoId=vid_id,
                    media_body=MediaFileUpload(thumb_path, mimetype="image/jpeg"),
                ).execute()
                print("High-CTR Thumbnail uploaded successfully!")
            except Exception as e:
                print(f"[Thumbnail Warning] {e}")
    except Exception as e:
        print(f"[YouTube Upload Failed - Non-Fatal] {e}. Download dubbed files from GitHub Artifacts.")


def process_one_part(part_mp4, part_num, total_parts, youtube):
    t_start = time.time()
    part_dir = os.path.join(WORK_DIR, f"part_{part_num}")
    temp_dir = os.path.join(part_dir, "tmp_segs")
    os.makedirs(temp_dir, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    fmt_dur = get_duration(part_mp4)
    v_start = get_stream_start_time(part_mp4, "v:0")
    a_start = get_stream_start_time(part_mp4, "a:0")
    v_dur = get_stream_duration(part_mp4, "v:0") or fmt_dur
    av_offset = a_start - v_start
    video_has_audio = has_audio_stream(part_mp4)

    print(
        f"=== START PART {part_num}/{total_parts} "
        f"({v_dur / 60:.1f} min, audio={video_has_audio}, "
        f"v_start={v_start:.3f}s, a_start={a_start:.3f}s, av_offset={av_offset:+.3f}s) ==="
    )

    if not video_has_audio:
        raise RuntimeError("Input video has no audio track to dub.")

    # Stage 1: Demucs FIRST (when USE_SEPARATOR=1) so Chinese voices are stripped
    # from BGM/fighting AND Whisper listens strictly to isolated pure Chinese speech!
    bg_source = None
    whisper_wav = ""
    voc_44k_wav = ""
    is_isolated_vocals = False

    if USE_SEPARATOR:
        try:
            t0 = time.time()
            bg_source, whisper_wav, voc_44k_wav = separate_audio_with_demucs(
                part_mp4, part_dir, av_offset=av_offset, target_dur=v_dur
            )
            is_isolated_vocals = True
            print(
                f"[Stage Time] Demucs done in {(time.time() - t0) / 60:.1f} min "
                f"(clean fighting/BGM saved, pure vocals ready for Whisper)"
            )
        except TimeoutError:
            raise
        except Exception as e:
            warn_msg = (
                f"[Separator Error] Demucs failed: {e}\n"
                f"Muting original Chinese background completely so ZERO Chinese voice leaks!"
            )
            print(warn_msg)
            with open(os.path.join(OUTPUT_DIR, f"demucs_warning_part_{part_num}.txt"), "w", encoding="utf-8") as wf:
                wf.write(warn_msg)
            bg_source = None
            whisper_wav = ""
            voc_44k_wav = ""
            is_isolated_vocals = False

    if not whisper_wav:
        whisper_wav = os.path.join(part_dir, "orig_full.wav")
        sync_af = build_sync_audio_filter(av_offset, v_dur, sr=16000, channels=1)
        run_cmd(["ffmpeg", "-y", "-i", part_mp4, "-vn", "-af", sync_af, "-ac", "1", "-ar", "16000", whisper_wav], timeout=300)

    # Stage 2: Whisper Transcription (task="transcribe", word_timestamps=True + vocals-only onset snap!)
    set_status("whisper", f"part {part_num}")
    t0 = time.time()
    raw_segs = transcribe_with_whisper(whisper_wav, v_dur, is_isolated_vocals=is_isolated_vocals)

    # Compute acoustic F0 pitch hints & detect untranscribed singing gaps BEFORE deleting whisper_wav
    attach_pitch_hints(raw_segs, whisper_wav)
    gap_singing_spans = (
        detect_untranscribed_singing_gaps(whisper_wav, raw_segs, v_dur)
        if (is_isolated_vocals and KEEP_ORIGINAL_SINGING)
        else []
    )
    if os.path.exists(whisper_wav):
        os.remove(whisper_wav)

    raw_path = os.path.join(OUTPUT_DIR, f"raw_segments_{TARGET_LANG}_part_{part_num}.json")
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(raw_segs, f, ensure_ascii=False, indent=2)
    print(f"[Stage Time] Whisper done in {(time.time() - t0) / 60:.1f} min (saved {raw_path})")

    # Stage 3: Glossary
    set_status("glossary", f"part {part_num}")
    t0 = time.time()
    glossary = build_story_glossary(raw_segs)
    glossary_path = os.path.join(OUTPUT_DIR, f"glossary_{TARGET_LANG}_part_{part_num}.json")
    with open(glossary_path, "w", encoding="utf-8") as f:
        json.dump(glossary, f, ensure_ascii=False, indent=2)
    print(f"Saved locked glossary: {glossary_path} ({(time.time() - t0):.1f}s)")

    # Stage 4: Translation (Multi-voice role tagging + number validator + singing detection)
    set_status("translation", f"part {part_num}")
    t0 = time.time()
    script_path = os.path.join(OUTPUT_DIR, f"dubbed_script_{TARGET_LANG}_part_{part_num}.json")
    translated_segs = translate_all_segments(
        raw_segs, glossary, batch_size=TRANSLATE_BATCH_SIZE, checkpoint_path=script_path
    )
    with open(script_path, "w", encoding="utf-8") as f:
        json.dump(translated_segs, f, ensure_ascii=False, indent=2)

    all_singing_spans = list(gap_singing_spans)
    if KEEP_ORIGINAL_SINGING and is_isolated_vocals:
        for s in translated_segs:
            if s.get("is_singing"):
                all_singing_spans.append((max(0.0, float(s["start"]) - 0.35), float(s["end"]) + 0.35))
    all_singing_spans = merge_time_spans(all_singing_spans)
    QA_STATS["singing_spans"] = len(all_singing_spans)

    qa_path = os.path.join(OUTPUT_DIR, f"qa_report_{TARGET_LANG}_part_{part_num}.txt")
    write_qa_report(translated_segs, glossary, all_singing_spans, qa_path)
    print(f"[Stage Time] Translation done in {(time.time() - t0) / 60:.1f} min (saved {script_path}, {qa_path})")

    sample_script = " ".join([s["text"] for s in translated_segs[:80] if s.get("text") and not s.get("is_singing")])
    chapters_text = build_chapters(translated_segs, v_dur)

    # Stage 5: Edge-TTS Multi-Voice & Sample-Accurate Timeline
    set_status("tts", f"part {part_num}")
    t0 = time.time()
    merged_audio = os.path.join(part_dir, "merged_dub.wav")
    build_synced_audio_track(translated_segs, v_dur, merged_audio, temp_dir)
    shutil.rmtree(temp_dir, ignore_errors=True)
    print(f"[Stage Time] Edge-TTS & timeline done in {(time.time() - t0) / 60:.1f} min")

    # Stage 6: Clean Audio Mix + Smooth Singing Restore + PTS-Matched Video Mux
    # STRICT GUARANTEE: Spoken Chinese is NEVER mixed back in; original song audio is restored
    # ONLY inside verified singing spans when Demucs succeeded & KEEP_ORIGINAL_SINGING=1.
    set_status("muxing", f"part {part_num}")
    main_dub_mp4 = os.path.join(part_dir, f"main_part_{part_num}.mp4")
    v_delay_ms = int(round(v_start * 1000.0)) if v_start > 0.015 else 0
    delay_suffix = f",adelay={v_delay_ms}:all=1" if v_delay_ms >= 15 else ""
    out_t = f"{v_dur + max(0.0, v_start):.3f}"
    pad_trim = f"aresample=44100,aformat=channel_layouts=stereo,apad=whole_dur={v_dur:.4f},atrim=0:{v_dur:.4f},asetpts=PTS-STARTPTS"

    if bg_source and os.path.exists(bg_source) and BG_VOLUME > 0:
        inputs = ["-i", part_mp4, "-i", bg_source, "-i", merged_audio]
        bg_in, dub_in = "1:a", "2:a"
        if USE_AUTO_DUCKING:
            print(
                f"Mixing CLEAN Demucs BGM/Fighting (vol={BG_VOLUME}) + {TARGET_LANG.upper()} dub "
                f"(vol={DUB_VOLUME}, auto-ducking=strong, v_delay={v_delay_ms}ms)..."
            )
            mix_fc = (
                f"[{bg_in}]{pad_trim},volume={BG_VOLUME}[bg];"
                f"[{dub_in}]{pad_trim},volume={DUB_VOLUME},asplit=2[dub_sc][dub_mix];"
                f"[bg][dub_sc]sidechaincompress=threshold=0.015:ratio=14:attack=5:release=260[bg_duck];"
                f"[bg_duck][dub_mix]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
                f"alimiter=limit=0.95[outa]"
            )
        else:
            mix_fc = (
                f"[{bg_in}]{pad_trim},volume={BG_VOLUME}[bg];"
                f"[{dub_in}]{pad_trim},volume={DUB_VOLUME}[dub];"
                f"[bg][dub]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
                f"alimiter=limit=0.95[outa]"
            )

        if KEEP_ORIGINAL_SINGING and all_singing_spans and voc_44k_wav and os.path.exists(voc_44k_wav):
            mixed_pre_wav = os.path.join(part_dir, "mixed_pre.wav")
            # Build synced pre-mix WAV (no v_delay yet so sample 0 matches bg_source & voc_44k_wav!)
            run_cmd([
                "ffmpeg", "-y",
                "-i", bg_source, "-i", merged_audio,
                "-filter_complex", mix_fc.replace("[1:a]", "[0:a]").replace("[2:a]", "[1:a]"),
                "-map", "[outa]",
                "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2",
                mixed_pre_wav,
            ], timeout=600)
            blend_singing_spans_into_mix(mixed_pre_wav, bg_source, voc_44k_wav, all_singing_spans)
            final_af = f"{pad_trim}{delay_suffix},alimiter=limit=0.95"
            run_cmd([
                "ffmpeg", "-y",
                "-i", part_mp4, "-i", mixed_pre_wav,
                "-filter_complex", f"[1:a]{final_af}[outa]",
                "-map", "0:v:0", "-map", "[outa]",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", "-t", out_t,
                main_dub_mp4,
            ], timeout=600)
            if os.path.exists(mixed_pre_wav):
                os.remove(mixed_pre_wav)
        else:
            filter_complex = mix_fc.replace("alimiter=limit=0.95[outa]", f"alimiter=limit=0.95{delay_suffix}[outa]")
            run_cmd([
                "ffmpeg", "-y",
                *inputs,
                "-filter_complex", filter_complex,
                "-map", "0:v:0",
                "-map", "[outa]",
                "-c:v", "copy",
                "-c:a", "aac",
                "-b:a", "192k",
                "-movflags", "+faststart",
                "-t", out_t,
                main_dub_mp4,
            ], timeout=600)
    else:
        print(
            f"Muxing PURE {TARGET_LANG.upper()} dub ONLY (original Chinese track MUTED, v_delay={v_delay_ms}ms)..."
        )
        filter_complex = (
            f"[1:a]{pad_trim},volume={DUB_VOLUME},alimiter=limit=0.95{delay_suffix}[outa]"
        )
        run_cmd([
            "ffmpeg", "-y",
            "-i", part_mp4,
            "-i", merged_audio,
            "-filter_complex", filter_complex,
            "-map", "0:v:0",
            "-map", "[outa]",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-movflags", "+faststart",
            "-t", out_t,
            main_dub_mp4,
        ], timeout=600)

    for cleanup_f in (merged_audio, bg_source, voc_44k_wav):
        if cleanup_f and os.path.exists(cleanup_f):
            os.remove(cleanup_f)

    # Stage 7: Optional Intro/Outro + Metadata + Thumbnail
    set_status("finalize", f"part {part_num}")
    final_candidate = os.path.join(part_dir, f"final_part_{part_num}.mp4")
    final_mp4 = attach_intro_outro(main_dub_mp4, part_num, total_parts, part_dir, final_candidate)
    if final_mp4 != main_dub_mp4 and os.path.exists(main_dub_mp4):
        os.remove(main_dub_mp4)

    meta = generate_metadata_with_gemini(part_num, total_parts, sample_script, chapters_text)
    saved_mp4 = os.path.join(OUTPUT_DIR, f"dubbed_{TARGET_LANG}_part_{part_num}.mp4")
    saved_jpg = os.path.join(OUTPUT_DIR, f"thumb_{TARGET_LANG}_part_{part_num}.jpg")
    saved_meta = os.path.join(OUTPUT_DIR, f"metadata_{TARGET_LANG}_part_{part_num}.json")

    shutil.move(final_mp4, saved_mp4)
    make_thumbnail(saved_mp4, meta.get("hook", "FULL STORY"), meta.get("thumb_prompt", ""), saved_jpg)
    with open(saved_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"Saved dubbed output for GitHub Artifacts: {saved_mp4}")

    # Stage 8: Optional YouTube Upload
    set_status("upload", f"part {part_num}")
    upload_to_youtube(youtube, saved_mp4, saved_jpg, meta)
    print(f"=== FINISHED PART {part_num} IN {(time.time() - t_start) / 60:.1f} MIN ===")


def main():
    signal.signal(signal.SIGTERM, _handle_termination_signal)
    signal.signal(signal.SIGINT, _handle_termination_signal)

    try:
        set_status("init", "")
        print(
            f"[Config] PART_MIN={PART_MINUTES}, WHISPER={WHISPER_MODEL_SIZE} "
            f"(beam={WHISPER_BEAM_SIZE}, word_ts={WORD_TIMESTAMPS}), "
            f"SEP={USE_SEPARATOR}, KEEP_BG={KEEP_ORIG_AUDIO}, BG_VOL={BG_VOLUME}, "
            f"PITCH_GUARD={USE_PITCH_GUARD}, KEEP_SINGING={KEEP_ORIGINAL_SINGING}, "
            f"MAX_ATEMPO={MAX_ATEMPO}, SKIP_UNTRANSLATED={SKIP_UNTRANSLATED_TTS}, "
            f"MAX_RUNTIME_MIN={MAX_RUNTIME_MIN}"
        )
        print(
            f"[Keys Loaded] GEMINI={bool(GEMINI_API_KEY)}, GROQ={bool(GROQ_API_KEY)}, "
            f"OPENROUTER={bool(OPENROUTER_API_KEY)}, CLOUDFLARE={bool(CF_ACCOUNT_ID and CF_API_TOKEN)}, "
            f"YOUTUBE={bool(TOKEN_JSON_2)}"
        )
        if not INPUT_URL:
            raise RuntimeError("INPUT Google Drive URL is missing.")
        if os.path.exists(WORK_DIR):
            shutil.rmtree(WORK_DIR)
        os.makedirs(WORK_DIR, exist_ok=True)
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        set_status("download", "")
        raw_video = os.path.join(WORK_DIR, "input_video.mp4")
        download_video(INPUT_URL, raw_video)

        set_status("parts_setup", "")
        total_dur = get_duration(raw_video)
        num_parts = max(1, math.ceil(total_dur / PART_SEC))
        print(f"Total video: {total_dur / 60:.1f} min -> {num_parts} part(s) of {PART_MINUTES} min")
        if START_PART > num_parts:
            raise RuntimeError(f"START_PART={START_PART} exceeds total parts ({num_parts}).")

        end_part = min(num_parts, START_PART + MAX_PARTS_PER_RUN - 1)
        set_status("youtube_auth", "")
        youtube = get_youtube_client() if UPLOAD_TO_YOUTUBE else None

        for p in range(START_PART - 1, end_part):
            set_status(f"part_{p + 1}", "slicing")
            part_mp4 = os.path.join(WORK_DIR, f"src_part_{p + 1}.mp4")
            if num_parts == 1 and end_part == 1:
                shutil.move(raw_video, part_mp4)
            else:
                start_s = p * PART_SEC
                dur_s = min(PART_SEC, total_dur - start_s)
                run_cmd([
                    "ffmpeg", "-y",
                    "-ss", str(start_s),
                    "-t", str(dur_s),
                    "-i", raw_video,
                    "-map", "0:v:0",
                    "-map", "0:a:0?",
                    "-c", "copy",
                    "-avoid_negative_ts", "make_zero",
                    part_mp4,
                ], timeout=300)
                if p + 1 == end_part and os.path.exists(raw_video):
                    os.remove(raw_video)

            process_one_part(part_mp4, p + 1, num_parts, youtube)
            if os.path.exists(part_mp4):
                os.remove(part_mp4)
    except SystemExit:
        raise
    except Exception as e:
        save_failure_diagnostics(RUN_STATUS.get("stage", "unknown"), e)
        raise


if __name__ == "__main__":
    main()

