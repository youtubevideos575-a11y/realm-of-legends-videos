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
import difflib
import traceback
import subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import requests
import numpy as np
import soundfile as sf
import gdown
import edge_tts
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

# Subtitle source:
#   "ocr"     = read hardcoded on-screen English subtitles directly (DEFAULT)
#   "whisper" = transcribe audio with faster-whisper (for videos with NO burned-in subtitles)
SUB_SOURCE = os.environ.get("SUB_SOURCE", "ocr").strip().lower()
OCR_LANG = os.environ.get("OCR_LANG", "en").strip().lower()
OCR_FPS = max(2, min(8, int(os.environ.get("OCR_FPS", "5").strip() or "5")))
OCR_MIN_FRAMES = max(1, min(5, int(os.environ.get("OCR_MIN_FRAMES", "2").strip() or "2")))
OCR_MAX_GAP_FRAMES = max(0, min(2, int(os.environ.get("OCR_MAX_GAP_FRAMES", "1").strip() or "1")))
OCR_WORD_MIN_CONF = float(os.environ.get("OCR_WORD_MIN_CONF", "38").strip() or "38")
OCR_LINE_MIN_CONF = float(os.environ.get("OCR_LINE_MIN_CONF", "48").strip() or "48")
SUB_CROP_Y_START = max(0.45, min(0.90, float(os.environ.get("SUB_CROP_Y_START", "0.68").strip() or "0.68")))
SUB_CROP_Y_END = max(0.80, min(1.00, float(os.environ.get("SUB_CROP_Y_END", "0.97").strip() or "0.97")))
SUB_CROP_X_MARGIN = max(0.0, min(0.15, float(os.environ.get("SUB_CROP_X_MARGIN", "0.03").strip() or "0.03")))
OCR_MIN_LINES_FOR_5MIN = 10

_raw_start_part = os.environ.get("START_PART", "1").strip()
START_PART = max(1, int(_raw_start_part)) if _raw_start_part.isdigit() else 1
MAX_PARTS_PER_RUN = 1  # Har run mein 1 part (safe finish)

PART_MINUTES = max(10, min(120, int(os.environ.get("PART_MINUTES", "30").strip() or "30")))
PART_SEC = PART_MINUTES * 60

MAX_ATEMPO = float(os.environ.get("MAX_ATEMPO", "1.45").strip() or "1.45")
TTS_CONCURRENCY = max(1, min(6, int(os.environ.get("TTS_CONCURRENCY", "4").strip() or "4")))
TTS_TIMEOUT_SEC = max(10, min(60, int(os.environ.get("TTS_TIMEOUT_SEC", "25").strip() or "25")))
TTS_RETRIES = max(1, min(4, int(os.environ.get("TTS_RETRIES", "3").strip() or "3")))
CMD_TIMEOUT_SEC = max(120, int(os.environ.get("CMD_TIMEOUT_SEC", "1800").strip() or "1800"))
MAX_RUNTIME_MIN = max(30, int(os.environ.get("MAX_RUNTIME_MIN", "325").strip() or "325"))
DEADLINE_TS = RUN_START_TS + MAX_RUNTIME_MIN * 60

USE_SEPARATOR = os.environ.get("USE_SEPARATOR", "1").strip() == "1"
KEEP_ORIG_AUDIO = USE_SEPARATOR
KEEP_ORIGINAL_SINGING = os.environ.get("KEEP_ORIGINAL_SINGING", "1").strip() == "1"
USE_PITCH_GUARD = os.environ.get("USE_PITCH_GUARD", "1").strip() == "1"
USE_AUTO_DUCKING = os.environ.get("USE_AUTO_DUCKING", "1").strip() == "1"
DEMUCS_MODEL = os.environ.get("DEMUCS_MODEL", "htdemucs").strip()
DEMUCS_CHUNK_SEC = 300
BG_VOLUME = float(os.environ.get("BG_VOLUME", "0.45").strip() or "0.45") if USE_SEPARATOR else 0.0
DUB_VOLUME = float(os.environ.get("DUB_VOLUME", "1.65").strip() or "1.65")
SKIP_UNTRANSLATED_TTS = os.environ.get("SKIP_UNTRANSLATED_TTS", "1").strip() == "1"

WORK_DIR = "work_dub"
OUTPUT_DIR = os.path.join(WORK_DIR, "output")

WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL", "small").strip()
WHISPER_BEAM_SIZE = max(1, min(5, int(os.environ.get("WHISPER_BEAM_SIZE", "5").strip() or "5")))
WORD_TIMESTAMPS = os.environ.get("WORD_TIMESTAMPS", "1").strip() == "1"
WHISPER_MODEL = None
DETECTED_SRC_LANG = "en" if SUB_SOURCE == "ocr" else ("zh" if SRC_LANG == "zh" else "auto")

VOICE_MAP = {
    "en": "en-US-ChristopherNeural",
    "hi": "hi-IN-MadhurNeural",
}
VOICE = VOICE_MAP.get(TARGET_LANG, "en-US-ChristopherNeural")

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
ROLE_PROSODY_BY_LANG = {
    "en": {
        "male_lead":    ("+0%", "+0Hz"),
        "male_other":   ("+2%", "-4Hz"),
        "male_elder":   ("-4%", "-14Hz"),
        "female_lead":  ("+0%", "+0Hz"),
        "female_other": ("+2%", "+5Hz"),
        "female_young": ("+3%", "+14Hz"),
        "narrator":     ("+0%", "-2Hz"),
    },
    "hi": {
        "male_lead":    ("+0%", "+0Hz"),
        "male_other":   ("+3%", "-8Hz"),
        "male_elder":   ("-6%", "-20Hz"),
        "female_lead":  ("+0%", "+0Hz"),
        "female_other": ("+3%", "+10Hz"),
        "female_young": ("+5%", "+20Hz"),
        "narrator":     ("-2%", "-4Hz"),
    },
}
ROLE_PROSODY = ROLE_PROSODY_BY_LANG.get(TARGET_LANG, ROLE_PROSODY_BY_LANG["en"])
VALID_ROLES = set(VOICE_CAST["en"].keys())

_env_gemini_models = os.environ.get("GEMINI_MODELS", "gemini-2.5-flash,gemini-2.5-flash-lite").strip()
GEMINI_MODELS = [m.strip() for m in _env_gemini_models.split(",") if m.strip()]

TRANSLATE_BATCH_SIZE = max(10, min(40, int(os.environ.get("TRANSLATE_BATCH_SIZE", "30").strip() or "30")))
TRANSLATE_LINE_RETRIES = max(1, min(2, int(os.environ.get("TRANSLATE_LINE_RETRIES", "1").strip() or "1")))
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
QA_STATS = {
    "sub_source_used": SUB_SOURCE,
    "ocr_raw_spans": 0,
    "ocr_single_frame_dropped": 0,
    "ocr_hud_dropped": 0,
    "ocr_low_conf_dropped": 0,
    "number_mismatches": 0,
    "singing_spans": 0,
    "role_pitch_overrides": 0,
    "loop_dropped": 0,
    "overlap_trimmed": 0,
    "tts_ok": 0,
    "tts_failed": 0,
}

RUN_STATUS = {"stage": "init", "detail": ""}

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
PURE_NUM_RE = re.compile(r"^[\d\s.,!?:;\-]+$")
SPEAKABLE_RE = re.compile(r"[a-zA-Z0-9\u0900-\u097F]")
HUD_UNIT_RE = re.compile(r"\b(?:km/h|mph|km|kc|kg|cm|mm|hz|rpm|fps|db|gb|mb|kb|l/100km|°c)\b", re.IGNORECASE)
PURE_NON_WORD_RE = re.compile(r"^[\d\s.,!?:;\-+=/\\()\[\]{}%°*#@&|~^_`'\"]+$")
VOWEL_RE = re.compile(r"[aeiouyAEIOUY]")
INTERJECTION_RE = re.compile(
    r"^(?:(?:hmm+|mmm+|mm+|hmph+|shh+|tch+|tsk+|pst+|brr+|oh+|ah+|uh+|eh+)[.!?,…\s—\-]*)+$",
    re.IGNORECASE,
)
MUSIC_NOTE_RE = re.compile(r"[♪♫♬♩]")
_NO_VOWEL_ALLOWED = {"shh", "hmm", "mmm", "tsk", "tch", "brr", "pst", "mr", "mrs", "ms", "dr", "st", "vs", "jr", "sr"}
_DANGLING_FRAG_SET = {
    "in", "of", "at", "to", "an", "as", "by", "on", "or", "the", "and", "for", "with", "from",
    "a", "i", "la", "le", "de", "en", "el", "un", "th", "re", "ve", "ll", "ts", "nt",
}
_VALID_TWO_LETTER = {
    "no", "go", "oh", "ah", "hi", "ok", "yo", "eh", "uh", "ha", "he", "me", "my",
    "we", "us", "so", "do", "be", "am", "up", "if", "ow", "hm", "mm", "it", "is",
}

GLOSSARY_KEYWORDS_ZH = (
    "长老", "宗", "门", "派", "家", "师", "叔", "哥", "姐", "弟", "妹",
    "小", "老", "坊", "殿", "房", "院", "丹", "草", "佩", "气", "管事",
    "化名", "毒", "机油", "煤气", "减压",
    "公主", "皇上", "皇后", "太后", "母后", "父王", "王爷", "本王",
    "公子", "少爷", "小姐", "丫鬟", "陛下", "娘娘", "万", "亿", "两",
)
GLOSSARY_KEYWORDS_EN = (
    "Highness", "Majesty", "Prince", "Princess", "Empress", "Emperor",
    "Master", "Elder", "Lord", "Lady", "Sect", "Clan", "General",
    "Cousin", "Brother", "Sister", "Father", "Mother", "Uncle",
    "Great ", "Turkic", "Palace", "Madam", "Miss", "Sir",
)

_CN_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000}
CN_LARGE_NUM_RE = re.compile(r"([零〇一二两三四五六七八九十百千万亿\d\.]+[万亿][零〇一二两三四五六七八九十百千万亿\d\.]*)")
_EN_SCALE = {"k": 1_000, "thousand": 1_000, "m": 1_000_000, "million": 1_000_000, "b": 1_000_000_000, "billion": 1_000_000_000}
_EN_WORD_NUM = {
    "a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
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
    total = section = num = last_unit = 0
    seen = False
    for i, ch in enumerate(s):
        if ch in _CN_DIGIT:
            num = _CN_DIGIT[ch]
            seen = True
            # Colloquial shorthand like 五万五 (55,000), 三千二 (3,200), 一亿二 (120,000,000), but NOT 一万零五
            if i == len(s) - 1 and i > 0 and s[i - 1] not in ("零", "〇") and last_unit >= 1000 and num > 0:
                total += num * (last_unit // 10)
                num = 0
        elif ch in _CN_UNIT:
            u = _CN_UNIT[ch]
            if num == 0 and (not seen or ch == "十"):
                num = 1
            section += num * u
            last_unit = u
            num = 0
            seen = True
        elif ch == "万":
            section = (section + num) if (section or num) else 1
            total += section * 10_000
            last_unit = 10_000
            section = num = 0
            seen = True
        elif ch == "亿":
            section = (section + num) if (section or num) else 1
            total += section * 100_000_000
            last_unit = 100_000_000
            section = num = 0
            seen = True
        else:
            return None
    return float(total + section + num) if seen else None


def extract_large_en_numbers(text):
    vals = []
    t = (text or "").lower().replace(",", "").replace("-", " ")
    for m in re.finditer(r"\b(\d+(?:\.\d+)?)\s*(k|m|b|billion|million|thousand)?\b", t):
        v = float(m.group(1))
        mult = _EN_SCALE.get(m.group(2) or "", 1)
        if v * mult >= 1000:
            vals.append(v * mult)
    tokens = re.findall(r"[a-z]+|\d+(?:\.\d+)?", t)
    i = 0
    while i < len(tokens):
        if tokens[i] in _EN_WORD_NUM or tokens[i] in ("hundred", "and"):
            cur = grp = 0
            matched_scale = False
            j = i
            while j < len(tokens):
                tok = tokens[j]
                if tok == "and" and grp > 0:
                    j += 1
                    continue
                if tok in _EN_WORD_NUM:
                    grp += _EN_WORD_NUM[tok]
                elif tok == "hundred":
                    grp = (grp or 1) * 100
                elif tok in ("thousand", "million", "billion"):
                    cur += (grp or 1) * _EN_SCALE[tok]
                    grp = 0
                    matched_scale = True
                else:
                    break
                j += 1
            if matched_scale and (cur + grp) >= 1000:
                vals.append(float(cur + grp))
            i = max(i + 1, j)
        else:
            i += 1
    return vals


def check_number_consistency(src_zh, trans_text):
    if TARGET_LANG != "en" or not has_cjk(src_zh):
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
    rate = 2.7 if TARGET_LANG == "en" else 2.3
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
        if st["consec_429"] >= 2:
            st["circuit_open"] = True
            print(f"[Circuit Open] {name}: Repeated HTTP 429 ({err_msg}). Disabling for rest of run.")
            return
        cool = max(12.0 * st["consec_429"], min(retry_after, 45.0))
        st["cooldown_until"] = time.time() + cool
        print(f"[Cooldown] {name}: HTTP 429 -> pausing {int(cool)}s ({st['consec_429']}/2)")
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
        "sub_source": SUB_SOURCE,
        "target_lang": TARGET_LANG,
        "src_lang": SRC_LANG,
        "whisper_model": WHISPER_MODEL_SIZE,
        "part_minutes": PART_MINUTES,
        "start_part": START_PART,
        "use_separator": USE_SEPARATOR,
        "keep_original_singing": KEEP_ORIGINAL_SINGING,
        "use_pitch_guard": USE_PITCH_GUARD,
        "qa_stats": QA_STATS,
        "provider_state": PROVIDER_STATE,
        "error": str(exc),
        "traceback_tail": tb[-3500:],
    }
    with open(os.path.join(WORK_DIR, "failure_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(os.path.join(WORK_DIR, "failure_summary.txt"), "w", encoding="utf-8") as f:
        f.write(f"Stage: {stage} ({report['detail']})\n")
        f.write(f"Elapsed: {elapsed_min:.1f} min / limit {MAX_RUNTIME_MIN} min\n")
        f.write(f"Part: {START_PART} ({PART_MINUTES} min) | SubSource: {SUB_SOURCE} | Target: {TARGET_LANG}\n")
        f.write(f"Separator: {USE_SEPARATOR} | PitchGuard: {USE_PITCH_GUARD} | KeepSinging: {KEEP_ORIGINAL_SINGING}\n")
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
    return float(run_cmd([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", file_path,
    ], timeout=60).strip())


def get_stream_start_time(file_path, stream_sel):
    try:
        lines = [ln.strip() for ln in run_cmd([
            "ffprobe", "-v", "error", "-select_streams", stream_sel,
            "-show_entries", "stream=start_time", "-of", "default=noprint_wrappers=1:nokey=1", file_path,
        ], timeout=30).splitlines() if ln.strip()]
        if lines and lines[0].upper() != "N/A":
            return float(lines[0])
    except Exception:
        pass
    return 0.0


def get_stream_duration(file_path, stream_sel):
    try:
        lines = [ln.strip() for ln in run_cmd([
            "ffprobe", "-v", "error", "-select_streams", stream_sel,
            "-show_entries", "stream=duration", "-of", "default=noprint_wrappers=1:nokey=1", file_path,
        ], timeout=30).splitlines() if ln.strip()]
        if lines and lines[0].upper() != "N/A":
            d = float(lines[0])
            if d > 0.1:
                return d
    except Exception:
        pass
    return 0.0


def has_audio_stream(video_path):
    try:
        return bool(run_cmd([
            "ffprobe", "-v", "error", "-select_streams", "a",
            "-show_entries", "stream=index", "-of", "csv=p=0", video_path,
        ], timeout=30).strip())
    except Exception:
        return False


def get_video_resolution(video_path):
    out = run_cmd([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", video_path,
    ], timeout=60).strip()
    w, h = out.split("x")
    return int(w), int(h)


def build_sync_audio_filter(av_offset, target_dur, sr=44100, channels=2):
    ch_layout = "mono" if channels == 1 else "stereo"
    parts = [f"aresample={sr}:async=1", f"aformat=channel_layouts={ch_layout}"]
    if av_offset > 0.015:
        parts.append(f"adelay={int(round(av_offset * 1000.0))}:all=1")
    elif av_offset < -0.015:
        parts.append(f"atrim=start={-av_offset:.4f},asetpts=PTS-STARTPTS")
    if target_dur and target_dur > 0.1:
        parts.append(f"apad=whole_dur={target_dur:.4f},atrim=0:{target_dur:.4f},asetpts=PTS-STARTPTS")
    return ",".join(parts)


# ================= STREAMING ON-SCREEN SUBTITLE OCR =================
def clean_ocr_text(raw):
    t = (raw or "").replace("\u2018", "'").replace("\u2019", "'")
    t = t.replace("\u201c", '"').replace("\u201d", '"')
    t = t.replace("\u2014", "—").replace("\u2013", "-")
    # Fix l / | misread as pronoun "I" BEFORE stripping stray pipe characters
    t = re.sub(r"(?:(?<=^)|(?<=\s))[l|](?='(?:m|ll|ve|d)\b)", "I", t)
    t = re.sub(
        r"(?:(?<=^)|(?<=\s))[l|](?=\s+(?:am|was|will|have|had|can|cannot|could|would|should|"
        r"don't|didn't|won't|think|know|need|want|must|swear|promise|just|only|never|always|saw|heard|got|went)\b)",
        "I", t,
    )
    t = re.sub(r"[|`~^_<>\\]", " ", t)
    t = re.sub(r"\s*([,.!?;:])\s*", r"\1 ", t)
    # Fix O/o mistaken for 0 inside numeric tokens BEFORE & AFTER rejoining split commas/dots (5O,000 -> 50,000)
    def _fix_num_tok(m):
        return m.group(0).replace("O", "0").replace("o", "0")
    t = re.sub(r"\b(?=[\dOo,.]*\d)[\dOo,.]+\b", _fix_num_tok, t)
    t = re.sub(r"(?<=\d),\s+(?=\d{3}\b)", ",", t)
    t = re.sub(r"(?<=\d)\.\s+(?=\d)", ".", t)
    t = re.sub(r"\b(?=[\dOo,.]*\d)[\dOo,.]+\b", _fix_num_tok, t)
    t = re.sub(r"([,.!?;:])\s+([\"'])", r"\1\2", t)
    t = re.sub(r"\s+'\s*(?=(?:m|s|t|re|ve|ll|d|em|til)\b)", "'", t, flags=re.IGNORECASE)
    t = re.sub(r"\b([A-Za-z]+)\s*'\s*(m|s|t|re|ve|ll|d)\b", r"\1'\2", t, flags=re.IGNORECASE)
    t = re.sub(r"\.{2,}", "...", t)
    t = re.sub(r"\s+", " ", t).strip(" -_")
    t = re.sub(r"^[!]\s+(?=[A-Z\"'])", "", t)
    return t.strip()


def is_likely_hud_text(txt):
    t = (txt or "").strip()
    if not t:
        return True
    if MUSIC_NOTE_RE.search(t):
        return False
    if PURE_NON_WORD_RE.match(t):
        return True
    if INTERJECTION_RE.match(t):
        return False
    alpha_chars = re.findall(r"[A-Za-z]", t)
    digit_chars = re.findall(r"\d", t)
    if len(alpha_chars) < 2:
        return True
    if digit_chars and len(digit_chars) >= len(alpha_chars):
        return True
    tokens = t.split()
    hud_hits = sum(1 for tok in tokens if re.fullmatch(r"[\d.,/°]+", tok) or HUD_UNIT_RE.fullmatch(tok))
    if tokens and hud_hits / len(tokens) >= 0.5:
        return True
    alpha_toks = [re.sub(r"[^A-Za-z]", "", tok) for tok in tokens]
    alpha_toks = [tok for tok in alpha_toks if tok]
    # Drop spaced single-letter noise like "J A", "X Y", "T H"
    if len(alpha_toks) >= 2 and all(len(tok) == 1 for tok in alpha_toks):
        return True
    # Drop consonant-only junk including 3-letter noise like "HTS", "BTR", "GRD"
    if len(alpha_chars) >= 3 and not VOWEL_RE.search(t):
        if len(alpha_toks) != 1 or alpha_toks[0].lower() not in _NO_VOWEL_ALLOWED:
            return True
    # Drop dangling isolated preposition/article fragments like "In.", "Of.", "The."
    if len(alpha_toks) == 1 and alpha_toks[0].lower() in _DANGLING_FRAG_SET and not t.endswith(("?", "!")):
        return True
    # Drop unknown stray 2-letter garbage like "Ht", "fL", "xT"
    if len(alpha_toks) == 1 and len(alpha_chars) == 2 and alpha_toks[0].lower() not in _VALID_TWO_LETTER and not t.endswith(("?", "!")):
        return True
    return False


def build_subtitle_mask(bgr_crop):
    """Isolate white/off-white OR yellow/gold subtitles bordered by dark outline/shadow.
    Groups boxes by horizontal row so top-of-crop chest glare never merges with bottom subtitles.
    Returns (clean_mask, nz, (tight_mask, tight_gray), est_lines).
    """
    h, w = bgr_crop.shape[:2]
    b, g, r = cv2.split(bgr_crop)
    max_c = np.maximum(np.maximum(b, g), r)
    min_c = np.minimum(np.minimum(b, g), r)
    white_core = (min_c >= 165) & ((max_c - min_c) <= 72)
    yellow_core = (r >= 175) & (g >= 145) & (b <= 140) & ((r.astype(np.int16) - b.astype(np.int16)) >= 55)
    text_core = ((white_core | yellow_core).astype(np.uint8)) * 255

    min_px = max(45, int(w * h * 0.00025))
    if int(cv2.countNonZero(text_core)) < min_px:
        return None, 0, None, 1

    dark_outline = (max_c <= 115).astype(np.uint8) * 255
    k_rad = max(3, int(round(h * 0.030)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_rad + 1, 2 * k_rad + 1))
    near_dark = cv2.dilate(dark_outline, kernel)
    bordered = cv2.bitwise_and(text_core, near_dark)

    if int(cv2.countNonZero(bordered)) < min_px:
        return None, 0, None, 1

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bordered, connectivity=8)
    valid_boxes = []
    min_ch_h = max(7, int(h * 0.048))
    max_ch_h = int(h * 0.40)
    max_ch_w = int(w * 0.22)
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        if area < 7 or bh < min_ch_h or bh > max_ch_h or bw > max_ch_w:
            continue
        if area / float(max(1, bw * bh)) > 0.92:
            continue
        valid_boxes.append((x, y, x + bw, y + bh, bh, area))

    if not valid_boxes:
        return None, 0, None, 1
    if len(valid_boxes) == 1:
        x0, y0, x1, y1, bh, area = valid_boxes[0]
        if (x1 - x0) < int(1.8 * bh) or area < 100:
            return None, 0, None, 1

    valid_boxes.sort(key=lambda bx: bx[0])
    clusters = [[valid_boxes[0]]]
    for bx in valid_boxes[1:]:
        if bx[0] - clusters[-1][-1][2] <= w * 0.14:
            clusters[-1].append(bx)
        else:
            clusters.append([bx])

    center_boxes = []
    for cl in clusters:
        cx0, cx1 = min(bx[0] for bx in cl), max(bx[2] for bx in cl)
        if cx1 >= w * 0.18 and cx0 <= w * 0.82:
            center_boxes.extend(cl)
    if not center_boxes:
        return None, 0, None, 1

    # Row grouping prevents bright objects near the top edge from polluting the subtitle crop
    center_boxes.sort(key=lambda bx: (bx[1] + bx[3]) * 0.5)
    rows = []
    for bx in center_boxes:
        cy = (bx[1] + bx[3]) * 0.5
        bh = bx[4]
        placed = False
        for row in rows:
            if abs(cy - row["cy"]) <= max(row["bh"], bh) * 0.55:
                row["boxes"].append(bx)
                row["cy"] = sum((z[1] + z[3]) * 0.5 for z in row["boxes"]) / len(row["boxes"])
                row["y0"] = min(row["y0"], bx[1])
                row["y1"] = max(row["y1"], bx[3])
                row["bh"] = float(np.median([z[4] for z in row["boxes"]]))
                row["area"] += bx[5]
                placed = True
                break
        if not placed:
            rows.append({"boxes": [bx], "cy": cy, "y0": bx[1], "y1": bx[3], "bh": float(bh), "area": bx[5]})

    strong_rows = [r_ for r_ in rows if len(r_["boxes"]) >= 2 or r_["area"] >= 100]
    if not strong_rows:
        return None, 0, None, 1
    strong_rows.sort(key=lambda r_: r_["y1"], reverse=True)
    main_row = strong_rows[0]
    kept_rows = [main_row]
    for cand_r in strong_rows[1:]:
        v_gap = main_row["y0"] - cand_r["y1"]
        if -main_row["bh"] * 0.30 <= v_gap <= main_row["bh"] * 1.35:
            mc0, mc1 = min(b_[0] for b_ in main_row["boxes"]), max(b_[2] for b_ in main_row["boxes"])
            cc0, cc1 = min(b_[0] for b_ in cand_r["boxes"]), max(b_[2] for b_ in cand_r["boxes"])
            if cc1 >= mc0 - w * 0.15 and cc0 <= mc1 + w * 0.15:
                kept_rows.append(cand_r)
                break

    kept_boxes = [bx for r_ in kept_rows for bx in r_["boxes"]]
    y0 = max(0, min(bx[1] for bx in kept_boxes) - 8)
    y1 = min(h, max(bx[3] for bx in kept_boxes) + 8)
    x0 = max(0, min(bx[0] for bx in kept_boxes) - 18)
    x1 = min(w, max(bx[2] for bx in kept_boxes) + 18)

    keep_lut = np.zeros(num_labels, dtype=np.uint8)
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        if area < 4 or bh > max_ch_h or bw > max_ch_w:
            continue
        if y >= y0 and (y + bh) <= y1 and x >= x0 and (x + bw) <= x1:
            keep_lut[i] = 255
    clean = keep_lut[labels]
    nz = int(cv2.countNonZero(clean))
    if nz < min_px:
        return None, 0, None, 1

    tight_mask = clean[y0:y1, x0:x1].copy()
    yc_tight = yellow_core[y0:y1, x0:x1]
    if int(np.count_nonzero(yc_tight)) > nz * 0.35:
        tight_gray = np.maximum(r[y0:y1, x0:x1], g[y0:y1, x0:x1]).copy()
    else:
        tight_gray = cv2.cvtColor(bgr_crop[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    return clean, nz, (tight_mask, tight_gray), len(kept_rows)


def _mask_iou(small_a, small_b):
    inter = int(np.count_nonzero(small_a & small_b))
    union = int(np.count_nonzero(small_a | small_b))
    return (inter / float(union)) if union > 0 else 0.0


def _prep_gray_for_ocr(tight_mask, tight_gray):
    """Build anti-aliased dark-text-on-white image so thin letters (c, r, e, n in 'Prince') stay intact."""
    dil = cv2.dilate(tight_mask, np.ones((3, 3), np.uint8), iterations=1)
    inv_gray = (255 - tight_gray).astype(np.float32)
    out_img = np.full_like(tight_gray, 255, dtype=np.uint8)
    fg_vals = inv_gray[tight_mask > 0]
    if len(fg_vals) > 0:
        fg_lo = float(np.percentile(fg_vals, 10))
        bg_hi = float(np.percentile(inv_gray[dil > 0], 95))
        denom = max(30.0, bg_hi - fg_lo)
        stretched = np.clip((inv_gray - fg_lo) / denom * 225.0, 0, 255).astype(np.uint8)
        out_img[dil > 0] = stretched[dil > 0]
    else:
        out_img = 255 - tight_mask
    if out_img.shape[0] < 110:
        scale = 2.5 if out_img.shape[0] < 55 else 1.8
        out_img = cv2.resize(out_img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(out_img, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)


def _prep_bin_for_ocr(tight_mask):
    inv = 255 - tight_mask
    if inv.shape[0] < 130:
        scale = 2.0 if inv.shape[0] < 70 else 1.5
        inv = cv2.resize(inv, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        _, inv = cv2.threshold(inv, 165, 255, cv2.THRESH_BINARY)
    return cv2.copyMakeBorder(inv, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)


def _run_tesseract_tsv(img_path, tess_lang, psm):
    res = subprocess.run(
        ["tesseract", img_path, "stdout", "-l", tess_lang, "--oem", "1", "--psm", str(psm), "tsv"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=12,
    )
    if res.returncode != 0 or not res.stdout:
        return "", 0.0, 0
    words, confs = [], []
    for ln in res.stdout.splitlines()[1:]:
        cols = ln.split("\t")
        if len(cols) < 12 or cols[0] != "5":
            continue
        txt_tok = cols[11].strip()
        if not txt_tok:
            continue
        try:
            conf = float(cols[10])
        except Exception:
            conf = -1.0
        if conf < OCR_WORD_MIN_CONF:
            continue
        if len(txt_tok) == 1 and txt_tok in "|~^_`\\®©¢":
            continue
        words.append(txt_tok)
        confs.append(conf)
    if not words:
        return "", 0.0, 0
    avg_conf = sum(confs) / float(len(confs))
    cleaned = clean_ocr_text(" ".join(words))
    return cleaned, avg_conf, len(words)


def _tesseract_one_mask(args):
    idx, start_t, end_t, gray_pack, n_lines, ocr_dir, tess_lang = args
    tight_mask, tight_gray = gray_pack
    if tight_mask is None or tight_mask.size == 0 or int(np.count_nonzero(tight_mask)) == 0:
        return None

    gray_path = os.path.join(ocr_dir, f"sub_{idx:05d}_g.png")
    bin_path = os.path.join(ocr_dir, f"sub_{idx:05d}_b.png")
    psm_main = "7" if n_lines == 1 else "6"
    psm_alt = "6" if psm_main == "7" else "7"
    candidates = []

    try:
        cv2.imwrite(gray_path, _prep_gray_for_ocr(tight_mask, tight_gray))
        c1, cf1, wc1 = _run_tesseract_tsv(gray_path, tess_lang, psm_main)
        if c1:
            candidates.append((cf1 + min(wc1, 6) * 2.0, c1, cf1))
        if not c1 or cf1 < 68.0:
            c2, cf2, wc2 = _run_tesseract_tsv(gray_path, tess_lang, psm_alt)
            if c2:
                candidates.append((cf2 + min(wc2, 6) * 2.0, c2, cf2))
        if not candidates or max(x[2] for x in candidates) < 62.0:
            cv2.imwrite(bin_path, _prep_bin_for_ocr(tight_mask))
            c3, cf3, wc3 = _run_tesseract_tsv(bin_path, tess_lang, psm_main)
            if c3:
                candidates.append((cf3 + min(wc3, 6) * 2.0, c3, cf3))

        if not candidates:
            return None
        non_hud = [x for x in candidates if not is_likely_hud_text(x[1])]
        _best_score, cleaned, avg_conf = max(non_hud if non_hud else candidates, key=lambda x: x[0])

        if is_likely_hud_text(cleaned):
            return {"dropped_hud": True, "text": cleaned}
        if avg_conf < OCR_LINE_MIN_CONF or (avg_conf < 62.0 and len(cleaned) <= 5):
            return {"dropped_low_conf": True, "text": cleaned}
        return {
            "start": round(float(start_t), 3),
            "end": round(float(end_t), 3),
            "src_text": cleaned,
            "ocr_conf": round(avg_conf, 1),
        }
    except Exception:
        return None
    finally:
        for p in (gray_path, bin_path):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


def merge_similar_ocr_spans(spans, max_gap=0.65):
    if not spans:
        return []
    spans = sorted(spans, key=lambda x: x["start"])
    merged = [dict(spans[0])]
    for cur in spans[1:]:
        prev = merged[-1]
        gap = float(cur["start"]) - float(prev["end"])
        na = re.sub(r"[^a-z0-9]+", "", prev["src_text"].lower())
        nb = re.sub(r"[^a-z0-9]+", "", cur["src_text"].lower())
        if not nb:
            continue
        if gap <= max_gap and na and nb:
            sim = difflib.SequenceMatcher(None, na, nb).ratio()
            if na == nb or sim >= 0.84:
                prev["end"] = max(prev["end"], cur["end"])
                if (cur.get("ocr_conf", 0), len(cur["src_text"])) > (prev.get("ocr_conf", 0), len(prev["src_text"])):
                    prev["src_text"] = cur["src_text"]
                    prev["ocr_conf"] = cur.get("ocr_conf", 0)
                continue
            if len(nb) > len(na) + 2 and nb.startswith(na) and gap <= 0.35:
                cur_new = dict(cur)
                cur_new["start"] = prev["start"]
                merged[-1] = cur_new
                continue
        merged.append(dict(cur))
    return merged


def ocr_extract_subtitles(part_mp4, part_dir, total_dur):
    if not shutil.which("tesseract"):
        raise RuntimeError("tesseract binary not found (install tesseract-ocr tesseract-ocr-eng).")

    vid_w, vid_h = get_video_resolution(part_mp4)
    crop_x = int(vid_w * SUB_CROP_X_MARGIN) & ~1
    crop_w = int(vid_w * (1.0 - 2.0 * SUB_CROP_X_MARGIN)) & ~1
    crop_y = int(vid_h * SUB_CROP_Y_START) & ~1
    crop_h = int(vid_h * (SUB_CROP_Y_END - SUB_CROP_Y_START)) & ~1
    crop_w = max(64, min(vid_w - crop_x, crop_w))
    crop_h = max(32, min(vid_h - crop_y, crop_h))
    frame_bytes = crop_w * crop_h * 3
    frame_dt = 1.0 / float(OCR_FPS)
    tess_lang = "eng"

    print(
        f"[OCR] Scanning burned-in subtitles at {OCR_FPS} fps (min_frames={OCR_MIN_FRAMES}, gap_bridge={OCR_MAX_GAP_FRAMES}) "
        f"(video={vid_w}x{vid_h}, crop={crop_w}x{crop_h}+{crop_x}+{crop_y})..."
    )

    cmd = [
        "ffmpeg", "-v", "error", "-i", part_mp4,
        "-vf", f"fps={OCR_FPS},crop={crop_w}:{crop_h}:{crop_x}:{crop_y}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
    ]
    spans_to_ocr = []
    cur_span = None
    frame_idx = 0
    single_frame_dropped = 0
    next_log_t = 300.0
    total_min = max(0.1, total_dur / 60.0)

    def _close_span(sp):
        nonlocal single_frame_dropped
        if sp is None:
            return
        if sp["frames"] < OCR_MIN_FRAMES:
            single_frame_dropped += 1
            return
        if (sp["end"] - sp["start"]) >= 0.24 and sp["best_pack"] is not None:
            spans_to_ocr.append((sp["start"], sp["end"], sp["best_pack"], sp["best_lines"]))

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        while True:
            check_deadline("OCR frame scanning")
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            ts = frame_idx * frame_dt
            frame_idx += 1

            if ts >= next_log_t:
                pct = min(100.0, (ts / max(1.0, total_dur)) * 100.0)
                msg = f"scan {ts / 60:.1f}/{total_min:.1f} min ({pct:.0f}%) | {len(spans_to_ocr)} unique boxes"
                set_status("ocr", msg)
                print(f"[OCR Progress] {msg}")
                next_log_t = ts + 300.0

            frame = np.frombuffer(raw, dtype=np.uint8).reshape((crop_h, crop_w, 3))
            mask, nz, gray_pack, n_lines = build_subtitle_mask(frame)
            if mask is None:
                if cur_span is not None:
                    cur_span["gap_miss"] += 1
                    if cur_span["gap_miss"] > OCR_MAX_GAP_FRAMES:
                        _close_span(cur_span)
                        cur_span = None
                continue

            small = cv2.resize(mask, (160, 36), interpolation=cv2.INTER_NEAREST) > 0
            if cur_span is None:
                cur_span = {
                    "start": ts, "end": ts + frame_dt, "small": small,
                    "first_nz": nz, "best_nz": nz, "best_pack": gray_pack,
                    "best_lines": n_lines, "frames": 1, "gap_miss": 0,
                }
            elif _mask_iou(cur_span["small"], small) >= 0.62:
                cur_span["end"] = ts + frame_dt
                cur_span["frames"] += 1
                cur_span["gap_miss"] = 0
                if nz > cur_span["best_nz"] and nz <= cur_span["first_nz"] * 1.65:
                    cur_span["best_nz"] = nz
                    cur_span["best_pack"] = gray_pack
                    cur_span["best_lines"] = n_lines
            else:
                _close_span(cur_span)
                cur_span = {
                    "start": ts, "end": ts + frame_dt, "small": small,
                    "first_nz": nz, "best_nz": nz, "best_pack": gray_pack,
                    "best_lines": n_lines, "frames": 1, "gap_miss": 0,
                }
    finally:
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()

    _close_span(cur_span)
    QA_STATS["ocr_raw_spans"] = len(spans_to_ocr)
    QA_STATS["ocr_single_frame_dropped"] = single_frame_dropped
    print(
        f"[OCR] Detected {len(spans_to_ocr)} multi-frame subtitle box(es) across {frame_idx} frames "
        f"(single-frame flashes dropped={single_frame_dropped}). Running Tesseract..."
    )
    if not spans_to_ocr:
        return []

    ocr_dir = os.path.join(part_dir, "ocr_tmp")
    os.makedirs(ocr_dir, exist_ok=True)
    workers = max(2, os.cpu_count() or 2)
    tasks = [(i, st, en, gpk, nl, ocr_dir, tess_lang) for i, (st, en, gpk, nl) in enumerate(spans_to_ocr)]
    raw_results = []
    hud_dropped = low_conf_dropped = 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for item in ex.map(_tesseract_one_mask, tasks):
                if not item:
                    continue
                if item.get("dropped_hud"):
                    hud_dropped += 1
                    continue
                if item.get("dropped_low_conf"):
                    low_conf_dropped += 1
                    continue
                raw_results.append(item)
    finally:
        shutil.rmtree(ocr_dir, ignore_errors=True)

    QA_STATS["ocr_hud_dropped"] = hud_dropped
    QA_STATS["ocr_low_conf_dropped"] = low_conf_dropped
    merged = merge_similar_ocr_spans(raw_results)
    print(
        f"[OCR OK] {len(merged)} clean subtitle lines "
        f"(boxes={len(spans_to_ocr)}, HUD dropped={hud_dropped}, low-conf dropped={low_conf_dropped}, "
        f"merged from {len(raw_results)})."
    )
    return merged


def snap_ocr_to_vocal_onset(segments, vocals_wav):
    """Gently lock OCR subtitle start time to real Demucs vocal onset within [-0.15s, +0.35s]."""
    if not segments or not vocals_wav or not os.path.exists(vocals_wav):
        return segments
    try:
        audio, sr = sf.read(vocals_wav, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        frame_len = max(1, int(sr * 0.02))
        total_len = len(audio)
        snapped = 0
        for seg in segments:
            orig_st, orig_en = float(seg["start"]), float(seg["end"])
            win_st, win_en = max(0.0, orig_st - 0.15), min(orig_en, orig_st + 0.45)
            if win_en - win_st < 0.10:
                continue
            s_idx, e_idx = int(round(win_st * sr)), min(total_len, int(round(win_en * sr)))
            if e_idx - s_idx < frame_len * 4:
                continue
            clip = audio[s_idx:e_idx]
            n_f = len(clip) // frame_len
            rms = np.sqrt(np.mean(clip[:n_f * frame_len].reshape(n_f, frame_len) ** 2, axis=1))
            peak = float(np.max(rms))
            if peak < 0.012:
                continue
            active = np.where(rms >= max(0.010, peak * 0.12))[0]
            if len(active) == 0:
                continue
            cand_st = max(orig_st - 0.15, min(orig_st + 0.35, win_st + max(0.0, (int(active[0]) - 1) * 0.02)))
            if orig_en - cand_st >= 0.25 and abs(cand_st - orig_st) >= 0.04:
                seg["start"] = round(cand_st, 3)
                snapped += 1
        print(f"[OCR Onset Snap] Nudged {snapped}/{len(segments)} subtitle timings to real vocal onset.")
    except Exception as e:
        print(f"[OCR Onset Snap Warning] Skipped ({e})")
    return segments


# ================= DEMUCS SEPARATION =================
def separate_audio_with_demucs(part_mp4, part_dir, av_offset=0.0, target_dur=0.0):
    chunk_dir = os.path.join(part_dir, "demucs_chunks")
    if os.path.exists(chunk_dir):
        shutil.rmtree(chunk_dir, ignore_errors=True)
    os.makedirs(chunk_dir, exist_ok=True)
    chunk_pattern = os.path.join(chunk_dir, "in_%03d.wav")

    sync_af = build_sync_audio_filter(av_offset, target_dur, sr=44100, channels=2)
    print(f"Extracting video-synced audio (av_offset={av_offset:+.3f}s) into {DEMUCS_CHUNK_SEC // 60}-min chunks for Demucs...")
    run_cmd([
        "ffmpeg", "-y", "-i", part_mp4, "-vn", "-af", sync_af,
        "-ac", "2", "-ar", "44100",
        "-f", "segment", "-segment_time", str(DEMUCS_CHUNK_SEC), "-reset_timestamps", "1",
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
    model = torch_mod = apply_model_fn = v_idx = None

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
                    print(f"[Demucs] Separating chunk {idx}/{len(chunks)}...")
                    audio, _sr = sf.read(ch_wav, dtype="float32", always_2d=True)
                    if audio.shape[1] == 1:
                        audio = np.repeat(audio, 2, axis=1)
                    elif audio.shape[1] > 2:
                        audio = audio[:, :2]
                    orig_samples = audio.shape[0]
                    wav_t = torch_mod.from_numpy(np.ascontiguousarray(audio.T, dtype=np.float32))
                    ref = wav_t.mean(0)
                    ref_mean, ref_std = ref.mean(), ref.std().clamp(min=1e-8)
                    wav_in = ((wav_t - ref_mean) / ref_std).unsqueeze(0)

                    with torch_mod.no_grad():
                        sources = apply_model_fn(
                            model, wav_in, device="cpu", shifts=0, split=True, overlap=0.1, progress=False
                        )[0]
                    sources = sources * ref_std + (ref_mean / sources.shape[0])
                    voc_t = sources[v_idx]
                    no_voc_t = sources.sum(dim=0) - voc_t

                    bg_out.write(np.clip(no_voc_t.cpu().numpy().T[:orig_samples], -0.99, 0.99))
                    voc_out.write(np.clip(voc_t.mean(dim=0).cpu().numpy()[:orig_samples], -0.99, 0.99))
                else:
                    sep_out = os.path.join(chunk_dir, f"sep_{idx:03d}")
                    os.makedirs(sep_out, exist_ok=True)
                    run_cmd([
                        "demucs", "-n", DEMUCS_MODEL, "--two-stems", "vocals",
                        "--shifts", "0", "--overlap", "0.1", "-j", str(jobs),
                        "-o", sep_out, ch_wav,
                    ], timeout=1500)
                    no_voc_path = voc_path = ""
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

    run_cmd(["ffmpeg", "-y", "-i", voc_44k_wav, "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", voc_16k_wav], timeout=180)
    if not KEEP_ORIGINAL_SINGING and os.path.exists(voc_44k_wav):
        os.remove(voc_44k_wav)
        voc_44k_wav = ""
    return clean_bg_wav, voc_16k_wav, voc_44k_wav


# ================= PITCH GUARD (IMMUNE TO ANGRY SHOUTING MEN!) =================
def estimate_pitch_stats(audio_16k, sr, start_s, end_s):
    i0, i1 = max(0, int(start_s * sr)), min(len(audio_16k), int(end_s * sr))
    if i1 - i0 < int(sr * 0.2):
        return None, None, 0
    seg = audio_16k[i0:i1]
    win_len, hop = int(0.04 * sr), int(0.02 * sr)
    min_lag, max_lag = max(1, int(sr / 380.0)), int(sr / 75.0)
    f0s = []
    for p in range(0, len(seg) - win_len, hop):
        frame = seg[p:p + win_len]
        if float(np.sqrt(np.mean(frame * frame))) < 0.018:
            continue
        frame = frame - np.mean(frame)
        corr = np.correlate(frame, frame, mode="full")[win_len - 1:]
        if corr[0] <= 1e-8 or max_lag >= len(corr):
            continue
        peak_idx = int(np.argmax(corr[min_lag:max_lag])) + min_lag
        if corr[peak_idx] / corr[0] > 0.55:
            f0s.append(sr / float(peak_idx))
    if len(f0s) < 4:
        return None, None, len(f0s)
    arr = np.array(f0s, dtype=np.float32)
    q25, q75 = np.percentile(arr, [25, 75])
    return float(np.median(arr)), float(q75 - q25), len(f0s)


def attach_pitch_hints(segments, vocals_16k_wav):
    if not USE_PITCH_GUARD or not segments or not vocals_16k_wav or not os.path.exists(vocals_16k_wav):
        return segments
    try:
        audio, sr = sf.read(vocals_16k_wav, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        tagged = 0
        for s in segments:
            f0, iqr, cnt = estimate_pitch_stats(audio, sr, float(s["start"]), float(s["end"]))
            s["f0"] = round(f0, 1) if f0 is not None else None
            s["f0_iqr"] = round(iqr, 1) if iqr is not None else None
            s["f0_cnt"] = int(cnt)
            if f0 is None:
                s["pitch_hint"] = "unknown"
            elif f0 >= 200.0 and cnt >= 6 and iqr is not None and iqr <= 45.0:
                s["pitch_hint"] = f"likely_female ({f0:.0f}Hz)"
                tagged += 1
            elif f0 <= 145.0 and cnt >= 6:
                s["pitch_hint"] = f"likely_male ({f0:.0f}Hz)"
                tagged += 1
            else:
                s["pitch_hint"] = f"ambiguous ({f0:.0f}Hz, shout/noisy)"
        print(f"[Pitch Guard] High-confidence F0 hints for {tagged}/{len(segments)} lines.")
    except Exception as e:
        print(f"[Pitch Guard Warning] Skipped ({e})")
    return segments


def reconcile_role_with_pitch(role, f0, f0_iqr=None, f0_cnt=0):
    role_clean = str(role or "").strip()
    if role_clean not in VALID_ROLES:
        role_clean = "female_lead" if (USE_PITCH_GUARD and f0 is not None and f0 >= 195.0 and f0_cnt >= 5) else "male_lead"
    if not USE_PITCH_GUARD or f0 is None or f0_cnt < 8 or f0_iqr is None:
        return role_clean
    # Only override AI gender on steady unambiguous voices (never angry shouting swings!)
    if role_clean.startswith("male") and f0 >= 230.0 and f0_iqr <= 30.0:
        QA_STATS["role_pitch_overrides"] += 1
        return "female_other" if role_clean == "male_other" else "female_lead"
    if role_clean.startswith("female") and 75.0 <= f0 <= 135.0 and f0_iqr <= 25.0:
        QA_STATS["role_pitch_overrides"] += 1
        return "male_other" if role_clean == "female_other" else "male_lead"
    return role_clean


# ================= STRICT SINGING VERIFICATION (ZERO DIALOGUE MUTE!) =================
def collect_verified_singing_spans(segments):
    if not KEEP_ORIGINAL_SINGING:
        return [], set()
    flagged = [
        i for i, s in enumerate(segments)
        if s.get("is_singing") or MUSIC_NOTE_RE.search(s.get("src_text", ""))
    ]
    if not flagged:
        return [], set()
    clusters, cur = [], [flagged[0]]
    for idx in flagged[1:]:
        if idx == cur[-1] + 1 and (segments[idx]["start"] - segments[cur[-1]]["end"]) <= 6.5:
            cur.append(idx)
        else:
            clusters.append(cur)
            cur = [idx]
    clusters.append(cur)

    spans, kept_indices = [], set()
    for cl in clusters:
        has_note = any(MUSIC_NOTE_RE.search(segments[i].get("src_text", "")) for i in cl)
        span_dur = segments[cl[-1]]["end"] - segments[cl[0]]["start"]
        # Never mute a single 5s dialogue line just because AI guessed is_singing=true
        if has_note or len(cl) >= 3 or (len(cl) >= 2 and span_dur >= 6.0):
            spans.append((max(0.0, segments[cl[0]]["start"] - 0.30), segments[cl[-1]]["end"] + 0.30))
            kept_indices.update(cl)
    return spans, kept_indices


def detect_harmonic_singing_gaps(vocals_16k_wav, segments, total_dur, min_gap_sec=12.0):
    """Whisper-mode ONLY: requires >=12s gap AND sustained steady harmonic pitch."""
    if not KEEP_ORIGINAL_SINGING or not vocals_16k_wav or not os.path.exists(vocals_16k_wav):
        return []
    try:
        audio, sr = sf.read(vocals_16k_wav, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        gaps, cur = [], 0.0
        for s in sorted(segments, key=lambda x: x["start"]):
            if float(s["start"]) - cur >= min_gap_sec:
                gaps.append((cur, float(s["start"])))
            cur = max(cur, float(s["end"]))
        if total_dur - cur >= min_gap_sec:
            gaps.append((cur, total_dur))

        spans = []
        win_len = hop = int(0.05 * sr)
        min_lag, max_lag = max(1, int(sr / 420.0)), int(sr / 95.0)
        for g0, g1 in gaps:
            a, b = int(g0 * sr), min(len(audio), int(g1 * sr))
            if b - a < int(sr * min_gap_sec):
                continue
            chunk = audio[a:b]
            f0_seq, voiced, total_f = [], 0, 0
            for p in range(0, len(chunk) - win_len, hop):
                total_f += 1
                fr = chunk[p:p + win_len]
                if float(np.sqrt(np.mean(fr * fr))) < 0.030:
                    f0_seq.append(0.0)
                    continue
                fr = fr - np.mean(fr)
                corr = np.correlate(fr, fr, mode="full")[win_len - 1:]
                if corr[0] <= 1e-8 or max_lag >= len(corr):
                    f0_seq.append(0.0)
                    continue
                pk = int(np.argmax(corr[min_lag:max_lag])) + min_lag
                if corr[pk] / corr[0] > 0.62:
                    f0_seq.append(sr / float(pk))
                    voiced += 1
                else:
                    f0_seq.append(0.0)
            if total_f < 10:
                continue
            diffs = [abs(f0_seq[k] - f0_seq[k - 1]) for k in range(1, len(f0_seq)) if f0_seq[k] > 0 and f0_seq[k - 1] > 0]
            if (voiced / float(total_f)) >= 0.62 and len(diffs) >= 20 and float(np.median(diffs)) <= 18.0:
                spans.append((round(g0, 2), round(g1, 2)))
                print(f"[Singing Guard] Harmonic singing gap {g0:.1f}s -> {g1:.1f}s")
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


def blend_singing_spans_into_mix(mixed_wav, bg_wav, voc_44k_wav, singing_spans, fade_sec=0.35):
    spans = merge_time_spans(singing_spans)
    if not spans or not os.path.exists(mixed_wav) or not os.path.exists(bg_wav) or not os.path.exists(voc_44k_wav):
        return False
    tmp_out = mixed_wav + ".sing.wav"
    chunk_frames = 44100 * 10
    with (
        sf.SoundFile(mixed_wav, "r") as f_mix,
        sf.SoundFile(bg_wav, "r") as f_bg,
        sf.SoundFile(voc_44k_wav, "r") as f_voc,
        sf.SoundFile(tmp_out, "w", samplerate=f_mix.samplerate, channels=2, subtype="PCM_16") as f_out,
    ):
        sr, pos = f_mix.samplerate, 0
        while True:
            mix_blk = f_mix.read(chunk_frames, dtype="float32", always_2d=True)
            if len(mix_blk) == 0:
                break
            n = len(mix_blk)
            t0, t1 = pos / float(sr), (pos + n) / float(sr)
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
            orig_song = np.clip(bg_blk[:, :2] + np.repeat(voc_blk[:, :1], 2, axis=1), -0.98, 0.98)
            times = (pos + np.arange(n, dtype=np.float32)) / float(sr)
            alpha = np.zeros(n, dtype=np.float32)
            for sa, sb in active:
                w = np.minimum(
                    np.clip((times - (sa - fade_sec)) / max(fade_sec, 0.05), 0.0, 1.0),
                    np.clip(((sb + fade_sec) - times) / max(fade_sec, 0.05), 0.0, 1.0),
                )
                alpha = np.maximum(alpha, (0.5 - 0.5 * np.cos(np.pi * w)).astype(np.float32))
            a2 = alpha[:, None]
            f_out.write(np.clip(mix_blk[:, :2] * (1.0 - a2) + orig_song * a2, -0.98, 0.98))
            pos += n
    shutil.move(tmp_out, mixed_wav)
    print(f"[Singing Guard] Smoothly restored original stereo song over {len(spans)} verified span(s).")
    return True


def get_whisper_model():
    global WHISPER_MODEL
    if WHISPER_MODEL is None:
        from faster_whisper import WhisperModel
        threads = max(1, os.cpu_count() or 4)
        print(f"Loading faster-whisper model: {WHISPER_MODEL_SIZE} (CPU, int8, threads={threads})...")
        WHISPER_MODEL = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8", cpu_threads=threads)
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
                    print(f"Download verified: {os.path.getsize(out_path) / (1024 * 1024):.1f} MB, {dur / 60:.1f} min")
                    return
                raise RuntimeError("Downloaded file has invalid duration (maybe Drive HTML error page).")
        except Exception as e:
            print(f"[Download Warning] attempt {attempt + 1}/3: {e}")
        time.sleep(3 * (attempt + 1))
    raise RuntimeError("Video download failed or file is invalid (check Google Drive share link = Anyone with link).")


# ================= MULTI-AI HELPERS =================
def call_gemini_rest(parts, timeout=AI_TIMEOUT_SEC):
    if not _provider_ready("gemini"):
        return ""
    last_err = ""
    hit_429 = False
    retry_after_sec = 0.0
    only_404 = True
    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        try:
            r = requests.post(
                url, headers={"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"},
                json={"contents": [{"parts": parts}]}, timeout=timeout,
            )
            if r.status_code == 200:
                _mark_provider_ok("gemini")
                cands = r.json().get("candidates", [])
                resp_parts = cands[0].get("content", {}).get("parts", []) if cands else []
                return resp_parts[0].get("text", "") if resp_parts else ""
            if r.status_code in (401, 403):
                _mark_provider_fail("gemini", f"{model} HTTP {r.status_code}", status_code=r.status_code)
                return ""
            if r.status_code == 429:
                only_404, hit_429 = False, True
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
        for lk in ("translations", "items", "data", "results"):
            if isinstance(parsed.get(lk), list):
                parsed = parsed[lk]
                break
        else:
            for k, v in parsed.items():
                if not str(k).isdigit():
                    continue
                if isinstance(v, str):
                    out[int(k)] = {"text": v.strip(), "role": "", "is_singing": False, "skip": False}
                elif isinstance(v, dict):
                    out[int(k)] = {
                        "text": str(v.get("text", "")).strip(),
                        "role": str(v.get("role", "")).strip(),
                        "is_singing": bool(v.get("is_singing", False)),
                        "skip": bool(v.get("skip", False) or v.get("is_hud", False)),
                    }
            return out
    if isinstance(parsed, list):
        for row in parsed:
            if isinstance(row, dict) and "id" in row:
                try:
                    out[int(row["id"])] = {
                        "text": str(row.get("text", "")).strip(),
                        "role": str(row.get("role", "")).strip(),
                        "is_singing": bool(row.get("is_singing", False)),
                        "skip": bool(row.get("skip", False) or row.get("is_hud", False)),
                    }
                except Exception:
                    continue
    return out


def _call_openai_compat(provider_name, url, api_key, model, prompt, timeout=AI_TIMEOUT_SEC):
    if not _provider_ready(provider_name):
        return ""
    try:
        r = requests.post(
            url, headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"model": model, "temperature": 0.1, "messages": [{"role": "user", "content": prompt}]},
            timeout=timeout,
        )
        if r.status_code != 200:
            _mark_provider_fail(provider_name, f"{model} HTTP {r.status_code}", status_code=r.status_code, retry_after=_parse_retry_after(r))
            return ""
        _mark_provider_ok(provider_name)
        choices = r.json().get("choices", [])
        return (choices[0].get("message", {}).get("content") or "").strip() if choices else ""
    except Exception as e:
        _mark_provider_fail(provider_name, f"{model} Exception: {e}")
        return ""


def _call_cloudflare_ai(prompt, timeout=AI_TIMEOUT_SEC):
    if not _provider_ready("cloudflare"):
        return ""
    try:
        r = requests.post(
            f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/@cf/meta/llama-3.1-8b-instruct",
            headers={"Authorization": f"Bearer {CF_API_TOKEN}", "Content-Type": "application/json"},
            json={"prompt": prompt}, timeout=timeout,
        )
        if r.status_code != 200:
            _mark_provider_fail("cloudflare", f"CF AI HTTP {r.status_code}", status_code=r.status_code, retry_after=_parse_retry_after(r))
            return ""
        _mark_provider_ok("cloudflare")
        return (r.json().get("result", {}).get("response") or "").strip()
    except Exception as e:
        _mark_provider_fail("cloudflare", f"CF AI Exception: {e}")
        return ""


def _get_ai_providers(prompt, timeout=AI_TIMEOUT_SEC):
    providers = []
    if _provider_ready("gemini"):
        providers.append(("gemini", lambda: call_gemini_rest([{"text": prompt}], timeout=timeout)))
    if _provider_ready("groq"):
        providers.append(("groq", lambda: _call_openai_compat("groq", "https://api.groq.com/openai/v1/chat/completions", GROQ_API_KEY, "llama-3.3-70b-versatile", prompt, timeout=timeout)))
    if _provider_ready("openrouter"):
        providers.append(("openrouter", lambda: _call_openai_compat("openrouter", "https://openrouter.ai/api/v1/chat/completions", OPENROUTER_API_KEY, "meta-llama/llama-3.3-70b-instruct:free", prompt, timeout=timeout)))
    if _provider_ready("cloudflare"):
        providers.append(("cloudflare", lambda: _call_cloudflare_ai(prompt, timeout=timeout)))
    return providers


def call_multi_ai_text(prompt, timeout=AI_TIMEOUT_SEC):
    for name, fn in _get_ai_providers(prompt, timeout=timeout):
        raw = (fn() or "").strip()
        if raw:
            return raw, name
    return "", "none"


# ================= GLOSSARY =================
def build_story_glossary(segments, text_is_english=False):
    glossary = {"characters": {}, "character_roles": {}, "terms": {}}
    if not segments:
        return glossary
    if GLOSSARY_EXTRA_JSON:
        extra = _parse_json_obj(GLOSSARY_EXTRA_JSON)
        for key in ("characters", "character_roles", "terms"):
            if isinstance(extra.get(key), dict):
                glossary[key].update({str(k): str(v) for k, v in extra[key].items()})
        for k, v in extra.items():
            if k not in ("characters", "character_roles", "terms") and isinstance(v, str):
                glossary["terms"][str(k)] = v
    if not any_ai_ready():
        return glossary

    keywords = GLOSSARY_KEYWORDS_EN if text_is_english else GLOSSARY_KEYWORDS_ZH
    picked, seen = [], set()
    for i, s in enumerate(segments):
        if any(k in (s.get("src_text") or "") for k in keywords):
            picked.append(i)
            seen.add(i)
    step = max(1, len(segments) // 140)
    for i in range(0, len(segments), step):
        if i not in seen:
            picked.append(i)
            seen.add(i)
    picked.sort()
    if len(picked) > 200:
        stride = len(picked) / 200.0
        picked = [picked[int(k * stride)] for k in range(200)]

    sample_text = "\n".join(segments[i]["src_text"] for i in picked if segments[i].get("src_text"))[:9000]
    if text_is_english:
        prompt = f"""
Analyze this English subtitle transcript and return a concise character voice glossary.
1. "characters": every recurring character name/title with ONE exact fixed spelling (e.g. "Lin Feng": "Lin Feng", "Prince Zhenbei": "Prince Zhenbei").
2. "character_roles": voice role from: male_lead, male_other, male_elder, female_lead, female_other, female_young, narrator.
   Use story cues (Prince/Lord/General/Young Master -> male, Princess/Empress/Cousin/Miss -> female, Old/Elder -> elder).
3. "terms": recurring kingdom/sect/clan names.

Transcript excerpt:
{sample_text}

Return STRICT JSON ONLY:
{{"characters": {{"Name": "Name"}}, "character_roles": {{"Name": "male_lead|female_lead|..."}}, "terms": {{"Term": "Term"}}}}
"""
    else:
        lang_name = "English" if TARGET_LANG == "en" else "simple everyday spoken Hindi (Devanagari)"
        prompt = f"""
Analyze this video transcript excerpt and build a strictly consistent translation glossary in {lang_name}.
1. "characters": recurring person/sect/family/title with ONE fixed spelling.
2. "character_roles": voice role from: male_lead, male_other, male_elder, female_lead, female_other, female_young, narrator.
3. "terms": key cultivation/drama terms accurately mapped (e.g. 内门=Inner Sect, 丹房=Alchemy Hall, 铁骑=iron cavalry).

Transcript excerpt:
{sample_text}

Return STRICT JSON ONLY:
{{"characters": {{"原文": "Fixed Name"}}, "character_roles": {{"原文": "male_lead|female_lead|..."}}, "terms": {{"原文": "accurate term"}}}}
"""
    raw, provider = call_multi_ai_text(prompt, timeout=45)
    if raw:
        parsed = _parse_json_obj(raw)
        for sec in ("characters", "terms"):
            if isinstance(parsed.get(sec), dict):
                for k, v in parsed[sec].items():
                    sk, sv = str(k).strip(), str(v).strip()
                    if sk and sv and sk not in glossary[sec]:
                        glossary[sec][sk] = sv
        if isinstance(parsed.get("character_roles"), dict):
            for k, v in parsed["character_roles"].items():
                sk, sv = str(k).strip(), str(v).strip()
                if sk and sv in VALID_ROLES and sk not in glossary["character_roles"]:
                    glossary["character_roles"][sk] = sv
        print(
            f"[Glossary OK] {provider}: {len(glossary['characters'])} chars, "
            f"{len(glossary['character_roles'])} roles, {len(glossary['terms'])} terms."
        )
    return glossary


def format_glossary_block(glossary, batch_texts=None):
    if not glossary:
        return "None."
    chars, roles, terms = glossary.get("characters") or {}, glossary.get("character_roles") or {}, glossary.get("terms") or {}
    joined = "\n".join(batch_texts or [])

    def pick(d, limit, with_role=False):
        matched, others = [], []
        for k, v in d.items():
            tag = f" ({roles[k]})" if (with_role and k in roles) else ""
            entry = f"{k}={v}{tag}"
            (matched if (joined and k in joined) else others).append(entry)
        return matched + others[:max(0, limit - len(matched))]

    lines = []
    if c_list := pick(chars, 35, with_role=True):
        lines.append("Locked names & roles: " + "; ".join(c_list))
    if t_list := pick(terms, 35):
        lines.append("Locked terms: " + "; ".join(t_list))
    return "\n".join(lines) if lines else "None."


# ================= OCR EXACT-VOICE CLEANUP & ROLE TAGGING =================
def cleanup_and_tag_ocr_segments(segments, glossary, batch_size=35, checkpoint_path=None):
    out, total = [], len(segments)
    ai_ok = raw_kept = hud_skipped = 0

    for batch_num, start_idx in enumerate(range(0, total, batch_size), 1):
        check_deadline("OCR cleanup & voice tagging")
        batch = segments[start_idx:start_idx + batch_size]
        set_status("ocr_tag", f"{start_idx}/{total} lines")

        mapping, provider_used = {}, "ocr_raw"
        min_full_hits = max(1, int(len(batch) * 0.6))
        if any_ai_ready():
            items = [{"id": i, "pitch_hint": s.get("pitch_hint", "unknown"), "text": s["src_text"]} for i, s in enumerate(batch)]
            ctx_lines = "\n".join(f"- [{c.get('role', '?')}] {c['text']}" for c in out[-5:]) or "(start of video)"
            prompt = f"""
You are preparing HARDCODED ENGLISH SUBTITLES from a Chinese 3D drama/donghua for multi-voice English TTS dubbing.
Rules (OBEY STRICTLY):
1. KEEP THE EXACT ENGLISH WORDING AND MEANING of each subtitle! DO NOT rewrite, summarize, paraphrase, or add/invent words.
2. Fix OCR typos ONLY: missing/broken letters inside words (e.g. 'prin e' -> 'Prince', 'l am' -> 'I am'), split numbers ('50, 000' -> '50,000'), broken apostrophes, stray chars.
3. Keep recurring character/place names EXACTLY identical to the Locked Story Glossary (no spelling drift!).
4. Set "skip": true ONLY for non-dialogue clutter (car speedometers, road signs, watermarks, random noise fragments like 'In.', 'J A', 'HTS') or duplicate fragments. Never skip real dialogue!
5. Assign "role" using story context, locked character roles, dialogue cues, AND "pitch_hint":
   male_lead, male_other, male_elder, female_lead, female_other, female_young, narrator.
   IMPORTANT: If pitch_hint says "ambiguous (shout/noisy)", trust story context instead of pitch! Keep each character's voice consistent across turns.
6. Set "is_singing": true ONLY for actual song lyrics sung to music (NOT normal dialogue, shouts, or exclamations).

Locked Story Glossary:
{format_glossary_block(glossary, [s['src_text'] for s in batch])}

Previous lines (context only):
{ctx_lines}

Input JSON:
{json.dumps(items, ensure_ascii=False)}

Return STRICT JSON array ONLY with EXACT matching "id":
[{{"id": 0, "text": "Exact cleaned subtitle", "role": "female_lead", "is_singing": false, "skip": false}}]
"""
            for name, fn in _get_ai_providers(prompt, timeout=AI_TIMEOUT_SEC):
                raw = fn()
                if not raw:
                    continue
                parsed = _parse_json_id_map(raw)
                if not parsed:
                    continue
                if len(parsed) > len(mapping):
                    mapping, provider_used = parsed, name
                if len(parsed) >= min_full_hits:
                    print(f"[OCR Tag OK] {name} ({len(parsed)}/{len(batch)} lines)")
                    break
                print(f"[OCR Tag Partial] {name} returned only {len(parsed)}/{len(batch)} lines; trying next provider...")

        for local_i, seg in enumerate(batch):
            src = seg["src_text"]
            ai_row = mapping.get(local_i) if isinstance(mapping.get(local_i), dict) else None
            # Anti-missing-voice guard: never drop a clear high-confidence 3+ word dialogue line
            high_conf_real = float(seg.get("ocr_conf") or 0.0) >= 78.0 and len(src.split()) >= 3 and not is_likely_hud_text(src)
            if ai_row and ai_row.get("skip") and not high_conf_real:
                hud_skipped += 1
                continue

            if ai_row and ai_row.get("text"):
                cand = clean_ocr_text(ai_row["text"])
                if cand and len(cand) <= max(24, int(len(src) * 1.45)) and not has_cjk(cand):
                    final_txt, src_tag = cand, provider_used
                    ai_ok += 1
                else:
                    final_txt, src_tag = src, "ocr_raw"
                    raw_kept += 1
            else:
                final_txt, src_tag = src, "ocr_raw"
                raw_kept += 1

            if is_likely_hud_text(final_txt):
                hud_skipped += 1
                continue

            final_role = reconcile_role_with_pitch(
                ai_row.get("role", "") if ai_row else "",
                seg.get("f0"), f0_iqr=seg.get("f0_iqr"), f0_cnt=int(seg.get("f0_cnt", 0)),
            )
            out.append({
                "start": seg["start"], "end": seg["end"], "src_text": src, "text": final_txt,
                "role": final_role, "f0": seg.get("f0"), "f0_cnt": int(seg.get("f0_cnt", 0)),
                "ocr_conf": seg.get("ocr_conf"),
                "is_singing": bool(ai_row.get("is_singing", False)) if (ai_row and KEEP_ORIGINAL_SINGING) else False,
                "source": src_tag,
            })

        if checkpoint_path and (batch_num % 5 == 0):
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"[OCR Tag Summary] {len(out)} lines ready (AI: {ai_ok}, Verbatim OCR fallback: {raw_kept}, HUD/noise skipped: {hud_skipped}).")
    return out


# ================= TRANSLATION (HINDI DUB / WHISPER FALLBACK) =================
def get_translation_rules(text_is_english=False):
    if TARGET_LANG == "hi":
        if text_is_english:
            return (
                "1. Translate the English subtitle into simple, natural everyday spoken Hindi (NOT heavy Sanskritized Hindi).\n"
                "2. Keep character names and titles strictly consistent with the glossary.\n"
                "3. Preserve exact numbers, meanings, and pronouns. Never repeat a previous line's translation.\n"
                "4. OBEY max_words strictly so every dubbed line fits cleanly inside its scene."
            )
        return (
            "1. Use simple, natural everyday spoken Hindi (NOT heavy Sanskritized Hindi).\n"
            "2. Keep Chinese currency as 'युआन' (yuan). Convert numbers accurately: 一万=10 हजार, 十万=1 लाख, 一百万=10 लाख.\n"
            "3. Keep ALL character names/titles strictly consistent with the glossary.\n"
            "4. Never repeat a previous line's translation for a different source line.\n"
            "5. OBEY max_words strictly."
        )
    return (
        "1. Use short, natural, punchy spoken English suitable for drama/donghua dubbing.\n"
        "2. Keep Chinese currency as 'yuan'. Convert numbers accurately: 一万=10,000, 五万=50,000, 十万=100,000, 五百万=5 million, 两=taels.\n"
        "3. Keep ALL character names, elder titles, and sect/family names strictly locked to the glossary.\n"
        "4. Translate exact meaning (铁骑='iron cavalry', 内门='Inner Sect', 丹房='Alchemy Hall', 化名='alias').\n"
        "5. Never repeat a previous line's translation for a different source line.\n"
        "6. OBEY max_words strictly."
    )


def enforce_translation_rules(src, text):
    out = re.sub(r"\s+", " ", (text or "")).strip()
    if not out:
        return ""
    src_s = src or ""
    if has_cjk(src_s) and re.search(r"(元|块|钱)", src_s):
        src_has_small_unit = bool(re.search(r"[角毛分]", src_s))
        if TARGET_LANG == "en":
            out = re.sub(r"\$\s*(\d+(?:\.\d+)?)", r"\1 yuan", out)
            out = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:dollars?|bucks?|usd)\b", r"\1 yuan", out, flags=re.IGNORECASE)
            out = re.sub(r"\b(?:dollars?|bucks?)\b", "yuan", out, flags=re.IGNORECASE)
            if not src_has_small_unit:
                out = re.sub(r"\b(\d+(?:\.\d+)?)\s*cents?\b", r"\1 yuan", out, flags=re.IGNORECASE)
        elif TARGET_LANG == "hi":
            out = re.sub(r"\$\s*(\d+(?:\.\d+)?)", r"\1 युआन", out)
            out = re.sub(r"\b(\d+(?:\.\d+)?)\s*(?:dollars?|bucks?|usd)\b", r"\1 युआन", out, flags=re.IGNORECASE)
            out = re.sub(r"डॉलर", "युआन", out)
    if TARGET_LANG == "en":
        if "李长老" in src_s:
            out = re.sub(r"\belderly\b", "Elder Li", out, flags=re.IGNORECASE)
        if "内门" in src_s:
            out = re.sub(r"\bintersect\b", "Inner Sect", out, flags=re.IGNORECASE)
        if "丹房" in src_s:
            out = re.sub(r"\b(?:the\s+)?prescription\b", "the Alchemy Hall", out, flags=re.IGNORECASE)
        if "铁骑" in src_s:
            out = re.sub(r"\biron\s+chickens?\b", "iron cavalry", out, flags=re.IGNORECASE)
        out = re.sub(r"\b([b-hj-zB-HJ-Z])[\s-]+(?=\1[a-z]{2,}\b)", "", out)
    return re.sub(r"\s+", " ", out).strip()


def _gt_http_one(txt, src_lang, target):
    try:
        r = requests.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": src_lang, "tl": target, "dt": "t", "q": txt},
            headers={"User-Agent": "Mozilla/5.0"}, timeout=FALLBACK_TIMEOUT_SEC,
        )
        if r.status_code != 200:
            return "", f"HTTP {r.status_code}", r.status_code
        data = r.json()
        if not isinstance(data, list) or not data or not isinstance(data[0], list):
            return "", "Invalid JSON", None
        return "".join(str(p[0]) for p in data[0] if isinstance(p, list) and p and p[0]).strip(), "", 200
    except Exception as e:
        return "", str(e), None


def _mm_http_one(txt, src_lang, target):
    try:
        r = requests.get(
            "https://api.mymemory.translated.net/get",
            params={"q": txt, "langpair": f"{src_lang}|{target}"}, timeout=FALLBACK_TIMEOUT_SEC,
        )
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


def translate_fallback_batch(src_texts, text_is_english=False):
    results, unique, seen = {}, [], set()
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
    src_lang = "en" if text_is_english else (
        "zh-CN" if DETECTED_SRC_LANG.startswith("zh") else ("auto" if DETECTED_SRC_LANG in ("", "auto") else DETECTED_SRC_LANG)
    )

    if _provider_ready("google_tx"):
        for chunk in _pack_chunks_by_chars(unique):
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
                for src, fut in [(src, ex.submit(_gt_http_one, src, src_lang, target)) for src in wave]:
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
        mm_src = "en-US" if text_is_english else ("zh-CN" if DETECTED_SRC_LANG.startswith("zh") else DETECTED_SRC_LANG)
        mm_tgt = "en-US" if target == "en" else "hi-IN"
        for w_start in range(0, len(still_missed), 2):
            if not _provider_ready("mymemory"):
                break
            wave = still_missed[w_start:w_start + 2]
            with ThreadPoolExecutor(max_workers=len(wave)) as ex:
                for src, fut in [(src, ex.submit(_mm_http_one, src[:450], mm_src, mm_tgt)) for src in wave]:
                    out, err, code = fut.result()
                    if err:
                        if code == 429:
                            PROVIDER_STATE["mymemory"]["circuit_open"] = True
                            PROVIDER_STATE["mymemory"]["last_error"] = err[:120]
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
    src_text, dur, glossary, text_is_english=False, prev_src="", prev_dub="", next_src="", forbidden_text="", num_hint=""
):
    if not forbidden_text and not num_hint and src_text in TRANSLATION_CACHE and not has_cjk(TRANSLATION_CACHE[src_text]):
        return TRANSLATION_CACHE[src_text], "cache"
    if not any_ai_ready():
        return "", "none"
    lang_name = "English" if TARGET_LANG == "en" else "simple everyday spoken Hindi"
    extra_guard = ""
    if forbidden_text:
        extra_guard += f'\nCRITICAL: Do NOT repeat: "{forbidden_text}". Translate ONLY the CURRENT line.'
    if num_hint:
        extra_guard += f"\nCRITICAL NUMBER CHECK: {num_hint}."
    prompt = (
        f"Translate the CURRENT line into ONE short, natural {lang_name} dub line "
        f"(fits in {dur:.1f}s, MAX {max_words_for_dur(dur)} words).\n"
        f"{get_translation_rules(text_is_english=text_is_english)}\n\n"
        f"Glossary:\n{format_glossary_block(glossary, [prev_src, src_text, next_src])}\n\n"
        f"Prev: {prev_src or '(none)'} -> {prev_dub or '(none)'}\nNext: {next_src or '(none)'}\n"
        f"{extra_guard}\n\nCURRENT line:\n{src_text}\n\nReturn ONLY the single translated line:"
    )
    for _ in range(TRANSLATE_LINE_RETRIES):
        if not any_ai_ready():
            break
        raw, provider = call_multi_ai_text(prompt, timeout=20)
        if raw:
            line = enforce_translation_rules(src_text, raw.splitlines()[0].strip().strip('"').strip("'"))
            if line and not has_cjk(line) and not (forbidden_text and _norm_text(line) == _norm_text(forbidden_text)):
                return line, provider
    return "", "failed"


def translate_batch_multi_ai(batch_segments, glossary, prev_context, text_is_english=False):
    if not any_ai_ready():
        return {}, "none"
    lang_name = "English" if TARGET_LANG == "en" else "simple everyday spoken Hindi"
    items = [
        {"id": i, "dur": round(max(0.4, s["end"] - s["start"]), 2), "max_words": max_words_for_dur(s["end"] - s["start"]), "pitch_hint": s.get("pitch_hint", "unknown"), "text": s["src_text"]}
        for i, s in enumerate(batch_segments)
    ]
    ctx_lines = "\n".join(f"- [{c.get('role', '?')}] {c['src_text']} => {c['text']}" for c in prev_context[-4:]) or "(start of video)"
    prompt = f"""
You are a professional drama/donghua dubbing translator translating into {lang_name}.
{get_translation_rules(text_is_english=text_is_english)}
7. Assign "role" using context & "pitch_hint" (ignore ambiguous shout/noisy pitch!):
   male_lead, male_other, male_elder, female_lead, female_other, female_young, narrator.
8. Set "is_singing": true ONLY for actual song lyrics sung with music.

Locked Glossary:
{format_glossary_block(glossary, [s['src_text'] for s in batch_segments])}

Previous context:
{ctx_lines}

Input JSON:
{json.dumps(items, ensure_ascii=False)}

Return STRICT JSON array ONLY:
[{{"id": 0, "text": "Short natural line", "role": "male_lead", "is_singing": false}}]
"""
    best_map, best_provider = {}, "none"
    min_full_hits = max(1, int(len(batch_segments) * 0.6))
    for name, fn in _get_ai_providers(prompt, timeout=AI_TIMEOUT_SEC):
        raw = fn()
        if raw and (mapping := _parse_json_id_map(raw)):
            if len(mapping) > len(best_map):
                best_map, best_provider = mapping, name
            if len(mapping) >= min_full_hits:
                print(f"[Translate OK] {name} ({len(mapping)}/{len(batch_segments)} lines)")
                return mapping, name
            print(f"[Translate Partial] {name} returned only {len(mapping)}/{len(batch_segments)} lines; trying next provider...")
    return best_map, best_provider


def translate_all_segments(segments, glossary, text_is_english=False, batch_size=TRANSLATE_BATCH_SIZE, checkpoint_path=None):
    translated, recent_out_norms = [], deque(maxlen=6)
    total = len(segments)
    ai_count = fallback_count = raw_kept = dedup_fixed = sing_count = loop_dropped = 0

    for batch_num, start_idx in enumerate(range(0, total, batch_size), 1):
        check_deadline("translation")
        batch = segments[start_idx:start_idx + batch_size]
        set_status("translation", f"{start_idx}/{total} lines")
        uncached_texts = [
            s["src_text"] for s in batch
            if s.get("src_text") and (s["src_text"] not in TRANSLATION_CACHE or has_cjk(TRANSLATION_CACHE[s["src_text"]]))
        ]

        mapping, provider_used, ai_hits = {}, "cache", 0
        if uncached_texts and any_ai_ready():
            mapping, provider_used = translate_batch_multi_ai(batch, glossary, translated[-4:], text_is_english=text_is_english)
            for local_i, seg in enumerate(batch):
                row = mapping.get(local_i) or {}
                if isinstance(row, dict) and (row.get("is_singing") or (enforce_translation_rules(seg["src_text"], row.get("text", "")) and not has_cjk(enforce_translation_rules(seg["src_text"], row.get("text", ""))))):
                    ai_hits += 1

        fb_map = {}
        if uncached_texts and ai_hits == 0:
            fb_map = translate_fallback_batch(uncached_texts, text_is_english=text_is_english)
            provider_used = "backup"

        single_ai_used, extra_fb_needed, batch_resolved = 0, [], []
        for local_i, seg in enumerate(batch):
            src = (seg.get("src_text") or "").strip()
            if not src:
                continue
            ai_row = mapping.get(local_i) if isinstance(mapping.get(local_i), dict) else {}
            if ai_row and ai_row.get("skip"):
                continue

            final_role = reconcile_role_with_pitch(
                ai_row.get("role", "") if ai_row else "", seg.get("f0"), f0_iqr=seg.get("f0_iqr"), f0_cnt=int(seg.get("f0_cnt", 0))
            )
            if ai_row and ai_row.get("is_singing") and KEEP_ORIGINAL_SINGING:
                sing_count += 1
                sing_txt = enforce_translation_rules(src, ai_row.get("text", ""))
                if not sing_txt and not has_cjk(src) and TARGET_LANG == "en":
                    sing_txt = src
                batch_resolved.append({
                    "start": seg["start"], "end": seg["end"], "src_text": src,
                    "text": sing_txt,
                    "role": final_role, "f0": seg.get("f0"), "f0_cnt": int(seg.get("f0_cnt", 0)), "is_singing": True, "source": provider_used,
                })
                continue

            prev_seg = batch_resolved[-1] if batch_resolved else (translated[-1] if translated else None)
            prev_src, prev_out = (prev_seg["src_text"], prev_seg["text"]) if prev_seg else ("", "")
            next_src = segments[start_idx + local_i + 1]["src_text"] if (start_idx + local_i + 1) < total else ""
            dur = max(0.4, float(seg["end"]) - float(seg["start"]))

            cand, cand_source = "", provider_used
            if src in TRANSLATION_CACHE and not has_cjk(TRANSLATION_CACHE[src]):
                cand = enforce_translation_rules(src, TRANSLATION_CACHE[src])
                cand_source = "backup" if src in fb_map else "cache"
            else:
                ai_cand = enforce_translation_rules(src, ai_row.get("text", "") if ai_row else "")
                if ai_cand and not has_cjk(ai_cand):
                    cand, cand_source = ai_cand, provider_used
                elif src in fb_map:
                    fb_cand = enforce_translation_rules(src, fb_map[src])
                    if fb_cand and not has_cjk(fb_cand):
                        cand, cand_source = fb_cand, "backup"

            norm_cand = _norm_text(cand)
            num_err = check_number_consistency(src, cand) if (cand and not has_cjk(cand)) else ""
            is_bad = (not cand) or has_cjk(cand) or bool(num_err)
            if (
                cand_source == "cache"
                and len(norm_cand) > 8
                and _norm_text(src) != _norm_text(prev_src)
                and recent_out_norms.count(norm_cand) >= 3
            ):
                loop_dropped += 1
                QA_STATS["loop_dropped"] += 1
                continue

            is_dup = (
                not is_bad and len(norm_cand) > 8
                and _norm_text(src) != _norm_text(prev_src)
                and (norm_cand == _norm_text(prev_out) or recent_out_norms.count(norm_cand) >= 3)
            )
            if not is_bad and not is_dup:
                TRANSLATION_CACHE[src] = cand
                if cand_source == "backup":
                    fallback_count += 1
                elif cand_source != "cache":
                    ai_count += 1
                recent_out_norms.append(norm_cand)
                batch_resolved.append({
                    "start": seg["start"], "end": seg["end"], "src_text": src, "text": cand,
                    "role": final_role, "f0": seg.get("f0"), "f0_cnt": int(seg.get("f0_cnt", 0)), "is_singing": False, "source": cand_source,
                })
            elif ai_hits > 0 and single_ai_used < MAX_SINGLE_AI_PER_BATCH and any_ai_ready():
                single_ai_used += 1
                if num_err:
                    QA_STATS["number_mismatches"] += 1
                elif is_dup:
                    dedup_fixed += 1
                rt, rsrc = translate_single_line_with_retry(
                    src, dur, glossary, text_is_english=text_is_english, prev_src=prev_src, prev_dub=prev_out,
                    next_src=next_src, forbidden_text=(prev_out if is_dup else ""), num_hint=num_err,
                )
                rt = enforce_translation_rules(src, rt)
                if rt and not has_cjk(rt):
                    if not (is_dup and _norm_text(rt) == _norm_text(prev_out)):
                        TRANSLATION_CACHE[src] = rt
                    ai_count += 1
                    recent_out_norms.append(_norm_text(rt))
                    batch_resolved.append({
                        "start": seg["start"], "end": seg["end"], "src_text": src, "text": rt,
                        "role": final_role, "f0": seg.get("f0"), "f0_cnt": int(seg.get("f0_cnt", 0)), "is_singing": False, "source": rsrc,
                    })
                elif cand and not has_cjk(cand) and not is_dup:
                    recent_out_norms.append(norm_cand)
                    batch_resolved.append({
                        "start": seg["start"], "end": seg["end"], "src_text": src, "text": cand,
                        "role": final_role, "f0": seg.get("f0"), "f0_cnt": int(seg.get("f0_cnt", 0)), "is_singing": False, "source": cand_source,
                    })
                else:
                    extra_fb_needed.append(len(batch_resolved))
                    batch_resolved.append({
                        "start": seg["start"], "end": seg["end"], "src_text": src, "text": "",
                        "role": final_role, "f0": seg.get("f0"), "f0_cnt": int(seg.get("f0_cnt", 0)), "is_singing": False, "source": "pending",
                    })
            elif cand and not has_cjk(cand) and not is_dup:
                recent_out_norms.append(norm_cand)
                batch_resolved.append({
                    "start": seg["start"], "end": seg["end"], "src_text": src, "text": cand,
                    "role": final_role, "f0": seg.get("f0"), "f0_cnt": int(seg.get("f0_cnt", 0)), "is_singing": False, "source": cand_source,
                })
            else:
                extra_fb_needed.append(len(batch_resolved))
                batch_resolved.append({
                    "start": seg["start"], "end": seg["end"], "src_text": src, "text": "",
                    "role": final_role, "f0": seg.get("f0"), "f0_cnt": int(seg.get("f0_cnt", 0)), "is_singing": False, "source": "pending",
                })

        if extra_fb_needed:
            extra_map = translate_fallback_batch([batch_resolved[idx]["src_text"] for idx in extra_fb_needed], text_is_english=text_is_english)
            for idx in extra_fb_needed:
                src = batch_resolved[idx]["src_text"]
                tr = enforce_translation_rules(src, extra_map.get(src, ""))
                if tr and not has_cjk(tr):
                    TRANSLATION_CACHE[src] = tr
                    batch_resolved[idx]["text"], batch_resolved[idx]["source"] = tr, "backup"
                    fallback_count += 1
                    recent_out_norms.append(_norm_text(tr))
                else:
                    raw_kept += 1
                    batch_resolved[idx]["text"] = "" if (SKIP_UNTRANSLATED_TTS and has_cjk(src)) else src
                    batch_resolved[idx]["source"] = "raw"

        translated.extend(batch_resolved)
        if checkpoint_path and (batch_num % 5 == 0):
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(translated, f, ensure_ascii=False, indent=2)
        if provider_used == "gemini" and gemini_available():
            time.sleep(0.25)

    print(
        f"Translated {len(translated)}/{total} lines (AI: {ai_count}, Backup: {fallback_count}, "
        f"Singing: {sing_count}, Dup-fixed: {dedup_fixed}, Loop-dropped: {loop_dropped}, Raw: {raw_kept})."
    )
    if total > 0 and raw_kept > total * 0.5 and not text_is_english:
        raise RuntimeError(f"Translation failed for most lines (Raw kept: {raw_kept}/{total}).")
    return translated


# ================= WHISPER FALLBACK (WITH LOOP & NOISE GUARD) =================
def split_long_segment(seg, max_dur=9.0):
    dur, txt = float(seg["end"]) - float(seg["start"]), (seg.get("src_text") or "").strip()
    if dur <= max_dur or len(txt) < 12:
        return [seg]
    parts = [p.strip() for p in re.split(r"(?<=[。！？.!?;；])", txt) if p.strip()]
    if len(parts) <= 1:
        parts = [p.strip() for p in re.split(r"(?<=[，,])", txt) if p.strip()]
    if len(parts) <= 1 or sum(len(p) for p in parts) == 0:
        return [seg]
    total_chars, out, cur_t = sum(len(p) for p in parts), [], float(seg["start"])
    for idx, p in enumerate(parts):
        en_t = float(seg["end"]) if idx == len(parts) - 1 else min(float(seg["end"]), cur_t + dur * (len(p) / total_chars))
        if en_t > cur_t + 0.15:
            out.append({"start": round(cur_t, 3), "end": round(en_t, 3), "src_text": p})
            cur_t = en_t
    return out or [seg]


def refine_segment_from_words(seg, max_seg_dur=9.0, pause_split_sec=0.45):
    words = list(getattr(seg, "words", None) or [])
    if not words:
        txt = (seg.text or "").strip()
        return split_long_segment({"start": round(float(seg.start), 3), "end": round(float(seg.end), 3), "src_text": txt}) if txt else []
    groups, cur_words = [], []
    for w in words:
        if not (w.word or "").strip():
            continue
        if cur_words:
            gap = float(w.start) - float(cur_words[-1].end)
            cur_dur = float(w.end) - float(cur_words[0].start)
            prev_txt = (cur_words[-1].word or "").strip()
            if (gap >= pause_split_sec) or (any(prev_txt.endswith(p) for p in ("。", "！", "？", ".", "!", "?", "；", ";")) and cur_dur >= 1.2) or (cur_dur >= max_seg_dur and gap >= 0.15):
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
        st, en = max(0.0, float(g[0].start)), max(float(g[0].start) + 0.15, float(g[-1].end))
        refined.append({"start": round(st, 3), "end": round(max(st + 0.15, en), 3), "src_text": re.sub(r"\s+", " ", raw_join).strip()})
    return refined


def snap_segments_to_vocal_onset(segments, vocals_wav):
    if not segments or not vocals_wav or not os.path.exists(vocals_wav):
        return segments
    try:
        audio, sr = sf.read(vocals_wav, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        frame_len, total_len = max(1, int(sr * 0.02)), len(audio)
        for seg in segments:
            s_idx, e_idx = max(0, int(round(float(seg["start"]) * sr))), min(total_len, int(round(float(seg["end"]) * sr)))
            if e_idx - s_idx < frame_len * 4:
                continue
            clip = audio[s_idx:e_idx]
            n_f = len(clip) // frame_len
            rms = np.sqrt(np.mean(clip[:n_f * frame_len].reshape(n_f, frame_len) ** 2, axis=1))
            peak = float(np.max(rms))
            if peak < 0.008:
                continue
            active = np.where(rms >= max(0.008, peak * 0.08))[0]
            if len(active) == 0:
                continue
            orig_st, orig_en = float(seg["start"]), float(seg["end"])
            if int(active[0]) >= 3:
                cand_st = orig_st + max(0.0, (int(active[0]) - 1) * 0.02)
                if orig_en - cand_st >= 0.15:
                    seg["start"] = round(cand_st, 3)
            if n_f - 1 - int(active[-1]) >= 10:
                cand_en = orig_st + min(n_f * 0.02, (int(active[-1]) + 3) * 0.02)
                if cand_en - seg["start"] >= 0.15:
                    seg["end"] = round(cand_en, 3)
    except Exception:
        pass
    return segments


def merge_short_segments(segments, max_gap=0.40, min_dur=0.90, max_merged_dur=9.0):
    if not segments:
        return []
    merged = [dict(segments[0])]
    for cur in segments[1:]:
        prev = merged[-1]
        gap = float(cur["start"]) - float(prev["end"])
        prev_txt = (prev["src_text"] or "").rstrip()
        incomplete = bool(prev_txt) and prev_txt[-1] not in "。！？.?!；;"
        if gap <= max_gap and (float(cur["end"]) - float(prev["start"])) <= max_merged_dur and (
            (float(prev["end"]) - float(prev["start"])) < min_dur or (float(cur["end"]) - float(cur["start"])) < min_dur or incomplete
        ):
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

    def _run_tr(use_vad):
        kw = {
            "language": lang_arg, "task": "transcribe", "beam_size": WHISPER_BEAM_SIZE,
            "best_of": 1, "temperature": 0.0, "vad_filter": use_vad,
            "word_timestamps": WORD_TIMESTAMPS, "condition_on_previous_text": False,
            "no_speech_threshold": 0.6, "log_prob_threshold": -1.0,
            "compression_ratio_threshold": 2.2, "initial_prompt": init_prompt,
        }
        if use_vad:
            kw["vad_parameters"] = {"min_silence_duration_ms": 400, "speech_pad_ms": 60}
        return model.transcribe(audio_wav, **kw)

    try:
        segments, info = _run_tr(True)
    except Exception:
        segments, info = _run_tr(False)

    DETECTED_SRC_LANG = (info.language or "zh").strip().lower()
    results, recent_norms = [], deque(maxlen=10)
    dropped_hallucinations = dropped_loops = 0
    next_log_t = 300.0
    total_min = max(0.1, total_dur / 60.0)

    for seg in segments:
        check_deadline("whisper transcription")
        if seg.end >= next_log_t:
            set_status("whisper", f"{seg.end / 60:.1f}/{total_min:.1f} min | {len(results)} lines")
            next_log_t = seg.end + 300.0
        raw_txt = (getattr(seg, "text", "") or "").strip()
        if not raw_txt:
            continue
        seg_dur = float(seg.end) - float(seg.start)
        no_sp = float(getattr(seg, "no_speech_prob", 0.0))
        avg_lp = float(getattr(seg, "avg_logprob", 0.0))
        if no_sp > 0.70 and avg_lp < -0.95:
            dropped_hallucinations += 1
            continue
        if avg_lp < -1.1 and seg_dur < 0.7 and len(raw_txt) <= 4:
            dropped_hallucinations += 1
            continue
        if PURE_NUM_RE.match(raw_txt) and seg_dur < 1.2 and avg_lp < -0.5:
            dropped_hallucinations += 1
            continue
        if not has_cjk(raw_txt) and is_likely_hud_text(raw_txt):
            dropped_hallucinations += 1
            continue
        for p in refine_segment_from_words(seg):
            norm = _norm_text(p["src_text"])
            if not norm:
                continue
            if recent_norms and recent_norms[-1][0] == norm and (p["start"] - recent_norms[-1][1]) < 4.0:
                dropped_loops += 1
                QA_STATS["loop_dropped"] += 1
                continue
            if sum(1 for rn, rt in recent_norms if rn == norm and (p["start"] - rt) <= 20.0) >= 2:
                dropped_loops += 1
                QA_STATS["loop_dropped"] += 1
                continue
            recent_norms.append((norm, p["end"]))
            results.append(p)

    if is_isolated_vocals:
        results = snap_segments_to_vocal_onset(results, audio_wav)
    results = merge_short_segments(results)
    print(f"Detected {len(results)} Whisper lines (hallucinations={dropped_hallucinations}, loops={dropped_loops}).")
    return results


# ================= QA, CHAPTERS, METADATA, THUMBNAIL =================
def format_ts(sec):
    return f"{int(sec // 60):02d}:{int(sec % 60):02d}"


def write_qa_report(translated_segs, glossary, singing_spans, out_path):
    voice_table = VOICE_CAST.get(TARGET_LANG, VOICE_CAST["en"])
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(
            f"=== QA REPORT ({TARGET_LANG.upper()}) | SubSource={QA_STATS['sub_source_used']} | "
            f"Lines={len(translated_segs)} | OCRRaw={QA_STATS['ocr_raw_spans']} | "
            f"SingleFrameDropped={QA_STATS['ocr_single_frame_dropped']} | "
            f"HUDDropped={QA_STATS['ocr_hud_dropped']} | LowConfDropped={QA_STATS['ocr_low_conf_dropped']} | "
            f"SingingSpans={len(singing_spans)} | LoopsDropped={QA_STATS['loop_dropped']} | "
            f"PitchOverrides={QA_STATS['role_pitch_overrides']} | OverlapTrimmed={QA_STATS['overlap_trimmed']} | "
            f"TTSOk={QA_STATS['tts_ok']} | TTSFail={QA_STATS['tts_failed']} ===\n"
        )
        if singing_spans:
            f.write(f"Verified singing spans restored: {singing_spans}\n")
        f.write(f"Glossary chars={len(glossary.get('characters', {}))}, terms={len(glossary.get('terms', {}))}\n\n")
        for s in translated_segs:
            role = s.get("role", "male_lead")
            voice = "ORIGINAL_SONG" if (KEEP_ORIGINAL_SINGING and s.get("is_singing_verified")) else voice_table.get(role, VOICE)
            conf_tag = f"conf={s.get('ocr_conf')} | " if s.get("ocr_conf") is not None else ""
            f.write(
                f"[{format_ts(s['start'])}->{format_ts(s['end'])}] ({role} | {voice} | f0={s.get('f0')} | {conf_tag}{s.get('source', '?')}) "
                f"SRC: {s.get('src_text', '')} || DUB: {s.get('text', '')}\n"
            )


def build_chapters(translated_segs, total_dur):
    if not translated_segs:
        return "00:00 Story Begins"
    step = max(300, int(total_dur // 6))
    lines = ["00:00 Introduction & Opening"]
    for t in range(step, int(total_dur) - 60, step):
        snippet = next(
            (" ".join((seg.get("text") or "").split()[:6]).strip(".,!?") for seg in translated_segs if seg["start"] >= t and not seg.get("is_singing_verified")),
            "",
        )
        lines.append(f"{format_ts(t)} {snippet.title() if len(snippet) > 6 else f'Chapter {len(lines) + 1}'}")
    return "\n".join(lines)


def generate_metadata_with_gemini(part_num, total_parts, sample_script, chapters_text):
    lang_name = "English" if TARGET_LANG == "en" else "Hindi"
    part_tag = f" | Part {part_num}" if total_parts > 1 else ""
    fallback = {
        "title": f"Everyone Mocked Him—Until He Proved Them All Wrong{part_tag}",
        "summary_hook": f"Watch this full episode dubbed in clear {lang_name} with immersive sound effects.",
        "tags": ["dubbed drama", "chinese drama", "donghua", f"{lang_name.lower()} dubbed", "full episode"],
        "hook": "THEY REGRETTED IT",
        "thumb_prompt": "Masterpiece 3D CGI key art thumbnail, confident hero on RIGHT side, dark moody space on LEFT for bold text. No text, no watermark.",
    }
    data = fallback
    if gemini_available():
        prompt = (
            f"You are a viral YouTube strategist for dubbed Chinese Drama & 3D Donghua.\n"
            f"Excerpt (Part {part_num}/{total_parts}):\n{sample_script[:3000]}\n"
            f'Return STRICT JSON ONLY: {{"title":"High-CTR title max 85 chars + \'{part_tag}\'","summary_hook":"2 punchy paragraphs","tags":["tag"],"hook":"2-3 WORD ALL CAPS","thumb_prompt":"8k key art right side hero, dark left side, no text"}}'
        )
        if parsed := _parse_json_obj(call_gemini_rest([{"text": prompt}], timeout=40)):
            data = {**fallback, **parsed}
    data["description"] = (
        f"{data.get('summary_hook', '')}\n\n⏱️ CHAPTERS:\n{chapters_text}\n\n"
        f"🔔 Subscribe for daily full-length dubbed episodes!\n"
        f"📌 Note: AI-assisted {lang_name} voice dubbing.\n\n#Dubbed #FullEpisode #ChineseDrama #Donghua"
    )
    return data


def generate_ai_thumbnail_bg(prompt, out_path):
    if not (CF_ACCOUNT_ID and CF_API_TOKEN and prompt) or PROVIDER_STATE["cloudflare"]["circuit_open"]:
        return False
    try:
        r = requests.post(
            f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/@cf/black-forest-labs/flux-1-schnell",
            headers={"Authorization": f"Bearer {CF_API_TOKEN}", "Content-Type": "application/json"},
            json={"prompt": prompt, "steps": 8}, timeout=45,
        )
        if r.status_code == 200 and (img_b64 := r.json().get("result", {}).get("image")):
            with open(out_path, "wb") as f:
                f.write(base64.b64decode(img_b64))
            return True
    except Exception:
        pass
    return False


def make_thumbnail(video_path, hook_text, thumb_prompt, out_jpg):
    bg_path = out_jpg + ".bg.png"
    if generate_ai_thumbnail_bg(thumb_prompt, bg_path) and os.path.exists(bg_path):
        img = Image.open(bg_path).convert("RGB").resize((1280, 720))
    else:
        frame_jpg = out_jpg + ".frame.jpg"
        dur = get_duration(video_path)
        run_cmd(["ffmpeg", "-y", "-ss", str(min(max(dur * 0.25, 5.0), max(dur - 5.0, 0.0))), "-i", video_path, "-frames:v", "1", "-q:v", "2", frame_jpg], timeout=60)
        img = Image.open(frame_jpg).convert("RGB").resize((1280, 720))
        if os.path.exists(frame_jpg):
            os.remove(frame_jpg)
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    for x in range(0, 560):
        odraw.line([(x, 0), (x, 720)], fill=(0, 0, 0, int(195 * (1 - x / 560.0))))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img)
    fp = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    draw.rectangle([(48, 48), (330, 102)], fill=(220, 20, 20))
    draw.text((64, 58), "FULL DUBBED", font=(ImageFont.truetype(fp, 30) if os.path.exists(fp) else ImageFont.load_default()), fill=(255, 255, 255))
    words = (hook_text or "FULL STORY").upper().strip().split()
    lines = [" ".join(words[:len(words) // 2]), " ".join(words[len(words) // 2:])] if len(words) >= 3 else (words or ["FULL", "STORY"])
    fs = 112 if len(lines) == 2 else 125
    font = ImageFont.truetype(fp, fs) if os.path.exists(fp) else ImageFont.load_default()
    for idx, ln in enumerate(lines):
        y = (180 if len(lines) == 2 else 250) + idx * (fs + 22)
        draw.text((54, y + 8), ln, font=font, fill=(0, 0, 0), stroke_width=10, stroke_fill=(0, 0, 0))
        draw.text((48, y), ln, font=font, fill=[(255, 230, 0), (255, 255, 255)][idx % 2], stroke_width=7, stroke_fill=(0, 0, 0))
    img.save(out_jpg, "JPEG", quality=95)
    if os.path.exists(bg_path):
        os.remove(bg_path)


# ================= EDGE-TTS & ZERO-OVERLAP TIMELINE =================
def clean_tts_text(text):
    if not text:
        return ""
    out = text.replace("—", ", ").replace("–", ", ")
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
    "areverse,silenceremove=start_periods=1:start_threshold=-42dB:start_silence=0.04,areverse"
)


def build_atempo_filter(speed):
    parts, rem = [], float(speed)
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
    return np.frombuffer(res.stdout[:n_bytes], dtype=np.float32).copy() if n_bytes > 0 else None


async def tts_one(text, out_mp3, role=None, timeout_sec=TTS_TIMEOUT_SEC, retries=TTS_RETRIES):
    clean = clean_tts_text(text)
    if not clean or not SPEAKABLE_RE.search(clean):
        return False
    voice = VOICE_CAST.get(TARGET_LANG, VOICE_CAST["en"]).get(role, VOICE) if role else VOICE
    rate, pitch = ROLE_PROSODY.get(role, ("+0%", "+0Hz")) if role else ("+0%", "+0Hz")
    for attempt in range(retries):
        try:
            try:
                await asyncio.wait_for(edge_tts.Communicate(clean, voice, rate=rate, pitch=pitch).save(out_mp3), timeout=timeout_sec)
            except Exception:
                await asyncio.sleep(0.5)
                await asyncio.wait_for(edge_tts.Communicate(clean, voice).save(out_mp3), timeout=timeout_sec)
            if os.path.exists(out_mp3) and os.path.getsize(out_mp3) >= 400:
                return True
        except Exception as e:
            print(f"[TTS Warning] attempt {attempt + 1}/{retries}: {e}")
        if os.path.exists(out_mp3):
            try:
                os.remove(out_mp3)
            except OSError:
                pass
        await asyncio.sleep(1.2 * (attempt + 1))
    return False


async def _tts_batch_async(segments, temp_dir, concurrency=TTS_CONCURRENCY):
    results, done, ok_count, consec_fail = {}, 0, 0, 0
    failed_indices = []
    total = len(segments)
    sem = asyncio.Semaphore(concurrency)

    async def worker(idx, seg, is_retry=False):
        nonlocal done, ok_count, consec_fail
        text = seg.get("text", "")
        if (KEEP_ORIGINAL_SINGING and seg.get("is_singing_verified")) or not text or not SPEAKABLE_RE.search(clean_tts_text(text)):
            results[idx] = ""
            if not is_retry:
                done += 1
            return
        raw_mp3 = os.path.join(temp_dir, f"s_{idx:05d}.mp3")
        t_out = (TTS_TIMEOUT_SEC + 10) if is_retry else TTS_TIMEOUT_SEC
        r_cnt = 2 if is_retry else TTS_RETRIES
        async with sem:
            if time.time() >= DEADLINE_TS:
                results[idx] = ""
                return
            if is_retry:
                await asyncio.sleep(0.3)
            ok = await tts_one(text, raw_mp3, role=seg.get("role"), timeout_sec=t_out, retries=r_cnt)
        if ok:
            results[idx] = raw_mp3
            ok_count += 1
            consec_fail = 0
        else:
            results[idx] = ""
            if not is_retry:
                failed_indices.append(idx)
                consec_fail += 1
                if consec_fail % 12 == 0:
                    print(f"[TTS Throttle] {consec_fail} consecutive failures -> cooling down 8s...")
                    await asyncio.sleep(8.0)
        if not is_retry:
            done += 1
            if done % 100 == 0 or done == total:
                msg = f"{done}/{total} lines ready (OK: {ok_count}, pending retry: {len(failed_indices)})"
                set_status("tts", msg)
                print(f"[TTS Progress] {msg}")

    for start_i in range(0, total, 100):
        check_deadline("edge-tts generation")
        await asyncio.gather(*(worker(start_i + k, seg, is_retry=False) for k, seg in enumerate(segments[start_i:start_i + 100])))

    # Pass 2: slow recovery retry for any lines that failed in Pass 1 (prevents silent gaps!)
    if failed_indices and time.time() < DEADLINE_TS:
        print(f"[TTS Retry Pass 2] Retrying {len(failed_indices)} failed line(s) at concurrency=2...")
        sem = asyncio.Semaphore(2)
        await asyncio.sleep(2.5)
        for start_r in range(0, len(failed_indices), 40):
            check_deadline("edge-tts retry pass 2")
            chunk_ids = failed_indices[start_r:start_r + 40]
            await asyncio.gather(*(worker(idx, segments[idx], is_retry=True) for idx in chunk_ids))
            if start_r + 40 < len(failed_indices):
                await asyncio.sleep(1.5)
    return results


def _fit_one_clip(args):
    j, seg, raw_mp3, next_start, total_dur, sr_target = args
    if not raw_mp3 or not os.path.exists(raw_mp3):
        return j, 0, None
    start_t, end_t = max(0.0, float(seg["start"])), min(float(seg["end"]), total_dur)
    try:
        if start_t >= total_dur - 0.08 or end_t <= start_t + 0.08:
            return j, 0, None
        raw_slot_dur = max(0.20, end_t - start_t)
        if next_start is not None:
            allowed = next_start - start_t - 0.05
            max_slot_dur = max(0.16, min(raw_slot_dur, total_dur - start_t - 0.05)) if allowed <= 0.18 else max(0.18, min(raw_slot_dur + 0.85, allowed, total_dur - start_t - 0.05))
        else:
            max_slot_dur = max(0.20, total_dur - start_t - 0.10)

        clip = _decode_mp3_to_pcm(raw_mp3, sr_target=sr_target, af=HEAD_TAIL_TRIM_AF)
        if clip is None or len(clip) == 0:
            clip = _decode_mp3_to_pcm(raw_mp3, sr_target=sr_target)
        if clip is None or len(clip) == 0 or (len(clip) / float(sr_target)) <= 0.08 or float(np.sqrt(np.mean(clip * clip))) < 0.002:
            return j, 0, None

        tts_dur = len(clip) / float(sr_target)
        if tts_dur > max_slot_dur:
            ratio = min(tts_dur / max_slot_dur, MAX_ATEMPO)
            af = f"{HEAD_TAIL_TRIM_AF},{build_atempo_filter(ratio)},afade=t=out:st={max(0.0, max_slot_dur - 0.04):.3f}:d=0.04"
            fitted = _decode_mp3_to_pcm(raw_mp3, sr_target=sr_target, af=af, max_dur=max_slot_dur)
            if fitted is not None and len(fitted) > 0:
                clip = fitted

        rms, peak = float(np.sqrt(np.mean(clip * clip))), float(np.max(np.abs(clip)))
        if rms > 0.004 and peak > 1e-4:
            clip = clip * min(0.14 / rms, 0.90 / peak, 2.5)
        return j, max(0, int(round(start_t * sr_target))), clip
    except Exception:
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
    print(f"Generating {len(segments)} Edge-TTS multi-voice lines (zero-overlap timeline + retry pass)...")
    mp3_map = asyncio.run(_tts_batch_async(segments, temp_dir, concurrency=TTS_CONCURRENCY))

    num_segs, tts_ok, tts_fail, prev_end_sample = len(segments), 0, 0, 0
    fade_len, fade_tail_cut, gap_30ms, max_shift = int(0.010 * sr_target), int(0.050 * sr_target), int(0.030 * sr_target), int(0.400 * sr_target)
    workers = max(2, os.cpu_count() or 2)

    for b_start in range(0, num_segs, 100):
        check_deadline("audio timeline assembly")
        tasks = [
            (j, segments[j], mp3_map.get(j, ""), float(segments[j + 1]["start"]) if j + 1 < num_segs else None, total_dur, sr_target)
            for j in range(b_start, min(b_start + 100, num_segs))
        ]
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for _j, start_sample, clip in ex.map(_fit_one_clip, tasks):
                if clip is None or len(clip) == 0:
                    tts_fail += 1
                    continue
                if start_sample < prev_end_sample + gap_30ms:
                    if (prev_end_sample + gap_30ms) - start_sample <= max_shift:
                        start_sample = prev_end_sample + gap_30ms
                    else:
                        cut_start = max(0, start_sample - fade_tail_cut)
                        if start_sample > cut_start:
                            timeline[cut_start:start_sample] *= np.linspace(1.0, 0.0, start_sample - cut_start, dtype=np.float32)
                        timeline[start_sample:prev_end_sample] = 0.0
                        QA_STATS["overlap_trimmed"] += 1
                if start_sample >= total_samples:
                    tts_fail += 1
                    continue
                c = clip.copy()
                if len(c) > fade_len * 2:
                    c[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
                    c[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
                end_sample = min(total_samples, start_sample + len(c))
                if end_sample > start_sample:
                    timeline[start_sample:end_sample] = c[:end_sample - start_sample]
                    prev_end_sample = end_sample
                    tts_ok += 1
                else:
                    tts_fail += 1

    QA_STATS["tts_ok"] = tts_ok
    QA_STATS["tts_failed"] = tts_fail
    np.clip(timeline, -0.98, 0.98, out=timeline)
    sf.write(out_wav, timeline, sr_target, subtype="PCM_16")
    print(f"[TTS Summary] OK: {tts_ok}, Failed/Skipped: {tts_fail}, Overlaps trimmed: {QA_STATS['overlap_trimmed']}")
    if num_segs >= 10 and tts_ok == 0:
        raise RuntimeError("Edge-TTS failed for ALL lines.")


# ================= YOUTUBE UPLOAD =================
def get_youtube_client():
    if not TOKEN_JSON_2:
        return None
    try:
        creds = Credentials.from_authorized_user_info(json.loads(TOKEN_JSON_2))
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
        return build("youtube", "v3", credentials=creds)
    except Exception as e:
        print(f"[YouTube Auth Skipped] ({e}). Video saved in GitHub Artifacts.")
        return None


def upload_to_youtube(youtube, video_path, thumb_path, meta):
    if youtube is None:
        return
    try:
        lang_code = "en" if TARGET_LANG == "en" else "hi"
        body = {
            "snippet": {
                "title": meta["title"][:98], "description": meta["description"][:4900],
                "tags": meta.get("tags", [])[:20], "categoryId": "24",
                "defaultLanguage": lang_code, "defaultAudioLanguage": lang_code,
            },
            "status": {
                "privacyStatus": "private", "embeddable": True, "publicStatsViewable": True,
                "selfDeclaredMadeForKids": False, "containsSyntheticMedia": True,
            },
        }
        req = youtube.videos().insert(part="snippet,status", body=body, media_body=MediaFileUpload(video_path, chunksize=5 * 1024 * 1024, resumable=True))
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
                    raise RuntimeError(f"Upload failed: {e}")
                time.sleep(10 * retry)
        vid_id = resp["id"]
        print(f"Uploaded video ID: https://youtu.be/{vid_id}")
        if os.path.exists(thumb_path):
            try:
                youtube.thumbnails().set(videoId=vid_id, media_body=MediaFileUpload(thumb_path, mimetype="image/jpeg")).execute()
            except Exception as e:
                print(f"[Thumbnail Warning] {e}")
    except Exception as e:
        print(f"[YouTube Upload Failed - Non-Fatal] {e}")


# ================= MAIN PIPELINE =================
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
    if not has_audio_stream(part_mp4):
        raise RuntimeError("Input video has no audio track to dub.")

    print(f"=== START PART {part_num}/{total_parts} ({v_dur / 60:.1f} min, sub_source={SUB_SOURCE}, target={TARGET_LANG}) ===")

    # Stage 1: Demucs (Chinese voice हटाता है, BGM/fighting SFX रखता है)
    bg_source = voc_16k_wav = voc_44k_wav = ""
    is_isolated_vocals = False
    if USE_SEPARATOR:
        try:
            t0 = time.time()
            bg_source, voc_16k_wav, voc_44k_wav = separate_audio_with_demucs(part_mp4, part_dir, av_offset=av_offset, target_dur=v_dur)
            is_isolated_vocals = True
            print(f"[Stage Time] Demucs done in {(time.time() - t0) / 60:.1f} min")
        except TimeoutError:
            raise
        except Exception as e:
            print(f"[Separator Error] Demucs failed ({e}). Muting original audio completely.")
            bg_source = voc_16k_wav = voc_44k_wav = ""

    if not voc_16k_wav:
        voc_16k_wav = os.path.join(part_dir, "orig_full.wav")
        run_cmd(["ffmpeg", "-y", "-i", part_mp4, "-vn", "-af", build_sync_audio_filter(av_offset, v_dur, sr=16000, channels=1), "-ac", "1", "-ar", "16000", voc_16k_wav], timeout=300)

    # Stage 2: Subtitles (OCR default -> auto-fallback to hardened Whisper if no burned-in subs!)
    active_sub_source = SUB_SOURCE
    raw_segs = []
    t0 = time.time()
    if SUB_SOURCE == "ocr":
        set_status("ocr", f"part {part_num}")
        raw_segs = ocr_extract_subtitles(part_mp4, part_dir, v_dur)
        min_needed = OCR_MIN_LINES_FOR_5MIN if v_dur >= 300 else max(3, int(v_dur / 30))
        if len(raw_segs) < min_needed:
            print(f"[OCR Auto-Fallback] Only {len(raw_segs)} lines (< {min_needed}). Falling back to Whisper...")
            active_sub_source = "whisper"
            raw_segs = []
        elif is_isolated_vocals:
            raw_segs = snap_ocr_to_vocal_onset(raw_segs, voc_16k_wav)

    if active_sub_source == "whisper":
        set_status("whisper", f"part {part_num}")
        raw_segs = transcribe_with_whisper(voc_16k_wav, v_dur, is_isolated_vocals=is_isolated_vocals)

    QA_STATS["sub_source_used"] = active_sub_source
    text_is_english = (active_sub_source == "ocr" and OCR_LANG.startswith("en"))
    attach_pitch_hints(raw_segs, voc_16k_wav)

    gap_singing_spans = (
        detect_harmonic_singing_gaps(voc_16k_wav, raw_segs, v_dur)
        if (active_sub_source == "whisper" and is_isolated_vocals and KEEP_ORIGINAL_SINGING)
        else []
    )
    if os.path.exists(voc_16k_wav):
        os.remove(voc_16k_wav)

    with open(os.path.join(OUTPUT_DIR, f"raw_segments_{TARGET_LANG}_part_{part_num}.json"), "w", encoding="utf-8") as f:
        json.dump(raw_segs, f, ensure_ascii=False, indent=2)
    print(f"[Stage Time] Subtitle extraction ({active_sub_source}) done in {(time.time() - t0) / 60:.1f} min")

    # Stage 3: Glossary
    set_status("glossary", f"part {part_num}")
    glossary = build_story_glossary(raw_segs, text_is_english=text_is_english)
    with open(os.path.join(OUTPUT_DIR, f"glossary_{TARGET_LANG}_part_{part_num}.json"), "w", encoding="utf-8") as f:
        json.dump(glossary, f, ensure_ascii=False, indent=2)

    # Stage 4: OCR-exact voice tagging (EN->EN) OR translation (EN->HI / Whisper)
    script_path = os.path.join(OUTPUT_DIR, f"dubbed_script_{TARGET_LANG}_part_{part_num}.json")
    t0 = time.time()
    if text_is_english and TARGET_LANG == "en":
        set_status("ocr_tag", f"part {part_num}")
        translated_segs = cleanup_and_tag_ocr_segments(raw_segs, glossary, checkpoint_path=script_path)
    else:
        set_status("translation", f"part {part_num}")
        translated_segs = translate_all_segments(raw_segs, glossary, text_is_english=text_is_english, checkpoint_path=script_path)

    lyric_spans, lyric_indices = collect_verified_singing_spans(translated_segs)
    for i, s in enumerate(translated_segs):
        s["is_singing_verified"] = (i in lyric_indices) and is_isolated_vocals and KEEP_ORIGINAL_SINGING
    all_singing_spans = merge_time_spans(list(gap_singing_spans) + (lyric_spans if is_isolated_vocals else []))
    QA_STATS["singing_spans"] = len(all_singing_spans)

    with open(script_path, "w", encoding="utf-8") as f:
        json.dump(translated_segs, f, ensure_ascii=False, indent=2)
    print(f"[Stage Time] Script ready in {(time.time() - t0) / 60:.1f} min | verified singing spans={len(all_singing_spans)}")

    # Stage 5: Edge-TTS + Zero-Overlap Assembly (with retry pass)
    set_status("tts", f"part {part_num}")
    t0 = time.time()
    merged_audio = os.path.join(part_dir, "merged_dub.wav")
    build_synced_audio_track(translated_segs, v_dur, merged_audio, temp_dir)
    shutil.rmtree(temp_dir, ignore_errors=True)
    write_qa_report(translated_segs, glossary, all_singing_spans, os.path.join(OUTPUT_DIR, f"qa_report_{TARGET_LANG}_part_{part_num}.txt"))
    print(f"[Stage Time] Edge-TTS done in {(time.time() - t0) / 60:.1f} min")

    # Stage 6: Audio Mix + Verified Singing Restore + Video Mux
    set_status("muxing", f"part {part_num}")
    main_dub_mp4 = os.path.join(part_dir, f"main_part_{part_num}.mp4")
    v_delay_ms = int(round(v_start * 1000.0)) if v_start > 0.015 else 0
    delay_suffix = f",adelay={v_delay_ms}:all=1" if v_delay_ms >= 15 else ""
    out_t = f"{v_dur + max(0.0, v_start):.3f}"
    pad_trim = f"aresample=44100,aformat=channel_layouts=stereo,apad=whole_dur={v_dur:.4f},atrim=0:{v_dur:.4f},asetpts=PTS-STARTPTS"

    if bg_source and os.path.exists(bg_source) and BG_VOLUME > 0:
        if USE_AUTO_DUCKING:
            mix_fc = (
                f"[1:a]{pad_trim},volume={BG_VOLUME}[bg];"
                f"[2:a]{pad_trim},volume={DUB_VOLUME},asplit=2[dub_sc][dub_mix];"
                f"[bg][dub_sc]sidechaincompress=threshold=0.015:ratio=14:attack=5:release=260[bg_duck];"
                f"[bg_duck][dub_mix]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
                f"alimiter=limit=0.95[outa]"
            )
        else:
            mix_fc = (
                f"[1:a]{pad_trim},volume={BG_VOLUME}[bg];"
                f"[2:a]{pad_trim},volume={DUB_VOLUME}[dub];"
                f"[bg][dub]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
                f"alimiter=limit=0.95[outa]"
            )

        if KEEP_ORIGINAL_SINGING and all_singing_spans and voc_44k_wav and os.path.exists(voc_44k_wav):
            mixed_pre_wav = os.path.join(part_dir, "mixed_pre.wav")
            run_cmd([
                "ffmpeg", "-y", "-i", bg_source, "-i", merged_audio,
                "-filter_complex", mix_fc.replace("[1:a]", "[0:a]").replace("[2:a]", "[1:a]"),
                "-map", "[outa]", "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2", mixed_pre_wav,
            ], timeout=600)
            blend_singing_spans_into_mix(mixed_pre_wav, bg_source, voc_44k_wav, all_singing_spans)
            run_cmd([
                "ffmpeg", "-y", "-i", part_mp4, "-i", mixed_pre_wav,
                "-filter_complex", f"[1:a]{pad_trim}{delay_suffix},alimiter=limit=0.95[outa]",
                "-map", "0:v:0", "-map", "[outa]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", "-t", out_t, main_dub_mp4,
            ], timeout=600)
            if os.path.exists(mixed_pre_wav):
                os.remove(mixed_pre_wav)
        else:
            run_cmd([
                "ffmpeg", "-y", "-i", part_mp4, "-i", bg_source, "-i", merged_audio,
                "-filter_complex", mix_fc.replace("alimiter=limit=0.95[outa]", f"alimiter=limit=0.95{delay_suffix}[outa]"),
                "-map", "0:v:0", "-map", "[outa]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", "-t", out_t, main_dub_mp4,
            ], timeout=600)
    else:
        run_cmd([
            "ffmpeg", "-y", "-i", part_mp4, "-i", merged_audio,
            "-filter_complex", f"[1:a]{pad_trim},volume={DUB_VOLUME},alimiter=limit=0.95{delay_suffix}[outa]",
            "-map", "0:v:0", "-map", "[outa]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", "-t", out_t, main_dub_mp4,
        ], timeout=600)

    for f in (merged_audio, bg_source, voc_44k_wav):
        if f and os.path.exists(f):
            os.remove(f)

    # Stage 7: Metadata, Thumbnail & Upload
    set_status("finalize", f"part {part_num}")
    sample_script = " ".join([s["text"] for s in translated_segs[:80] if s.get("text") and not s.get("is_singing_verified")])
    meta = generate_metadata_with_gemini(part_num, total_parts, sample_script, build_chapters(translated_segs, v_dur))
    saved_mp4 = os.path.join(OUTPUT_DIR, f"dubbed_{TARGET_LANG}_part_{part_num}.mp4")
    saved_jpg = os.path.join(OUTPUT_DIR, f"thumb_{TARGET_LANG}_part_{part_num}.jpg")
    saved_meta = os.path.join(OUTPUT_DIR, f"metadata_{TARGET_LANG}_part_{part_num}.json")

    shutil.move(main_dub_mp4, saved_mp4)
    make_thumbnail(saved_mp4, meta.get("hook", "FULL STORY"), meta.get("thumb_prompt", ""), saved_jpg)
    with open(saved_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"Saved dubbed output: {saved_mp4}")

    set_status("upload", f"part {part_num}")
    upload_to_youtube(youtube, saved_mp4, saved_jpg, meta)
    print(f"=== FINISHED PART {part_num} IN {(time.time() - t_start) / 60:.1f} MIN ===")


def main():
    signal.signal(signal.SIGTERM, _handle_termination_signal)
    signal.signal(signal.SIGINT, _handle_termination_signal)
    try:
        set_status("init", "")
        print(
            f"[Config] SUB_SOURCE={SUB_SOURCE} (OCR_FPS={OCR_FPS}, MIN_FRAMES={OCR_MIN_FRAMES}, "
            f"GAP_BRIDGE={OCR_MAX_GAP_FRAMES}, CROP_Y={SUB_CROP_Y_START}-{SUB_CROP_Y_END}), "
            f"PART_MIN={PART_MINUTES}, SEP={USE_SEPARATOR}, BG_VOL={BG_VOLUME}, "
            f"PITCH_GUARD={USE_PITCH_GUARD}, KEEP_SINGING={KEEP_ORIGINAL_SINGING}"
        )
        if not INPUT_URL:
            raise RuntimeError("INPUT Google Drive URL is missing.")
        if os.path.exists(WORK_DIR):
            shutil.rmtree(WORK_DIR)
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        set_status("download", "")
        raw_video = os.path.join(WORK_DIR, "input_video.mp4")
        download_video(INPUT_URL, raw_video)

        total_dur = get_duration(raw_video)
        num_parts = max(1, math.ceil(total_dur / PART_SEC))
        if START_PART > num_parts:
            raise RuntimeError(f"START_PART={START_PART} exceeds total parts ({num_parts}).")
        end_part = min(num_parts, START_PART + MAX_PARTS_PER_RUN - 1)
        youtube = get_youtube_client() if UPLOAD_TO_YOUTUBE else None

        for p in range(START_PART - 1, end_part):
            set_status(f"part_{p + 1}", "slicing")
            part_mp4 = os.path.join(WORK_DIR, f"src_part_{p + 1}.mp4")
            if num_parts == 1 and end_part == 1:
                shutil.move(raw_video, part_mp4)
            else:
                run_cmd([
                    "ffmpeg", "-y", "-ss", str(p * PART_SEC), "-t", str(min(PART_SEC, total_dur - p * PART_SEC)),
                    "-i", raw_video, "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
                    "-avoid_negative_ts", "make_zero", part_mp4,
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

