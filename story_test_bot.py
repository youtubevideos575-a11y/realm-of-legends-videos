import os
import re
import json
import math
import time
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

try:
    from deep_translator import GoogleTranslator, MyMemoryTranslator
except Exception:
    GoogleTranslator = None
    MyMemoryTranslator = None

# ================= CONFIG =================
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

START_PART = max(1, int(os.environ.get("START_PART", "1")))
MAX_PARTS_PER_RUN = 1  # Har run mein 1 part (6 ghante ke andar safe finish)

PART_SEC = 3600        # 1 hour per part
MAX_ATEMPO = float(os.environ.get("MAX_ATEMPO", "1.85"))
TTS_CONCURRENCY = max(1, min(6, int(os.environ.get("TTS_CONCURRENCY", "4"))))
KEEP_ORIG_AUDIO = os.environ.get("KEEP_ORIG_AUDIO", "1").strip() == "1"
USE_SEPARATOR = os.environ.get("USE_SEPARATOR", "0").strip() == "1"
USE_INTRO_OUTRO = os.environ.get("USE_INTRO_OUTRO", "0").strip() == "1"
USE_AUTO_DUCKING = os.environ.get("USE_AUTO_DUCKING", "1").strip() == "1"
DEMUCS_MODEL = os.environ.get("DEMUCS_MODEL", "htdemucs").strip()
BG_VOLUME = float(os.environ.get("BG_VOLUME", "0.22" if KEEP_ORIG_AUDIO else "0.0"))
DUB_VOLUME = float(os.environ.get("DUB_VOLUME", "1.65"))
SKIP_UNTRANSLATED_TTS = os.environ.get("SKIP_UNTRANSLATED_TTS", "0").strip() == "1"

WORK_DIR = "work_dub"
OUTPUT_DIR = os.path.join(WORK_DIR, "output")

WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL", "small").strip()
WHISPER_MODEL = None
DETECTED_SRC_LANG = "zh" if SRC_LANG == "zh" else "auto"

VOICE_MAP = {
    "en": "en-US-ChristopherNeural",
    "hi": "hi-IN-MadhurNeural",
}
VOICE = VOICE_MAP.get(TARGET_LANG, "en-US-ChristopherNeural")

_env_gemini_models = os.environ.get("GEMINI_MODELS", "gemini-2.5-flash,gemini-2.5-flash-lite").strip()
GEMINI_MODELS = [m.strip() for m in _env_gemini_models.split(",") if m.strip()]

# Fast Batch & Circuit-Breaker Config (prevents 429 infinite loops)
TRANSLATE_BATCH_SIZE = max(10, min(40, int(os.environ.get("TRANSLATE_BATCH_SIZE", "30"))))
TRANSLATE_LINE_RETRIES = max(1, min(2, int(os.environ.get("TRANSLATE_LINE_RETRIES", "1"))))
MAX_SINGLE_AI_PER_BATCH = 5
AI_TIMEOUT_SEC = 60

PROVIDER_STATE = {
    "gemini": {"cooldown_until": 0.0, "consec_429": 0, "consec_err": 0, "circuit_open": False, "last_error": ""},
    "groq": {"cooldown_until": 0.0, "consec_429": 0, "consec_err": 0, "circuit_open": False, "last_error": ""},
    "openrouter": {"cooldown_until": 0.0, "consec_429": 0, "consec_err": 0, "circuit_open": False, "last_error": ""},
    "cloudflare": {"cooldown_until": 0.0, "consec_429": 0, "consec_err": 0, "circuit_open": False, "last_error": ""},
    "google_tx": {"cooldown_until": 0.0, "consec_429": 0, "consec_err": 0, "circuit_open": False, "last_error": ""},
    "mymemory": {"cooldown_until": 0.0, "consec_429": 0, "consec_err": 0, "circuit_open": False, "last_error": ""},
}
TRANSLATION_CACHE = {}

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

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
PURE_NUM_RE = re.compile(r"^[\d\s.,!?:;\-]+$")
GLOSSARY_KEYWORDS = (
    "长老", "宗", "门", "派", "家", "师", "叔", "哥", "姐", "弟", "妹",
    "小", "老", "坊", "殿", "房", "院", "丹", "草", "佩", "气", "管事",
    "化名", "毒", "机油", "煤气", "减压",
)


def has_cjk(text):
    return bool(CJK_RE.search(text or ""))


def _norm_text(s):
    return re.sub(r"[^a-z0-9\u0900-\u097f\u4e00-\u9fff]+", "", (s or "").lower()).strip()


def max_words_for_dur(dur):
    rate = 2.6 if TARGET_LANG == "en" else 2.3
    return max(2, int(round(max(0.5, float(dur)) * rate)))


def _parse_retry_after(resp):
    try:
        ra = (resp.headers.get("Retry-After") or "").strip()
        if ra.isdigit():
            return min(float(ra), 60.0)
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
    if name == "google_tx":
        return GoogleTranslator is not None
    if name == "mymemory":
        return MyMemoryTranslator is not None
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

    # Immediate permanent disable on auth/missing-model errors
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
        max_429 = 2 if name == "cloudflare" else 3
        if st["consec_429"] >= max_429:
            st["circuit_open"] = True
            print(f"[Circuit Open] {name}: Repeated HTTP 429 ({err_msg}). Disabling for rest of run.")
            return
        cool = max(15.0 * st["consec_429"], min(retry_after, 60.0))
        st["cooldown_until"] = time.time() + cool
        print(f"[Cooldown] {name}: HTTP 429 -> pausing {int(cool)}s ({st['consec_429']}/{max_429})")
        return

    st["consec_err"] += 1
    if st["consec_err"] >= 4:
        st["circuit_open"] = True
        print(f"[Circuit Open] {name}: Repeated errors ({err_msg}). Disabling for rest of run.")
        return
    st["cooldown_until"] = time.time() + 10.0
    print(f"[Cooldown] {name}: {err_msg} -> pausing 10s ({st['consec_err']}/4)")


def any_ai_ready():
    return any(_provider_ready(p) for p in ("gemini", "groq", "openrouter", "cloudflare"))


def gemini_available():
    return _provider_ready("gemini")


def save_failure_diagnostics(stage, exc):
    """Save sanitized error details for artifact upload and review."""
    os.makedirs(WORK_DIR, exist_ok=True)
    tb = traceback.format_exc()
    report = {
        "stage": stage,
        "target_lang": TARGET_LANG,
        "src_lang": SRC_LANG,
        "whisper_model": WHISPER_MODEL_SIZE,
        "start_part": START_PART,
        "provider_state": PROVIDER_STATE,
        "error": str(exc),
        "traceback_tail": tb[-3500:],
    }
    report_path = os.path.join(WORK_DIR, "failure_report.json")
    summary_path = os.path.join(WORK_DIR, "failure_summary.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"Stage: {stage}\n")
        f.write(f"Part: {START_PART} | Src: {SRC_LANG} -> Target: {TARGET_LANG}\n")
        f.write(f"Whisper: {WHISPER_MODEL_SIZE} | Separator: {USE_SEPARATOR}\n")
        f.write(f"Provider State: {json.dumps(PROVIDER_STATE, ensure_ascii=False)}\n")
        f.write(f"Error: {exc}\n\n")
        f.write(tb[-2500:])


def run_cmd(cmd):
    res = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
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
    return float(run_cmd(cmd).strip())


def has_audible_audio(file_path, min_mean_db=-55.0):
    """Per-line verification: checks if audio file actually has sound (not silent)."""
    if not os.path.exists(file_path) or os.path.getsize(file_path) < 300:
        return False
    res = subprocess.run(
        [
            "ffmpeg", "-i", file_path,
            "-af", "volumedetect",
            "-vn", "-sn", "-dn",
            "-f", "null", os.devnull,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    m = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", res.stderr)
    if not m:
        return False
    return float(m.group(1)) > min_mean_db


def separate_instrumental_audio(part_mp4, part_dir):
    """Demucs se original vocals alag karke sirf BGM/SFX (no_vocals) nikalta hai."""
    raw_wav = os.path.join(part_dir, "sep_input.wav")
    run_cmd(["ffmpeg", "-y", "-i", part_mp4, "-vn", "-ac", "2", "-ar", "44100", raw_wav])

    sep_out = os.path.join(part_dir, "demucs_out")
    os.makedirs(sep_out, exist_ok=True)
    print(f"Separating vocals with Demucs ({DEMUCS_MODEL}, two-stems=vocals)...")
    run_cmd([
        "demucs",
        "-n", DEMUCS_MODEL,
        "--two-stems", "vocals",
        "-o", sep_out,
        raw_wav,
    ])

    base_name = os.path.splitext(os.path.basename(raw_wav))[0]
    no_vocals_path = os.path.join(sep_out, DEMUCS_MODEL, base_name, "no_vocals.wav")
    if not os.path.exists(no_vocals_path):
        for root, _, files in os.walk(sep_out):
            if "no_vocals.wav" in files:
                no_vocals_path = os.path.join(root, "no_vocals.wav")
                break
    if not os.path.exists(no_vocals_path):
        raise RuntimeError("Demucs no_vocals.wav not found.")

    clean_bg_wav = os.path.join(part_dir, "bg_instrumental.wav")
    run_cmd(["ffmpeg", "-y", "-i", no_vocals_path, "-ar", "44100", "-ac", "2", clean_bg_wav])
    if os.path.exists(raw_wav):
        os.remove(raw_wav)
    return clean_bg_wav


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
            if file_id:
                gdown.download(id=file_id, output=out_path, quiet=False)
            else:
                gdown.download(url, output=out_path, quiet=False, fuzzy=True)
            if os.path.exists(out_path) and os.path.getsize(out_path) >= 10000:
                return
        except Exception as e:
            print(f"[Download Warning] attempt {attempt + 1}/3: {e}")
        time.sleep(3 * (attempt + 1))
    raise RuntimeError("Video download failed or file is too small.")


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
                return {}
    out = {}
    if isinstance(parsed, list):
        for row in parsed:
            if isinstance(row, dict) and "id" in row and "text" in row:
                try:
                    out[int(row["id"])] = str(row["text"]).strip()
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
    """Single-attempt per ready provider — NO nested retry storms."""
    for name, fn in _get_ai_providers(prompt, timeout=timeout):
        raw = (fn() or "").strip()
        if raw:
            return raw, name
    return "", "none"


def build_story_glossary(segments):
    """Prioritize character names, elder titles, sects, and key terms across the entire video."""
    glossary = {"characters": {}, "terms": {}}
    if not segments:
        return glossary

    # Apply optional user overrides from GLOSSARY_EXTRA_JSON secret/env even if AI is unavailable
    if GLOSSARY_EXTRA_JSON:
        extra = _parse_json_obj(GLOSSARY_EXTRA_JSON)
        if isinstance(extra.get("characters"), dict):
            glossary["characters"].update({str(k): str(v) for k, v in extra["characters"].items()})
        if isinstance(extra.get("terms"), dict):
            glossary["terms"].update({str(k): str(v) for k, v in extra["terms"].items()})
        for k, v in extra.items():
            if k not in ("characters", "terms") and isinstance(v, str):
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
2. "terms": key cultivation, drama, cooking, or equipment terms that must be translated accurately and consistently:
   - e.g. "内门": "Inner Sect", "外门": "Outer Sect", "丹房": "Alchemy Hall", "废药园": "Waste Herb Garden", "敛气佩": "Qi-concealing pendant", "炼气": "Qi Refining", "凝气草": "Qi-Condensing Grass", "化名": "alias", "风声太紧": "things are too hot", "木秀于林，风必摧之": "tall trees catch the wind", "机油": "engine oil", "减压阀"/"压煤气": "gas regulator", "火小了": "the fire is low".

Transcript excerpt:
{sample_text}

Return STRICT JSON object ONLY:
{{"characters": {{"原文": "Fixed Name"}}, "terms": {{"原文": "accurate term"}}}}
"""
    raw, provider = call_multi_ai_text(prompt, timeout=60)
    if raw:
        parsed = _parse_json_obj(raw)
        if isinstance(parsed.get("characters"), dict):
            for k, v in parsed["characters"].items():
                sk, sv = str(k).strip(), str(v).strip()
                if sk and sv and sk not in glossary["characters"]:
                    glossary["characters"][sk] = sv
        if isinstance(parsed.get("terms"), dict):
            for k, v in parsed["terms"].items():
                sk, sv = str(k).strip(), str(v).strip()
                if sk and sv and sk not in glossary["terms"]:
                    glossary["terms"][sk] = sv
        print(
            f"[Glossary OK] {provider}: "
            f"{len(glossary['characters'])} characters, {len(glossary['terms'])} terms locked."
        )
    else:
        print("[Glossary Warning] AI unavailable; continuing with fast translation.")
    return glossary


def format_glossary_block(glossary, batch_texts=None):
    """Always include EVERY glossary entry appearing in the current batch, plus top recurring entries."""
    if not glossary:
        return "None."
    chars = glossary.get("characters") or {}
    terms = glossary.get("terms") or {}
    joined = "\n".join(batch_texts or [])

    def pick(d, limit):
        matched, others = [], []
        for k, v in d.items():
            if joined and k in joined:
                matched.append(f"{k}={v}")
            else:
                others.append(f"{k}={v}")
        return matched + others[:max(0, limit - len(matched))]

    lines = []
    c_list = pick(chars, 35)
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
            "2. Keep Chinese currency consistently as 'युआन' (yuan). NEVER convert to dollars, bucks, or cents.\n"
            "3. Keep ALL character names, elder titles, and sect/family names strictly identical to the glossary throughout the whole video.\n"
            "4. Translate meaning and idioms accurately from context: e.g. 丹房=कीमिया कक्ष/पिल रूम, 内门=इनर सेक्ट, 化名=नकली नाम, 风声太紧=माहौल बहुत गर्म है, 机油=इंजन ऑयल, 火小了=आग धीमी है, 减压阀/压煤气=गैस रेगुलेटर, 腥味 on meat=कच्चे मीट की गंध.\n"
            "5. Never repeat a previous line's translation for a different source line. Match pronouns (he/she/I/you) accurately.\n"
            "6. OBEY max_words strictly so every dubbed line finishes cleanly inside its scene before the next cut."
        )
    return (
        "1. Use short, natural, punchy spoken English suitable for drama/anime/donghua dubbing.\n"
        "2. Keep Chinese currency consistently as 'yuan'. NEVER convert yuan/kuai into dollars, bucks, USD, or cents.\n"
        "3. Keep ALL character names, elder titles, and sect/family names strictly locked to the glossary throughout the whole video (e.g. 李长老='Elder Li' NEVER 'Elderly', 张长老='Elder Zhang', 小雅='Xiao Ya' NEVER 'Sharp'/'Xiao Ying', 老田='Old Tian', 罗家='Luo family'). NEVER invent extra names.\n"
        "4. Translate exact real-world meaning & idioms from context: e.g. 内门='Inner Sect' (NEVER 'intersect'), 丹房='Alchemy Hall' (NEVER 'prescription'), 化名='alias' (NEVER 'flower name'), 风声太紧='things are too hot' (NEVER 'Tai Chi'), 木秀于林风必摧之='tall trees catch the wind', 凑够钱了='gathered enough money', 哥活下去='Brother, live on!', 哼='Hmph.', 机油='engine oil' (NOT soy sauce), 火小了='the fire is low', 减压阀/压煤气='gas regulator', 腥味 on meat='gamey/raw smell'.\n"
        "5. Never repeat a previous line's translation for a different source line. Preserve accurate pronouns (I/you/he/she) and clean grammar (e.g. 'Who dares...', 'threat' not 'thread').\n"
        "6. OBEY max_words strictly so every dubbed line finishes cleanly inside its scene before the next cut."
    )


def enforce_translation_rules(src, text):
    """Deterministic cleanup for currency, known mis-translations, and stutter artifacts."""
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


def _gt_one(txt, src_lang, target):
    try:
        out = GoogleTranslator(source=src_lang, target=target).translate(txt)
        return (out or "").strip(), ""
    except Exception as e:
        return "", str(e)


def _mm_one(txt, src_lang, target):
    try:
        out = MyMemoryTranslator(source=src_lang, target=target).translate(txt)
        return (out or "").strip(), ""
    except Exception as e:
        return "", str(e)


def translate_fallback_batch(src_texts):
    """Fast chunked GoogleTranslator + parallel backup fallback (finishes 1000 lines in ~30s)."""
    results = {}
    unique = []
    seen = set()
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

    # Step 1: Fast chunked newline translation via GoogleTranslator
    if _provider_ready("google_tx"):
        chunk_size = 12
        for i in range(0, len(unique), chunk_size):
            if not _provider_ready("google_tx"):
                break
            chunk = unique[i:i + chunk_size]
            clean_chunk = [re.sub(r"\s+", " ", c).strip() for c in chunk]
            joined = "\n".join(clean_chunk)
            out, err = _gt_one(joined, src_lang, target)
            if err:
                is_429 = ("429" in err) or ("too many" in err.lower())
                _mark_provider_fail("google_tx", f"GoogleTx: {err[:120]}", status_code=(429 if is_429 else None))
                if is_429:
                    break
                continue
            _mark_provider_ok("google_tx")
            lines = [ln.strip() for ln in out.splitlines()]
            if len(lines) == len(chunk):
                for src, tr in zip(chunk, lines):
                    cleaned = enforce_translation_rules(src, tr)
                    if cleaned and not has_cjk(cleaned):
                        results[src] = cleaned
                        TRANSLATION_CACHE[src] = cleaned

        # Parallel single-line retry ONLY for lines missed by chunk alignment
        missed = [t for t in unique if t not in results]
        if missed and _provider_ready("google_tx"):
            with ThreadPoolExecutor(max_workers=4) as ex:
                futs = [(src, ex.submit(_gt_one, src, src_lang, target)) for src in missed]
                for src, fut in futs:
                    out, err = fut.result()
                    if err:
                        is_429 = ("429" in err) or ("too many" in err.lower())
                        _mark_provider_fail("google_tx", f"GoogleTx: {err[:120]}", status_code=(429 if is_429 else None))
                        continue
                    cleaned = enforce_translation_rules(src, out)
                    if cleaned and not has_cjk(cleaned):
                        results[src] = cleaned
                        TRANSLATION_CACHE[src] = cleaned

    # Step 2: MyMemory backup ONLY for any remaining unresolved lines
    still_missed = [t for t in unique if t not in results]
    if still_missed and _provider_ready("mymemory"):
        mm_src = "zh-CN" if DETECTED_SRC_LANG.startswith("zh") else DETECTED_SRC_LANG
        mm_tgt = "en-US" if target == "en" else "hi-IN"
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = [(src, ex.submit(_mm_one, src, mm_src, mm_tgt)) for src in still_missed]
            for src, fut in futs:
                if not _provider_ready("mymemory"):
                    break
                out, err = fut.result()
                if err:
                    if ("USED ALL AVAILABLE" in err.upper()) or ("429" in err):
                        PROVIDER_STATE["mymemory"]["circuit_open"] = True
                        PROVIDER_STATE["mymemory"]["last_error"] = err[:120]
                        print("[Circuit Open] mymemory: free quota exhausted.")
                    else:
                        _mark_provider_fail("mymemory", f"MyMemory: {err[:120]}")
                    continue
                if "MYMEMORY WARNING" in out.upper():
                    PROVIDER_STATE["mymemory"]["circuit_open"] = True
                    PROVIDER_STATE["mymemory"]["last_error"] = "MyMemory daily quota exhausted"
                    print("[Circuit Open] mymemory: free quota exhausted.")
                    continue
                cleaned = enforce_translation_rules(src, out)
                if cleaned and not has_cjk(cleaned):
                    results[src] = cleaned
                    TRANSLATION_CACHE[src] = cleaned

    return results


def translate_single_line_with_retry(
    src_text, dur, glossary, prev_src="", prev_dub="", next_src="", forbidden_text=""
):
    if not forbidden_text and src_text in TRANSLATION_CACHE:
        cached = TRANSLATION_CACHE[src_text]
        if not has_cjk(cached):
            return cached, "cache"

    if not any_ai_ready():
        return "", "none"

    lang_name = "English" if TARGET_LANG == "en" else "simple everyday spoken Hindi"
    max_words = max_words_for_dur(dur)
    extra_guard = ""
    if forbidden_text:
        extra_guard = (
            f'\nCRITICAL: Do NOT repeat or copy this previous line: "{forbidden_text}". '
            f"Translate ONLY the CURRENT line accurately."
        )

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
        raw, provider = call_multi_ai_text(prompt, timeout=35)
        if raw:
            line = raw.splitlines()[0].strip().strip('"').strip("'")
            line = enforce_translation_rules(src_text, line)
            if line and not has_cjk(line):
                if forbidden_text and _norm_text(line) == _norm_text(forbidden_text):
                    continue
                return line, provider
    return "", "failed"


def refine_segment_from_words(seg, max_seg_dur=10.0, pause_split_sec=0.80):
    """Tighten Whisper timestamps with word_timestamps without over-splitting into tiny fragments."""
    words = list(getattr(seg, "words", None) or [])
    if not words:
        txt = (seg.text or "").strip()
        if not txt:
            return []
        return [{
            "start": round(float(seg.start), 3),
            "end": round(float(seg.end), 3),
            "src_text": txt,
        }]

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
            if (gap >= pause_split_sec) or (ends_sentence and cur_dur >= 2.2) or (cur_dur >= max_seg_dur and gap >= 0.20):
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
        st = max(0.0, float(g[0].start) - 0.03)
        en = max(st + 0.15, float(g[-1].end) + 0.04)
        refined.append({
            "start": round(st, 3),
            "end": round(en, 3),
            "src_text": re.sub(r"\s+", " ", raw_join).strip(),
        })
    return refined


def merge_short_segments(segments, max_gap=0.35, min_dur=0.8, max_merged_dur=9.0):
    """Merge tiny consecutive fragments so API calls stay low and speech flows naturally."""
    if not segments:
        return []
    merged = [dict(segments[0])]
    for cur in segments[1:]:
        prev = merged[-1]
        gap = float(cur["start"]) - float(prev["end"])
        prev_dur = float(prev["end"]) - float(prev["start"])
        cur_dur = float(cur["end"]) - float(cur["start"])
        total_dur = float(cur["end"]) - float(prev["start"])
        if gap <= max_gap and total_dur <= max_merged_dur and (prev_dur < min_dur or cur_dur < min_dur):
            sep = "" if (has_cjk(prev["src_text"]) and has_cjk(cur["src_text"])) else " "
            prev["end"] = cur["end"]
            prev["src_text"] = (prev["src_text"] + sep + cur["src_text"]).strip()
        else:
            merged.append(dict(cur))
    return merged


def transcribe_with_whisper(audio_wav):
    global DETECTED_SRC_LANG
    model = get_whisper_model()
    lang_arg = None if SRC_LANG == "auto" else SRC_LANG
    init_prompt = "以下是清晰的普通话对白，请准确识别人名、称呼和标点符号。" if SRC_LANG == "zh" else None

    print(
        f"Transcribing with faster-whisper ({WHISPER_MODEL_SIZE}, "
        f"lang={SRC_LANG}, word_timestamps=True, condition_on_previous_text=False)..."
    )
    segments, info = model.transcribe(
        audio_wav,
        language=lang_arg,
        beam_size=5,
        best_of=5,
        temperature=(0.0, 0.2, 0.4),
        vad_filter=False,
        word_timestamps=True,
        condition_on_previous_text=False,
        no_speech_threshold=0.6,
        log_prob_threshold=-1.0,
        compression_ratio_threshold=2.2,
        initial_prompt=init_prompt,
    )
    DETECTED_SRC_LANG = (info.language or "zh").strip().lower()
    print(f"Detected language: {DETECTED_SRC_LANG} ({info.language_probability:.2f})")

    results = []
    last_norm = ""
    last_end = -10.0
    dropped_hallucinations = 0

    for seg in segments:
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
            "text": s["src_text"],
        }
        for i, s in enumerate(batch_segments)
    ]
    ctx_lines = "\n".join(
        f"- {c['src_text']} => {c['text']}" for c in prev_context[-3:]
    ) or "(start of video)"
    batch_texts = [s["src_text"] for s in batch_segments]

    prompt = f"""
You are a professional drama/donghua dubbing translator translating into {lang_name}.
Follow these rules strictly:
{get_translation_rules()}

Locked Story Glossary:
{format_glossary_block(glossary, batch_texts)}

Previous context (do NOT include these in output, use for continuity/pronouns only):
{ctx_lines}

Input JSON (translate EVERY item accurately with its EXACT matching "id", staying within "max_words"):
{json.dumps(items, ensure_ascii=False)}

Return STRICT JSON array ONLY with the SAME "id" values:
[{{"id": 0, "text": "Short natural line"}}]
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


def translate_all_segments(segments, glossary, batch_size=TRANSLATE_BATCH_SIZE):
    translated = []
    total = len(segments)
    ai_count = 0
    fallback_count = 0
    raw_kept = 0
    dedup_fixed = 0

    for start_idx in range(0, total, batch_size):
        batch = segments[start_idx:start_idx + batch_size]
        uncached_texts = [
            s["src_text"] for s in batch
            if s.get("src_text") and (s["src_text"] not in TRANSLATION_CACHE or has_cjk(TRANSLATION_CACHE[s["src_text"]]))
        ]

        mapping = {}
        provider_used = "cache"
        ai_hits = 0
        if uncached_texts and any_ai_ready():
            print(f"Translating {start_idx + 1}-{start_idx + len(batch)}/{total} via Multi-AI...")
            mapping, provider_used = translate_batch_multi_ai(batch, glossary, translated[-3:])
            for local_i, seg in enumerate(batch):
                cand_check = enforce_translation_rules(seg["src_text"], mapping.get(local_i, ""))
                if cand_check and not has_cjk(cand_check):
                    ai_hits += 1

        # If ALL AI providers failed/circuit-opened on this batch, jump straight to fast batch fallback
        fb_map = {}
        if uncached_texts and ai_hits == 0:
            print(f"Translating {start_idx + 1}-{start_idx + len(batch)}/{total} via fast batch fallback...")
            fb_map = translate_fallback_batch(uncached_texts)
            provider_used = "backup"

        single_ai_used = 0
        extra_fb_needed = []

        # First pass for this batch
        batch_resolved = []
        for local_i, seg in enumerate(batch):
            global_i = start_idx + local_i
            src = (seg.get("src_text") or "").strip()
            if not src:
                continue

            prev_seg = batch_resolved[-1] if batch_resolved else (translated[-1] if translated else None)
            prev_src = prev_seg["src_text"] if prev_seg else ""
            prev_out = prev_seg["text"] if prev_seg else ""
            next_src = segments[global_i + 1]["src_text"] if global_i + 1 < total else ""
            dur = max(0.4, float(seg["end"]) - float(seg["start"]))

            if src in TRANSLATION_CACHE and not has_cjk(TRANSLATION_CACHE[src]):
                out_text = enforce_translation_rules(src, TRANSLATION_CACHE[src])
                src_tag = "backup" if provider_used == "backup" else "cache"
                if src in fb_map:
                    fallback_count += 1
                batch_resolved.append({
                    "start": seg["start"], "end": seg["end"], "src_text": src, "text": out_text, "source": src_tag
                })
                continue

            cand = enforce_translation_rules(src, mapping.get(local_i, ""))
            if (not cand or has_cjk(cand)) and src in fb_map:
                cand = enforce_translation_rules(src, fb_map[src])
                if cand and not has_cjk(cand):
                    TRANSLATION_CACHE[src] = cand
                    fallback_count += 1
                    batch_resolved.append({
                        "start": seg["start"], "end": seg["end"], "src_text": src, "text": cand, "source": "backup"
                    })
                    continue

            is_bad = (not cand) or has_cjk(cand)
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
                    "start": seg["start"], "end": seg["end"], "src_text": src, "text": cand, "source": provider_used
                })
            elif ai_hits > 0 and single_ai_used < MAX_SINGLE_AI_PER_BATCH and any_ai_ready():
                single_ai_used += 1
                if is_dup:
                    dedup_fixed += 1
                    print(f"[Dup Guard] Re-translating line {global_i + 1}")
                forbidden = prev_out if is_dup else ""
                retried_text, source = translate_single_line_with_retry(
                    src, dur, glossary,
                    prev_src=prev_src, prev_dub=prev_out, next_src=next_src, forbidden_text=forbidden,
                )
                retried_text = enforce_translation_rules(src, retried_text)
                if retried_text and not has_cjk(retried_text):
                    if not (is_dup and _norm_text(retried_text) == _norm_text(prev_out)):
                        TRANSLATION_CACHE[src] = retried_text
                    ai_count += 1
                    batch_resolved.append({
                        "start": seg["start"], "end": seg["end"], "src_text": src, "text": retried_text, "source": source
                    })
                else:
                    extra_fb_needed.append(len(batch_resolved))
                    batch_resolved.append({
                        "start": seg["start"], "end": seg["end"], "src_text": src, "text": "", "source": "pending"
                    })
            else:
                extra_fb_needed.append(len(batch_resolved))
                batch_resolved.append({
                    "start": seg["start"], "end": seg["end"], "src_text": src, "text": "", "source": "pending"
                })

        # Resolve any leftover lines via batch fallback in one pass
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
        if provider_used == "gemini" and gemini_available():
            time.sleep(0.35)

    print(
        f"Translated {len(translated)}/{total} lines "
        f"(Multi-AI: {ai_count}, Backup: {fallback_count}, Dup-fixed: {dedup_fixed}, Raw kept: {raw_kept})."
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


def build_chapters(translated_segs, total_dur):
    if not translated_segs:
        return "00:00 Story Begins"
    step = max(300, int(total_dur // 6))
    lines = ["00:00 Introduction & Opening"]
    for t in range(step, int(total_dur) - 60, step):
        snippet = ""
        for seg in translated_segs:
            if seg["start"] >= t:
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
            raw = call_gemini_rest([{"text": prompt}], timeout=60).strip()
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
        r = requests.post(url, headers=headers, json={"prompt": prompt, "steps": 8}, timeout=60)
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
        run_cmd(["ffmpeg", "-y", "-ss", str(seek_t), "-i", video_path, "-frames:v", "1", "-q:v", "2", frame_jpg])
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
    """Apply TTS-only pronunciation fixes without altering the saved script."""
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


async def tts_one(text, out_mp3):
    clean = clean_tts_text(text)
    if not clean or len(clean) < 2:
        return False
    for attempt in range(3):
        try:
            await edge_tts.Communicate(clean, VOICE).save(out_mp3)
            if has_audible_audio(out_mp3):
                return True
        except Exception as e:
            print(f"[TTS Warning] attempt {attempt + 1}/3: {e}")
        if os.path.exists(out_mp3):
            try:
                os.remove(out_mp3)
            except OSError:
                pass
        await asyncio.sleep(0.8 * (attempt + 1))
    return False


async def _tts_batch_async(segments, temp_dir, concurrency=TTS_CONCURRENCY):
    sem = asyncio.Semaphore(concurrency)
    results = {}
    done = 0
    total = len(segments)

    async def worker(idx, text):
        nonlocal done
        raw_mp3 = os.path.join(temp_dir, f"s_{idx:05d}.mp3")
        async with sem:
            ok = await tts_one(text, raw_mp3)
        results[idx] = raw_mp3 if ok else ""
        done += 1
        if done % 100 == 0 or done == total:
            print(f"[TTS Progress] {done}/{total} lines ready")

    await asyncio.gather(*(worker(j, seg.get("text", "")) for j, seg in enumerate(segments)))
    return results


def build_synced_audio_track(segments, total_dur, out_wav, temp_dir):
    """Sample-accurate numpy timeline builder — zero sync drift, no spillover into next scenes."""
    sr_target = 24000
    total_samples = max(1, int(math.ceil(total_dur * sr_target)))
    timeline = np.zeros(total_samples, dtype=np.float32)

    if not segments:
        sf.write(out_wav, timeline, sr_target, subtype="PCM_16")
        return

    segments = sorted(segments, key=lambda x: x["start"])
    print(f"Generating {len(segments)} Edge-TTS lines (concurrency={TTS_CONCURRENCY})...")
    mp3_map = asyncio.run(_tts_batch_async(segments, temp_dir, concurrency=TTS_CONCURRENCY))

    tts_ok_count = 0
    tts_fail_count = 0
    num_segs = len(segments)

    for j, seg in enumerate(segments):
        raw_mp3 = mp3_map.get(j, "")
        if not raw_mp3 or not os.path.exists(raw_mp3):
            tts_fail_count += 1
            continue

        start_t = max(0.0, float(seg["start"]))
        end_t = min(float(seg["end"]), total_dur)
        if start_t >= total_dur - 0.08 or end_t <= start_t + 0.08:
            os.remove(raw_mp3)
            continue

        raw_slot_dur = max(0.20, end_t - start_t)
        if j + 1 < num_segs:
            next_start = float(segments[j + 1]["start"])
            allowed_until_next = next_start - start_t - 0.04
            max_slot_dur = min(raw_slot_dur + 0.35, allowed_until_next)
            max_slot_dur = max(0.25, min(max_slot_dur, total_dur - start_t - 0.05))
        else:
            max_slot_dur = max(0.20, total_dur - start_t - 0.10)

        fitted_wav = os.path.join(temp_dir, f"f_{j:05d}.wav")
        try:
            tts_dur = get_duration(raw_mp3)
            if tts_dur <= 0.08:
                tts_fail_count += 1
                continue

            if tts_dur > max_slot_dur:
                ratio = min(tts_dur / max_slot_dur, MAX_ATEMPO)
                fade_st = max(0.0, max_slot_dur - 0.04)
                af = f"atempo={ratio:.4f},afade=t=out:st={fade_st:.3f}:d=0.04"
                run_cmd([
                    "ffmpeg", "-y", "-i", raw_mp3,
                    "-af", af,
                    "-t", f"{max_slot_dur:.3f}",
                    "-ar", str(sr_target), "-ac", "1", "-c:a", "pcm_s16le",
                    fitted_wav,
                ])
            else:
                run_cmd([
                    "ffmpeg", "-y", "-i", raw_mp3,
                    "-ar", str(sr_target), "-ac", "1", "-c:a", "pcm_s16le",
                    fitted_wav,
                ])

            if os.path.exists(fitted_wav):
                clip, sr = sf.read(fitted_wav, dtype="float32")
                if clip.ndim > 1:
                    clip = clip.mean(axis=1)
                if len(clip) > 0 and sr == sr_target:
                    rms = float(np.sqrt(np.mean(clip * clip)))
                    peak = float(np.max(np.abs(clip)))
                    if rms > 0.004 and peak > 1e-4:
                        gain = min(0.14 / rms, 0.90 / peak, 2.5)
                        clip = clip * gain
                    start_sample = max(0, int(round(start_t * sr_target)))
                    end_sample = min(total_samples, start_sample + len(clip))
                    if end_sample > start_sample:
                        timeline[start_sample:end_sample] += clip[:end_sample - start_sample]
                        tts_ok_count += 1
                    else:
                        tts_fail_count += 1
                else:
                    tts_fail_count += 1
            else:
                tts_fail_count += 1
        except Exception as e:
            print(f"[Audio Place Warning] seg {j}: {e}")
            tts_fail_count += 1
        finally:
            for p in (raw_mp3, fitted_wav):
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass

    np.clip(timeline, -0.98, 0.98, out=timeline)
    sf.write(out_wav, timeline, sr_target, subtype="PCM_16")
    print(f"[TTS Summary] OK: {tts_ok_count}, Failed/Silent: {tts_fail_count}")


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
        ])
    else:
        run_cmd([
            "ffmpeg", "-y", "-loop", "1", "-t", "4.0",
            "-i", card_img, "-f", "lavfi", "-t", "4.0", "-i", "anullsrc=r=44100:cl=stereo",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4,
        ])
    for f in (card_img, voice_mp3):
        if os.path.exists(f):
            os.remove(f)


def get_video_resolution(video_path):
    out = run_cmd([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", video_path,
    ]).strip()
    w, h = out.split("x")
    return int(w), int(h)


def attach_intro_outro(main_mp4, part_num, total_parts, work_dir, out_final_mp4):
    if not USE_INTRO_OUTRO:
        shutil.copy2(main_mp4, out_final_mp4)
        return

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
    ])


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
    total_dur = get_duration(part_mp4)
    print(f"=== START PART {part_num}/{total_parts} ({total_dur / 60:.1f} min) ===")

    t0 = time.time()
    full_orig_wav = os.path.join(part_dir, "orig_full.wav")
    run_cmd(["ffmpeg", "-y", "-i", part_mp4, "-vn", "-ac", "1", "-ar", "16000", full_orig_wav])
    raw_segs = transcribe_with_whisper(full_orig_wav)
    if os.path.exists(full_orig_wav):
        os.remove(full_orig_wav)
    print(f"[Stage Time] Whisper done in {(time.time() - t0) / 60:.1f} min")

    t0 = time.time()
    glossary = build_story_glossary(raw_segs)
    glossary_path = os.path.join(OUTPUT_DIR, f"glossary_{TARGET_LANG}_part_{part_num}.json")
    with open(glossary_path, "w", encoding="utf-8") as f:
        json.dump(glossary, f, ensure_ascii=False, indent=2)
    print(f"Saved locked glossary: {glossary_path} ({(time.time() - t0):.1f}s)")

    t0 = time.time()
    translated_segs = translate_all_segments(raw_segs, glossary, batch_size=TRANSLATE_BATCH_SIZE)
    print(f"[Stage Time] Translation done in {(time.time() - t0) / 60:.1f} min")

    script_path = os.path.join(OUTPUT_DIR, f"dubbed_script_{TARGET_LANG}_part_{part_num}.json")
    with open(script_path, "w", encoding="utf-8") as f:
        json.dump(translated_segs, f, ensure_ascii=False, indent=2)
    print(f"Saved dubbed script checkpoint: {script_path}")

    sample_script = " ".join([s["text"] for s in translated_segs[:80] if s.get("text")])
    chapters_text = build_chapters(translated_segs, total_dur)

    t0 = time.time()
    merged_audio = os.path.join(part_dir, "merged_dub.wav")
    build_synced_audio_track(translated_segs, total_dur, merged_audio, temp_dir)
    print(f"[Stage Time] Edge-TTS & timeline done in {(time.time() - t0) / 60:.1f} min")

    bg_source = part_mp4
    if KEEP_ORIG_AUDIO and BG_VOLUME > 0 and USE_SEPARATOR:
        try:
            t0 = time.time()
            bg_source = separate_instrumental_audio(part_mp4, part_dir)
            print(f"Using separated instrumental audio: {bg_source} ({(time.time() - t0) / 60:.1f} min)")
        except Exception as e:
            print(f"[Separator Warning] Falling back to original audio: {e}")
            bg_source = part_mp4

    main_dub_mp4 = os.path.join(part_dir, f"main_part_{part_num}.mp4")
    if KEEP_ORIG_AUDIO and BG_VOLUME > 0:
        if bg_source != part_mp4:
            inputs = ["-i", part_mp4, "-i", bg_source, "-i", merged_audio]
            bg_in, dub_in = "1:a", "2:a"
        else:
            inputs = ["-i", part_mp4, "-i", merged_audio]
            bg_in, dub_in = "0:a", "1:a"

        if USE_AUTO_DUCKING:
            print("Mixing audio with Auto Ducking (sidechaincompress + limiter)...")
            filter_complex = (
                f"[{bg_in}]aresample=44100,aformat=channel_layouts=stereo,volume={BG_VOLUME}[bg];"
                f"[{dub_in}]aresample=44100,aformat=channel_layouts=stereo,volume={DUB_VOLUME},asplit=2[dub_sc][dub_mix];"
                f"[bg][dub_sc]sidechaincompress=threshold=0.025:ratio=10:attack=15:release=280[bg_duck];"
                f"[bg_duck][dub_mix]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,alimiter=limit=0.95[outa]"
            )
        else:
            filter_complex = (
                f"[{bg_in}]aresample=44100,aformat=channel_layouts=stereo,volume={BG_VOLUME}[bg];"
                f"[{dub_in}]aresample=44100,aformat=channel_layouts=stereo,volume={DUB_VOLUME}[dub];"
                f"[bg][dub]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,alimiter=limit=0.95[outa]"
            )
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
            "-t", f"{total_dur:.3f}",
            main_dub_mp4,
        ])
    else:
        run_cmd([
            "ffmpeg", "-y",
            "-i", part_mp4,
            "-i", merged_audio,
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-movflags", "+faststart",
            "-t", f"{total_dur:.3f}",
            main_dub_mp4,
        ])

    final_mp4 = os.path.join(part_dir, f"final_part_{part_num}.mp4")
    attach_intro_outro(main_dub_mp4, part_num, total_parts, part_dir, final_mp4)

    meta = generate_metadata_with_gemini(part_num, total_parts, sample_script, chapters_text)
    thumb_jpg = os.path.join(part_dir, f"thumb_{part_num}.jpg")
    make_thumbnail(main_dub_mp4, meta.get("hook", "FULL STORY"), meta.get("thumb_prompt", ""), thumb_jpg)

    saved_mp4 = os.path.join(OUTPUT_DIR, f"dubbed_{TARGET_LANG}_part_{part_num}.mp4")
    saved_jpg = os.path.join(OUTPUT_DIR, f"thumb_{TARGET_LANG}_part_{part_num}.jpg")
    saved_meta = os.path.join(OUTPUT_DIR, f"metadata_{TARGET_LANG}_part_{part_num}.json")
    shutil.copy2(final_mp4, saved_mp4)
    if os.path.exists(thumb_jpg):
        shutil.copy2(thumb_jpg, saved_jpg)
    with open(saved_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"Saved dubbed output for GitHub Artifacts: {saved_mp4}")

    upload_to_youtube(youtube, final_mp4, thumb_jpg, meta)
    print(f"=== FINISHED PART {part_num} IN {(time.time() - t_start) / 60:.1f} MIN ===")


def main():
    stage = "init"
    try:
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

        stage = "download"
        raw_video = os.path.join(WORK_DIR, "input_video.mp4")
        download_video(INPUT_URL, raw_video)

        stage = "parts_setup"
        total_dur = get_duration(raw_video)
        num_parts = max(1, math.ceil(total_dur / PART_SEC))
        if START_PART > num_parts:
            raise RuntimeError(f"START_PART={START_PART} exceeds total parts ({num_parts}).")

        end_part = min(num_parts, START_PART + MAX_PARTS_PER_RUN - 1)
        stage = "youtube_auth"
        youtube = get_youtube_client() if UPLOAD_TO_YOUTUBE else None

        for p in range(START_PART - 1, end_part):
            stage = f"part_{p + 1}"
            part_mp4 = os.path.join(WORK_DIR, f"src_part_{p + 1}.mp4")
            start_s = p * PART_SEC
            dur_s = min(PART_SEC, total_dur - start_s)
            run_cmd([
                "ffmpeg", "-y",
                "-ss", str(start_s),
                "-t", str(dur_s),
                "-i", raw_video,
                "-c", "copy",
                "-avoid_negative_ts", "make_zero",
                part_mp4,
            ])
            process_one_part(part_mp4, p + 1, num_parts, youtube)
            if os.path.exists(part_mp4):
                os.remove(part_mp4)
    except Exception as e:
        save_failure_diagnostics(stage, e)
        raise


if __name__ == "__main__":
    main()

