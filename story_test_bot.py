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
import requests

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
UPLOAD_TO_YOUTUBE = os.environ.get("UPLOAD_TO_YOUTUBE", "1").strip() == "1"
INPUT_URL = os.environ.get("INPUT", "").strip()
TARGET_LANG = os.environ.get("LANGUAGE", "en").strip().lower()

START_PART = max(1, int(os.environ.get("START_PART", "1")))
MAX_PARTS_PER_RUN = 1  # Har run mein 1 part (6 ghante ke andar 100% safe finish)

PART_SEC = 3600        # 1 hour per part
MAX_ATEMPO = 1.55      # Natural speech speed-up cap (timing preserved)
KEEP_ORIG_AUDIO = os.environ.get("KEEP_ORIG_AUDIO", "1").strip() == "1"
USE_SEPARATOR = os.environ.get("USE_SEPARATOR", "0").strip() == "1"
USE_AUTO_DUCKING = os.environ.get("USE_AUTO_DUCKING", "1").strip() == "1"
DEMUCS_MODEL = os.environ.get("DEMUCS_MODEL", "htdemucs").strip()
BG_VOLUME = float(os.environ.get("BG_VOLUME", "0.22" if KEEP_ORIG_AUDIO else "0.0"))
DUB_VOLUME = float(os.environ.get("DUB_VOLUME", "1.9"))
SKIP_UNTRANSLATED_TTS = os.environ.get("SKIP_UNTRANSLATED_TTS", "0").strip() == "1"
WORK_DIR = "work_dub"
OUTPUT_DIR = os.path.join(WORK_DIR, "output")

WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL", "base").strip()
WHISPER_MODEL = None

VOICE_MAP = {
    "en": "en-US-ChristopherNeural",
    "hi": "hi-IN-MadhurNeural",
}
VOICE = VOICE_MAP.get(TARGET_LANG, "en-US-ChristopherNeural")

# Sahi aur chalne wale Gemini models
GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]

# Retry & Circuit-Breaker Config
MAX_RETRIES_PER_MODEL = 1
TRANSLATE_BATCH_SIZE = 16
TRANSLATE_LINE_RETRIES = max(1, min(3, int(os.environ.get("TRANSLATE_LINE_RETRIES", "2"))))
GEMINI_COOLDOWN_UNTIL = 0.0
GEMINI_CONSECUTIVE_429 = 0
GEMINI_CIRCUIT_OPEN = False
GEMINI_LAST_ERROR = ""
TRANSLATION_CACHE = {}
FALLBACK_ERROR_LOGGED = False

# Fixed Intro/Outro copy (same across every video)
FIXED_INTRO_TITLE = "AI DUBBED DISCLAIMER"
FIXED_INTRO_SUB = "Like, Subscribe & Comment your feedback\nif any improvement is needed!"
FIXED_INTRO_VOICE = (
    "This video is AI dubbed. Please like, subscribe, and leave a comment "
    "if any improvement can be made."
)

FIXED_OUTRO_TITLE = "THANKS FOR WATCHING"
FIXED_OUTRO_SUB = "Like, Subscribe & Comment\nyour suggestions for improvements!"
FIXED_OUTRO_VOICE = (
    "Thanks for watching. Like, subscribe, and leave a comment "
    "with any improvements."
)


def save_failure_diagnostics(stage, exc):
    """Save sanitized error details for artifact upload and agent/PR review."""
    os.makedirs(WORK_DIR, exist_ok=True)
    tb = traceback.format_exc()
    report = {
        "stage": stage,
        "target_lang": TARGET_LANG,
        "start_part": START_PART,
        "gemini_last_error": GEMINI_LAST_ERROR,
        "gemini_circuit_open": GEMINI_CIRCUIT_OPEN,
        "error": str(exc),
        "traceback_tail": tb[-3500:],
    }
    report_path = os.path.join(WORK_DIR, "failure_report.json")
    summary_path = os.path.join(WORK_DIR, "failure_summary.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"Stage: {stage}\n")
        f.write(f"Part: {START_PART} | Lang: {TARGET_LANG}\n")
        f.write(f"Gemini Circuit Open: {GEMINI_CIRCUIT_OPEN}\n")
        f.write(f"Gemini Last Error: {GEMINI_LAST_ERROR or 'none'}\n")
        f.write(f"Error: {exc}\n\n")
        f.write(tb[-2500:])


def run_cmd(cmd):
    res = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace"
    )
    if res.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{res.stderr[-1500:]}")
    return res.stdout


def get_duration(file_path):
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path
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
    mean_db = float(m.group(1))
    return mean_db > min_mean_db


def separate_instrumental_audio(part_mp4, part_dir):
    """Demucs se Chinese vocals alag karke sirf BGM/SFX (no_vocals) nikalta hai."""
    raw_wav = os.path.join(part_dir, "sep_input.wav")
    run_cmd(["ffmpeg", "-y", "-i", part_mp4, "-vn", "-ac", "2", "-ar", "44100", raw_wav])

    sep_out = os.path.join(part_dir, "demucs_out")
    os.makedirs(sep_out, exist_ok=True)
    print(f"Separating Chinese vocals with Demucs ({DEMUCS_MODEL}, two-stems=vocals)...")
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
    return clean_bg_wav


def get_whisper_model():
    global WHISPER_MODEL
    if WHISPER_MODEL is None:
        print(f"Loading faster-whisper model: {WHISPER_MODEL_SIZE} (CPU, int8)...")
        WHISPER_MODEL = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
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


def gemini_available():
    return bool(GEMINI_API_KEY) and (not GEMINI_CIRCUIT_OPEN) and time.time() >= GEMINI_COOLDOWN_UNTIL


def call_gemini_rest(parts, timeout=120):
    global GEMINI_COOLDOWN_UNTIL, GEMINI_CONSECUTIVE_429, GEMINI_CIRCUIT_OPEN, GEMINI_LAST_ERROR

    if not gemini_available():
        return ""

    last_err = ""
    hit_429_this_call = False

    for model in GEMINI_MODELS:
        if GEMINI_CIRCUIT_OPEN:
            break
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"}
        payload = {"contents": [{"parts": parts}]}

        for attempt in range(MAX_RETRIES_PER_MODEL + 1):
            try:
                r = requests.post(url, headers=headers, json=payload, timeout=timeout)
                if r.status_code == 200:
                    GEMINI_CONSECUTIVE_429 = 0
                    data = r.json()
                    cands = data.get("candidates", [])
                    if not cands:
                        return ""
                    resp_parts = cands[0].get("content", {}).get("parts", [])
                    return resp_parts[0].get("text", "") if resp_parts else ""

                if r.status_code == 429:
                    hit_429_this_call = True
                    last_err = f"{model} HTTP 429"
                    GEMINI_CONSECUTIVE_429 += 1
                    if GEMINI_CONSECUTIVE_429 >= 5:
                        GEMINI_CIRCUIT_OPEN = True
                        GEMINI_LAST_ERROR = last_err
                        print("[Gemini Circuit Open] Repeated 429; switching to backup AI chain.")
                        return ""
                    if attempt < MAX_RETRIES_PER_MODEL:
                        time.sleep(2)
                        continue
                    break

                if r.status_code in (404, 400):
                    last_err = f"{model} HTTP {r.status_code}"
                    break

                if r.status_code in (500, 502, 503, 504):
                    last_err = f"{model} HTTP {r.status_code}"
                    if attempt < MAX_RETRIES_PER_MODEL:
                        time.sleep(2)
                        continue
                    break

                last_err = f"{model} HTTP {r.status_code}"
                break
            except Exception as e:
                last_err = f"{model} Exception: {e}"
                if attempt < MAX_RETRIES_PER_MODEL:
                    time.sleep(2)
                    continue
                break

    GEMINI_LAST_ERROR = last_err
    if hit_429_this_call and not GEMINI_CIRCUIT_OPEN:
        GEMINI_COOLDOWN_UNTIL = time.time() + 15.0
    return ""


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
                out[int(row["id"])] = str(row["text"]).strip()
    return out


def _call_openai_compat(url, api_key, model, prompt, timeout=60):
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "temperature": 0.2,
        "messages": [{"role": "user", "content": prompt}],
    }
    r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"{model} HTTP {r.status_code}")
    data = r.json()
    choices = data.get("choices", [])
    if not choices:
        return ""
    return (choices[0].get("message", {}).get("content") or "").strip()


def _call_cloudflare_ai(prompt, timeout=60):
    if not (CF_ACCOUNT_ID and CF_API_TOKEN):
        return ""
    url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/@cf/meta/llama-3.1-8b-instruct"
    headers = {
        "Authorization": f"Bearer {CF_API_TOKEN}",
        "Content-Type": "application/json",
    }
    r = requests.post(url, headers=headers, json={"prompt": prompt}, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"CF AI HTTP {r.status_code}")
    res = r.json().get("result", {})
    return (res.get("response") or "").strip()


def translate_fallback_line(src_text):
    global FALLBACK_ERROR_LOGGED

    txt = (src_text or "").strip()
    if not txt:
        return ""
    if txt in TRANSLATION_CACHE:
        return TRANSLATION_CACHE[txt]

    target = "en" if TARGET_LANG == "en" else "hi"
    last_err = ""

    if GoogleTranslator is not None:
        for src_lang in ("auto", "zh-CN"):
            for attempt in range(TRANSLATE_LINE_RETRIES):
                try:
                    out = GoogleTranslator(source=src_lang, target=target).translate(txt)
                    if out and out.strip():
                        res = out.strip()
                        TRANSLATION_CACHE[txt] = res
                        return res
                except Exception as e:
                    last_err = f"GoogleTranslator({src_lang}): {e}"
                    time.sleep(0.6 * (attempt + 1))
    else:
        last_err = "deep-translator not installed"

    if MyMemoryTranslator is not None:
        for attempt in range(TRANSLATE_LINE_RETRIES):
            try:
                out = MyMemoryTranslator(source="zh-CN", target=target).translate(txt)
                if out and out.strip():
                    res = out.strip()
                    TRANSLATION_CACHE[txt] = res
                    return res
            except Exception as e:
                last_err = f"MyMemoryTranslator: {e}"
                time.sleep(0.8 * (attempt + 1))

    if not FALLBACK_ERROR_LOGGED:
        print(f"[Backup Translator Error] {last_err}")
        FALLBACK_ERROR_LOGGED = True
    return ""


def translate_single_line_with_retry(src_text, dur):
    if src_text in TRANSLATION_CACHE:
        return TRANSLATION_CACHE[src_text], "cache"

    if TARGET_LANG == "hi":
        lang_rule = "simple everyday spoken Hindi (NOT heavy/pure Sanskritized Hindi)"
    else:
        lang_rule = "natural English"

    prompt = (
        f"Translate this dialogue into one short, natural {lang_rule} dub line "
        f"(fits in {dur:.1f}s). Return ONLY the translated line:\n{src_text}"
    )

    if gemini_available():
        for retry_idx in range(1, TRANSLATE_LINE_RETRIES + 1):
            raw = call_gemini_rest([{"text": prompt}], timeout=40).strip()
            if raw:
                line = raw.splitlines()[0].strip().strip('"').strip("'")
                if line:
                    TRANSLATION_CACHE[src_text] = line
                    return line, "gemini"
            if GEMINI_CIRCUIT_OPEN:
                break
            time.sleep(0.5 * retry_idx)

    if GROQ_API_KEY:
        for attempt in range(2):
            try:
                raw = _call_openai_compat(
                    "https://api.groq.com/openai/v1/chat/completions",
                    GROQ_API_KEY,
                    "llama-3.3-70b-versatile",
                    prompt,
                )
                if raw:
                    line = raw.splitlines()[0].strip().strip('"').strip("'")
                    if line:
                        TRANSLATION_CACHE[src_text] = line
                        return line, "groq"
            except Exception:
                time.sleep(0.8 * (attempt + 1))

    if OPENROUTER_API_KEY:
        for attempt in range(2):
            try:
                raw = _call_openai_compat(
                    "https://openrouter.ai/api/v1/chat/completions",
                    OPENROUTER_API_KEY,
                    "meta-llama/llama-3.3-70b-instruct:free",
                    prompt,
                )
                if raw:
                    line = raw.splitlines()[0].strip().strip('"').strip("'")
                    if line:
                        TRANSLATION_CACHE[src_text] = line
                        return line, "openrouter"
            except Exception:
                time.sleep(0.8 * (attempt + 1))

    if CF_ACCOUNT_ID and CF_API_TOKEN:
        for attempt in range(2):
            try:
                raw = _call_cloudflare_ai(prompt)
                if raw:
                    line = raw.splitlines()[0].strip().strip('"').strip("'")
                    if line:
                        TRANSLATION_CACHE[src_text] = line
                        return line, "cloudflare"
            except Exception:
                time.sleep(0.8 * (attempt + 1))

    fb = translate_fallback_line(src_text)
    if fb:
        return fb, "backup"
    return "", "failed"


def transcribe_with_whisper(audio_wav):
    model = get_whisper_model()
    print("Transcribing exact speech timestamps with faster-whisper (VAD OFF for full dialogue)...")
    segments, info = model.transcribe(
        audio_wav,
        beam_size=2,
        vad_filter=False,
    )
    print(f"Detected language: {info.language} ({info.language_probability:.2f})")
    results = []
    seen = set()
    for seg in segments:
        txt = (seg.text or "").strip()
        if not txt:
            continue
        norm = re.sub(r"\s+", " ", txt.lower()).strip()
        if norm in seen and (seg.end - seg.start) < 1.5:
            continue
        seen.add(norm)
        results.append({
            "start": round(float(seg.start), 3),
            "end": round(float(seg.end), 3),
            "src_text": txt,
        })
    print(f"Detected {len(results)} speech segments.")
    return results


def translate_batch_multi_ai(batch_segments):
    if TARGET_LANG == "hi":
        style_rule = (
            "simple, natural everyday spoken Hindi (NOT pure/heavy Sanskritized Hindi). "
            "Keep cultivation/donghua terms like Dou Qi, Qi, sect, master easy to understand."
        )
    else:
        style_rule = "short, natural, punchy spoken English suitable for anime/donghua dubbing."

    items = [
        {"id": i, "dur": round(max(0.4, s["end"] - s["start"]), 2), "text": s["src_text"]}
        for i, s in enumerate(batch_segments)
    ]
    prompt = f"""
Translate each dialogue item into very SHORT, {style_rule}
Each line must fit comfortably inside its "dur" seconds.
Input JSON:
{json.dumps(items, ensure_ascii=False)}
Return STRICT JSON array ONLY with the SAME "id" values:
[{{"id": 0, "text": "Short line"}}]
"""

    providers = []
    if gemini_available():
        providers.append(("gemini", lambda: call_gemini_rest([{"text": prompt}], timeout=90)))
    if GROQ_API_KEY:
        providers.append((
            "groq",
            lambda: _call_openai_compat(
                "https://api.groq.com/openai/v1/chat/completions",
                GROQ_API_KEY,
                "llama-3.3-70b-versatile",
                prompt,
            ),
        ))
    if OPENROUTER_API_KEY:
        providers.append((
            "openrouter",
            lambda: _call_openai_compat(
                "https://openrouter.ai/api/v1/chat/completions",
                OPENROUTER_API_KEY,
                "meta-llama/llama-3.3-70b-instruct:free",
                prompt,
            ),
        ))
    if CF_ACCOUNT_ID and CF_API_TOKEN:
        providers.append(("cloudflare", lambda: _call_cloudflare_ai(prompt)))

    for name, fn in providers:
        for attempt in range(2):
            try:
                raw = fn()
                mapping = _parse_json_id_map(raw)
                if mapping:
                    print(f"[Translate OK] {name} ({len(mapping)}/{len(batch_segments)} lines)")
                    return mapping, name
            except Exception as e:
                print(f"[Translate {name} try {attempt+1}/2] {e}")
                time.sleep(1.5 * (attempt + 1))

    return {}, "none"


def translate_all_segments(segments, batch_size=TRANSLATE_BATCH_SIZE):
    translated = []
    total = len(segments)
    ai_count = 0
    fallback_count = 0
    raw_kept = 0

    for start_idx in range(0, total, batch_size):
        batch = segments[start_idx:start_idx + batch_size]
        uncached = [s for s in batch if s["src_text"] not in TRANSLATION_CACHE]

        mapping = {}
        provider_used = "cache"
        if uncached:
            print(f"Translating {start_idx + 1}-{start_idx + len(batch)}/{total} via Multi-AI chain...")
            mapping, provider_used = translate_batch_multi_ai(batch)

        for local_i, seg in enumerate(batch):
            src = (seg.get("src_text") or "").strip()
            if not src:
                continue

            if src in TRANSLATION_CACHE:
                out_text = TRANSLATION_CACHE[src]
                translated.append({"start": seg["start"], "end": seg["end"], "src_text": src, "text": out_text})
                continue

            out_text = mapping.get(local_i, "").strip()
            if out_text:
                TRANSLATION_CACHE[src] = out_text
                ai_count += 1
            else:
                dur = max(0.4, float(seg["end"]) - float(seg["start"]))
                retried_text, source = translate_single_line_with_retry(src, dur)
                if source in ("gemini", "groq", "openrouter", "cloudflare", "cache"):
                    out_text = retried_text
                    ai_count += 1
                elif source == "backup":
                    out_text = retried_text
                    fallback_count += 1
                else:
                    raw_kept += 1
                    out_text = "" if SKIP_UNTRANSLATED_TTS else src

            translated.append({"start": seg["start"], "end": seg["end"], "src_text": src, "text": out_text})

        if provider_used == "gemini" and gemini_available():
            time.sleep(0.4)

    print(
        f"Translated {len(translated)}/{total} lines "
        f"(Multi-AI: {ai_count}, Backup: {fallback_count}, Raw kept: {raw_kept})."
    )

    if total > 0 and raw_kept > total * 0.5:
        raise RuntimeError(
            f"Translation failed for most lines (Raw kept: {raw_kept}/{total}). "
            f"Check GEMINI_API_KEY / GROQ_API_KEY / OPENROUTER_API_KEY / network before uploading."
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
    lines = ["00:00 Introduction & Awakening"]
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
        "title": f"Everyone Mocked the Weakest Cultivator—Until His Forbidden Power Awakened{part_tag}",
        "summary_hook": (
            "Betrayed and underestimated by everyone in his clan, a young cultivator unlocks an ancient forbidden power that shakes the heavens!\n\n"
            f"Watch this intense 3D Donghua cultivation saga dubbed in clear {lang_name} with immersive sound effects."
        ),
        "tags": [
            "donghua", "cultivation anime", "3d donghua", f"{lang_name.lower()} dubbed donghua",
            "overpowered mc", "martial arts", "xianxia", "anime story", "full dubbed"
        ],
        "hook": "GOD AWAKENED",
        "thumb_prompt": (
            "Masterpiece 3D Chinese Donghua CGI key art thumbnail, Unreal Engine 5 render, 8k. "
            "On the right side: a handsome powerful young male cultivator with glowing golden eyes and blazing dragon aura alongside a gorgeous celestial jade-beauty heroine in flowing silk robes, intense dramatic action pose. "
            "On the left side: dark smoky moody background space for text. Cinematic rim lighting, ultra detailed faces, no text, no watermark"
        )
    }

    if not gemini_available():
        data = fallback_data
    else:
        prompt = f"""
You are a top viral YouTube strategist for 3D Chinese Donghua & Cultivation Anime channels.
Read this {lang_name} story excerpt (Part {part_num} of {total_parts}):
---
{sample_script[:3000]}
---
Return STRICT JSON ONLY (no markdown fences) with these exact keys:
{{
  "title": "ONE-LINE high-CTR viral YouTube title (max 85 chars) with emotional curiosity hook + '{part_tag}' at the end.",
  "summary_hook": "2 punchy paragraphs summarizing the thrilling plot, betrayal, power-up, and climax of this episode to hook viewers to watch till the end.",
  "tags": ["donghua", "cultivation anime", "3d donghua", "anime recap", "{lang_name.lower()} dubbed donghua", "martial arts anime", "overpowered mc", "system anime", "xianxia", "donghua full movie", "new donghua 2026", "cultivation story"],
  "hook": "2-3 WORD VIRAL THUMBNAIL TEXT IN ALL CAPS (e.g. GOD AWAKENED, 1000X POWER, BETRAYED TO KING)",
  "thumb_prompt": "Masterpiece 3D Chinese Donghua CGI key art thumbnail, Unreal Engine 5 render, 8k resolution. On the RIGHT and CENTER-RIGHT: a handsome cool young male cultivator hero with glowing golden-blue eyes and flowing dark hair standing beside a stunning ethereal jade-beauty heroine in flowing silk robes with glowing celestial aura, intense dramatic expressions, blazing golden dragon spirit and magical energy swirling around them. On the LEFT third: dark moody atmospheric smoke and shadow space for bold text. Sharp focus, cinematic rim lighting, vibrant contrast, no text, no letters, no watermark"
}}
"""
        try:
            raw = call_gemini_rest([{"text": prompt}], timeout=90).strip()
            raw = re.sub(r"^```json\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
            parsed = json.loads(raw)
            data = {**fallback_data, **(parsed if isinstance(parsed, dict) else {})}
        except Exception as e:
            print(f"[Metadata Warning] Using viral fallback: {e}")
            data = fallback_data

    full_desc = (
        f"{data.get('summary_hook', '')}\n\n"
        f"⏱️ CHAPTERS:\n{chapters_text}\n\n"
        f"🔔 Subscribe for daily full-length 3D Donghua episodes!\n"
        f"📌 Note: This episode features AI-assisted {lang_name} voice dubbing for international fans.\n\n"
        f"#Donghua #Cultivation #3DDonghua #Anime #Xianxia #OverpoweredMC #FullEpisode"
    )
    data["description"] = full_desc
    return data


def generate_ai_thumbnail_bg(prompt, out_path):
    if not (CF_ACCOUNT_ID and CF_API_TOKEN and prompt):
        return False
    url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    headers = {"Authorization": f"Bearer {CF_API_TOKEN}", "Content-Type": "application/json"}
    for attempt in range(3):
        try:
            r = requests.post(url, headers=headers, json={"prompt": prompt, "steps": 8}, timeout=90)
            if r.status_code == 200:
                img_b64 = r.json().get("result", {}).get("image")
                if img_b64:
                    with open(out_path, "wb") as f:
                        f.write(base64.b64decode(img_b64))
                    print("High-CTR Hero+Heroine AI thumbnail background generated!")
                    return True
            time.sleep(5)
        except Exception as e:
            print(f"[Thumb AI Warning] {e}")
            time.sleep(5)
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

    words = (hook_text or "GOD AWAKENED").upper().strip().split()
    if len(words) >= 3:
        lines = [" ".join(words[:len(words)//2]), " ".join(words[len(words)//2:])]
    elif len(words) == 2:
        lines = [words[0], words[1]]
    else:
        lines = [words[0]] if words else ["GOD", "AWAKENED"]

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
    pattern = r"[^a-zA-Z0-9.,!?'\"\-\s]" if TARGET_LANG == "en" else r"[^\u0900-\u097Fa-zA-Z0-9.,!?'\"\-\s]"
    return re.sub(r"\s+", " ", re.sub(pattern, " ", text)).strip()


async def tts_one(text, out_mp3):
    clean = clean_tts_text(text)
    if not clean or len(clean) < 2:
        return False
    for attempt in range(5):
        try:
            await edge_tts.Communicate(clean, VOICE).save(out_mp3)
            if has_audible_audio(out_mp3):
                return True
        except Exception as e:
            print(f"[TTS Warning] attempt {attempt+1}/5: {e}")
        if os.path.exists(out_mp3):
            try:
                os.remove(out_mp3)
            except OSError:
                pass
        await asyncio.sleep(1.2 * (attempt + 1))
    return False


def make_silence(target_dur, out_wav):
    run_cmd([
        "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
        "-t", f"{max(target_dur, 0.05):.3f}",
        "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", out_wav
    ])


def build_synced_audio_track(segments, total_dur, out_wav, temp_dir):
    if not segments:
        make_silence(total_dur, out_wav)
        return
    segments = sorted(segments, key=lambda x: x["start"])
    timeline_files, cursor = [], 0.0
    tts_ok_count = 0
    tts_fail_count = 0

    for j, seg in enumerate(segments):
        start_t = max(cursor, float(seg["start"]))
        end_t = min(float(seg["end"]), total_dur)
        if start_t >= total_dur - 0.05 or end_t <= start_t + 0.08:
            continue

        if start_t - cursor > 0.02:
            gap_wav = os.path.join(temp_dir, f"gap_{j:05d}.wav")
            make_silence(start_t - cursor, gap_wav)
            timeline_files.append(gap_wav)

        slot_dur = end_t - start_t
        raw_mp3 = os.path.join(temp_dir, f"s_{j:05d}.mp3")
        fitted_wav = os.path.join(temp_dir, f"f_{j:05d}.wav")
        ok = asyncio.run(tts_one(seg.get("text", ""), raw_mp3))
        if ok and os.path.exists(raw_mp3):
            tts_dur = get_duration(raw_mp3)
            if tts_dur > 0.08:
                ratio = tts_dur / slot_dur
                af = f"atempo={min(ratio, MAX_ATEMPO):.4f},apad=whole_dur={slot_dur:.3f}" if ratio > 1.0 else f"apad=whole_dur={slot_dur:.3f}"
                run_cmd([
                    "ffmpeg", "-y", "-i", raw_mp3, "-af", af,
                    "-t", f"{slot_dur:.3f}",
                    "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le", fitted_wav
                ])
                if has_audible_audio(fitted_wav):
                    tts_ok_count += 1
                    timeline_files.append(fitted_wav)
                else:
                    tts_fail_count += 1
                    make_silence(slot_dur, fitted_wav)
                    timeline_files.append(fitted_wav)
            else:
                tts_fail_count += 1
                make_silence(slot_dur, fitted_wav)
                timeline_files.append(fitted_wav)
            os.remove(raw_mp3)
        else:
            tts_fail_count += 1
            make_silence(slot_dur, fitted_wav)
            timeline_files.append(fitted_wav)
        cursor = end_t

    print(f"[TTS Summary] OK: {tts_ok_count}, Failed/Silent: {tts_fail_count}")

    if total_dur - cursor > 0.02:
        tail_wav = os.path.join(temp_dir, "tail.wav")
        make_silence(total_dur - cursor, tail_wav)
        timeline_files.append(tail_wav)

    concat_txt = os.path.join(temp_dir, "timeline.txt")
    with open(concat_txt, "w", encoding="utf-8") as f:
        for wp in timeline_files:
            safe_p = os.path.abspath(wp).replace("'", "'\\''")
            f.write(f"file '{safe_p}'\n")
    run_cmd(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c:a", "pcm_s16le", out_wav])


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
            fill=(30, 110, 235, alpha)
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
        run_cmd(["ffmpeg", "-y", "-loop", "1", "-t", f"{dur:.3f}", "-i", card_img, "-i", voice_mp3, "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2", "-shortest", out_mp4])
    else:
        run_cmd(["ffmpeg", "-y", "-loop", "1", "-t", "4.0", "-i", card_img, "-f", "lavfi", "-t", "4.0", "-i", "anullsrc=r=44100:cl=stereo", "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4])
    for f in (card_img, voice_mp3):
        if os.path.exists(f):
            os.remove(f)


def get_video_resolution(video_path):
    out = run_cmd(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", video_path]).strip()
    w, h = out.split("x")
    return int(w), int(h)


def attach_intro_outro(main_mp4, part_num, total_parts, work_dir, out_final_mp4):
    w, h = get_video_resolution(main_mp4)
    intro_mp4 = os.path.join(work_dir, f"intro_{part_num}.mp4")
    outro_mp4 = os.path.join(work_dir, f"outro_{part_num}.mp4")

    create_card_clip(
        FIXED_INTRO_TITLE,
        FIXED_INTRO_SUB,
        FIXED_INTRO_VOICE,
        w, h, intro_mp4, part_footer=""
    )

    if part_num < total_parts:
        outro_voice = f"{FIXED_OUTRO_VOICE} Part {part_num + 1} is coming soon."
        outro_footer = f"NEXT: PART {part_num + 1} COMING SOON"
    else:
        outro_voice = f"{FIXED_OUTRO_VOICE} Story finale."
        outro_footer = "FINALE — MORE STORIES COMING SOON"

    create_card_clip(
        FIXED_OUTRO_TITLE,
        FIXED_OUTRO_SUB,
        outro_voice,
        w, h, outro_mp4, part_footer=outro_footer
    )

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
        "-c:a", "aac", "-b:a", "192k", out_final_mp4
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
                youtube.thumbnails().set(videoId=vid_id, media_body=MediaFileUpload(thumb_path, mimetype="image/jpeg")).execute()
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
    print(f"=== START PART {part_num}/{total_parts} ({total_dur/60:.1f} min) ===")

    full_orig_wav = os.path.join(part_dir, "orig_full.wav")
    run_cmd(["ffmpeg", "-y", "-i", part_mp4, "-vn", "-ac", "1", "-ar", "16000", full_orig_wav])
    raw_segs = transcribe_with_whisper(full_orig_wav)
    if os.path.exists(full_orig_wav):
        os.remove(full_orig_wav)

    translated_segs = translate_all_segments(raw_segs, batch_size=TRANSLATE_BATCH_SIZE)

    script_path = os.path.join(OUTPUT_DIR, f"dubbed_script_{TARGET_LANG}_part_{part_num}.json")
    with open(script_path, "w", encoding="utf-8") as f:
        json.dump(translated_segs, f, ensure_ascii=False, indent=2)
    print(f"Saved dubbed script checkpoint: {script_path}")

    sample_script = " ".join([s["text"] for s in translated_segs[:80] if s.get("text")])
    chapters_text = build_chapters(translated_segs, total_dur)

    merged_audio = os.path.join(part_dir, "merged_dub.wav")
    build_synced_audio_track(translated_segs, total_dur, merged_audio, temp_dir)

    bg_source = part_mp4
    if KEEP_ORIG_AUDIO and BG_VOLUME > 0 and USE_SEPARATOR:
        try:
            bg_source = separate_instrumental_audio(part_mp4, part_dir)
            print(f"Using separated instrumental audio: {bg_source}")
        except Exception as e:
            print(f"[Separator Warning] Falling back to original audio: {e}")
            bg_source = part_mp4

    main_dub_mp4 = os.path.join(part_dir, f"main_part_{part_num}.mp4")
    if KEEP_ORIG_AUDIO and BG_VOLUME > 0:
        if USE_AUTO_DUCKING:
            print("Mixing audio with Level-3 Auto Ducking (sidechaincompress)...")
            filter_complex = (
                f"[0:a]aresample=44100,aformat=channel_layouts=stereo,volume={BG_VOLUME}[bg];"
                f"[1:a]aresample=44100,aformat=channel_layouts=stereo,volume={DUB_VOLUME},asplit=2[dub_sc][dub_mix];"
                f"[bg][dub_sc]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=350[bg_duck];"
                f"[bg_duck][dub_mix]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[outa]"
            )
        else:
            filter_complex = (
                f"[0:a]aresample=44100,aformat=channel_layouts=stereo,volume={BG_VOLUME}[bg];"
                f"[1:a]aresample=44100,aformat=channel_layouts=stereo,volume={DUB_VOLUME}[dub];"
                f"[bg][dub]amix=inputs=2:duration=longest:dropout_transition=0:normalize=0[outa]"
            )
        run_cmd([
            "ffmpeg", "-y",
            "-i", bg_source,
            "-i", merged_audio,
            "-filter_complex", filter_complex,
            "-map", "0:v:0",
            "-map", "[outa]",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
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
            "-shortest",
            main_dub_mp4,
        ])

    final_mp4 = os.path.join(part_dir, f"final_part_{part_num}.mp4")
    attach_intro_outro(main_dub_mp4, part_num, total_parts, part_dir, final_mp4)

    meta = generate_metadata_with_gemini(part_num, total_parts, sample_script, chapters_text)
    thumb_jpg = os.path.join(part_dir, f"thumb_{part_num}.jpg")
    make_thumbnail(main_dub_mp4, meta.get("hook", "GOD AWAKENED"), meta.get("thumb_prompt", ""), thumb_jpg)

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
    print(f"=== FINISHED PART {part_num} IN {(time.time() - t_start)/60:.1f} MIN ===")


def main():
    stage = "init"
    try:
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
            stage = f"part_{p+1}"
            part_mp4 = os.path.join(WORK_DIR, f"src_part_{p+1}.mp4")
            start_s = p * PART_SEC
            dur_s = min(PART_SEC, total_dur - start_s)
            run_cmd(["ffmpeg", "-y", "-ss", str(start_s), "-t", str(dur_s), "-i", raw_video, "-c", "copy", part_mp4])
            process_one_part(part_mp4, p + 1, num_parts, youtube)
            if os.path.exists(part_mp4):
                os.remove(part_mp4)
    except Exception as e:
        save_failure_diagnostics(stage, e)
        raise


if __name__ == "__main__":
    main()

