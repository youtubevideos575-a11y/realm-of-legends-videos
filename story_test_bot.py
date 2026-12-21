import os
import re
import json
import math
import time
import base64
import shutil
import asyncio
import subprocess
import requests
from concurrent.futures import ThreadPoolExecutor

import gdown
import edge_tts
from PIL import Image, ImageDraw, ImageFont
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# ================= CONFIG =================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
TOKEN_JSON_2 = os.environ.get("TOKEN_JSON_2", "").strip()
INPUT_URL = os.environ.get("INPUT", "").strip()
TARGET_LANG = os.environ.get("LANGUAGE", "en").strip().lower()

# Part 1 pehle hi upload ho chuka hai, isliye 2 se chalu hoga.
# Naye video ke liye isko 1 kar dena.
START_PART = int(os.environ.get("START_PART", "2"))

PART_SEC = 3600       # 1 hour per part
CHUNK_SEC = 180       # 3 min chunks for accurate sync
MAX_ATEMPO = 1.35     # Maximum speed-up limit for audio sync
WORK_DIR = "work_dub"

VOICE_MAP = {
    "en": "en-US-ChristopherNeural",
    "hi": "hi-IN-MadhurNeural",
}
VOICE = VOICE_MAP.get(TARGET_LANG, "en-US-ChristopherNeural")

GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
]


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
    out = run_cmd(cmd).strip()
    return float(out)


def extract_drive_id(url):
    patterns = [
        r"/file/d/([a-zA-Z0-9_-]+)",
        r"id=([a-zA-Z0-9_-]+)",
        r"/d/([a-zA-Z0-9_-]+)"
    ]
    for p in patterns:
        m = re.search(p, url)
        if m:
            return m.group(1)
    return None


def download_video(url, out_path):
    print(f"Downloading video from: {url}")
    file_id = extract_drive_id(url)
    if file_id:
        gdown.download(id=file_id, output=out_path, quiet=False)
    else:
        gdown.download(url, output=out_path, quiet=False, fuzzy=True)
    if not os.path.exists(out_path) or os.path.getsize(out_path) < 10000:
        raise RuntimeError("Video download failed or file is too small.")


def call_gemini_rest(parts, timeout=180):
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is empty in environment.")
    last_err = None
    for model in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={GEMINI_API_KEY}"
        payload = {"contents": [{"parts": parts}]}
        for attempt in range(2):
            try:
                r = requests.post(url, json=payload, timeout=timeout)
                if r.status_code == 200:
                    data = r.json()
                    candidates = data.get("candidates", [])
                    if not candidates:
                        return ""
                    content = candidates[0].get("content", {})
                    resp_parts = content.get("parts", [])
                    if not resp_parts:
                        return ""
                    return resp_parts[0].get("text", "")
                elif r.status_code == 503:
                    last_err = f"{model} HTTP 503: {r.text[:300]}"
                    print(f"[Gemini Warning] {last_err} (retrying...)")
                    time.sleep(3)
                else:
                    last_err = f"{model} HTTP {r.status_code}: {r.text[:500]}"
                    print(f"[Gemini Warning] {last_err}")
                    break
            except Exception as e:
                last_err = f"{model} Exception: {e}"
                print(f"[Gemini Warning] {last_err}")
                time.sleep(2)
    print(f"[Gemini Warning] All models failed ({last_err}). Returning empty string so bot continues.")
    return ""


def translate_chunk_with_gemini(wav_path, chunk_duration):
    if chunk_duration < 1.0:
        return []
    with open(wav_path, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode("utf-8")

    lang_name = "English" if TARGET_LANG == "en" else "Hindi"
    prompt = f"""
Listen carefully to this {chunk_duration:.1f}-second audio clip from a donghua/story video.
Translate and adapt ALL spoken dialogue and narration into natural, engaging {lang_name} voiceover script.
Rules:
- Keep timing proportional so it fits naturally within {chunk_duration:.1f} seconds when spoken at normal pace.
- Return ONLY the clean spoken script lines with no timestamps, no speaker labels, no markdown, no notes.
- If there is only music/silence and no speech, return an empty string.
"""
    parts = [
        {"text": prompt},
        {
            "inline_data": {
                "mime_type": "audio/wav",
                "data": audio_b64
            }
        }
    ]
    text = call_gemini_rest(parts, timeout=240).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return lines


def generate_metadata_with_gemini(part_num, total_parts, sample_script):
    lang_name = "English" if TARGET_LANG == "en" else "Hindi"
    part_label = f"Part {part_num}/{total_parts}" if total_parts > 1 else "Full Story"
    prompt = f"""
You are a viral YouTube packaging expert for cultivation donghua & story videos.
Based on this excerpt of the dubbed {lang_name} script ({part_label}):
---
{sample_script[:2500]}
---
Return STRICT JSON only (no markdown fences) with these exact keys:
{{
  "title": "Catchy viral YouTube title under 95 characters including {part_label if total_parts > 1 else ''}",
  "description": "Engaging SEO description (3-4 short paragraphs) with relevant hashtags at bottom",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6", "tag7", "tag8"],
  "hook": "2-4 WORD PUNCHY THUMBNAIL HOOK IN ALL CAPS"
}}
"""
    try:
        raw = call_gemini_rest([{"text": prompt}], timeout=90).strip()
        if not raw:
            raise ValueError("Empty metadata response")
        raw = re.sub(r"^```json\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
        data = json.loads(raw)
        return data
    except Exception as e:
        print(f"[Metadata Warning] Using fallback metadata: {e}")
        return {
            "title": f"Epic Cultivation Story Dubbed ({part_label})" if total_parts > 1 else "Epic Cultivation Story Full Dubbed",
            "description": "Full dubbed cultivation donghua story. Subscribe for more epic parts!\n#donghua #cultivation #anime",
            "tags": ["donghua", "cultivation", "story", "explained", "dubbed"],
            "hook": "GOD TIER POWER"
        }


def make_thumbnail(video_path, hook_text, out_jpg):
    frame_jpg = out_jpg + ".frame.jpg"
    dur = get_duration(video_path)
    seek_t = min(max(dur * 0.2, 5.0), max(dur - 5.0, 0.0))
    run_cmd([
        "ffmpeg", "-y", "-ss", str(seek_t), "-i", video_path,
        "-frames:v", "1", "-q:v", "2", frame_jpg
    ])
    img = Image.open(frame_jpg).convert("RGB").resize((1280, 720))

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    odraw.rectangle([(0, 500), (1280, 720)], fill=(0, 0, 0, 145))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img)

    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    font = ImageFont.truetype(font_path, 92) if os.path.exists(font_path) else ImageFont.load_default()

    hook_text = (hook_text or "EPIC STORY").upper()[:24]
    bbox = draw.textbbox((0, 0), hook_text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (1280 - tw) // 2
    y = 560

    draw.text((x + 4, y + 4), hook_text, font=font, fill=(0, 0, 0))
    draw.text((x, y), hook_text, font=font, fill=(255, 230, 0))
    img.save(out_jpg, "JPEG", quality=92)
    if os.path.exists(frame_jpg):
        os.remove(frame_jpg)


def clean_tts_text(text):
    if not text:
        return ""
    if TARGET_LANG == "en":
        cleaned = re.sub(r"[^a-zA-Z0-9.,!?'\"\-\s]", " ", text)
    else:
        cleaned = re.sub(r"[^\u0900-\u097Fa-zA-Z0-9.,!?'\"\-\s]", " ", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


async def tts_one(text, out_mp3):
    clean = clean_tts_text(text)
    if not clean or len(clean) < 2:
        return False

    for attempt in range(3):
        try:
            communicate = edge_tts.Communicate(clean, VOICE)
            await communicate.save(out_mp3)
            if os.path.exists(out_mp3) and os.path.getsize(out_mp3) > 500:
                return True
        except Exception as e:
            print(f"[TTS Warning] attempt {attempt+1}/3 failed: {e}")
            if os.path.exists(out_mp3):
                try:
                    os.remove(out_mp3)
                except OSError:
                    pass
            await asyncio.sleep(2 * (attempt + 1))
    return False


def make_silence(target_dur, out_wav):
    run_cmd([
        "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
        "-t", f"{max(target_dur, 0.1):.3f}", out_wav
    ])


def synthesize_chunk_audio(lines, target_dur, out_wav):
    full_text = " ".join(lines).strip()
    if not full_text or target_dur < 1.0:
        make_silence(target_dur, out_wav)
        return

    raw_mp3 = out_wav + ".raw.mp3"
    ok = asyncio.run(tts_one(full_text, raw_mp3))
    if not ok or not os.path.exists(raw_mp3):
        print(f"[TTS Warning] Skipping chunk audio (using silence for {target_dur:.1f}s).")
        make_silence(target_dur, out_wav)
        return

    tts_dur = get_duration(raw_mp3)
    if tts_dur <= 0.1:
        make_silence(target_dur, out_wav)
        if os.path.exists(raw_mp3):
            os.remove(raw_mp3)
        return

    ratio = tts_dur / max(target_dur, 0.1)
    if ratio > 1.0:
        atempo = min(ratio, MAX_ATEMPO)
        af = f"atempo={atempo:.4f},aresample=async=1,apad=whole_dur={target_dur:.3f}"
    else:
        af = f"aresample=async=1,apad=whole_dur={target_dur:.3f}"

    run_cmd([
        "ffmpeg", "-y", "-i", raw_mp3,
        "-af", af,
        "-t", f"{target_dur:.3f}",
        "-ar", "24000", "-ac", "1", out_wav
    ])
    if os.path.exists(raw_mp3):
        os.remove(raw_mp3)


def get_youtube_client():
    if not TOKEN_JSON_2:
        raise RuntimeError("TOKEN_JSON_2 secret is missing.")
    token_data = json.loads(TOKEN_JSON_2)
    creds = Credentials.from_authorized_user_info(token_data)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
    return build("youtube", "v3", credentials=creds)


def upload_to_youtube(youtube, video_path, thumb_path, meta):
    body = {
        "snippet": {
            "title": meta["title"][:98],
            "description": meta["description"][:4900],
            "tags": meta.get("tags", [])[:15],
            "categoryId": "24",
        },
        "status": {
            "privacyStatus": "private",
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(video_path, chunksize=5 * 1024 * 1024, resumable=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = None
    retry = 0
    max_retries = 5

    while resp is None:
        try:
            status, resp = req.next_chunk()
            if status:
                print(f"Upload progress: {int(status.progress() * 100)}%")
                retry = 0
        except (BrokenPipeError, ConnectionResetError, OSError, Exception) as e:
            retry += 1
            if retry > max_retries:
                raise RuntimeError(f"Upload failed after {max_retries} retries: {e}")
            wait_s = 10 * retry
            print(f"[Upload Warning] Network error ({e}). Retry {retry}/{max_retries} in {wait_s}s...")
            time.sleep(wait_s)

    vid_id = resp["id"]
    print(f"Uploaded video ID: https://youtu.be/{vid_id}")

    if os.path.exists(thumb_path):
        try:
            youtube.thumbnails().set(
                videoId=vid_id,
                media_body=MediaFileUpload(thumb_path, mimetype="image/jpeg")
            ).execute()
            print("Thumbnail uploaded successfully.")
        except Exception as e:
            print(f"[Thumbnail Warning] {e}")


def process_one_part(part_mp4, part_num, total_parts, youtube):
    part_dir = os.path.join(WORK_DIR, f"part_{part_num}")
    os.makedirs(part_dir, exist_ok=True)
    total_dur = get_duration(part_mp4)
    num_chunks = math.ceil(total_dur / CHUNK_SEC)
    print(f"=== START PART {part_num}/{total_parts} ({total_dur/60:.1f} min, {num_chunks} chunks) ===")

    chunk_wavs = []
    sample_scripts = []

    for i in range(num_chunks):
        start_t = i * CHUNK_SEC
        c_dur = min(CHUNK_SEC, total_dur - start_t)
        print(f"Part {part_num} | Chunk {i+1}/{num_chunks} [{int(start_t)}s - {int(start_t+c_dur)}s]")

        if c_dur < 1.0:
            print(f"Skipping tiny tail chunk ({c_dur:.2f}s).")
            continue

        orig_wav = os.path.join(part_dir, f"orig_{i:03d}.wav")
        dub_wav = os.path.join(part_dir, f"dub_{i:03d}.wav")

        run_cmd([
            "ffmpeg", "-y", "-ss", str(start_t), "-t", str(c_dur),
            "-i", part_mp4, "-vn", "-ac", "1", "-ar", "16000", orig_wav
        ])

        lines = translate_chunk_with_gemini(orig_wav, c_dur)
        if lines and len(" ".join(sample_scripts)) < 2500:
            sample_scripts.extend(lines)

        synthesize_chunk_audio(lines, c_dur, dub_wav)
        chunk_wavs.append(dub_wav)

        if os.path.exists(orig_wav):
            os.remove(orig_wav)

    concat_txt = os.path.join(part_dir, "concat.txt")
    with open(concat_txt, "w", encoding="utf-8") as f:
        for w in chunk_wavs:
            f.write(f"file '{os.path.abspath(w)}'\n")

    merged_audio = os.path.join(part_dir, "merged_dub.wav")
    run_cmd([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt,
        "-c", "copy", merged_audio
    ])

    final_mp4 = os.path.join(part_dir, f"final_part_{part_num}.mp4")
    run_cmd([
        "ffmpeg", "-y",
        "-i", part_mp4,
        "-i", merged_audio,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", final_mp4
    ])

    meta = generate_metadata_with_gemini(part_num, total_parts, " ".join(sample_scripts))
    thumb_jpg = os.path.join(part_dir, f"thumb_{part_num}.jpg")
    make_thumbnail(final_mp4, meta.get("hook", "EPIC STORY"), thumb_jpg)
    upload_to_youtube(youtube, final_mp4, thumb_jpg, meta)


def main():
    if not INPUT_URL:
        raise RuntimeError("INPUT Google Drive URL is missing.")
    if os.path.exists(WORK_DIR):
        shutil.rmtree(WORK_DIR)
    os.makedirs(WORK_DIR, exist_ok=True)

    raw_video = os.path.join(WORK_DIR, "input_video.mp4")
    download_video(INPUT_URL, raw_video)

    total_dur = get_duration(raw_video)
    num_parts = max(1, math.ceil(total_dur / PART_SEC))
    print(f"Total Duration: {total_dur/3600:.2f} hours -> Splitting into {num_parts} part(s) of 1 hour each.")
    print(f"Starting from Part {START_PART}/{num_parts}...")

    youtube = get_youtube_client()

    for p in range(START_PART - 1, num_parts):
        part_mp4 = os.path.join(WORK_DIR, f"src_part_{p+1}.mp4")
        start_s = p * PART_SEC
        dur_s = min(PART_SEC, total_dur - start_s)
        run_cmd([
            "ffmpeg", "-y", "-ss", str(start_s), "-t", str(dur_s),
            "-i", raw_video, "-c", "copy", part_mp4
        ])
        process_one_part(part_mp4, p + 1, num_parts, youtube)
        if os.path.exists(part_mp4):
            os.remove(part_mp4)


if __name__ == "__main__":
    main()

