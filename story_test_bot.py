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

import gdown
import edge_tts
from PIL import Image, ImageDraw, ImageFont
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# ================= CONFIG =================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
CF_ACCOUNT_ID = os.environ.get("CF_ACCOUNT_ID", "").strip()
CF_API_TOKEN = os.environ.get("CF_API_TOKEN", "").strip()
TOKEN_JSON_2 = os.environ.get("TOKEN_JSON_2", "").strip()
INPUT_URL = os.environ.get("INPUT", "").strip()
TARGET_LANG = os.environ.get("LANGUAGE", "en").strip().lower()

# Part 1 se shuru karne ke liye 1 set kiya hai
START_PART = int(os.environ.get("START_PART", "1"))

PART_SEC = 3600       # 1 hour per part
CHUNK_SEC = 30        # 30 second chunks for timestamp extraction
MAX_ATEMPO = 1.45     # Speed-up limit so line finishes inside start..end window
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
                    last_err = f"{model} HTTP 503"
                    print(f"[Gemini Warning] {last_err} (retrying...)")
                    time.sleep(3)
                else:
                    last_err = f"{model} HTTP {r.status_code}"
                    print(f"[Gemini Warning] {last_err}")
                    break
            except Exception as e:
                last_err = f"{model} Exception: {e}"
                print(f"[Gemini Warning] {last_err}")
                time.sleep(2)
    print(f"[Gemini Warning] All models failed ({last_err}). Skipping chunk.")
    return ""


def clean_segments(segments, chunk_duration):
    """Duplicate, out-of-range, aur loop wale segments ko saaf karta hai."""
    cleaned = []
    seen_texts = set()
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        norm = re.sub(r"\s+", " ", text.lower()).strip()
        if norm in seen_texts:
            continue
        try:
            start = float(seg.get("start", 0.0))
            end = float(seg.get("end", start + 2.0))
        except (TypeError, ValueError):
            continue

        start = max(0.0, min(start, chunk_duration - 0.2))
        end = max(start + 0.4, min(end, chunk_duration))
        seen_texts.add(norm)
        cleaned.append({"start": start, "end": end, "text": text})

    cleaned.sort(key=lambda x: x["start"])
    return cleaned


def translate_chunk_with_timestamps(wav_path, chunk_duration):
    """Gemini se EXACT start & end second ke saath har dialogue JSON mein lata hai."""
    if chunk_duration < 1.0:
        return []
    with open(wav_path, "rb") as f:
        audio_b64 = base64.b64encode(f.read()).decode("utf-8")

    lang_name = "English" if TARGET_LANG == "en" else "Hindi"
    prompt = f"""
Listen carefully to this {chunk_duration:.1f}-second audio clip from a 3D donghua video.
Translate ONLY the spoken dialogue into concise, natural {lang_name} WITH EXACT TIMESTAMPS so each line plays at the exact second the speaker talks.

Return STRICT JSON array ONLY (no markdown fences, no notes):
[
  {{"start": 1.2, "end": 4.5, "text": "Short spoken line matching that exact moment"}},
  {{"start": 8.0, "end": 11.2, "text": "Next spoken line"}}
]

RULES:
- "start" and "end" are seconds relative to this clip (0.0 to {chunk_duration:.1f}).
- Keep each translated line SHORT so it finishes naturally between "start" and "end".
- Do NOT fill silences, music, or pauses. If nobody speaks during 5.0-9.0s, leave that gap empty!
- Do NOT repeat any sentence or phrase.
- If there is NO speech at all (only music/SFX/silence), return [].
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
    raw = call_gemini_rest(parts, timeout=180).strip()
    if not raw:
        return []
    raw = re.sub(r"^```json\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return clean_segments(data, chunk_duration)
    except Exception:
        # Agar JSON parse fail ho to brackets ke andar se nikalne ki koshish
        m = re.search(r"\[.*\]", raw, flags=re.DOTALL)
        if m:
            try:
                data = json.loads(m.group(0))
                if isinstance(data, list):
                    return clean_segments(data, chunk_duration)
            except Exception:
                pass
    print("[Timestamp Warning] JSON parse failed, skipping chunk.")
    return []


def generate_metadata_with_gemini(part_num, total_parts, sample_script):
    lang_name = "English" if TARGET_LANG == "en" else "Hindi"
    part_label = f"Part {part_num}/{total_parts}" if total_parts > 1 else "Full Story"
    prompt = f"""
You are a viral YouTube packaging expert for 3D cultivation donghua recap channels (like HUNG Supreme Evolution).
Based on this excerpt of the dubbed {lang_name} script ({part_label}):
---
{sample_script[:2500]}
---
Return STRICT JSON only (no markdown fences) with these exact keys:
{{
  "title": "Catchy viral YouTube title under 95 characters including {part_label if total_parts > 1 else ''}",
  "description": "Engaging SEO description (3-4 short paragraphs) with relevant hashtags at bottom",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6", "tag7", "tag8"],
  "hook": "2-4 WORD PUNCHY THUMBNAIL HOOK IN ALL CAPS (e.g. 10X POWER, DRAGON ASCENT, SSS-RANK)",
  "thumb_prompt": "Ultra detailed 3D Chinese Donghua CGI YouTube thumbnail background matching this exact story. Main hero on the RIGHT side facing slightly left, glowing golden/fire/purple qi aura, dramatic dragon or spiritual beasts or floating talismans behind him, dark smoky space on the LEFT side for big text overlay, Unreal Engine 5 render, sharp face, cinematic lighting, 16:9 widescreen, no text, no letters, no watermark"
}}
"""
    try:
        raw = call_gemini_rest([{"text": prompt}], timeout=90).strip()
        if not raw:
            raise ValueError("Empty metadata response")
        raw = re.sub(r"^```json\s*|\s*```$", "", raw, flags=re.IGNORECASE).strip()
        return json.loads(raw)
    except Exception as e:
        print(f"[Metadata Warning] Using fallback metadata: {e}")
        return {
            "title": f"Epic Cultivation Story Dubbed ({part_label})" if total_parts > 1 else "Epic Cultivation Story Full Dubbed",
            "description": "Full dubbed cultivation donghua story. Subscribe for more epic parts!\n#donghua #cultivation #anime",
            "tags": ["donghua", "cultivation", "story", "explained", "dubbed"],
            "hook": "10X POWER",
            "thumb_prompt": "Ultra detailed 3D Chinese Donghua CGI male cultivator hero on the right side with glowing golden dragon aura and floating talismans, dark fiery atmosphere on the left side for text, Unreal Engine 5 render, 8k cinematic lighting, no text, no watermark"
        }


def generate_ai_thumbnail_bg(prompt, out_path):
    if not (CF_ACCOUNT_ID and CF_API_TOKEN and prompt):
        return False
    url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    headers = {
        "Authorization": f"Bearer {CF_API_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {"prompt": prompt, "steps": 6}
    for attempt in range(3):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=90)
            if r.status_code == 200:
                img_b64 = r.json().get("result", {}).get("image")
                if img_b64:
                    with open(out_path, "wb") as f:
                        f.write(base64.b64decode(img_b64))
                    print("AI Donghua thumbnail background generated successfully!")
                    return True
            print(f"[Thumb AI Warning] Cloudflare ({r.status_code}), attempt {attempt+1}/3")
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
        print("[Thumb Warning] Using video frame fallback.")
        frame_jpg = out_jpg + ".frame.jpg"
        dur = get_duration(video_path)
        seek_t = min(max(dur * 0.2, 5.0), max(dur - 5.0, 0.0))
        run_cmd([
            "ffmpeg", "-y", "-ss", str(seek_t), "-i", video_path,
            "-frames:v", "1", "-q:v", "2", frame_jpg
        ])
        img = Image.open(frame_jpg).convert("RGB").resize((1280, 720))
        if os.path.exists(frame_jpg):
            os.remove(frame_jpg)

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    for x in range(0, 620):
        alpha = int(170 * (1 - x / 620.0))
        odraw.line([(x, 0), (x, 720)], fill=(0, 0, 0, alpha))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img)

    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    words = (hook_text or "10X POWER").upper().strip().split()
    if len(words) >= 3:
        lines = [" ".join(words[:len(words)//2]), " ".join(words[len(words)//2:])]
    elif len(words) == 2:
        lines = [words[0], words[1]]
    else:
        lines = [words[0]] if words else ["10X POWER"]

    font_size = 115 if len(lines) == 2 else 125
    font = ImageFont.truetype(font_path, font_size) if os.path.exists(font_path) else ImageFont.load_default()

    start_y = 200 if len(lines) == 2 else 280
    colors = [(255, 230, 0), (255, 255, 255)]
    for idx, ln in enumerate(lines):
        y = start_y + idx * (font_size + 18)
        x = 55
        draw.text((x + 6, y + 6), ln, font=font, fill=(0, 0, 0), stroke_width=8, stroke_fill=(0, 0, 0))
        draw.text((x, y), ln, font=font, fill=colors[idx % 2], stroke_width=6, stroke_fill=(0, 0, 0))

    img.save(out_jpg, "JPEG", quality=94)
    if os.path.exists(bg_path):
        os.remove(bg_path)


def clean_tts_text(text):
    if not text:
        return ""
    if TARGET_LANG == "en":
        cleaned = re.sub(r"[^a-zA-Z0-9.,!?'\"\-\s]", " ", text)
    else:
        cleaned = re.sub(r"[^\u0900-\u097Fa-zA-Z0-9.,!?'\"\-\s]", " ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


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


def synthesize_timestamped_chunk(segments, target_dur, out_wav, temp_dir, chunk_idx):
    """Har dialogue ko theek uske start second par adelay se place karta hai."""
    if not segments or target_dur < 1.0:
        make_silence(target_dur, out_wav)
        return

    seg_files = []
    for j, seg in enumerate(segments):
        raw_mp3 = os.path.join(temp_dir, f"c{chunk_idx}_s{j}.mp3")
        fitted_wav = os.path.join(temp_dir, f"c{chunk_idx}_s{j}.wav")
        ok = asyncio.run(tts_one(seg["text"], raw_mp3))
        if not ok or not os.path.exists(raw_mp3):
            continue

        tts_dur = get_duration(raw_mp3)
        if tts_dur <= 0.1:
            os.remove(raw_mp3)
            continue

        slot_dur = max(0.5, seg["end"] - seg["start"])
        ratio = tts_dur / slot_dur
        if ratio > 1.0:
            atempo = min(ratio, MAX_ATEMPO)
            af = f"atempo={atempo:.4f}"
        else:
            af = "anull"

        run_cmd([
            "ffmpeg", "-y", "-i", raw_mp3,
            "-af", af,
            "-ar", "24000", "-ac", "1",
            fitted_wav
        ])
        os.remove(raw_mp3)
        delay_ms = int(seg["start"] * 1000)
        seg_files.append((fitted_wav, delay_ms))

    if not seg_files:
        make_silence(target_dur, out_wav)
        return

    # Base silence track + har dialogue ko exact delay_ms par mix karna
    inputs = ["-f", "lavfi", "-t", f"{target_dur:.3f}", "-i", "anullsrc=r=24000:cl=mono"]
    filter_parts = []
    mix_labels = ["[0:a]"]

    for idx, (f_path, d_ms) in enumerate(seg_files, start=1):
        inputs.extend(["-i", f_path])
        filter_parts.append(f"[{idx}:a]adelay={d_ms}|{d_ms}[a{idx}]")
        mix_labels.append(f"[a{idx}]")

    n_inputs = len(mix_labels)
    filter_parts.append(
        f"{''.join(mix_labels)}amix=inputs={n_inputs}:duration=first:dropout_transition=0:normalize=0[outa]"
    )
    filter_complex = ";".join(filter_parts)

    run_cmd([
        "ffmpeg", "-y", *inputs,
        "-filter_complex", filter_complex,
        "-map", "[outa]",
        "-t", f"{target_dur:.3f}",
        "-ar", "24000", "-ac", "1",
        out_wav
    ])

    for f_path, _ in seg_files:
        if os.path.exists(f_path):
            os.remove(f_path)


def create_card_clip(title_text, sub_text, voice_text, width, height, out_mp4):
    card_img = out_mp4 + ".png"
    voice_mp3 = out_mp4 + ".mp3"
    img = Image.new("RGB", (width, height), (12, 12, 18))
    draw = ImageDraw.Draw(img)

    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    f_big = ImageFont.truetype(font_path, max(36, int(height * 0.08))) if os.path.exists(font_path) else ImageFont.load_default()
    f_sub = ImageFont.truetype(font_path, max(24, int(height * 0.048))) if os.path.exists(font_path) else ImageFont.load_default()

    bbox1 = draw.textbbox((0, 0), title_text, font=f_big)
    tw1 = bbox1[2] - bbox1[0]
    draw.text(((width - tw1) // 2, int(height * 0.34)), title_text, font=f_big, fill=(255, 220, 0))

    y = int(height * 0.50)
    for ln in sub_text.splitlines():
        bbox2 = draw.textbbox((0, 0), ln, font=f_sub)
        tw2, th2 = bbox2[2] - bbox2[0], bbox2[3] - bbox2[1]
        draw.text(((width - tw2) // 2, y), ln, font=f_sub, fill=(255, 255, 255))
        y += th2 + 16

    img.save(card_img, "PNG")

    ok = asyncio.run(tts_one(voice_text, voice_mp3))
    if ok and os.path.exists(voice_mp3):
        dur = max(3.5, get_duration(voice_mp3) + 0.5)
        run_cmd([
            "ffmpeg", "-y",
            "-loop", "1", "-t", f"{dur:.3f}", "-i", card_img,
            "-i", voice_mp3,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
            "-shortest", out_mp4
        ])
    else:
        run_cmd([
            "ffmpeg", "-y",
            "-loop", "1", "-t", "3.5", "-i", card_img,
            "-f", "lavfi", "-t", "3.5", "-i", "anullsrc=r=44100:cl=stereo",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4
        ])

    for f in (card_img, voice_mp3):
        if os.path.exists(f):
            os.remove(f)


def get_video_resolution(video_path):
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", video_path
    ]
    out = run_cmd(cmd).strip()
    w, h = out.split("x")
    return int(w), int(h)


def attach_intro_outro(main_mp4, part_num, total_parts, work_dir, out_final_mp4):
    w, h = get_video_resolution(main_mp4)
    intro_mp4 = os.path.join(work_dir, f"intro_{part_num}.mp4")
    outro_mp4 = os.path.join(work_dir, f"outro_{part_num}.mp4")

    intro_title = "AI DUBBED DISCLAIMER"
    intro_sub = "This video is AI-dubbed in English.\nLike & Subscribe for more episodes!"
    intro_voice = "This video is AI dubbed in English. If you enjoy the story, please like and subscribe to the channel."
    create_card_clip(intro_title, intro_sub, intro_voice, w, h, intro_mp4)

    if part_num < total_parts:
        outro_title = f"PART {part_num + 1} COMING TOMORROW!"
        outro_sub = "Subscribe & turn on notifications\nso you don't miss the next part!"
        outro_voice = f"Part {part_num + 1} is coming tomorrow. Subscribe and turn on the bell icon so you do not miss it."
    else:
        outro_title = "THANK YOU FOR WATCHING!"
        outro_sub = "Like & Subscribe for more\nepic cultivation stories!"
        outro_voice = "Thank you for watching. Please like and subscribe for more epic stories."
    create_card_clip(outro_title, outro_sub, outro_voice, w, h, outro_mp4)

    run_cmd([
        "ffmpeg", "-y",
        "-i", intro_mp4,
        "-i", main_mp4,
        "-i", outro_mp4,
        "-filter_complex",
        "[0:v]setsar=1[v0];[1:v]setsar=1[v1];[2:v]setsar=1[v2];"
        "[0:a]aresample=44100,aformat=channel_layouts=stereo[a0];"
        "[1:a]aresample=44100,aformat=channel_layouts=stereo[a1];"
        "[2:a]aresample=44100,aformat=channel_layouts=stereo[a2];"
        "[v0][a0][v1][a1][v2][a2]concat=n=3:v=1:a=1[outv][outa]",
        "-map", "[outv]", "-map", "[outa]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        out_final_mp4
    ])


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
    temp_dir = os.path.join(part_dir, "tmp_segs")
    os.makedirs(temp_dir, exist_ok=True)
    total_dur = get_duration(part_mp4)
    num_chunks = math.ceil(total_dur / CHUNK_SEC)
    print(f"=== START PART {part_num}/{total_parts} ({total_dur/60:.1f} min, {num_chunks} chunks of {CHUNK_SEC}s TIMESTAMP SYNC) ===")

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

        segments = translate_chunk_with_timestamps(orig_wav, c_dur)
        if segments and len(" ".join(sample_scripts)) < 2500:
            sample_scripts.extend([s["text"] for s in segments])

        synthesize_timestamped_chunk(segments, c_dur, dub_wav, temp_dir, i)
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

    main_dub_mp4 = os.path.join(part_dir, f"main_part_{part_num}.mp4")
    run_cmd([
        "ffmpeg", "-y",
        "-i", part_mp4,
        "-i", merged_audio,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", main_dub_mp4
    ])

    final_mp4 = os.path.join(part_dir, f"final_part_{part_num}.mp4")
    print(f"Adding Intro (AI Disclaimer + Like/Sub) & Outro (Part {part_num + 1} Tomorrow)...")
    attach_intro_outro(main_dub_mp4, part_num, total_parts, part_dir, final_mp4)

    meta = generate_metadata_with_gemini(part_num, total_parts, " ".join(sample_scripts))
    thumb_jpg = os.path.join(part_dir, f"thumb_{part_num}.jpg")
    make_thumbnail(main_dub_mp4, meta.get("hook", "10X POWER"), meta.get("thumb_prompt", ""), thumb_jpg)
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

