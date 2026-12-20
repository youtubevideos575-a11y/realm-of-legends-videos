import asyncio
import json
import math
import os
import re
import subprocess
from io import BytesIO

import edge_tts
import gdown
import google.generativeai as genai
import requests
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from PIL import Image, ImageDraw, ImageFont

# ================= SETTINGS =================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
TOKEN_JSON_STR = os.environ.get("TOKEN_JSON_2", "").strip()

DRIVE_URL = os.environ.get("INPUT", "").strip()
LANGUAGE = os.environ.get("LANGUAGE", "en").strip().lower()  # "en" ya "hi"

PART_SEC = 3600        # 1 ghanta (3600s) per YouTube upload part
CHUNK_SEC = 180        # 3 minute chunk dubbing ke liye
MAX_PARALLEL_TTS = 5   # Ek saath 5 edge-tts lines (3-4x fast)
MAX_ATEMPO = 1.35      # Sync drift rokne ke liye speed limit

VOICE_NAME = "AndrewMultilingualNeural" if LANGUAGE == "en" else "MadhurNeural"

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)


# ================= HELPERS =================
def run_cmd(cmd):
    subprocess.run(cmd, check=True)


def get_duration(file_path):
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", file_path
    ]
    out = subprocess.check_output(cmd).decode().strip()
    return float(out) if out else 0.0


def extract_drive_id(url):
    m = re.search(r"/d/([a-zA-Z0-9_-]+)", url)
    if m:
        return m.group(1)
    m = re.search(r"id=([a-zA-Z0-9_-]+)", url)
    return m.group(1) if m else url


def download_from_drive(url, out_path="input_full.mp4"):
    fid = extract_drive_id(url)
    gdown.download(id=fid, output=out_path, quiet=False)
    return out_path


def detect_season_from_text(text):
    m = re.search(r"(season\s*\d+|s\d+)", text, re.IGNORECASE)
    return m.group(1).title() if m else "Season 1"


# ================= GEMINI TRANSCRIBE & TRANSLATE =================
def translate_chunk_with_gemini(audio_wav, chunk_dur):
    lang_label = (
        "natural simple English"
        if LANGUAGE == "en"
        else "simple everyday spoken Hindi (natural Devanagari)"
    )
    prompt = f"""
Listen to this {chunk_dur:.1f}s audio clip carefully.
Return ONLY a valid JSON array of spoken dialogues with accurate start and end timestamps in seconds (0 to {chunk_dur:.1f}).
Translate every dialogue into {lang_label}. Keep translations concise so they fit the spoken duration.
Format strictly like:
[{{"start": 1.2, "end": 4.0, "text": "..."}}]
If no speech, return [].
"""
    uploaded = genai.upload_file(audio_wav)
    try:
        model = genai.GenerativeModel("gemini-2.5-flash")
        resp = model.generate_content([prompt, uploaded])
        raw = resp.text.strip()
        raw = re.sub(r"^```json\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
        data = json.loads(raw)
        return data if isinstance(data, list) else []
    except Exception as e:
        print(f"Gemini error: {e}")
        return []
    finally:
        try:
            genai.delete_file(uploaded.name)
        except Exception:
            pass


# ================= AUTO VIRAL SEO + THUMBNAIL HOOK =================
def generate_viral_metadata(sample_dialogues, season_label, part_num, total_parts, lang_tag):
    joined = "\n".join(sample_dialogues[:120])[:6000]
    prompt = f"""
Based on these translated dialogues from a cultivation donghua/manhua recap ({season_label}, Part {part_num}/{total_parts}, {lang_tag}):
---
{joined}
---
Return ONLY valid JSON with these exact keys:
{{
  "title": "Catchy curiosity-driven YouTube title under 75 chars (no part label needed, I will add it)",
  "hook_top": "1-2 short punchy uppercase words for thumbnail top line (e.g. GOLD, CHEAT, DRAGON)",
  "hook_bottom": "1-2 short punchy uppercase words for thumbnail bottom line (e.g. SYSTEM, ASCENDS, AWAKENS)",
  "thumb_scene": "Vivid 1-sentence 3D donghua fantasy art scene matching this exact part, no text, no watermark",
  "description_hook": "3-4 engaging sentences summarizing what happens in this part without spoiling the ending",
  "tags": ["10 to 12 relevant YouTube search tags"]
}}
"""
    fallback = {
        "title": f"He Awakens a Forbidden Cheat System in a Brutal Cultivation World!",
        "hook_top": "CHEAT",
        "hook_bottom": "SYSTEM",
        "thumb_scene": "cinematic 3D donghua fantasy art, powerful young cultivator holding glowing golden sword, giant fiery dragon aura behind him, dark dramatic sky",
        "description_hook": f"In {season_label} Part {part_num}, the battle for survival intensifies as hidden secrets and deadly enemies emerge!",
        "tags": ["Donghua", "Manhua", "Anime Recap", lang_tag, "Cultivation Donghua", "System Manhwa"],
    }
    try:
        model = genai.GenerativeModel("gemini-2.5-flash")
        resp = model.generate_content(prompt)
        raw = resp.text.strip()
        raw = re.sub(r"^```json\s*|\s*```$", "", raw, flags=re.MULTILINE).strip()
        meta = json.loads(raw)
        for k, v in fallback.items():
            if not meta.get(k):
                meta[k] = v
        return meta
    except Exception as e:
        print(f"Metadata error, using fallback: {e}")
        return fallback


# ================= PARALLEL EDGE-TTS =================
async def _tts_one(idx, text, out_mp3, sem):
    async with sem:
        for attempt in range(3):
            try:
                comm = edge_tts.Communicate(text, VOICE_NAME)
                await comm.save(out_mp3)
                return idx, out_mp3
            except Exception as e:
                print(f"TTS retry {attempt + 1} line {idx}: {e}")
                await asyncio.sleep(1.0 * (attempt + 1))
        return idx, None


async def generate_tts_batch(lines, work_dir):
    sem = asyncio.Semaphore(MAX_PARALLEL_TTS)
    tasks = []
    for i, item in enumerate(lines):
        txt = (item.get("text") or "").strip()
        if not txt:
            continue
        out_mp3 = os.path.join(work_dir, f"tts_{i}.mp3")
        tasks.append(_tts_one(i, txt, out_mp3, sem))
    results = await asyncio.gather(*tasks)
    return {idx: path for idx, path in results if path and os.path.exists(path)}


# ================= SYNCED CHUNK BUILDER =================
def build_synced_chunk_audio(chunk_wav, chunk_dur, lines, work_dir, out_wav):
    tts_map = asyncio.run(generate_tts_batch(lines, work_dir))

    base_wav = os.path.join(work_dir, "base_silence.wav")
    run_cmd([
        "ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=24000:cl=mono",
        "-t", f"{chunk_dur:.3f}", base_wav
    ])

    inputs = ["-i", base_wav]
    filters = []
    mix_labels = ["[0:a]"]
    input_idx = 1

    for i, item in enumerate(lines):
        mp3_path = tts_map.get(i)
        if not mp3_path:
            continue
        start_s = max(0.0, float(item.get("start", 0.0)))
        end_s = min(chunk_dur, float(item.get("end", start_s + 2.0)))
        slot_len = max(0.5, end_s - start_s)

        raw_dur = get_duration(mp3_path)
        if raw_dur <= 0.05:
            continue

        tempo = 1.0
        if raw_dur > slot_len:
            tempo = min(MAX_ATEMPO, raw_dur / slot_len)

        delay_ms = int(round(start_s * 1000))
        inputs.extend(["-i", mp3_path])
        filters.append(
            f"[{input_idx}:a]atempo={tempo:.3f},aresample=async=1,adelay={delay_ms}|{delay_ms}[a{input_idx}]"
        )
        mix_labels.append(f"[a{input_idx}]")
        input_idx += 1

    if len(mix_labels) == 1:
        run_cmd(["ffmpeg", "-y", "-i", base_wav, "-t", f"{chunk_dur:.3f}", out_wav])
        return

    filter_str = (
        ";".join(filters)
        + f";{''.join(mix_labels)}amix=inputs={len(mix_labels)}:normalize=0,alimiter=limit=0.95[outa]"
    )
    run_cmd([
        "ffmpeg", "-y", *inputs,
        "-filter_complex", filter_str,
        "-map", "[outa]",
        "-t", f"{chunk_dur:.3f}",
        "-ar", "24000", "-ac", "1",
        out_wav
    ])


# ================= PRO AI THUMBNAIL (HUNG STYLE) =================
def _load_bold_font(size):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def make_thumbnail(scene_prompt, hook_top, hook_bottom, season_label, part_num, out_jpg):
    full_prompt = (
        f"{scene_prompt}, ultra detailed, vibrant dramatic lighting, sharp focus, "
        f"no text, no letters, no watermark, no subtitles, {season_label} Part {part_num}"
    )
    url = (
        f"https://image.pollinations.ai/prompt/{requests.utils.quote(full_prompt)}"
        f"?width=1280&height=720&nologo=true&model=flux"
    )

    img = None
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=45)
            if r.status_code == 200 and len(r.content) > 15000:
                img = Image.open(BytesIO(r.content)).convert("RGBA").resize((1280, 720))
                break
        except Exception as e:
            print(f"Thumbnail retry {attempt + 1}: {e}")

    if img is None:
        return None

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    for x in range(0, 650):
        alpha = int(185 * (1 - x / 650))
        odraw.line([(x, 0), (x, 720)], fill=(0, 0, 0, alpha))
    img = Image.alpha_composite(img, overlay)

    draw = ImageDraw.Draw(img)
    font_big = _load_bold_font(96)
    font_sub = _load_bold_font(54)

    draw.text(
        (55, 210), hook_top.upper()[:14],
        font=font_big, fill=(255, 220, 0, 255),
        stroke_width=8, stroke_fill=(0, 0, 0, 255)
    )
    draw.text(
        (55, 325), hook_bottom.upper()[:14],
        font=font_big, fill=(255, 255, 255, 255),
        stroke_width=8, stroke_fill=(0, 0, 0, 255)
    )
    draw.text(
        (55, 455), f"PART {part_num}",
        font=font_sub, fill=(255, 90, 40, 255),
        stroke_width=6, stroke_fill=(0, 0, 0, 255)
    )

    img.convert("RGB").save(out_jpg, "JPEG", quality=95)
    return out_jpg


# ================= YOUTUBE UPLOAD =================
def get_youtube_service():
    creds_info = json.loads(TOKEN_JSON_STR)
    creds = Credentials.from_authorized_user_info(creds_info)
    return build("youtube", "v3", credentials=creds)


def upload_private_part(youtube, video_path, title, description, tags, thumb_path=None):
    body = {
        "snippet": {
            "title": title[:100],
            "description": description[:5000],
            "tags": tags[:15],
            "categoryId": "24",
        },
        "status": {
            "privacyStatus": "private",
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(video_path, chunksize=-1, resumable=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = req.execute()
    vid_id = resp["id"]
    print(f"Uploaded PRIVATE: https://youtu.be/{vid_id}")

    if thumb_path and os.path.exists(thumb_path):
        try:
            youtube.thumbnails().set(
                videoId=vid_id, media_body=MediaFileUpload(thumb_path)
            ).execute()
            print("Thumbnail uploaded successfully!")
        except Exception as e:
            print(f"Thumb upload skipped: {e}")
    return vid_id


# ================= MAIN PIPELINE =================
def process_one_part(part_video, part_num, total_parts, season_label, youtube):
    part_dur = get_duration(part_video)
    num_chunks = math.ceil(part_dur / CHUNK_SEC)
    chunk_wavs = []
    collected_lines = []

    print(f"\n=== START PART {part_num}/{total_parts} ({part_dur/60:.1f} min, {num_chunks} chunks) ===")

    for c in range(num_chunks):
        c_start = c * CHUNK_SEC
        c_dur = min(CHUNK_SEC, part_dur - c_start)
        work_dir = f"work_p{part_num}_c{c}"
        os.makedirs(work_dir, exist_ok=True)

        orig_wav = os.path.join(work_dir, "orig.wav")
        dub_wav = os.path.join(work_dir, "dub.wav")

        run_cmd([
            "ffmpeg", "-y", "-ss", f"{c_start:.3f}", "-t", f"{c_dur:.3f}",
            "-i", part_video, "-vn", "-ar", "16000", "-ac", "1", orig_wav
        ])

        print(f"Part {part_num} | Chunk {c+1}/{num_chunks} [{c_start:.0f}s - {c_start+c_dur:.0f}s]")
        lines = translate_chunk_with_gemini(orig_wav, c_dur)
        for item in lines:
            t = (item.get("text") or "").strip()
            if t:
                collected_lines.append(t)

        build_synced_chunk_audio(orig_wav, c_dur, lines, work_dir, dub_wav)
        chunk_wavs.append(dub_wav)

    concat_txt = f"concat_p{part_num}.txt"
    with open(concat_txt, "w") as f:
        for w in chunk_wavs:
            f.write(f"file '{os.path.abspath(w)}'\n")

    final_dub_wav = f"dub_part_{part_num}.wav"
    run_cmd(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt, "-c", "copy", final_dub_wav])

    final_part_mp4 = f"final_part_{part_num}.mp4"
    run_cmd([
        "ffmpeg", "-y", "-i", part_video, "-i", final_dub_wav,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
        "-shortest", final_part_mp4
    ])

    lang_tag = "English Dub" if LANGUAGE == "en" else "Hindi Dub"
    meta = generate_viral_metadata(collected_lines, season_label, part_num, total_parts, lang_tag)

    title = f"{meta['title']} | {season_label} Part {part_num} ({lang_tag})"
    desc = (
        f"{meta['description_hook']}\n\n"
        f"Watch {season_label} | Part {part_num}/{total_parts} ({lang_tag})\n"
        f"Don't forget to LIKE, COMMENT, and SUBSCRIBE for more epic donghua and manhua recaps!\n\n"
        f"Chapters:\n"
        f"00:00 Story Begins\n"
        f"20:00 Conflict Intensifies\n"
        f"40:00 Major Turning Point\n\n"
        f"#Donghua #ManhwaRecap #AnimeRecap #{lang_tag.replace(' ', '')} #CultivationDonghua #SystemManhwa"
    )
    tags = meta["tags"] + [season_label, f"Part {part_num}", lang_tag]

    thumb_path = make_thumbnail(
        meta["thumb_scene"], meta["hook_top"], meta["hook_bottom"],
        season_label, part_num, f"thumb_p{part_num}.jpg"
    )
    upload_private_part(youtube, final_part_mp4, title, desc, tags, thumb_path)

    for p in [part_video, final_dub_wav, final_part_mp4, concat_txt, thumb_path]:
        if p and os.path.exists(p):
            os.remove(p)
    for c in range(num_chunks):
        subprocess.run(["rm", "-rf", f"work_p{part_num}_c{c}"])


def main():
    if not DRIVE_URL:
        raise ValueError("INPUT (Google Drive URL) khali hai!")

    youtube = get_youtube_service()
    full_video = download_from_drive(DRIVE_URL, "input_full.mp4")
    total_dur = get_duration(full_video)
    season_label = detect_season_from_text(DRIVE_URL)

    num_parts = max(1, math.ceil(total_dur / PART_SEC))
    print(f"Total Duration: {total_dur/3600:.2f} hours -> Splitting into {num_parts} part(s) of 1 hour each.")

    for p in range(num_parts):
        p_start = p * PART_SEC
        p_dur = min(PART_SEC, total_dur - p_start)
        part_mp4 = f"raw_part_{p+1}.mp4"
        run_cmd([
            "ffmpeg", "-y", "-ss", f"{p_start:.3f}", "-t", f"{p_dur:.3f}",
            "-i", full_video, "-c", "copy", part_mp4
        ])
        process_one_part(part_mp4, p + 1, num_parts, season_label, youtube)

    if os.path.exists(full_video):
        os.remove(full_video)


if __name__ == "__main__":
    main()

