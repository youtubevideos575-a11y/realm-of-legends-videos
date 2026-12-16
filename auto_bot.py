
import os
import re
import json
import math
import time
import random
import asyncio
import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import edge_tts
from moviepy.editor import VideoClip, AudioFileClip
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload
from googleapiclient.errors import HttpError

# ==========================================
# 1. CONFIGURATION & ENVIRONMENT VARIABLES
# ==========================================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
TOKEN_JSON_STR = os.environ.get("TOKEN_JSON_2", "").strip()
PROGRESS_FILE = Path("progress.json")
OUTPUT_VIDEO = "evening_episode.mp4"
TEMP_AUDIO = "narration.mp3"

CHANNEL_TITLE = "Realm of Legends"
VOICE_NAME = "hi-IN-MadhurNeural"  # Deep male Hindi storytelling voice


def sanitize_youtube_text(text: str, max_len: int, fallback: str = "") -> str:
    """Removes invalid YouTube characters (<, >, control chars) and enforces length."""
    if not text:
        return fallback
    # Remove angle brackets and null/control characters
    cleaned = text.replace("<", "").replace(">", "")
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3].rsplit(" ", 1)[0] + "..."
    return cleaned if cleaned else fallback


def sanitize_tags(tags_list) -> list:
    """Cleans tags so total character count stays safely under YouTube's 500-char limit."""
    clean_list = []
    total_chars = 0
    for tag in tags_list or []:
        t = sanitize_youtube_text(str(tag), 40).replace(",", "").strip()
        if not t or t.lower() in [x.lower() for x in clean_list]:
            continue
        if total_chars + len(t) + 1 > 420:
            break
        clean_list.append(t)
        total_chars += len(t) + 1
    return clean_list or ["Realm of Legends", "Hindi Story", "Fantasy", "Anime Story"]


# ==========================================
# 2. PROGRESS TRACKING (NON-REPEATING STORY)
# ==========================================
def load_progress() -> dict:
    if PROGRESS_FILE.exists():
        try:
            with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception as e:
            print(f"Warning reading progress.json: {e}")
    return {
        "episode": 1,
        "series_title": "सप्तलोक के योद्धा (Warriors of the Seven Realms)",
        "protagonist": "आर्यन (Aryan)",
        "summary_so_far": "एक साधारण गाँव का युवक आर्यन, जिसके भीतर प्राचीन अग्नि-अस्त्र की सोई हुई शक्ति जागने वाली है।",
        "used_titles": [],
    }


def save_progress(progress: dict):
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(progress, f, ensure_ascii=False, indent=2)


# ==========================================
# 3. GEMINI STORY & METADATA GENERATION
# ==========================================
def generate_episode_script(progress: dict) -> dict:
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is missing in GitHub Secrets!")

    client = genai.Client(api_key=GEMINI_API_KEY)
    ep_num = progress.get("episode", 1)
    series_title = progress.get("series_title", "Realm of Legends")
    summary_so_far = progress.get("summary_so_far", "")
    used_titles = progress.get("used_titles", [])[-15:]

    prompt = f"""
You are a master Hindi fantasy/cultivation/anime storyteller for the YouTube channel "{CHANNEL_TITLE}".
Write Episode {ep_num} of the ongoing epic series "{series_title}".

Story summary so far:
{summary_so_far}

Previously used episode titles (DO NOT repeat these):
{json.dumps(used_titles, ensure_ascii=False)}

Requirements:
1. Language: Natural, gripping spoken Hindi (Devanagari script) suitable for dramatic voiceover narration. No English words mixed into the narration script.
2. Length: Around 550 to 700 words (approx 4 to 5 minutes of dramatic narration).
3. Structure:
   - Strong hook in the first 2 sentences.
   - Rising action, martial/magical battle or mystery, emotional stakes, and a cliffhanger ending for Episode {ep_num + 1}.
4. Strictly DO NOT use '<' or '>' symbols anywhere in title, description, or script.
5. Return ONLY valid JSON with these exact keys:
{{
  "youtube_title": "Catchy Hindi + Hinglish title with Episode {ep_num} (max 85 chars, no < or >)",
  "youtube_description": "Engaging 2-paragraph Hindi/English summary + hashtags (max 1500 chars, no < or >)",
  "tags": ["Realm of Legends", "Hindi Kahani", "Fantasy Story", "Episode {ep_num}"],
  "narration_script": "Full Hindi narration text in Devanagari only, clean paragraphs.",
  "scene_mood": "fire" or "mystic" or "storm" or "gold",
  "updated_summary": "Updated 3-4 sentence summary including events of Episode {ep_num} for the next episode."
}}
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.85,
        ),
    )

    raw_text = response.text.strip()
    data = json.loads(raw_text)
    return data


# ==========================================
# 4. HINDI VOICEOVER GENERATION (EDGE-TTS)
# ==========================================
async def _synthesize_tts(text: str, out_path: str):
    communicate = edge_tts.Communicate(text, VOICE_NAME, rate="-4%", pitch="-2Hz")
    await communicate.save(out_path)


def create_voiceover(script_text: str, out_path: str) -> float:
    clean_speech = re.sub(r"[#*`_<>]", "", script_text).strip()
    asyncio.run(_synthesize_tts(clean_speech, out_path))
    audio = AudioFileClip(out_path)
    duration = audio.duration
    audio.close()
    return duration


# ==========================================
# 5. DYNAMIC ANIME-STYLE BACKGROUND RENDERER
# ==========================================
MOOD_PALETTES = {
    "fire": ((18, 6, 12), (120, 28, 14), (255, 145, 45)),
    "mystic": ((10, 12, 34), (42, 24, 98), (110, 195, 255)),
    "storm": ((8, 16, 24), (24, 58, 78), (140, 225, 245)),
    "gold": ((22, 16, 6), (96, 68, 16), (255, 215, 95)),
}


def build_base_artwork(width: int, height: int, mood: str, ep_num: int) -> np.ndarray:
    c1, c2, accent = MOOD_PALETTES.get(mood, MOOD_PALETTES["mystic"])
    y = np.linspace(0, 1, height)[:, None]
    x = np.linspace(0, 1, width)[None, :]

    # Smooth radial + vertical gradient
    dist = np.sqrt((x - 0.5) ** 2 + (y - 0.42) ** 2)
    blend = np.clip(1.0 - dist * 1.35, 0, 1)

    img_arr = np.zeros((height, width, 3), dtype=np.float32)
    for ch in range(3):
        base_grad = c1[ch] * (1 - y) + c2[ch] * y
        img_arr[:, :, ch] = base_grad * (1 - 0.55 * blend) + accent[ch] * (0.45 * blend)

    img = Image.fromarray(np.clip(img_arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img, "RGBA")

    # Energy aura rings & floating embers/orbs (deterministic per episode)
    rng = random.Random(ep_num * 101)
    cx, cy = width // 2, int(height * 0.44)
    for r in range(140, 520, 75):
        alpha = max(12, 48 - r // 14)
        draw.ellipse(
            [cx - r, cy - r, cx + r, cy + r],
            outline=(accent[0], accent[1], accent[2], alpha),
            width=3,
        )

    for _ in range(95):
        px = rng.randint(40, width - 40)
        py = rng.randint(40, height - 40)
        pr = rng.randint(2, 7)
        pa = rng.randint(50, 170)
        draw.ellipse(
            [px - pr, py - pr, px + pr, py + pr],
            fill=(accent[0], accent[1], accent[2], pa),
        )

    img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
    return np.array(img, dtype=np.uint8)


def render_video(audio_path: str, video_path: str, mood: str, ep_num: int):
    W, H = 1280, 720
    # Slightly oversized canvas for smooth slow zoom/pan motion
    CW, CH = 1408, 792
    canvas = build_base_artwork(CW, CH, mood, ep_num)

    audio = AudioFileClip(audio_path)
    duration = audio.duration

    # Precompute particle positions for gentle floating motion
    rng = random.Random(ep_num * 777)
    particles = [
        (
            rng.uniform(0, W),
            rng.uniform(0, H),
            rng.uniform(12, 34),
            rng.uniform(0, 2 * math.pi),
            rng.randint(2, 4),
        )
        for _ in range(40)
    ]
    accent = MOOD_PALETTES.get(mood, MOOD_PALETTES["mystic"])[2]

    def make_frame(t):
        progress_ratio = t / max(duration, 0.1)
        # Slow cinematic zoom-in + subtle drift
        zoom = 1.0 + 0.08 * math.sin(progress_ratio * math.pi)
        crop_w = int(W / zoom)
        crop_h = int(H / zoom)
        max_x = CW - crop_w
        max_y = CH - crop_h
        x0 = int(max_x * (0.5 + 0.35 * math.sin(t * 0.15)))
        y0 = int(max_y * (0.5 + 0.35 * math.cos(t * 0.12)))

        cropped = canvas[y0 : y0 + crop_h, x0 : x0 + crop_w]
        frame_img = Image.fromarray(cropped).resize((W, H), Image.BILINEAR)
        draw = ImageDraw.Draw(frame_img, "RGBA")

        for px, py, speed, phase, rad in particles:
            ny = (py - t * speed) % H
            nx = (px + math.sin(t * 0.8 + phase) * 18) % W
            draw.ellipse(
                [nx - rad, ny - rad, nx + rad, ny + rad],
                fill=(accent[0], accent[1], accent[2], 140),
            )

        return np.array(frame_img)

    clip = VideoClip(make_frame, duration=duration).set_audio(audio)
    clip.write_videofile(
        video_path,
        fps=24,
        codec="libx264",
        audio_codec="aac",
        preset="veryfast",
        threads=4,
        logger="bar",
    )
    clip.close()
    audio.close()


# ==========================================
# 6. YOUTUBE UPLOAD WITH SAFE METADATA
# ==========================================
def get_youtube_service():
    if not TOKEN_JSON_STR:
        raise ValueError("TOKEN_JSON_2 is missing in GitHub Secrets!")
    token_data = json.loads(TOKEN_JSON_STR)
    creds = Credentials.from_authorized_user_info(token_data)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
    return build("youtube", "v3", credentials=creds)


def upload_to_youtube(video_path: str, title: str, description: str, tags: list) -> str:
    youtube = get_youtube_service()

    safe_title = sanitize_youtube_text(
        title, max_len=95, fallback="Realm of Legends - New Episode"
    )
    safe_description = sanitize_youtube_text(
        description,
        max_len=4800,
        fallback="Realm of Legends Hindi Fantasy Story Series.",
    )
    safe_tags = sanitize_tags(tags)

    print(f"Uploading Title ({len(safe_title)} chars): {safe_title}")
    print(f"Uploading Description ({len(safe_description)} chars)")

    body = {
        "snippet": {
            "title": safe_title,
            "description": safe_description,
            "tags": safe_tags,
            "categoryId": "24",  # Entertainment
            "defaultLanguage": "hi",
            "defaultAudioLanguage": "hi",
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(video_path, chunksize=4 * 1024 * 1024, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            print(f"Upload progress: {int(status.progress() * 100)}%")

    video_id = response.get("id")
    print(f"SUCCESS! Video uploaded: https://youtu.be/{video_id}")
    return video_id


# ==========================================
# 7. MAIN PIPELINE
# ==========================================
def main():
    progress = load_progress()
    ep_num = progress.get("episode", 1)
    print(f"=== Starting Generation for Episode {ep_num} ===")

    story_data = generate_episode_script(progress)
    title = story_data.get("youtube_title", f"Realm of Legends | Episode {ep_num}")
    description = story_data.get("youtube_description", "")
    tags = story_data.get("tags", [])
    script = story_data.get("narration_script", "")
    mood = story_data.get("scene_mood", "mystic")

    if not script:
        raise ValueError("Gemini returned empty narration script.")

    print("Generating Hindi voiceover...")
    dur = create_voiceover(script, TEMP_AUDIO)
    print(f"Audio ready ({dur:.1f}s). Rendering video...")

    render_video(TEMP_AUDIO, OUTPUT_VIDEO, mood, ep_num)
    print(f"Video ready: {OUTPUT_VIDEO}")

    try:
        upload_to_youtube(OUTPUT_VIDEO, title, description, tags)
    except HttpError as e:
        print(f"YouTube API Error: {e}")
        raise

    # Update progress only after successful upload
    used_titles = progress.get("used_titles", [])
    used_titles.append(title)
    progress["episode"] = ep_num + 1
    progress["summary_so_far"] = story_data.get(
        "updated_summary", progress.get("summary_so_far", "")
    )
    progress["used_titles"] = used_titles[-30:]
    save_progress(progress)
    print(f"Updated progress.json to Episode {ep_num + 1}")


if __name__ == "__main__":
    main()
