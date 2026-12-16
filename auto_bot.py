
import os
import re
import io
import json
import time
import random
import asyncio
import datetime
import requests
import urllib.parse
import edge_tts
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if not hasattr(Image, "ANTIALIAS"):
    Image.ANTIALIAS = Image.Resampling.LANCZOS

from moviepy.editor import (
    ImageClip,
    AudioFileClip,
    CompositeVideoClip,
    CompositeAudioClip,
    concatenate_videoclips,
    concatenate_audioclips,
)
from moviepy.audio.AudioClip import AudioArrayClip
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

PROGRESS_FILE = "progress.json"
WORKFLOW_FILE = ".github/workflows/legends.yml"

WORKFLOW_YAML = """name: Realm of Legends Auto Videos

on:
  schedule:
    - cron: '30 2 * * 1,3,5'
    - cron: '30 7 * * 1,3,5'
    - cron: '30 13 * * 1,3,5'
  workflow_dispatch:
    inputs:
      slot:
        description: 'Run slot by time or choose one (AUTO / morning / afternoon / evening)'
        required: true
        default: 'AUTO'

permissions:
  contents: write

jobs:
  generate-and-publish:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
      - name: Install dependencies
        run: |
          sudo apt-get update && sudo apt-get install -y fonts-noto-core ffmpeg
          pip install --upgrade edge-tts
          pip install moviepy==1.0.3 pillow numpy requests google-api-python-client google-auth-oauthlib
      - name: Generate and Publish Video
        env:
          TOKEN_JSON_2: ${{ secrets.TOKEN_JSON_2 }}
          GEMINI_API_KEY: ${{ secrets.GEMINI_API_KEY }}
          RUN_MODE: ${{ github.event.inputs.slot || 'AUTO' }}
        run: python auto_bot.py
      - name: Save story progress
        run: |
          git config user.name "github-actions[bot]"
          git config user.email "github-actions[bot]@users.noreply.github.com"
          git add progress.json .github/workflows/legends.yml
          git commit -m "Update Realm of Legends schedule and progress" || exit 0
          git push
"""

SLOTS = {
    "morning": {
        "label": "Morning Slot (Manhwa / Martial Arts Mega Saga)",
        "style": "Martial Arts Cultivation and Murim Manhwa style epic long-form saga",
        "default_hero": "young male martial artist with messy black hair, sharp golden eyes, dark blue traditional murim robe, silver katana",
        "voice": "en-US-AndrewNeural",
        "publish_hour_ist": 8,
        "publish_min_ist": 0,
    },
    "afternoon": {
        "label": "Afternoon Slot (100% AI Original Fantasy Mega Saga)",
        "style": "Level-Up System Fantasy and Dungeon Hunter original long-form series",
        "default_hero": "young male dungeon hunter with silver-white hair, glowing cyan eyes, sleek black tactical armor coat, twin daggers",
        "voice": "en-US-AvaNeural",
        "publish_hour_ist": 13,
        "publish_min_ist": 0,
    },
    "evening": {
        "label": "Evening Slot (Web Novel Reincarnation Mega Saga)",
        "style": "Dark Reincarnation and Ancient Magic Web Novel long-form saga",
        "default_hero": "young aristocratic mage with crimson-streaked dark hair, violet glowing eyes, ornate black and gold royal cloak",
        "voice": "en-US-AndrewNeural",
        "publish_hour_ist": 19,
        "publish_min_ist": 0,
    },
}


def detect_slot_by_ist_time():
    ist = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    now_ist = datetime.datetime.now(ist)
    if now_ist.hour < 11:
        return "morning"
    elif now_ist.hour < 16:
        return "afternoon"
    return "evening"


def sanitize_yt_text(text, max_len, fallback=""):
    if not text:
        return fallback
    cleaned = str(text).replace("->", "→").replace("<-", "←")
    cleaned = cleaned.replace("<", "").replace(">", "")
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3].rsplit(" ", 1)[0] + "..."
    return cleaned if cleaned else fallback


def sanitize_yt_tags(tags):
    clean_tags = []
    total_len = 0
    for t in tags or []:
        ct = sanitize_yt_text(t, 45).replace(",", "").strip()
        if not ct or ct.lower() in [x.lower() for x in clean_tags]:
            continue
        if total_len + len(ct) + 1 > 450:
            break
        clean_tags.append(ct)
        total_len += len(ct) + 1
    return clean_tags or ["Realm of Legends", "Anime Story", "Fantasy Web Novel"]


def ensure_workflow_synced():
    try:
        os.makedirs(os.path.dirname(WORKFLOW_FILE), exist_ok=True)
        current = ""
        if os.path.exists(WORKFLOW_FILE):
            with open(WORKFLOW_FILE, "r", encoding="utf-8") as f:
                current = f.read()
        if current.strip() != WORKFLOW_YAML.strip():
            with open(WORKFLOW_FILE, "w", encoding="utf-8") as f:
                f.write(WORKFLOW_YAML)
            print("Workflow schedule synced automatically.")
    except Exception as e:
        print("Workflow sync note:", e)


def load_progress():
    default_state = {
        slot: {
            "series_title": "",
            "hero_appearance": "",
            "season": 1,
            "part": 1,
            "last_summary": "A new journey begins.",
            "used_titles": [],
        }
        for slot in SLOTS
    }
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
                for slot in SLOTS:
                    if slot in saved:
                        default_state[slot].update(saved[slot])
        except Exception as e:
            print("Progress load warning:", e)
    return default_state


def save_progress(state):
    try:
        with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print("Progress save warning:", e)


def parse_token_json(raw_token):
    cleaned = raw_token.strip().replace("youtubein.upload", "youtube.upload")
    try:
        info = json.loads(cleaned, strict=False)
    except Exception:
        sanitized = re.sub(r"[\x00-\x1f\x7f]", "", cleaned)
        info = json.loads(sanitized, strict=False)
    if isinstance(info.get("scopes"), list):
        info["scopes"] = [
            s.replace("youtubein.upload", "youtube.upload") for s in info["scopes"]
        ]
    return info


def verify_youtube_token():
    token_str = os.environ.get("TOKEN_JSON_2", "").strip()
    if not token_str:
        raise RuntimeError("TOKEN_JSON_2 secret is missing in GitHub Secrets!")
    token_info = parse_token_json(token_str)
    creds = Credentials.from_authorized_user_info(token_info)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
    youtube = build("youtube", "v3", credentials=creds)
    ch_res = youtube.channels().list(part="snippet", mine=True).execute()
    items = ch_res.get("items", [])
    if not items:
        raise RuntimeError("Token valid, but no YouTube channel found on this account!")
    ch_title = items[0]["snippet"]["title"]
    print(f"PRE-FLIGHT CHECK PASSED! Connected to YouTube Channel: '{ch_title}'")
    return youtube


def extract_json_object(text):
    cleaned = text.replace("```json", "").replace("```", "").strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned, strict=False)


def call_gemini_json(prompt, api_key, slot_key):
    models = [
        "gemini-3.0-flash",
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash-lite",
    ]
    base = "https://generativelanguage.googleapis.com/v1beta/models"
    if not api_key:
        return None
    for model in models:
        url = f"{base}/{model}:generateContent?key={api_key}"
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        try:
            r = requests.post(url, json=payload, timeout=90)
            res_json = r.json()
            if "candidates" not in res_json:
                print(f"[{slot_key}] {model} error:", res_json)
                time.sleep(3)
                continue
            raw_text = res_json["candidates"][0]["content"]["parts"][0]["text"].strip()
            return extract_json_object(raw_text)
        except Exception as e:
            print(f"[{slot_key}] {model} parse/network error:", e)
            time.sleep(3)
    return None


def get_fallback_scenes(hero_desc):
    base = [
        {
            "narration": "In the dead of night, when every warrior of the shattered kingdom had surrendered to despair, a blinding blue aura erupted atop the misty mountain peak and shook the entire valley below.",
            "image_prompt": f"{hero_desc}, standing on misty mountain peak at night with glowing aura, cinematic 16:9",
        },
        {
            "narration": "Cast out from the royal palace for years as a powerless outcast, the young protagonist now stood resolute with an ancient bloodline roaring inside his veins.",
            "image_prompt": f"{hero_desc}, standing in ancient temple ruins, dramatic lighting, anime art",
        },
        {
            "narration": "Ten thousand shadow soldiers marched across the gorge in dark armor, yet the lone warrior did not take a single step backward as he prepared to strike.",
            "image_prompt": f"massive dark army in valley facing {hero_desc}, epic fantasy anime scene",
        },
        {
            "narration": "The instant he unleashed his hidden power, crimson lightning split the storm clouds overhead and howling winds tore across the stone battlefield.",
            "image_prompt": f"{hero_desc}, unleashing luminous energy attack with lightning in stormy sky, wide shot",
        },
        {
            "narration": "With a single devastating strike, the vanguard of the enemy legion shattered into dust, sending a shockwave of pure spiritual energy echoing across the empire.",
            "image_prompt": f"{hero_desc}, shockwave of energy blasting across battlefield, dynamic anime action frame",
        },
        {
            "narration": "Yet this triumph was merely the opening move, for high above the clouds on an obsidian throne, the true Sovereign of Shadows smiled and awakened his deadliest general.",
            "image_prompt": "mysterious dark emperor on obsidian throne in shadowy palace, anime fantasy art",
        },
    ]
    return base * 11


def generate_long_episode_script(slot_key, slot_cfg, slot_state):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    season = slot_state["season"]
    part = slot_state["part"]
    series_title = slot_state["series_title"]
    hero_appearance = slot_state.get("hero_appearance") or slot_cfg["default_hero"]
    last_summary = slot_state["last_summary"]
    used = ", ".join(slot_state["used_titles"][-20:]) or "none"

    if part == 1 or not series_title:
        arc_instruction = (
            f"Create a brand new original series in the style of: {slot_cfg['style']}. "
            f"Do NOT reuse these series titles: [{used}]. This is Season {season}, Part 1. "
            "Also define a unique, consistent main protagonist visual design in 'hero_appearance' matching their starting age in the story."
        )
    else:
        arc_instruction = (
            f"Continue the ongoing series '{series_title}' (Season {season}, Part {part} of 5). "
            f"Previous protagonist look: '{hero_appearance}'. "
            "Keep the SAME face, hair color, and eye color, ONLY update age (e.g., child to teenager to adult warrior) and outfit/armor if time passed or the hero grew stronger in the story. "
            f"Previous episode recap: {last_summary}."
        )

    all_scenes = []
    final_series = series_title or "Shadow Blade Chronicles"
    final_ep = f"Rise of the Forgotten Sovereign - Part {part}"
    final_desc = ""
    final_recap = last_summary
    chapter_recap = last_summary

    for ch in range(1, 4):
        if ch == 1:
            ch_goal = (
                f"{arc_instruction} Write Chapter 1 of 3 (Opening & Rising Conflict) of this 25-30 minute mega-episode."
            )
        elif ch == 2:
            ch_goal = (
                f"Continue '{final_series}' (Season {season}, Part {part}), writing Chapter 2 of 3 (Deep Lore, Betrayal & Escalation). "
                f"Protagonist look: '{hero_appearance}'. Events so far in Chapter 1: {chapter_recap}."
            )
        else:
            ch_goal = (
                f"Conclude '{final_series}' (Season {season}, Part {part}), writing Chapter 3 of 3 (Climax Battle & Cliffhanger). "
                f"Protagonist look: '{hero_appearance}'. Events so far in Chapter 2: {chapter_recap}."
            )

        prompt = (
            "You are an expert English fantasy and anime storytelling scriptwriter for 'Realm of Legends'. "
            f"{ch_goal} "
            "Return ONLY valid JSON with these exact keys:\n"
            '1. "series_title": Catchy English series title (3-5 words).\n'
            '2. "hero_appearance": Fixed 15-word visual description of the main hero (age, hair color, eye color, outfit, weapon) so every scene draws the exact same character.\n'
            '3. "episode_title": Engaging English YouTube episode title (6-10 words).\n'
            '4. "description": Detailed 3-paragraph YouTube description written completely in English (do not use < or > characters).\n'
            '5. "chapter_summary": 2-sentence English summary of what happened in this chapter.\n'
            '6. "scenes": A list of 22 scene objects, each having:\n'
            '   - "narration": Dramatic English storytelling paragraph (58-68 English words per scene, natural pacing with commas, no emojis, no markdown).\n'
            '   - "image_prompt": Detailed anime/manhwa cinematic illustration prompt in English featuring the protagonist in action (no text/words in image, 16:9 widescreen).'
        )

        parsed = call_gemini_json(prompt, api_key, f"{slot_key}-ch{ch}")
        if parsed and isinstance(parsed.get("scenes"), list) and len(parsed["scenes"]) >= 12:
            print(f"[{slot_key}] Chapter {ch}/3 generated ({len(parsed['scenes'])} scenes)")
            all_scenes.extend(parsed["scenes"])
            if ch == 1:
                final_series = parsed.get("series_title") or final_series
                hero_appearance = parsed.get("hero_appearance") or hero_appearance
                final_ep = parsed.get("episode_title") or final_ep
                final_desc = parsed.get("description") or final_desc
            chapter_recap = parsed.get("chapter_summary") or chapter_recap
            final_recap = chapter_recap
        else:
            print(f"[{slot_key}] Chapter {ch}/3 fallback used")
            all_scenes.extend(get_fallback_scenes(hero_appearance)[:22])
        time.sleep(10)

    return {
        "series_title": final_series,
        "hero_appearance": hero_appearance,
        "episode_title": final_ep,
        "description": final_desc,
        "recap_summary": final_recap,
        "scenes": all_scenes,
    }


def download_anime_image(prompt_text, hero_appearance, out_path, seed):
    full_prompt = (
        f"anime key visual, {hero_appearance}, {prompt_text}, "
        "manhwa webtoon art style, vibrant cinematic lighting, highly detailed, no text"
    )
    encoded = urllib.parse.quote(full_prompt)
    urls = [
        f"https://image.pollinations.ai/prompt/{encoded}?width=1280&height=720&seed={seed}&model=flux&nologo=true",
        f"https://image.pollinations.ai/prompt/{encoded}?width=1280&height=720&seed={seed + 7}&model=turbo&nologo=true",
        f"https://image.pollinations.ai/prompt/{encoded}?width=1280&height=720&seed={seed + 19}&nologo=true",
    ]
    for url in urls:
        try:
            r = requests.get(url, timeout=35)
            if r.status_code == 200 and len(r.content) > 12000:
                img = Image.open(io.BytesIO(r.content)).convert("RGB")
                img = img.resize((1280, 720), Image.Resampling.BILINEAR)
                img.save(out_path, quality=86)
                return True
        except Exception:
            time.sleep(1)

    img = Image.new("RGB", (1280, 720), (14, 18, 32))
    draw = ImageDraw.Draw(img)
    for i in range(0, 720, 12):
        shade = int(14 + (i / 720) * 28)
        draw.line([(0, i), (1280, i)], fill=(shade, shade + 6, shade + 24), width=12)
    img.save(out_path)
    return False


def make_episode_thumbnail(base_img_path, series_title, season, part, out_thumb):
    try:
        img = Image.open(base_img_path).convert("RGBA").resize((1280, 720), Image.Resampling.LANCZOS)
    except Exception:
        img = Image.new("RGBA", (1280, 720), (20, 26, 52, 255))

    overlay = Image.new("RGBA", (1280, 720), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle([0, 440, 1280, 720], fill=(8, 10, 20, 195))
    draw.rounded_rectangle([40, 36, 430, 100], radius=18, fill=(220, 38, 38, 235))
    draw.rounded_rectangle([40, 465, 370, 520], radius=14, fill=(255, 200, 40, 240))

    font_path = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
    try:
        tag_font = ImageFont.truetype(font_path, 34)
        ep_font = ImageFont.truetype(font_path, 30)
        title_font = ImageFont.truetype(font_path, 62)
    except Exception:
        tag_font = ep_font = title_font = ImageFont.load_default()

    draw.text((235, 68), "REALM OF LEGENDS", fill="#FFFFFF", font=tag_font, anchor="mm")
    draw.text((205, 492), f"SEASON {season} • PART {part}", fill="#111111", font=ep_font, anchor="mm")

    clean_title = series_title.upper()[:30]
    draw.text(
        (45, 595),
        clean_title,
        fill="#FFFFFF",
        font=title_font,
        anchor="lm",
        stroke_width=4,
        stroke_fill="#000000",
    )

    combined = Image.alpha_composite(img, overlay).convert("RGB")
    combined.save(out_thumb, format="JPEG", quality=90)
    return out_thumb


def make_fast_scene_clip(img_path, duration, shift_left=True):
    img = Image.open(img_path).convert("RGB").resize((1344, 756), Image.Resampling.BILINEAR)
    arr = np.array(img)
    base = ImageClip(arr).set_duration(duration)
    if shift_left:
        return base.set_position(lambda t: (int(-64 * (t / max(duration, 0.1))), -18))
    return base.set_position(lambda t: (int(-64 + 64 * (t / max(duration, 0.1))), -18))


async def generate_scene_audio(text, voice_name, out_path):
    voices_to_try = [voice_name, "en-US-GuyNeural", "en-GB-RyanNeural"]
    for attempt in range(4):
        v = voices_to_try[attempt % len(voices_to_try)]
        try:
            comm = edge_tts.Communicate(text, v, rate="+0%", pitch="+0Hz")
            await comm.save(out_path)
            if os.path.exists(out_path) and os.path.getsize(out_path) > 500:
                await asyncio.sleep(0.4)
                return True
        except Exception as e:
            print(f"TTS retry {attempt + 1}/4 ({v}):", e)
            await asyncio.sleep(2 + attempt * 2)
    raise RuntimeError("TTS failed after 4 retries")


def generate_epic_bgm(duration, fps=44100):
    total_samples = int(fps * duration)
    t = np.linspace(0, duration, total_samples, endpoint=False)
    freqs = [73.42, 110.0, 146.83, 220.0]
    wave = np.zeros_like(t)
    for f in freqs:
        wave += np.sin(2 * np.pi * f * t)
    pulse = 0.6 + 0.4 * np.sin(2 * np.pi * 0.2 * t)
    wave = (wave / len(freqs)) * pulse * 0.032
    fade = min(int(fps * 2.0), total_samples // 4)
    if fade > 0:
        wave[:fade] *= np.linspace(0, 1, fade)
        wave[-fade:] *= np.linspace(1, 0, fade)
    stereo = np.column_stack([wave, wave])
    return AudioArrayClip(stereo, fps=fps).set_duration(duration)


def format_srt_time(seconds):
    ms = int(round((seconds - int(seconds)) * 1000))
    total_sec = int(seconds)
    hrs = total_sec // 3600
    mins = (total_sec % 3600) // 60
    secs = total_sec % 60
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def make_english_subtitle(phrase, font):
    img = Image.new("RGBA", (1280, 140), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([140, 18, 1140, 122], radius=18, fill=(8, 10, 18, 185))
    draw.text(
        (640, 70),
        phrase,
        font=font,
        fill="#FFFFFF",
        anchor="mm",
        stroke_width=2,
        stroke_fill="#000000",
    )
    return np.array(img)


def make_channel_watermark():
    img = Image.new("RGBA", (300, 50), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font_path = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
    try:
        fnt = ImageFont.truetype(font_path, 19)
    except Exception:
        fnt = ImageFont.load_default()
    draw.rounded_rectangle(
        [6, 6, 294, 44],
        radius=14,
        fill=(12, 14, 24, 175),
        outline=(255, 200, 60, 190),
        width=2,
    )
    draw.text((150, 25), "REALM OF LEGENDS", fill="#FFD700", font=fnt, anchor="mm")
    return np.array(img)


def upload_public_video(youtube, video_path, srt_path, thumb_path, title, description, tags):
    safe_title = sanitize_yt_text(title, 95, fallback="Realm of Legends - Full Fantasy Anime Saga")
    safe_desc = sanitize_yt_text(
        description,
        4800,
        fallback="Watch the latest full-length fantasy anime saga on Realm of Legends.",
    )
    safe_tags = sanitize_yt_tags(tags)

    body = {
        "snippet": {
            "title": safe_title,
            "description": safe_desc,
            "tags": safe_tags,
            "categoryId": "24",
            "defaultLanguage": "en",
            "defaultAudioLanguage": "en",
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(video_path, chunksize=5 * 1024 * 1024, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        _, response = request.next_chunk()
    vid_id = response.get("id")
    print("Uploaded & Published Public Video! Video ID:", vid_id)

    if vid_id and os.path.exists(thumb_path):
        try:
            youtube.thumbnails().set(
                videoId=vid_id,
                media_body=MediaFileUpload(thumb_path, mimetype="image/jpeg"),
            ).execute()
            print("Custom Thumbnail uploaded successfully!")
        except Exception as e:
            print("Thumbnail upload note:", e)

    if vid_id and os.path.exists(srt_path):
        try:
            cap_body = {
                "snippet": {
                    "videoId": vid_id,
                    "language": "en",
                    "name": "English",
                    "isDraft": False,
                }
            }
            cap_media = MediaFileUpload(srt_path, mimetype="application/octet-stream", resumable=False)
            youtube.captions().insert(part="snippet", body=cap_body, media_body=cap_media).execute()
            print("English CC track attached!")
        except Exception as e:
            print("Caption upload note:", e)

    return vid_id


def run_slot(youtube, slot_key, state):
    slot_cfg = SLOTS[slot_key]
    slot_state = state[slot_key]
    print(f"\n=== Running {slot_cfg['label']} ===")

    story = generate_long_episode_script(slot_key, slot_cfg, slot_state)
    series_title = story.get("series_title") or slot_state["series_title"] or "Realm Legends"
    hero_appearance = story.get("hero_appearance") or slot_state.get("hero_appearance") or slot_cfg["default_hero"]
    ep_title = story.get("episode_title") or f"{series_title} - Part {slot_state['part']}"
    eng_desc = story.get("description", "")
    scenes = story.get("scenes", [])

    font_path = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
    try:
        sub_font = ImageFont.truetype(font_path, 28)
    except Exception:
        sub_font = ImageFont.load_default()

    video_segments = []
    audio_segments = []
    sub_overlays = []
    srt_entries = []
    srt_idx = 1
    cur_time = 0.0
    first_valid_img = None

    for idx, sc in enumerate(scenes):
        narration = (sc.get("narration") or "").replace("*", "").strip()
        img_prompt = sc.get("image_prompt", "epic anime fantasy landscape")
        if not narration:
            continue

        aud_file = f"{slot_key}_aud_{idx}.mp3"
        img_file = f"{slot_key}_img_{idx}.jpg"
        asyncio.run(generate_scene_audio(narration, slot_cfg["voice"], aud_file))
        ok = download_anime_image(img_prompt, hero_appearance, img_file, seed=random.randint(1000, 999999))
        if ok and first_valid_img is None:
            first_valid_img = img_file

        ac = AudioFileClip(aud_file)
        dur = ac.duration + 0.35
        audio_segments.append(ac)
        silence = AudioArrayClip(
            np.zeros((int(44100 * 0.35), 2), dtype=np.float32), fps=44100
        ).set_duration(0.35)
        audio_segments.append(silence)

        vc = make_fast_scene_clip(img_file, dur, shift_left=(idx % 2 == 0))
        video_segments.append(vc)

        words = narration.split()
        chunks = [" ".join(words[i : i + 8]) for i in range(0, len(words), 8)]
        if chunks:
            c_dur = ac.duration / len(chunks)
            for c_i, chunk in enumerate(chunks):
                t_start = cur_time + c_i * c_dur
                t_end = t_start + c_dur
                sub_arr = make_english_subtitle(chunk, sub_font)
                sc_clip = (
                    ImageClip(sub_arr)
                    .set_start(t_start)
                    .set_duration(c_dur)
                    .set_position(("center", 550))
                )
                sub_overlays.append(sc_clip)
                srt_entries.append(
                    f"{srt_idx}\n{format_srt_time(t_start)} --> {format_srt_time(t_end)}\n{chunk}\n"
                )
                srt_idx += 1

        cur_time += dur

    full_voice = concatenate_audioclips(audio_segments)
    total_dur = full_voice.duration
    bgm = generate_epic_bgm(total_dur)
    final_audio = CompositeAudioClip([full_voice, bgm]).set_duration(total_dur)

    main_visual = concatenate_videoclips(video_segments, method="compose").set_duration(total_dur)
    watermark = (
        ImageClip(make_channel_watermark())
        .set_position((955, 22))
        .set_duration(total_dur)
    )

    final_video = (
        CompositeVideoClip([main_visual, watermark] + sub_overlays, size=(1280, 720))
        .set_audio(final_audio)
        .set_duration(total_dur)
    )

    out_mp4 = f"{slot_key}_episode.mp4"
    out_srt = f"{slot_key}_episode.srt"
    out_thumb = f"{slot_key}_thumb.jpg"
    with open(out_srt, "w", encoding="utf-8") as sf:
        sf.write("\n".join(srt_entries))

    season = slot_state["season"]
    part = slot_state["part"]
    thumb_base = first_valid_img or f"{slot_key}_img_0.jpg"
    make_episode_thumbnail(thumb_base, series_title, season, part, out_thumb)

    final_video.write_videofile(
        out_mp4,
        fps=15,
        codec="libx264",
        audio_codec="aac",
        preset="ultrafast",
        threads=4,
    )

    yt_title = f"{ep_title} | {series_title} S{season} Ep{part} | Full Fantasy Anime Saga"
    if not eng_desc:
        eng_desc = (
            f"Watch {series_title} (Season {season}, Episode {part}) on Realm of Legends. "
            "An epic full-length martial arts, dungeon system, and fantasy web novel audio-visual saga."
        )

    yt_desc = (
        f"{series_title} — Season {season}, Episode {part}\n"
        f"Channel: Realm of Legends\n\n"
        f"{eng_desc}\n\n"
        "----------------------------------------\n"
        "Tip: Click CC (Subtitles) → Settings → Auto-Translate to watch with Hindi or any language captions.\n"
        "----------------------------------------\n"
        "#RealmOfLegends #AnimeStory #ManhwaRecap #FantasyStory #WebNovel #Cultivation"
    )
    yt_tags = [
        "Realm of Legends",
        "Anime Story",
        "Manhwa Recap",
        "Fantasy Web Novel",
        "Cultivation Story",
        series_title,
    ]

    upload_public_video(youtube, out_mp4, out_srt, out_thumb, yt_title, yt_desc, yt_tags)

    slot_state["series_title"] = series_title
    slot_state["hero_appearance"] = hero_appearance
    slot_state["last_summary"] = story.get("recap_summary", slot_state["last_summary"])
    if part >= 5:
        slot_state["season"] = season + 1
        slot_state["part"] = 1
        if series_title not in slot_state["used_titles"]:
            slot_state["used_titles"].append(series_title)
        slot_state["series_title"] = ""
        slot_state["hero_appearance"] = ""
    else:
        slot_state["part"] = part + 1


def main():
    ensure_workflow_synced()
    youtube = verify_youtube_token()
    mode = os.environ.get("RUN_MODE", "AUTO").strip().lower()
    state = load_progress()

    if mode in SLOTS:
        slot_to_run = mode
    else:
        slot_to_run = detect_slot_by_ist_time()

    print(f"Selected slot to run now: {slot_to_run}")
    run_slot(youtube, slot_to_run, state)
    save_progress(state)


if __name__ == "__main__":
    main()
