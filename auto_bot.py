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
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

PROGRESS_FILE = "progress.json"

SLOTS = {
    "morning": {
        "label": "Morning Slot (Manhwa / Martial Arts Style)",
        "style": "Martial Arts Cultivation and Murim Manhwa style epic story",
        "voice": "en-US-AndrewNeural",
        "publish_hour_ist": 8,
        "publish_min_ist": 0,
    },
    "afternoon": {
        "label": "Afternoon Slot (100% AI Original Fantasy Series)",
        "style": "Level-Up System Fantasy and Dungeon Hunter original series",
        "voice": "en-US-AvaNeural",
        "publish_hour_ist": 13,
        "publish_min_ist": 0,
    },
    "evening": {
        "label": "Evening Slot (Web Novel Reincarnation Style)",
        "style": "Dark Reincarnation and Ancient Magic Web Novel saga",
        "voice": "en-US-AndrewNeural",
        "publish_hour_ist": 19,
        "publish_min_ist": 0,
    },
}


def load_progress():
    default_state = {
        slot: {
            "series_title": "",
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


def extract_json_object(text):
    cleaned = text.replace("```json", "").replace("```", "").strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned, strict=False)


def generate_episode_script(slot_key, slot_cfg, slot_state):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    season = slot_state["season"]
    part = slot_state["part"]
    series_title = slot_state["series_title"]
    last_summary = slot_state["last_summary"]
    used = ", ".join(slot_state["used_titles"][-20:]) or "none"

    if part == 1 or not series_title:
        arc_instruction = (
            f"Create a brand new original series in the style of: {slot_cfg['style']}. "
            f"Do NOT reuse these series titles: [{used}]. This is Season {season}, Part 1."
        )
    else:
        arc_instruction = (
            f"Continue the ongoing series '{series_title}' (Season {season}, Part {part} of 5). "
            f"Previous episode recap: {last_summary}. "
            "End with a gripping cliffhanger for the next part (or epic finale if Part 5)."
        )

    prompt = (
        "You are an expert English fantasy and anime storytelling scriptwriter for the YouTube channel 'Realm of Legends'. "
        f"{arc_instruction} "
        "Write an immersive 8 to 10 minute long-form episode completely in vivid, dramatic English. "
        "Return ONLY valid JSON with these exact keys:\n"
        '1. "series_title": Catchy English series title (3-5 words).\n'
        '2. "episode_title": Engaging English YouTube episode title (6-10 words).\n'
        '3. "description": Detailed 3-paragraph YouTube description written completely in English summarizing the episode plot, world-building, and characters without major spoilers.\n'
        '4. "recap_summary": 2-sentence English summary of what happened in this part for next episode memory.\n'
        '5. "scenes": A list of 22 scene objects, each having:\n'
        '   - "narration": Dramatic English storytelling paragraph (55-65 English words per scene, natural pacing with commas, no emojis, no markdown).\n'
        '   - "image_prompt": Detailed anime/manhwa cinematic illustration prompt in English (no text/words in image, 16:9 widescreen composition).'
    )

    models = ["gemini-2.5-flash", "gemini-2.0-flash"]
    base = "https://generativelanguage.googleapis.com/v1beta/models"
    if api_key:
        for model in models:
            url = f"{base}/{model}:generateContent?key={api_key}"
            payload = {"contents": [{"parts": [{"text": prompt}]}]}
            try:
                r = requests.post(url, json=payload, timeout=90)
                res_json = r.json()
                if "candidates" not in res_json:
                    print(f"[{slot_key}] {model} error:", res_json)
                    continue
                raw_text = res_json["candidates"][0]["content"]["parts"][0]["text"].strip()
                parsed = extract_json_object(raw_text)
                scenes = parsed.get("scenes", [])
                if isinstance(scenes, list) and len(scenes) >= 12:
                    print(f"[{slot_key}] English story generated using {model} ({len(scenes)} scenes)")
                    return parsed
            except Exception as e:
                print(f"[{slot_key}] {model} parse/network error:", e)

    fallback_scenes = [
        {
            "narration": "In the dead of night, when every warrior of the shattered kingdom had surrendered to despair, a blinding blue aura erupted atop the misty mountain peak and shook the entire valley below.",
            "image_prompt": "anime warrior standing on misty mountain peak at night with glowing blue aura, cinematic 16:9",
        },
        {
            "narration": "Cast out from the royal palace for years as a powerless outcast, the young swordsman now stood with blazing golden eyes and an ancient bloodline roaring inside his veins.",
            "image_prompt": "young martial artist with glowing golden eyes in ancient temple ruins, dramatic lighting, anime art",
        },
        {
            "narration": "Ten thousand shadow soldiers marched across the gorge in dark armor, yet the lone warrior did not take a single step backward as he gripped the hilt of his ancestral blade.",
            "image_prompt": "massive dark army in valley facing lone silhouetted swordsman, epic fantasy anime scene",
        },
        {
            "narration": "The instant he drew the luminous sword from its scabbard, crimson lightning split the storm clouds overhead and howling winds tore across the stone battlefield.",
            "image_prompt": "anime hero unsheathing luminous energy sword with lightning in stormy sky, wide shot",
        },
        {
            "narration": "With a single crescent slash, the vanguard of the enemy legion shattered into dust, sending a shockwave of pure spiritual energy echoing across the empire.",
            "image_prompt": "shockwave of blue energy blasting across battlefield, dynamic anime action frame",
        },
        {
            "narration": "Yet this triumph was merely the opening move, for high above the clouds on an obsidian throne, the true Sovereign of Shadows smiled and awakened his deadliest general.",
            "image_prompt": "mysterious dark emperor on obsidian throne in shadowy palace, anime fantasy art",
        },
    ] * 3

    return {
        "series_title": series_title or "Shadow Blade Chronicles",
        "episode_title": f"Rise of the Forgotten Sovereign - Part {part}",
        "description": (
            f"Welcome to {series_title or 'Shadow Blade Chronicles'}, Season {season} Episode {part} on Realm of Legends. "
            "In a world governed by ancient martial sects and hidden bloodlines, a banished warrior awakens a forbidden power.\n\n"
            "As dark legions gather at the borders of the empire, forgotten oaths are tested and new legends are forged in battle. "
            "Turn on YouTube CC / Auto-Translate in player settings for subtitles in Hindi or any preferred language.\n\n"
            "Subscribe to Realm of Legends for daily fantasy, anime, manhwa, and web novel storytelling."
        ),
        "recap_summary": "The hero awakens hidden spiritual power and defeats the vanguard ambush.",
        "scenes": fallback_scenes,
    }


def download_anime_image(prompt_text, out_path, seed):
    encoded = urllib.parse.quote(f"{prompt_text}, masterpiece anime key visual, vibrant lighting, 4k")
    url = f"https://image.pollinations.ai/prompt/{encoded}?width=1280&height=720&seed={seed}&nologo=true"
    try:
        r = requests.get(url, timeout=45)
        if r.status_code == 200 and len(r.content) > 15000:
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            img = img.resize((1920, 1080), Image.Resampling.LANCZOS)
            img.save(out_path, quality=90)
            return True
    except Exception as e:
        print("Image fetch warning:", e)

    img = Image.new("RGB", (1920, 1080), (14, 18, 32))
    draw = ImageDraw.Draw(img)
    for i in range(0, 1080, 12):
        shade = int(14 + (i / 1080) * 28)
        draw.line([(0, i), (1920, i)], fill=(shade, shade + 6, shade + 24), width=12)
    img.save(out_path)
    return False


def make_ken_burns_clip(img_path, duration, zoom_in=True):
    base_clip = ImageClip(img_path).set_duration(duration)

    def effect(get_frame, t):
        progress = t / max(duration, 0.1)
        scale = (1.0 + 0.08 * progress) if zoom_in else (1.08 - 0.08 * progress)
        frame = get_frame(t)
        h, w, _ = frame.shape
        new_w, new_h = int(w / scale), int(h / scale)
        x1 = (w - new_w) // 2
        y1 = (h - new_h) // 2
        cropped = frame[y1 : y1 + new_h, x1 : x1 + new_w]
        pil_img = Image.fromarray(cropped).resize((1920, 1080), Image.Resampling.BILINEAR)
        return np.array(pil_img)

    return base_clip.fl(effect)


async def generate_scene_audio(text, voice_name, out_path):
    comm = edge_tts.Communicate(text, voice_name, rate="+0%", pitch="+0Hz")
    await comm.save(out_path)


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
    img = Image.new("RGBA", (1920, 210), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([220, 30, 1700, 180], radius=24, fill=(8, 10, 18, 185))
    draw.text(
        (960, 105),
        phrase,
        font=font,
        fill="#FFFFFF",
        anchor="mm",
        stroke_width=3,
        stroke_fill="#000000",
    )
    return np.array(img)


def make_channel_watermark():
    img = Image.new("RGBA", (420, 70), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    font_path = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
    try:
        fnt = ImageFont.truetype(font_path, 26)
    except Exception:
        fnt = ImageFont.load_default()
    draw.rounded_rectangle(
        [10, 10, 410, 60],
        radius=20,
        fill=(12, 14, 24, 175),
        outline=(255, 200, 60, 190),
        width=2,
    )
    draw.text((210, 35), "REALM OF LEGENDS", fill="#FFD700", font=fnt, anchor="mm")
    return np.array(img)


def get_next_publish_iso(hour_ist, minute_ist):
    ist = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
    now_ist = datetime.datetime.now(ist)
    target = now_ist.replace(hour=hour_ist, minute=minute_ist, second=0, microsecond=0)
    if target <= now_ist + datetime.timedelta(minutes=15):
        target += datetime.timedelta(days=1)
    return target.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def upload_scheduled_video(video_path, srt_path, title, description, tags, publish_at_iso):
    token_str = os.environ.get("TOKEN_JSON_2", "").strip()
    if not token_str:
        print("TOKEN_JSON_2 secret missing, skipping upload.")
        return None
    token_info = json.loads(token_str)
    creds = Credentials.from_authorized_user_info(token_info)
    youtube = build("youtube", "v3", credentials=creds)
    body = {
        "snippet": {
            "title": title[:95],
            "description": description,
            "tags": tags,
            "categoryId": "24",
            "defaultLanguage": "en",
            "defaultAudioLanguage": "en",
        },
        "status": {
            "privacyStatus": "private",
            "publishAt": publish_at_iso,
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(video_path, chunksize=-1, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        _, response = request.next_chunk()
    vid_id = response.get("id")
    print(f"Uploaded & Scheduled for {publish_at_iso}! Video ID:", vid_id)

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
            print("English CC track attached (supports YouTube Auto-Translate to Hindi)!")
        except Exception as e:
            print("Caption upload note:", e)

    return vid_id


def run_slot(slot_key, state):
    slot_cfg = SLOTS[slot_key]
    slot_state = state[slot_key]
    print(f"\n=== Running {slot_cfg['label']} ===")

    story = generate_episode_script(slot_key, slot_cfg, slot_state)
    series_title = story.get("series_title") or slot_state["series_title"] or "Realm Legends"
    ep_title = story.get("episode_title") or f"{series_title} - Part {slot_state['part']}"
    eng_desc = story.get("description", "")
    scenes = story.get("scenes", [])

    font_path = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
    try:
        sub_font = ImageFont.truetype(font_path, 42)
    except Exception:
        sub_font = ImageFont.load_default()

    video_segments = []
    audio_segments = []
    sub_overlays = []
    srt_entries = []
    srt_idx = 1
    cur_time = 0.0

    for idx, sc in enumerate(scenes):
        narration = (sc.get("narration") or "").replace("*", "").strip()
        img_prompt = sc.get("image_prompt", "epic anime fantasy landscape")
        if not narration:
            continue

        aud_file = f"{slot_key}_aud_{idx}.mp3"
        img_file = f"{slot_key}_img_{idx}.jpg"
        asyncio.run(generate_scene_audio(narration, slot_cfg["voice"], aud_file))
        download_anime_image(img_prompt, img_file, seed=random.randint(1000, 999999))

        ac = AudioFileClip(aud_file)
        dur = ac.duration + 0.35
        audio_segments.append(ac)
        silence = AudioArrayClip(
            np.zeros((int(44100 * 0.35), 2), dtype=np.float32), fps=44100
        ).set_duration(0.35)
        audio_segments.append(silence)

        vc = make_ken_burns_clip(img_file, dur, zoom_in=(idx % 2 == 0))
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
                    .set_position(("center", 825))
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
        .set_position((1460, 35))
        .set_duration(total_dur)
    )

    final_video = (
        CompositeVideoClip([main_visual, watermark] + sub_overlays, size=(1920, 1080))
        .set_audio(final_audio)
        .set_duration(total_dur)
    )

    out_mp4 = f"{slot_key}_episode.mp4"
    out_srt = f"{slot_key}_episode.srt"
    with open(out_srt, "w", encoding="utf-8") as sf:
        sf.write("\n".join(srt_entries))

    final_video.write_videofile(
        out_mp4,
        fps=24,
        codec="libx264",
        audio_codec="aac",
        threads=4,
    )

    season = slot_state["season"]
    part = slot_state["part"]
    yt_title = f"{ep_title} | {series_title} S{season} Ep{part} | Fantasy Anime Story"
    if not eng_desc:
        eng_desc = (
            f"Watch {series_title} (Season {season}, Episode {part}) on Realm of Legends. "
            "An epic martial arts, dungeon system, and fantasy web novel audio-visual series."
        )

    yt_desc = (
        f"{series_title} — Season {season}, Episode {part}\n"
        f"Channel: Realm of Legends\n\n"
        f"{eng_desc}\n\n"
        "----------------------------------------\n"
        "Tip: Click CC (Subtitles) -> Settings -> Auto-Translate to watch with Hindi or any language captions.\n"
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

    publish_iso = get_next_publish_iso(slot_cfg["publish_hour_ist"], slot_cfg["publish_min_ist"])
    upload_scheduled_video(out_mp4, out_srt, yt_title, yt_desc, yt_tags, publish_iso)

    slot_state["series_title"] = series_title
    slot_state["last_summary"] = story.get("recap_summary", slot_state["last_summary"])
    if part >= 5:
        slot_state["season"] = season + 1
        slot_state["part"] = 1
        if series_title not in slot_state["used_titles"]:
            slot_state["used_titles"].append(series_title)
        slot_state["series_title"] = ""
    else:
        slot_state["part"] = part + 1


def main():
    mode = os.environ.get("RUN_MODE", "ALL").strip().lower()
    state = load_progress()

    if mode in SLOTS:
        run_slot(mode, state)
    else:
        for slot_key in ["morning", "afternoon", "evening"]:
            try:
                run_slot(slot_key, state)
                time.sleep(5)
            except Exception as e:
                print(f"[{slot_key}] Slot error:", e)

    save_progress(state)


if __name__ == "__main__":
    main()
