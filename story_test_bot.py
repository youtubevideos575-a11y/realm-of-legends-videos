import os
import json
import time
import shutil
import asyncio
import urllib.parse
import subprocess
import requests
import edge_tts
from google import genai
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

try:
    from PIL import Image, ImageDraw, ImageFont, ImageEnhance
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

VOICE_MAP = {
    "english": "en-US-ChristopherNeural",
    "hindi": "hi-IN-MadhurNeural",
}

STYLE_LOCK = (
    "high-detail Korean manhwa illustration, semi-realistic dark fantasy digital painting, "
    "sharp clean lineart, dramatic cinematic lighting, glowing spiritual qi aura, "
    "rich martial arts cultivation atmosphere, 16:9 widescreen, detailed background, "
    "masterwork quality, NO cartoon, NO chibi, NO plastic 3D look, NO text, NO watermark"
)


def get_youtube_client():
    token_json = os.environ.get("TOKEN_JSON_2")
    if not token_json:
        raise ValueError("TOKEN_JSON_2 secret is missing!")
    creds = Credentials.from_authorized_user_info(json.loads(token_json))
    return build("youtube", "v3", credentials=creds)


def generate_auto_cultivation_story(target_lang="english"):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY secret is missing!")
    client = genai.Client(api_key=api_key)

    if target_lang == "hindi":
        lang_rule = (
            "Write every scene's narration in simple, natural, everyday conversational HINDI (Devanagari script) "
            "like a popular YouTube donghua/manhwa explainer. Avoid heavy bookish Hindi. Use easy words and natural "
            "common English words in Hindi script where Indians use them (e.g. पावर, लेवल, सिस्टम, स्किल, बॉस, "
            "अटैक, एम्पायर, फाइट, मास्टर, स्पिरिट, कल्टीवेशन)."
        )
    else:
        lang_rule = (
            "Write every scene's narration in clean, smooth, natural ENGLISH like 'Manhwa Enjoyer'—direct, "
            "engaging storytelling with zero filler, zero repetitions, and easy-to-follow sentences."
        )

    prompt = f"""
You are creating a 5-minute narrated Chinese Cultivation / Martial Arts (Xianxia) manhwa-style visual story video.
Automatically invent an exciting, original Chapter 1 story with classic tropes: a crippled or underestimated outer-sect disciple, a humiliating betrayal by arrogant sect geniuses, awakening a forbidden ancient cultivation artifact/system, a dramatic breakthrough with glowing qi energy, and a thrilling comeback moment ending on a great hook.

Tasks:
1. Create a catchy English title (max 10 words, manhwa/donghua style).
2. Define ONE fixed main character appearance description in English (hair, eyes, tattered/dark cultivation robe, age, build) so every scene stays visually consistent.
3. Break the story into EXACTLY 12 sequential scenes that form a complete, gripping 5-minute opening (~650 to 750 spoken words total, ~55 to 65 words per scene).
4. For each scene, provide:
   - "narration": the spoken story text for this scene ({lang_rule})
   - "image_prompt": a vivid English visual description of the scene action, environment, martial arts qi effects, and dramatic lighting. Include the exact character appearance whenever the main character appears. Do NOT include any text or speech bubbles in the image.

Reply ONLY in valid JSON with this exact format:
{{
  "title": "...",
  "character_lock": "...",
  "scenes": [
    {{
      "narration": "...",
      "image_prompt": "..."
    }}
  ]
}}
"""
    print("Auto-generating 5-minute cultivation story & 12 scenes with Gemini...")
    models_to_try = [
        "gemini-2.5-flash",
        "gemini-2.0-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
    ]
    resp = None
    last_err = None
    for m_name in models_to_try:
        try:
            print(f"Trying model: {m_name}...")
            resp = client.models.generate_content(
                model=m_name,
                contents=prompt,
            )
            print(f"Success with {m_name}!")
            break
        except Exception as e:
            print(f"{m_name} failed ({e}), trying next model...")
            last_err = e
            time.sleep(3)
    if resp is None:
        raise RuntimeError(f"All Gemini models failed. Last error: {last_err}")

    txt = (resp.text or "").strip()
    if txt.startswith("```"):
        txt = txt.strip("`")
        if txt.lower().startswith("json"):
            txt = txt[4:].strip()
    data = json.loads(txt)
    if "scenes" not in data or not data["scenes"]:
        raise RuntimeError("Gemini did not return valid scenes JSON!")
    return data


def generate_image_pollinations(prompt_text, out_path, seed=42):
    encoded = urllib.parse.quote(prompt_text, safe="")
    base = "https:" + "//image.pollinations.ai/prompt/" + encoded
    urls_to_try = [
        base + f"?width=1280&height=720&model=flux&seed={seed}&nologo=true",
        base + f"?width=1280&height=720&model=turbo&seed={seed}&nologo=true",
        base + f"?width=1280&height=720&seed={seed}&nologo=true",
    ]
    for attempt in range(3):
        for url in urls_to_try:
            try:
                r = requests.get(url, timeout=60)
                if r.status_code == 200 and len(r.content) > 15000:
                    with open(out_path, "wb") as f:
                        f.write(r.content)
                    print(f"Saved image: {out_path} ({len(r.content) // 1024} KB)")
                    time.sleep(2)
                    return True
                print(f"Image retry {attempt + 1}/3 (status {r.status_code})...")
            except Exception as e:
                print(f"Image error retry {attempt + 1}/3: {e}")
            time.sleep(2)
        time.sleep(4)

    for prev in range(1, 13):
        prev_path = f"work/scene_{prev:02d}.jpg"
        if os.path.exists(prev_path) and os.path.getsize(prev_path) > 15000:
            shutil.copy(prev_path, out_path)
            print(f"Fallback: Reused {prev_path} for {out_path} so video finishes!")
            return True

    raise RuntimeError(f"Failed to generate image: {out_path}")


async def generate_scene_audio(text, out_audio, target_lang="english"):
    voice = VOICE_MAP.get(target_lang, "en-US-ChristopherNeural")
    clean_text = text.replace("*", "").replace("#", "").strip()
    for attempt in range(4):
        try:
            communicate = edge_tts.Communicate(clean_text, voice, rate="+2%")
            await communicate.save(out_audio)
            if os.path.exists(out_audio) and os.path.getsize(out_audio) > 1000:
                return
        except Exception as e:
            print(f"TTS retry {attempt + 1}/4: {e}")
            await asyncio.sleep(4)
    raise RuntimeError(f"Failed to generate TTS audio: {out_audio}")


def get_audio_duration(audio_path):
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        audio_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def build_scene_clip(img_path, audio_path, out_clip, zoom_in=True):
    dur = get_audio_duration(audio_path)
    fps = 24
    total_frames = max(int(dur * fps), 24)
    if zoom_in:
        z_expr = "min(zoom+0.0005,1.09)"
    else:
        z_expr = "if(lte(zoom,1.0),1.09,max(1.001,zoom-0.0005))"

    vf = (
        f"scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,"
        f"zoompan=z='{z_expr}':d={total_frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1280x720:fps={fps}"
    )
    cmd = [
        "ffmpeg", "-y",
        "-loop", "1",
        "-i", img_path,
        "-i", audio_path,
        "-vf", vf,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        out_clip,
    ]
    subprocess.run(cmd, check=True)


def concat_clips(clip_files, final_out):
    list_file = "clips_list.txt"
    with open(list_file, "w", encoding="utf-8") as f:
        for c in clip_files:
            f.write(f"file '{c}'\n")
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file, "-c", "copy", final_out],
        check=True,
    )
    print(f"Final 5-min auto cultivation video ready: {final_out}")


def create_thumbnail(first_img, thumb_out, title_text):
    if not HAS_PIL or not os.path.exists(first_img):
        return first_img if os.path.exists(first_img) else None
    try:
        img = Image.open(first_img).convert("RGBA").resize((1280, 720))
        img = ImageEnhance.Contrast(img).enhance(1.18)
        img = ImageEnhance.Color(img).enhance(1.22)
        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        for y in range(400, 720):
            alpha = int(((y - 400) / 320) * 215)
            draw.line([(0, y), (1280, y)], fill=(0, 0, 0, alpha))
        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        title_font = ImageFont.truetype(font_path, 60) if os.path.exists(font_path) else ImageFont.load_default()
        badge_font = ImageFont.truetype(font_path, 32) if os.path.exists(font_path) else ImageFont.load_default()

        draw.rounded_rectangle([36, 30, 350, 88], radius=10, fill=(215, 25, 25, 240))
        draw.text((54, 41), "5-MIN AUTO TEST", font=badge_font, fill=(255, 230, 0, 255))

        short_title = title_text.upper()[:28]
        x, y = 40, 585
        for dx, dy in [(-3, -3), (3, -3), (-3, 3), (3, 3)]:
            draw.text((x + dx, y + dy), short_title, font=title_font, fill=(0, 0, 0, 255))
        draw.text((x, y), short_title, font=title_font, fill=(255, 215, 0, 255))

        Image.alpha_composite(img, overlay).convert("RGB").save(thumb_out, "JPEG", quality=93)
        return thumb_out
    except Exception:
        return first_img


def upload_private(youtube, video_path, title, description, thumb_path=None):
    body = {
        "snippet": {
            "title": title[:95],
            "description": description,
            "tags": ["cultivation", "martial arts", "manhwa", "donghua", "story explained", "realm of legends"],
            "categoryId": "24",
        },
        "status": {
            "privacyStatus": "private",
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(video_path, chunksize=5 * 1024 * 1024, resumable=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    res = None
    while res is None:
        status, res = req.next_chunk()
        if status:
            print(f"Uploading... {int(status.progress() * 100)}%")
    vid_id = res["id"]
    print(f"Uploaded PRIVATE video! ID: {vid_id}")

    if thumb_path and os.path.exists(thumb_path):
        try:
            youtube.thumbnails().set(
                videoId=vid_id,
                media_body=MediaFileUpload(thumb_path, mimetype="image/jpeg"),
            ).execute()
            print("Thumbnail uploaded!")
        except Exception as e:
            print(f"Thumbnail upload skipped: {e}")


def main():
    language = os.environ.get("LANGUAGE", "english").strip().lower()
    if language not in VOICE_MAP:
        language = "english"

    os.makedirs("work", exist_ok=True)
    data = generate_auto_cultivation_story(target_lang=language)
    title = data.get("title", "Realm of Legends Cultivation Test")
    char_lock = data.get("character_lock", "")
    scenes = data["scenes"]
    print(f"Story Title: {title} | Scenes: {len(scenes)}")

    clip_files = []
    first_img = None
    base_seed = 4096

    for idx, scene in enumerate(scenes, start=1):
        img_path = f"work/scene_{idx:02d}.jpg"
        audio_path = f"work/scene_{idx:02d}.mp3"
        clip_path = f"work/scene_{idx:02d}.mp4"

        full_prompt = f"{char_lock}, {scene['image_prompt']}, {STYLE_LOCK}"
        print(f"\n--- Scene {idx}/{len(scenes)} ---")
        generate_image_pollinations(full_prompt, img_path, seed=base_seed + idx)
        if first_img is None:
            first_img = img_path

        asyncio.run(generate_scene_audio(scene["narration"], audio_path, target_lang=language))
        build_scene_clip(img_path, audio_path, clip_path, zoom_in=(idx % 2 == 1))
        clip_files.append(clip_path)

    final_video = "work/final_5min_cultivation.mp4"
    concat_clips(clip_files, final_video)

    thumb_path = "work/thumb_cultivation.jpg"
    thumb_file = create_thumbnail(first_img, thumb_path, title)

    youtube = get_youtube_client()
    desc = (
        f"⚔️ {title} — 5-Minute Auto Cultivation Story Test\n\n"
        f"Generated with custom Manhwa-style Full HD illustrations and smooth {language.capitalize()} narration.\n"
        f"#RealmOfLegends #Cultivation #MartialArts #Manhwa #Donghua"
    )
    upload_private(youtube, final_video, f"(Auto Test) {title}", desc, thumb_file)


if __name__ == "__main__":
    main()
