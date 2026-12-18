import time
import os
import re
import json
import subprocess
import datetime
import asyncio
import glob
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

# --- CONFIGURATION ---
PROGRESS_FILE = "progress.json"
CHUNK_DURATION_SEC = 180  # 3-3 minute ke audio chunks (video ki koi length limit nahi)

VOICE_MAP = {
    "english": "en-US-ChristopherNeural",
    "hindi": "hi-IN-MadhurNeural",
}


# --- PROGRESS / SERIES TRACKING ---
def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if "series_map" not in data:
                data["series_map"] = {}
            return data
    return {"series_map": {}}


def save_progress(data):
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def get_youtube_client():
    token_json = os.environ.get("TOKEN_JSON_2")
    if not token_json:
        raise ValueError("TOKEN_JSON_2 secret is missing!")
    creds = Credentials.from_authorized_user_info(json.loads(token_json))
    return build("youtube", "v3", credentials=creds)


# --- 1. DOWNLOAD ANY URL (YOUTUBE FIX + NO LENGTH LIMIT) ---
def _yt_base_args(use_cookies=True, client="android,web"):
    args = [
        "--no-playlist",
        "--extractor-args", f"youtube:player_client={client}",
    ]
    if use_cookies and os.path.exists("cookies.txt") and os.path.getsize("cookies.txt") > 10:
        args.extend(["--cookies", "cookies.txt"])
    return args


def get_video_info(url):
    cmd = ["yt-dlp", "--dump-json"] + _yt_base_args(use_cookies=True) + [url]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not res.stdout.strip():
        return {"title": "Cultivation Donghua Story", "duration": 0}
    try:
        info = json.loads(res.stdout.splitlines()[0])
        return {
            "title": info.get("title", "Cultivation Donghua Story"),
            "duration": int(info.get("duration") or 0),
        }
    except Exception:
        return {"title": "Cultivation Donghua Story", "duration": 0}


def download_full_video(url, out_path):
    attempts = [
        {"use_cookies": True, "client": "android,web", "fmt": "bv*+ba/b"},
        {"use_cookies": True, "client": "ios,web", "fmt": "best"},
        {"use_cookies": False, "client": "android,web", "fmt": "best"},
    ]
    for idx, opt in enumerate(attempts, start=1):
        if os.path.exists(out_path):
            os.remove(out_path)
        print(f"Download attempt {idx}/{len(attempts)} (cookies={opt['use_cookies']}, client={opt['client']})...")
        cmd = [
            "yt-dlp",
            "-f", opt["fmt"],
            "--merge-output-format", "mp4",
            "--ignore-errors",
            "--skip-unavailable-fragments",
        ] + _yt_base_args(use_cookies=opt["use_cookies"], client=opt["client"]) + [
            "-o", out_path,
            url,
        ]
        subprocess.run(cmd, check=False)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 10000:
            print(f"Downloaded full video: {out_path} ({os.path.getsize(out_path) // (1024*1024)} MB)")
            return

    raise RuntimeError(f"Download failed for URL after all attempts: {url}")


# --- 2. EXTRACT ORIGINAL AUDIO CHUNKS ---
def extract_original_audio_chunks(video_in, chunk_prefix="chunk"):
    for old_file in glob.glob(f"{chunk_prefix}_*.mp3"):
        os.remove(old_file)
    cmd = [
        "ffmpeg", "-y",
        "-i", video_in,
        "-vn",
        "-acodec", "libmp3lame",
        "-ar", "16000",
        "-ac", "1",
        "-b:a", "48k",
        "-f", "segment",
        "-segment_time", str(CHUNK_DURATION_SEC),
        f"{chunk_prefix}_%03d.mp3",
    ]
    subprocess.run(cmd, check=True)
    return sorted(glob.glob(f"{chunk_prefix}_*.mp3"))


# --- 3. AI STORY MATCH ---
def resolve_series_name_and_season(raw_title, story_sample, series_map, custom_name=""):
    if custom_name and custom_name.strip():
        name = custom_name.strip()
        season = int(series_map.get(name, 0)) + 1
        return name, season

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return raw_title[:55], 1

    client = genai.Client(api_key=api_key)
    existing_names = list(series_map.keys())
    prompt = (
        f"You organize a YouTube channel called 'Realm of Legends' for Chinese cultivation/fantasy donghua stories.\n"
        f"Source video title: '{raw_title}'\n"
        f"Story excerpt from audio: '{story_sample[:2000]}'\n"
        f"Existing series on channel: {json.dumps(existing_names)}\n\n"
        f"Task:\n"
        f"1. Match by STORY & MAIN CHARACTERS (not just title). If this is clearly the same story as an existing series above, reuse that EXACT series name.\n"
        f"2. Otherwise, create a catchy, clean English series name (max 6 words, NO 'Session', 'Part', 'Completed', or emojis).\n"
        f"3. Extract the season number if present (e.g., Session 10 -> 10), else 1.\n"
        f"Reply ONLY in valid JSON: {{\"series_name\": \"...\", \"season\": 1}}"
    )
    try:
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        text = (resp.text or "").strip()
        if text.startswith("```"):
            text = text.strip("`").replace("json", "", 1).strip()
        parsed = json.loads(text)
        name = parsed.get("series_name", raw_title[:55]).strip()
        season = int(parsed.get("season", 1))
        if name in series_map and season <= series_map[name]:
            season = series_map[name] + 1
        return name, season
    except Exception:
        return raw_title[:55], 1


# --- 4. EXPLAINER / NARRATOR SCRIPT GENERATION (Aasaan Bolchal Bhasha) ---
def remove_repetition_loop(text):
    sentences = re.split(r'(?<=[.!?।])\s+', text.strip())
    cleaned = []
    seen = set()
    for s in sentences:
        norm = re.sub(r'\W+', '', s.lower())
        if not norm or norm in seen:
            continue
        seen.add(norm)
        cleaned.append(s.strip())
    return " ".join(cleaned)


def explain_audio_chunks(chunk_files, target_lang="english"):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY secret is missing!")
    client = genai.Client(api_key=api_key)

    if target_lang == "hindi":
        lang_instruction = (
            "Write the narration in simple, everyday, conversational HINDI (Devanagari script) like a popular Indian YouTube anime/donghua explainer. "
            "IMPORTANT: Do NOT use pure/heavy/bookish Hindi words (shuddh Hindi). "
            "Use easy spoken words that everyone understands, and naturally keep common English words written in Hindi script where normal Indians use them "
            "(for example: पावर, लेवल, अटैक, बॉस, गेम, स्किल, सिस्टम, फाइट, टीम, मास्टर, प्लान, ट्रैप, एनर्जी, हीरो, विलेन, सीन, चांस). "
            "Keep sentences short, natural, exciting, and easy to follow."
        )
    else:
        lang_instruction = (
            "Write the narration in simple, everyday, easy-to-understand ENGLISH like a popular YouTube story explainer. "
            "Avoid complex, formal, or rare vocabulary. Use clear, casual, exciting storytelling language that anyone—even a non-native English speaker—can easily follow with zero unnecessary filler."
        )

    full_script = []
    for idx, audio_path in enumerate(chunk_files, start=1):
        print(f"Creating {target_lang} explainer script chunk {idx}/{len(chunk_files)}: {audio_path}")
        audio_file = client.files.upload(file=audio_path)
        prompt = (
            f"Listen carefully to this 3-minute audio segment from a fantasy/cultivation story.\n"
            f"{lang_instruction}\n"
            f"Rules:\n"
            f"- Act as an engaging third-person story explainer/narrator summarizing and explaining everything happening.\n"
            f"- Do NOT repeat the same sentence or loop.\n"
            f"- Do NOT invent unrelated jokes or fake events.\n"
            f"- Output ONLY the spoken narration text (no timestamps, no speaker labels, no markdown, no bullets)."
        )
        for attempt in range(5):
            try:
                resp = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=[audio_file, prompt],
                )
                if resp.text:
                    clean_chunk = remove_repetition_loop(resp.text.strip())
                    if clean_chunk:
                        full_script.append(clean_chunk)
                break
            except Exception as e:
                if "503" in str(e) or "UNAVAILABLE" in str(e):
                    print(f"Server busy (503). Waiting 20s ({attempt + 1}/5)...")
                    time.sleep(20)
                else:
                    raise e
        try:
            client.files.delete(name=audio_file.name)
        except Exception:
            pass

    return " ".join(full_script)


# --- 5. TEXT TO SPEECH ---
def split_text_into_safe_chunks(text, max_chars=1200):
    sentences = re.split(r'(?<=[.!?।])\s+', text.strip())
    chunks = []
    current = ""
    for s in sentences:
        if len(current) + len(s) + 1 <= max_chars:
            current = f"{current} {s}".strip()
        else:
            if current:
                chunks.append(current)
            if len(s) > max_chars:
                words = s.split()
                temp = ""
                for w in words:
                    if len(temp) + len(w) + 1 <= max_chars:
                        temp = f"{temp} {w}".strip()
                    else:
                        if temp:
                            chunks.append(temp)
                        temp = w
                current = temp
            else:
                current = s
    if current:
        chunks.append(current)
    return chunks


async def text_to_speech(text, out_audio, target_lang="english"):
    voice = VOICE_MAP.get(target_lang, "en-US-ChristopherNeural")
    parts = split_text_into_safe_chunks(text, max_chars=1200)
    part_files = []
    for i, part in enumerate(parts):
        clean_part = part.replace("*", "").replace("#", "").strip()
        if not clean_part:
            continue
        p_file = f"tts_part_{target_lang}_{i:03d}.mp3"
        saved = False
        for attempt in range(4):
            try:
                communicate = edge_tts.Communicate(clean_part, voice, rate="+5%")
                await communicate.save(p_file)
                if os.path.exists(p_file) and os.path.getsize(p_file) > 1000:
                    saved = True
                    break
            except Exception as e:
                print(f"TTS part {i+1}/{len(parts)} retry ({attempt+1}/4): {e}")
                await asyncio.sleep(5)
        if saved:
            part_files.append(p_file)

    if not part_files:
        raise RuntimeError(f"No TTS audio generated for {target_lang}!")

    list_file = f"tts_list_{target_lang}.txt"
    with open(list_file, "w", encoding="utf-8") as f:
        for pf in part_files:
            f.write(f"file '{pf}'\n")

    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file, "-c", "copy", out_audio],
        check=True,
    )
    for pf in part_files:
        if os.path.exists(pf):
            os.remove(pf)


# --- 6. ORIGINAL VIDEO QUALITY + 0% ORIGINAL SOUND + NEW NARRATION ---
def render_edited_video(video_in, audio_in, video_out):
    """
    Video bilkul original quality mein (-c:v copy — zero zoom, zero color filter).
    Original aawaz 0% (puri tarah hatayi gayi), sirf nayi explainer aawaz.
    """
    cmd = [
        "ffmpeg", "-y",
        "-i", video_in,
        "-i", audio_in,
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-af", "volume=1.35",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        video_out,
    ]
    subprocess.run(cmd, check=True)
    print(f"Rendered final video (original video quality, 0% original audio): {video_out}")


# --- 7. THUMBNAIL ---
def create_thumbnail(video_in, thumb_out, series_label, season_num, target_lang="english"):
    cmd = [
        "ffmpeg", "-y",
        "-ss", "00:02:00",
        "-i", video_in,
        "-frames:v", "1",
        "-vf", "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720",
        thumb_out,
    ]
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0 or not os.path.exists(thumb_out):
        subprocess.run([
            "ffmpeg", "-y", "-ss", "00:00:25", "-i", video_in,
            "-frames:v", "1",
            "-vf", "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720",
            thumb_out,
        ], check=False)

    if not HAS_PIL or not os.path.exists(thumb_out):
        return thumb_out if os.path.exists(thumb_out) else None

    try:
        img = Image.open(thumb_out).convert("RGBA")
        img = ImageEnhance.Contrast(img).enhance(1.22)
        img = ImageEnhance.Color(img).enhance(1.30)

        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        for y in range(360, 720):
            alpha = int(((y - 360) / 360) * 230)
            draw.line([(0, y), (1280, y)], fill=(0, 0, 0, alpha))

        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if os.path.exists(font_path):
            badge_font = ImageFont.truetype(font_path, 38)
            small_badge_font = ImageFont.truetype(font_path, 30)
            title_font = ImageFont.truetype(font_path, 76)
        else:
            badge_font = ImageFont.load_default()
            small_badge_font = ImageFont.load_default()
            title_font = ImageFont.load_default()

        session_text = f"SEASON {season_num}"
        draw.rounded_rectangle([36, 30, 310, 96], radius=12, fill=(215, 25, 25, 245))
        draw.text((58, 42), session_text, font=badge_font, fill=(255, 230, 0, 255))

        lang_badge = "EN" if target_lang == "english" else "HI"
        draw.rounded_rectangle([1155, 30, 1244, 92], radius=12, fill=(20, 20, 20, 230), outline=(255, 215, 0, 255), width=3)
        draw.text((1174, 42), lang_badge, font=small_badge_font, fill=(255, 255, 255, 255))

        draw.rounded_rectangle([40, 480, 370, 534], radius=10, fill=(255, 205, 0, 245))
        draw.text((58, 491), "COMPLETED STORY", font=small_badge_font, fill=(0, 0, 0, 255))

        short_title = series_label.upper()[:22]
        x, y = 40, 558
        for dx, dy in [(-4, -4), (4, -4), (-4, 4), (4, 4), (0, 5)]:
            draw.text((x + dx, y + dy), short_title, font=title_font, fill=(0, 0, 0, 255))
        draw.text((x, y), short_title, font=title_font, fill=(255, 215, 0, 255))

        final_img = Image.alpha_composite(img, overlay).convert("RGB")
        final_img.save(thumb_out, "JPEG", quality=93)
        print(f"Custom thumbnail created: {thumb_out}")
        return thumb_out
    except Exception as e:
        print(f"Thumbnail styling skipped: {e}")
        return thumb_out


# --- 8. MASTER DESCRIPTION + AI CHAPTERS ---
def generate_master_description(series_label, season_num, target_lang, script_text):
    lang_label = "English" if target_lang == "english" else "Hindi"
    story_summary = (
        "Step into an epic world of immortal cultivation, martial arts, and high-stakes battles. "
        "Watch the complete story adapted into smooth, uninterrupted narration with zero filler."
    )
    chapters_text = "00:00 Story Begins"

    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key and script_text:
        try:
            client = genai.Client(api_key=api_key)
            sample = script_text[:6000]
            prompt = (
                f"Create a YouTube description hook + summary and 5 chapter titles based on this story narration.\n"
                f"Series: {series_label} (Season {season_num}, Language: {lang_label})\n"
                f"Script excerpt:\n{sample}\n\n"
                f"Reply ONLY in valid JSON:\n"
                f"{{\"summary\": \"3 to 4 exciting spoiler-free sentences in English\", "
                f"\"chapters\": [\"00:00 ...\", \"15:00 ...\", \"30:00 ...\", \"45:00 ...\", \"60:00 ...\"]}}"
            )
            resp = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            txt = (resp.text or "").strip()
            if txt.startswith("```"):
                txt = txt.strip("`").replace("json", "", 1).strip()
            parsed = json.loads(txt)
            if parsed.get("summary"):
                story_summary = parsed["summary"].strip()
            if parsed.get("chapters"):
                chapters_text = "\n".join(str(c) for c in parsed["chapters"])
        except Exception as e:
            print(f"Master description AI skipped: {e}")

    return (
        f"⚔️ Welcome to Realm of Legends — {series_label} | Season {season_num} (Completed {lang_label} Story Explained)\n\n"
        f"{story_summary}\n\n"
        f"Tired of unfinished stories and endless cliffhangers? At Realm of Legends, every episode is adapted into "
        f"a smooth, uninterrupted story experience—zero unnecessary filler, completely clean narration, and high quality "
        f"visuals designed to be both watched and listened to.\n\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📌 EPISODE DETAILS\n"
        f"• Series: {series_label}\n"
        f"• Season: {season_num}\n"
        f"• Language: {lang_label}\n"
        f"• Style: Story Narration\n\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"⏱️ CHAPTERS\n"
        f"{chapters_text}\n\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"💬 Which moment or fight surprised you the most? Drop your thoughts in the comments below!\n"
        f"If you enjoyed this story, hit Like and Subscribe to Realm of Legends so you never miss the next part.\n\n"
        f"#RealmOfLegends #Donghua #Cultivation #StoryExplained #MartialArts #ChineseAnime"
    )


# --- 9. UPLOAD AS PRIVATE ---
def upload_video(youtube, file_path, title, description, thumb_path=None):
    youtube = get_youtube_client()
    body = {
        "snippet": {
            "title": title[:95],
            "description": description,
            "tags": ["donghua", "chinese anime", "cultivation", "story explained", "realm of legends", "completed story"],
            "categoryId": "24",
        },
        "status": {
            "privacyStatus": "private",
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(file_path, chunksize=5 * 1024 * 1024, resumable=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    res = None
    while res is None:
        try:
            status, res = req.next_chunk()
            if status:
                print(f"Uploading... {int(status.progress() * 100)}%")
        except Exception as e:
            print(f"Upload hiccup ({e}), retrying in 10s...")
            time.sleep(10)

    vid_id = res["id"]
    print(f"Uploaded successfully (PRIVATE)! Video ID: {vid_id}")

    if thumb_path and os.path.exists(thumb_path):
        try:
            youtube.thumbnails().set(
                videoId=vid_id,
                media_body=MediaFileUpload(thumb_path, mimetype="image/jpeg"),
            ).execute()
            print(f"Thumbnail uploaded successfully for Video ID: {vid_id}")
        except Exception as e:
            print(f"Thumbnail upload skipped: {e}")


# --- MAIN ---
def main():
    video_url = os.environ.get("VIDEO_URL", "").strip()
    language_choice = os.environ.get("LANGUAGE", "english").strip().lower()
    custom_series = os.environ.get("CUSTOM_SERIES_NAME", "").strip()

    if not video_url:
        raise ValueError("VIDEO_URL is empty! Please paste a video link when running the workflow.")

    languages = ["english", "hindi"] if language_choice == "both" else [language_choice if language_choice in VOICE_MAP else "english"]

    youtube = get_youtube_client()
    ch = youtube.channels().list(part="snippet", mine=True).execute()
    print(f"Connected to YouTube Channel: '{ch['items'][0]['snippet']['title']}'")

    progress = load_progress()
    series_map = progress.setdefault("series_map", {})

    raw_video = "source_full.mp4"
    info = get_video_info(video_url)
    print(f"Source Title: {info['title']} | Duration: {info['duration'] // 60} min")
    download_full_video(video_url, raw_video)

    chunk_files = extract_original_audio_chunks(raw_video)

    for lang in languages:
        print(f"\n=== Processing Language: {lang.upper()} ===")
        script_text = explain_audio_chunks(chunk_files, target_lang=lang)
        series_name, season_num = resolve_series_name_and_season(info["title"], script_text, series_map, custom_series)

        lang_tag = "English" if lang == "english" else "Hindi"
        upload_title = f"(Completed) SEASON {season_num} {series_name} | Full {lang_tag} Story Explained"

        dub_audio = f"narration_{lang}.mp3"
        final_video = f"final_{lang}.mp4"
        thumb_path = f"thumb_{lang}.jpg"

        asyncio.run(text_to_speech(script_text, dub_audio, target_lang=lang))
        render_edited_video(raw_video, dub_audio, final_video)
        thumb_file = create_thumbnail(raw_video, thumb_path, series_name, season_num, target_lang=lang)
        upload_desc = generate_master_description(series_name, season_num, lang, script_text)

        upload_video(youtube, final_video, upload_title, upload_desc, thumb_file)

        series_map[series_name] = season_num
        save_progress(progress)


if __name__ == "__main__":
    main()
