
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


# --- 1. DOWNLOAD ANY URL (NO LENGTH LIMIT) ---
def get_video_info(url):
    cmd = ["yt-dlp", "--dump-json", "--no-playlist", url]
    if os.path.exists("cookies.txt") and os.path.getsize("cookies.txt") > 10:
        cmd.extend(["--cookies", "cookies.txt"])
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
    cmd = [
        "yt-dlp",
        "-f", "bv*+ba/best",
        "--merge-output-format", "mp4",
        "--no-playlist",
        "--ignore-errors",
        "--skip-unavailable-fragments",
        "-o", out_path,
        url,
    ]
    if os.path.exists("cookies.txt") and os.path.getsize("cookies.txt") > 10:
        cmd.extend(["--cookies", "cookies.txt"])
    subprocess.run(cmd, check=False)
    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        raise RuntimeError(f"Download failed for URL: {url}")
    print(f"Downloaded full video: {out_path} ({os.path.getsize(out_path) // (1024*1024)} MB)")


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
        cleaned.append(s.
