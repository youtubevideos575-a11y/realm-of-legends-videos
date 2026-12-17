
import os
import json
import subprocess
import datetime
import asyncio
import edge_tts
from google import genai
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# --- CONFIGURATION ---
PROGRESS_FILE = "progress.json"
COOKIES_FILE = "cookies.txt"

SLOTS = {
    "morning": {
        "label": "Martial Arts / Murim CC Dub",
        "query": "manhwa recap creative commons",
    },
    "afternoon": {
        "label": "System / Dungeon CC Dub",
        "query": "anime recap explained creative commons",
    },
    "evening": {
        "label": "Cultivation / Fantasy CC Dub",
        "query": "cultivation manhua recap creative commons",
    },
}

# --- HELPERS ---
def get_current_slot():
    target = os.environ.get("TARGET_SLOT", "AUTO").strip().lower()
    if target in SLOTS:
        return target
    ist_now = datetime.datetime.utcnow() + datetime.timedelta(hours=5, minutes=30)
    hour = ist_now.hour
    if hour < 11:
        return "morning"
    elif hour < 16:
        return "afternoon"
    else:
        return "evening"


def load_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "morning": {"video_id": None, "title": "", "part": 0, "done_ids": []},
        "afternoon": {"video_id": None, "title": "", "part": 0, "done_ids": []},
        "evening": {"video_id": None, "title": "", "part": 0, "done_ids": []},
    }


def save_progress(data):
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def get_youtube_client():
    token_json = os.environ.get("TOKEN_JSON_2")
    if not token_json:
        raise ValueError("TOKEN_JSON_2 secret is missing!")
    creds = Credentials.from_authorized_user_info(json.loads(token_json))
    return build("youtube", "v3", credentials=creds)


def find_cc_video(youtube, query, done_ids):
    res = youtube.search().list(
        q=query,
        part="snippet",
        type="video",
        videoLicense="creativeCommon",
        videoDuration="long",
        maxResults=15,
    ).execute()
    for item in res.get("items", []):
        vid = item["id"]["videoId"]
        if vid not in done_ids:
            return vid, item["snippet"]["title"]
    return None, None


def get_video_duration(url):
    cmd = ["yt-dlp"]
    if os.path.exists(COOKIES_FILE):
        cmd += ["--cookies", COOKIES_FILE]
    cmd += ["--get-duration", url]
    out = subprocess.check_output(cmd, text=True).strip()
    parts = [int(p) for p in out.split(":")]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    elif len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0]


def download_segment(url, start_sec, end_sec, out_path):
    cmd = ["yt-dlp"]
    if os.path.exists(COOKIES_FILE):
        cmd += ["--cookies", COOKIES_FILE]
    cmd += [
        "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best",
        "--download-sections", f"*{start_sec}-{end_sec}",
        "--force-keyframes-at-cuts",
        "-o", out_path,
        url,
    ]
    subprocess.run(cmd, check=True)


def generate_english_script(title, part_num):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY secret is missing!")
    client = genai.Client(api_key=api_key)
    prompt = (
        f"Write an engaging, fast-paced English anime/manhwa recap narration script "
        f"for Part {part_num} of 5 of the story titled '{title}'. "
        f"Keep it natural, exciting, and roughly 450 words long. "
        f"Output ONLY the spoken narration text with no stage directions or markdown."
    )
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return resp.text.strip()


async def text_to_speech(text, out_audio):
    communicate = edge_tts.Communicate(text, "en-US-ChristopherNeural")
    await communicate.save(out_audio)


def merge_video_audio(video_in, audio_in, video_out):
    cmd = [
        "ffmpeg", "-y",
        "-i", video_in,
        "-i", audio_in,
        "-c:v", "copy",
        "-c:a", "aac",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-shortest",
        video_out,
    ]
    subprocess.run(cmd, check=True)


def upload_video(youtube, file_path, title, description):
    body = {
        "snippet": {
            "title": title[:95],
            "description": description,
            "tags": ["manhwa recap", "anime recap", "realm of legends", "dubbed"],
            "categoryId": "24",
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(file_path, chunksize=-1, resumable=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    res = req.execute()
    print(f"Uploaded successfully! Video ID: {res['id']}")


def main():
    youtube = get_youtube_client()
    ch = youtube.channels().list(part="snippet", mine=True).execute()
    ch_name = ch["items"][0]["snippet"]["title"]
    print(f"Connected to YouTube Channel: '{ch_name}'")

    slot = get_current_slot()
    print(f"Selected slot: {slot}")
    print(f"=== Running {slot.capitalize()} Slot ({SLOTS[slot]['label']}) ===")

    progress = load_progress()
    state = progress[slot]

    if not state.get("video_id") or state.get("part", 0) >= 5:
        vid, title = find_cc_video(youtube, SLOTS[slot]["query"], state.get("done_ids", []))
        if not vid:
            raise RuntimeError(f"No new Creative Commons video found for query: {SLOTS[slot]['query']}")
        state["video_id"] = vid
        state["title"] = title
        state["part"] = 1
        print(f"Selected CC Video: {title} ({vid})")
    else:
        state["part"] += 1
        print(f"Continuing CC Video: {state['title']} ({state['video_id']}) - Part {state['part']}")

    url = f"https://www.youtube.com/watch?v={state['video_id']}"
    duration = get_video_duration(url)
    seg_len = max(60, duration // 5)
    start_sec = (state["part"] - 1) * seg_len
    end_sec = duration if state["part"] == 5 else state["part"] * seg_len

    raw_video = "raw_part.mp4"
    dub_audio = "dub_part.mp3"
    final_video = "final_part.mp4"

    download_segment(url, start_sec, end_sec, raw_video)
    script = generate_english_script(state["title"], state["part"])
    asyncio.run(text_to_speech(script, dub_audio))
    merge_video_audio(raw_video, dub_audio, final_video)

    upload_title = f"{state['title']} | Part {state['part']} (English Dub)"
    upload_desc = (
        f"Realm of Legends presents Part {state['part']} of {state['title']}.\n"
        f"Source licensed under Creative Commons."
    )
    upload_video(youtube, final_video, upload_title, upload_desc)

    if state["part"] == 5:
        state.setdefault("done_ids", []).append(state["video_id"])
    save_progress(progress)


if __name__ == "__main__":
    main()
