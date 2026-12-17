import os
import json
import re
import subprocess
import datetime
import asyncio
import glob
import edge_tts
from google import genai
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# --- CONFIGURATION ---
PROGRESS_FILE = "progress.json"
COOKIES_FILE = "cookies.txt"
SINGLE_VIDEO_LIMIT_SEC = 5400  # 1.5 hours (90 minutes) minimum per part
CHUNK_DURATION_SEC = 600       # 10-minute audio chunks for safe Gemini translation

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
            data = json.load(f)
            if "series_map" not in data:
                data["series_map"] = {}
            return data
    return {
        "morning": {"video_id": None, "title": "", "series_name": "", "season": 1, "part": 0, "total_parts": 1, "done_ids": []},
        "afternoon": {"video_id": None, "title": "", "series_name": "", "season": 1, "part": 0, "total_parts": 1, "done_ids": []},
        "evening": {"video_id": None, "title": "", "series_name": "", "season": 1, "part": 0, "total_parts": 1, "done_ids": []},
        "series_map": {},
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


def get_video_duration_api(youtube, video_id):
    res = youtube.videos().list(part="contentDetails", id=video_id).execute()
    items = res.get("items", [])
    if not items:
        return 3600
    iso_dur = items[0]["contentDetails"]["duration"]
    match = re.match(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", iso_dur)
    if not match:
        return 3600
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    seconds = int(match.group(3) or 0)
    return hours * 3600 + minutes * 60 + seconds


def download_video(url, out_path, start_sec=None, end_sec=None):
    base_attempts = [
        ["yt-dlp", "--extractor-args", "youtube:player_client=tv,web", "--js-runtimes", "node", "--remote-components", "ejs:github"],
        ["yt-dlp", "--extractor-args", "youtube:player_client=mweb", "--js-runtimes", "node", "--remote-components", "ejs:github"],
        ["yt-dlp", "--extractor-args", "youtube:player_client=android,ios"],
    ]
    if os.path.exists(COOKIES_FILE) and os.path.getsize(COOKIES_FILE) > 0:
        base_attempts.insert(0, ["yt-dlp", "--cookies", COOKIES_FILE, "--js-runtimes", "node", "--remote-components", "ejs:github"])

    last_err = None
    for base_cmd in base_attempts:
        cmd = base_cmd + [
            "-f", "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]/best",
            "--ignore-errors",
            "-o", out_path,
        ]
        if start_sec is not None and end_sec is not None:
            cmd += ["--download-sections", f"*{start_sec}-{end_sec}", "--force-keyframes-at-cuts"]
        cmd.append(url)
        try:
            subprocess.run(cmd, check=True)
            if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                return
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"All yt-dlp download methods failed: {last_err}")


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


def resolve_series_name_and_season(raw_title, series_map):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return raw_title[:60], 1

    client = genai.Client(api_key=api_key)
    existing_names = list(series_map.keys())
    prompt = (
        f"You are organizing a YouTube channel for manga/manhwa/donghua recaps.\n"
        f"Original video title: '{raw_title}'\n"
        f"Already used series names on this channel: {json.dumps(existing_names)}\n\n"
        f"Task:\n"
        f"1. If this video is clearly another season or continuation of one of the existing series names above, "
        f"reuse that EXACT same series name.\n"
        f"2. Otherwise, create a clean, catchy English series name based on the story (max 6 words, NO 'Part', 'Season', 'Recap', or emojis).\n"
        f"3. Identify the season number from the title if mentioned (e.g., Season 2 -> 2), else default to 1.\n\n"
        f"Reply ONLY in valid JSON like: {{\"series_name\": \"...\", \"season\": 1}}"
    )
    try:
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        text = resp.text.strip()
        if text.startswith("```"):
            text = text.strip("`").replace("json", "", 1).strip()
        parsed = json.loads(text)
        name = parsed.get("series_name", raw_title[:60]).strip()
        season = int(parsed.get("season", 1))
        if name in series_map and season <= series_map[name]:
            season = series_map[name] + 1
        return name, season
    except Exception:
        return raw_title[:60], 1


def translate_audio_chunks_to_english(chunk_files):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY secret is missing!")
    client = genai.Client(api_key=api_key)

    full_translation = []
    for idx, audio_path in enumerate(chunk_files, start=1):
        print(f"Translating audio chunk {idx}/{len(chunk_files)}: {audio_path}")
        audio_file = client.files.upload(file=audio_path)
        prompt = (
            "Listen carefully to this audio and directly translate everything spoken into natural, clear English. "
            "Keep the exact meaning, flow, and pacing of the original speaker. "
            "Do NOT invent a new story or add extra commentary. "
            "Output ONLY the spoken English translation text with no timestamps, speaker labels, or markdown."
        )
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[audio_file, prompt],
        )
        if resp.text:
            full_translation.append(resp.text.strip())
        try:
            client.files.delete(name=audio_file.name)
        except Exception:
            pass

    return " ".join(full_translation)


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
    series_map = progress.setdefault("series_map", {})
    state = progress[slot]
    total_parts_prev = state.get("total_parts", 1)

    if not state.get("video_id") or state.get("part", 0) >= total_parts_prev:
        vid, title = find_cc_video(youtube, SLOTS[slot]["query"], state.get("done_ids", []))
        if not vid:
            raise RuntimeError(f"No new Creative Commons video found for query: {SLOTS[slot]['query']}")
        state["video_id"] = vid
        state["title"] = title
        state["part"] = 1

        series_name, season = resolve_series_name_and_season(title, series_map)
        state["series_name"] = series_name
        state["season"] = season

        url = "https://" + "www.you" + "tube" + ".com/watch?v=" + vid
        duration = get_video_duration_api(youtube, vid)
        total_parts = max(1, duration // SINGLE_VIDEO_LIMIT_SEC)
        state["total_parts"] = total_parts
        print(
            f"Selected CC Video ({duration // 60} min): {series_name} | Season {season} — "
            f"Splitting into {total_parts} part(s) (min 90 min each)."
        )
    else:
        state["part"] += 1
        url = "https://" + "www.you" + "tube" + ".com/watch?v=" + state["video_id"]
        duration = get_video_duration_api(youtube, state["video_id"])
        if not state.get("series_name"):
            series_name, season = resolve_series_name_and_season(state["title"], series_map)
            state["series_name"] = series_name
            state["season"] = season
        print(
            f"Continuing CC Video: {state['series_name']} | Season {state['season']} - "
            f"Part {state['part']}/{state['total_parts']}"
        )

    raw_video = "raw_part.mp4"
    dub_audio = "dub_part.mp3"
    final_video = "final_part.mp4"

    series_label = state["series_name"]
    season_num = state.get("season", 1)
    total_parts = state["total_parts"]

    if total_parts == 1:
        download_video(url, raw_video)
        upload_title = f"{series_label} | Season {season_num} (Full English Dub)"
        upload_desc = (
            f"Realm of Legends presents {series_label} - Season {season_num} (Full Video, English Dub).\n"
            f"Source licensed under Creative Commons."
        )
    else:
        seg_len = duration // total_parts
        start_sec = (state["part"] - 1) * seg_len
        end_sec = duration if state["part"] == total_parts else state["part"] * seg_len
        download_video(url, raw_video, start_sec, end_sec)
        upload_title = f"{series_label} | Season {season_num} Part {state['part']} (English Dub)"
        upload_desc = (
            f"Realm of Legends presents {series_label} - Season {season_num} Part {state['part']} (English Dub).\n"
            f"Source licensed under Creative Commons."
        )

    chunk_files = extract_original_audio_chunks(raw_video)
    english_text = translate_audio_chunks_to_english(chunk_files)
    asyncio.run(text_to_speech(english_text, dub_audio))
    merge_video_audio(raw_video, dub_audio, final_video)
    upload_video(youtube, final_video, upload_title, upload_desc)

    if state["part"] >= total_parts:
        state.setdefault("done_ids", []).append(state["video_id"])
        series_map[series_label] = season_num
    save_progress(progress)


if __name__ == "__main__":
    main()
