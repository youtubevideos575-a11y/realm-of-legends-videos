
import time
import os
import re
import json
import urllib.request
import urllib.parse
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
SINGLE_VIDEO_LIMIT_SEC = 5400  # 1.5 hours (90 minutes) per part
CHUNK_DURATION_SEC = 180       # 3-minute audio chunks for clean, loop-free Gemini translation

SLOTS = {
    "morning": {
        "label": "Martial Arts / Cultivation Donghua",
        "query": "donghua 2025",
    },
    "afternoon": {
        "label": "Action / Power Donghua",
        "query": "donghua 2026",
    },
    "evening": {
        "label": "Cultivation / Fantasy Donghua",
        "query": "donghua cultivation",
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
        "morning": {"video_id": None, "url": "", "title": "", "series_name": "", "season": 1, "part": 0, "total_parts": 1, "done_ids": []},
        "afternoon": {"video_id": None, "url": "", "title": "", "series_name": "", "season": 1, "part": 0, "total_parts": 1, "done_ids": []},
        "evening": {"video_id": None, "url": "", "title": "", "series_name": "", "season": 1, "part": 0, "total_parts": 1, "done_ids": []},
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


def find_dailymotion_video(query, done_ids):
    params = urllib.parse.urlencode({
        "search": query,
        "fields": "id,title,duration,url",
        "limit": 50,
        "longer_than": 40,  # कम से कम 40 मिनट (ताकि 45 min का Part 1 न छूटे)
        "sort": "recent",   # नए (2025/2026) डोंगुआ सबसे पहले उठाने के लिए
    })
    api_url = f"https://api.dailymotion.com/videos?{params}"
    req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    must_have = [
        "donghua", "cultivation", "cultivator", "sect",
        "immortal", "murim", "qi ", "alchemy", "heavenly",
        "supreme", "emperor", "overpowered", "reincarnat", "dungeon"
    ]
    bad_words = [
        "manhwa", "manhua", "manga", "recap", "recapped", "comic",
        "webtoon", "panel", "explained", "summary", "slideshow",
        "documentary", "shaolin", "kung fu", "bruce lee", "live action",
        "ceo", "billionaire", "pregnant", "romance", "romantic",
        "kiss", "school", "slice of life", "wedding", "baby"
    ]

    # पार्ट 2, 3, E-2, E-3, Season 2, 3 को सीधे शुरू में उठाने से रोकेगा
    sequel_pattern = re.compile(
        r"\b(part|pt|ep|episode|e|season|s)\s*[-:]?\s*([2-9]|[1-9]\d+)\b"
    )

    for item in data.get("list", []):
        vid = item["id"]
        title_lower = item.get("title", "").lower()
        if vid in done_ids:
            continue
        if any(bad in title_lower for bad in bad_words):
            continue
        # सिर्फ़ तभी उठाएगा जब टाइटल में donghua / anime / animation लिखा हो
        if not any(tag in title_lower for tag in ["donghua", "anime", "animation"]):
            continue
        if sequel_pattern.search(title_lower):
            continue  # Part 2/3/E-3 सीधे छोड़ देगा
        if any(good in title_lower for good in must_have):
            return vid, item["title"], int(item.get("duration", 1800)), item["url"]

    return None, None, 0, None


def download_video(url, out_path, start_sec=None, end_sec=None):
    cmd = [
        "yt-dlp",
        "-f", "bv*+ba/best",  # जो भी सबसे ऊँची क्वालिटी (4K/2K/1080p/720p) उपलब्ध हो वही उठाएगा
        "--merge-output-format", "mp4",
        "--ignore-errors",
        "--skip-unavailable-fragments",
        "-o", out_path,
    ]
    if start_sec is not None and end_sec is not None:
        cmd += ["--download-sections", f"*{start_sec}-{end_sec}", "--force-keyframes-at-cuts"]
    cmd.append(url)
    subprocess.run(cmd, check=False)
    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        raise RuntimeError(f"Download failed completely: {out_path} not created.")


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
        f"You are organizing a YouTube channel for donghua and anime dubs.\n"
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
            model="gemini-3.5-flash-lite",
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


def remove_repetition_loop(text):
    # किसी एक वाक्य ही नहीं, बल्कि बार-बार दोहराए गए पूरे पैराग्राफ़ को भी हटाता है
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    cleaned = []
    seen = set()
    for s in sentences:
        norm = re.sub(r'\W+', '', s.lower())
        if not norm or norm in seen:
            continue
        seen.add(norm)
        cleaned.append(s.strip())
    return " ".join(cleaned)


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
            "Do NOT repeat the same sentence or dialogue in a loop. "
            "Do NOT invent a new story or add extra commentary or jokes. "
            "Output ONLY the spoken English translation text with no timestamps, speaker labels, or markdown."
        )
        for attempt in range(5):
            try:
                resp = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=[audio_file, prompt],
                )
                if resp.text:
                    clean_chunk = remove_repetition_loop(resp.text.strip())
                    if clean_chunk:
                        full_translation.append(clean_chunk)
                break
            except Exception as e:
                if "503" in str(e) or "UNAVAILABLE" in str(e):
                    print(f"Server busy (503). Waiting 25s before retry ({attempt + 1}/5)...")
                    time.sleep(25)
                else:
                    raise e
        try:
            client.files.delete(name=audio_file.name)
        except Exception:
            pass

    return " ".join(full_translation)


def split_text_into_safe_chunks(text, max_chars=1200):
    # पूरे वाक्य पर ही तोड़ेगा ताकि कोई शब्द बीच से न कटे
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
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


async def text_to_speech(text, out_audio):
    parts = split_text_into_safe_chunks(text, max_chars=1200)
    part_files = []
    for i, part in enumerate(parts):
        clean_part = part.replace("*", "").replace("#", "").strip()
        if not clean_part:
            continue
        p_file = f"tts_part_{i:03d}.mp3"
        saved = False
        for attempt in range(4):
            try:
                communicate = edge_tts.Communicate(clean_part, "en-US-ChristopherNeural")
                await communicate.save(p_file)
                if os.path.exists(p_file) and os.path.getsize(p_file) > 1000:
                    saved = True
                    break
            except Exception as e:
                print(f"TTS part {i+1}/{len(parts)} failed (attempt {attempt+1}/4): {e}")
                await asyncio.sleep(5)
        if saved:
            part_files.append(p_file)
        else:
            print(f"Skipping empty/failed TTS part {i+1}/{len(parts)}")

    if not part_files:
        raise RuntimeError("No TTS audio parts were generated!")

    with open("tts_list.txt", "w", encoding="utf-8") as f:
        for pf in part_files:
            f.write(f"file '{pf}'\n")

    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "tts_list.txt", "-c", "copy", out_audio],
        check=True,
    )
    for pf in part_files:
        if os.path.exists(pf):
            os.remove(pf)


def merge_video_audio(video_in, audio_in, video_out):
    # बैकग्राउंड साउंड को एकदम कम (5%) और ऊपर की इंग्लिश आवाज़ को तेज़ और साफ़ (130%) रखेगा
    cmd = [
        "ffmpeg", "-y",
        "-i", video_in,
        "-i", audio_in,
        "-filter_complex", "[0:a]volume=0.05[bg];[1:a]volume=1.3[fg];[bg][fg]amix=inputs=2:duration=shortest:dropout_transition=2[aout]",
        "-c:v", "copy",
        "-c:a", "aac",
        "-map", "0:v:0",
        "-map", "[aout]",
        "-shortest",
        video_out,
    ]
    subprocess.run(cmd, check=True)


def upload_video(youtube, file_path, title, description):
    youtube = get_youtube_client()  # ताज़ा कनेक्शन और टोकन के लिए
    body = {
        "snippet": {
            "title": title[:95],
            "description": description,
            "tags": ["donghua", "chinese anime", "cultivation", "realm of legends", "dubbed"],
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

    if not state.get("video_id") or not state.get("url") or state.get("part", 0) >= total_parts_prev:
        vid, title, duration, url = find_dailymotion_video(SLOTS[slot]["query"], state.get("done_ids", []))
        if not vid:
            raise RuntimeError(f"No new Dailymotion video found for query: {SLOTS[slot]['query']}")
        state["video_id"] = vid
        state["url"] = url
        state["title"] = title
        state["duration"] = duration
        state["part"] = 1

        series_name, season = resolve_series_name_and_season(title, series_map)
        state["series_name"] = series_name
        state["season"] = season

        total_parts = max(1, duration // SINGLE_VIDEO_LIMIT_SEC)
        state["total_parts"] = total_parts
        print(
            f"Selected Dailymotion Video ({duration // 60} min): {series_name} | Season {season} — "
            f"URL: {url} — Splitting into {total_parts} part(s)."
        )
    else:
        state["part"] += 1
        url = state["url"]
        duration = state.get("duration", 1800)
        if not state.get("series_name"):
            series_name, season = resolve_series_name_and_season(state["title"], series_map)
            state["series_name"] = series_name
            state["season"] = season
        print(
            f"Continuing Dailymotion Video: {state['series_name']} | Season {state['season']} - "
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
            f"Realm of Legends presents {series_label} - Season {season_num} (Full Video, English Dub)."
        )
    else:
        seg_len = duration // total_parts
        start_sec = (state["part"] - 1) * seg_len
        end_sec = duration if state["part"] == total_parts else state["part"] * seg_len
        download_video(url, raw_video, start_sec, end_sec)
        upload_title = f"{series_label} | Season {season_num} Part {state['part']} (English Dub)"
        upload_desc = (
            f"Realm of Legends presents {series_label} - Season {season_num} Part {state['part']} (English Dub)."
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
