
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
from google.genai import types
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
TARGET_DURATION_SEC = 5400     # कम से कम 1.5 घंटा (90 मिनट) प्रति वीडियो
CHUNK_DURATION_SEC = 180       # 3-minute audio chunks for clean, loop-free Gemini translation

SLOTS = {
    "morning": {
        "label": "Chinese Cultivation Donghua",
        "query": "donghua cultivation",
    },
    "afternoon": {
        "label": "Chinese Cultivation Donghua",
        "query": "donghua immortal",
    },
    "evening": {
        "label": "Chinese Cultivation Donghua",
        "query": "chinese donghua",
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
        "morning": {"video_id": None, "url": "", "title": "", "series_name": "", "season": 1, "duration": 0, "resume_offset": 0, "part": 0, "done_ids": []},
        "afternoon": {"video_id": None, "url": "", "title": "", "series_name": "", "season": 1, "duration": 0, "resume_offset": 0, "part": 0, "done_ids": []},
        "evening": {"video_id": None, "url": "", "title": "", "series_name": "", "season": 1, "duration": 0, "resume_offset": 0, "part": 0, "done_ids": []},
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


def is_real_chinese_donghua_ai(title, thumbnail_url):
    """Gemini ko video ka title aur thumbnail dikha kar check karta hai ki yeh asli Chinese donghua/anime hai ya nahi."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key or not thumbnail_url:
        return True

    try:
        req = urllib.request.Request(thumbnail_url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            img_bytes = resp.read()

        client = genai.Client(api_key=api_key)
        prompt = (
            f"Video title: '{title}'\n\n"
            "Look at the thumbnail image and title. Is this an animated Chinese donghua / anime "
            "(cultivation, martial arts, fantasy, immortal, action animation)?\n"
            "Reply ONLY 'YES' if it is animated Chinese donghua/anime.\n"
            "Reply ONLY 'NO' if it is a real-life vlog, temple/travel video, documentary, real human actors, "
            "news, podcast, or still-image comic/manhwa panel."
        )
        resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                prompt,
            ],
        )
        answer = (resp.text or "").strip().upper()
        print(f"AI Check [{answer}] -> {title}")
        return answer.startswith("YES")
    except Exception as e:
        print(f"AI check skipped for '{title}': {e}")
        return False


def find_dailymotion_video(query, blocked_ids):
    fallback_queries = [
        query,
        "donghua",
        "donghua full",
        "donghua eng sub",
        "donghua cultivation",
        "chinese anime",
        "chinese animation",
        "donghua movie",
        "donghua 2025",
        "donghua 2026",
    ]

    bad_words = [
        "manhwa", "manhua", "manga", "recap", "recapped", "comic",
        "motion comic", "webtoon", "panel", "explained", "summary",
        "slideshow", "still image", "photo", "picture", "novel",
        "documentary", "shaolin", "kung fu", "bruce lee", "live action",
        "vlog", "travel", "tour", "temple", "buddha", "walk",
        "walking", "museum", "park", "nature", "scenery", "4k walk",
        "ceo", "billionaire", "pregnant", "romance", "romantic",
        "kiss", "school", "slice of life", "wedding", "baby"
    ]

    for q in fallback_queries:
        for sort_by in ["relevance", "visited"]:
            params = urllib.parse.urlencode({
                "search": q,
                "fields": "id,title,duration,url,thumbnail_url",
                "limit": 50,
                "longer_than": 1800,  # कम से कम 30 मिनट का वीडियो
                "sort": sort_by,
            })
            api_url = f"https://api.dailymotion.com/videos?{params}"
            try:
                req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except Exception as e:
                print(f"Search error for '{q}': {e}")
                continue

            for item in data.get("list", []):
                vid = item["id"]
                title = item.get("title", "")
                title_lower = title.lower()
                duration = int(item.get("duration", 0))
                thumb_url = item.get("thumbnail_url", "")

                if vid in blocked_ids or duration < 1800:
                    continue
                if any(bad in title_lower for bad in bad_words):
                    continue

                if is_real_chinese_donghua_ai(title, thumb_url):
                    print(f"Matched & AI-Verified using '{q}' ({sort_by}): {title}")
                    return vid, title, duration, item["url"]

    return None, None, 0, None


def download_video_segment(url, out_path, start_sec, end_sec):
    cmd = [
        "yt-dlp",
        "-f", "bv*+ba/best",
        "--merge-output-format", "mp4",
        "--ignore-errors",
        "--skip-unavailable-fragments",
        "--download-sections", f"*{start_sec}-{end_sec}",
        "--force-keyframes-at-cuts",
        "-o", out_path,
        url,
    ]
    subprocess.run(cmd, check=False)
    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        raise RuntimeError(f"Download failed completely: {out_path} not created.")


def concat_videos(video_files, output_path):
    if len(video_files) == 1:
        if video_files[0] != output_path:
            os.replace(video_files[0], output_path)
        return

    with open("video_concat_list.txt", "w", encoding="utf-8") as f:
        for vf in video_files:
            f.write(f"file '{vf}'\n")

    res = subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "video_concat_list.txt", "-c", "copy", output_path],
        check=False,
    )
    if res.returncode != 0 or not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        inputs = []
        filter_parts = []
        for idx, vf in enumerate(video_files):
            inputs += ["-i", vf]
            filter_parts.append(
                f"[{idx}:v]scale=1280:720:force_original_aspect_ratio=decrease,"
                f"pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1[v{idx}];"
                f"[{idx}:a]aformat=sample_rates=44100:channel_layouts=stereo[a{idx}];"
            )
        concat_inputs = "".join(f"[v{i}][a{i}]" for i in range(len(video_files)))
        filter_str = "".join(filter_parts) + f"{concat_inputs}concat=n={len(video_files)}:v=1:a=1[vout][aout]"
        subprocess.run(
            ["ffmpeg", "-y"] + inputs + ["-filter_complex", filter_str, "-map", "[vout]", "-map", "[aout]", "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", output_path],
            check=True,
        )


def collect_90min_video(state, query, raw_video_out, global_blocked_ids=None):
    done_ids = state.setdefault("done_ids", [])
    blocked = set(done_ids) | (set(global_blocked_ids) if global_blocked_ids else set())
    collected_files = []
    collected_sec = 0
    seg_index = 0

    while collected_sec < TARGET_DURATION_SEC:
        if not state.get("video_id") or not state.get("url"):
            vid, title, duration, url = find_dailymotion_video(query, blocked)
            if not vid:
                if collected_files:
                    break
                raise RuntimeError(f"No new Chinese cultivation donghua found for query: {query}")
            state["video_id"] = vid
            state["url"] = url
            state["title"] = title
            state["duration"] = duration
            state["resume_offset"] = 0
            blocked.add(vid)
            print(f"Picked new video ({duration // 60} min): {title} — {url}")

        start_sec = int(state.get("resume_offset", 0))
        duration = int(state.get("duration", 0))
        available_sec = max(0, duration - start_sec)

        if available_sec <= 60:
            if state["video_id"] not in done_ids:
                done_ids.append(state["video_id"])
            blocked.add(state["video_id"])
            state["video_id"] = None
            state["url"] = ""
            state["resume_offset"] = 0
            continue

        needed_sec = TARGET_DURATION_SEC - collected_sec
        take_sec = min(available_sec, needed_sec)
        end_sec = start_sec + take_sec

        seg_file = f"seg_{seg_index}.mp4"
        print(f"Downloading segment {seg_index + 1}: {start_sec}s to {end_sec}s ({take_sec // 60} min) from {state['title']}")
        download_video_segment(state["url"], seg_file, start_sec, end_sec)
        collected_files.append(seg_file)
        collected_sec += take_sec
        seg_index += 1

        if end_sec >= duration - 10:
            if state["video_id"] not in done_ids:
                done_ids.append(state["video_id"])
            blocked.add(state["video_id"])
            state["video_id"] = None
            state["url"] = ""
            state["resume_offset"] = 0
        else:
            state["resume_offset"] = end_sec
            break

    concat_videos(collected_files, raw_video_out)
    for f in collected_files:
        if f != raw_video_out and os.path.exists(f):
            os.remove(f)
    print(f"Prepared combined video of ~{collected_sec // 60} minutes at {raw_video_out}")


def create_thumbnail(video_in, thumb_out, series_label, part_num):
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
            "ffmpeg", "-y", "-ss", "00:00:30", "-i", video_in,
            "-frames:v", "1",
            "-vf", "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720",
            thumb_out,
        ], check=False)

    if not HAS_PIL or not os.path.exists(thumb_out):
        return thumb_out if os.path.exists(thumb_out) else None

    try:
        img = Image.open(thumb_out).convert("RGBA")
        img = ImageEnhance.Contrast(img).enhance(1.15)
        img = ImageEnhance.Color(img).enhance(1.2)

        overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        for y in range(380, 720):
            alpha = int(((y - 380) / 340) * 210)
            draw.line([(0, y), (1280, y)], fill=(0, 0, 0, alpha))

        badge_text = f"PART {part_num}  •  90 MIN ENGLISH DUB"
        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if os.path.exists(font_path):
            badge_font = ImageFont.truetype(font_path, 34)
            title_font = ImageFont.truetype(font_path, 66)
        else:
            badge_font = ImageFont.load_default()
            title_font = ImageFont.load_default()

        draw.rounded_rectangle([40, 36, 590, 96], radius=14, fill=(220, 30, 30, 240))
        draw.text((62, 48), badge_text, font=badge_font, fill=(255, 255, 255, 255))

        short_title = series_label.upper()[:28]
        x, y = 50, 560
        for dx, dy in [(-3, -3), (3, -3), (-3, 3), (3, 3)]:
            draw.text((x + dx, y + dy), short_title, font=title_font, fill=(0, 0, 0, 255))
        draw.text((x, y), short_title, font=title_font, fill=(255, 215, 0, 255))

        final_img = Image.alpha_composite(img, overlay).convert("RGB")
        final_img.save(thumb_out, "JPEG", quality=92)
        print(f"Thumbnail created: {thumb_out}")
        return thumb_out
    except Exception as e:
        print(f"Thumbnail styling skipped: {e}")
        return thumb_out


def generate_story_description(series_label, season_num, part_num, english_text):
    default_summary = (
        "Step into a world of cultivation, martial arts, and epic immortal battles. "
        "Watch the full uninterrupted Chinese Donghua dubbed cleanly into English."
    )
    story_summary = default_summary

    api_key = os.environ.get("GEMINI_API_KEY")
    if api_key and english_text:
        try:
            client = genai.Client(api_key=api_key)
            sample_text = english_text[:4000]
            prompt = (
                f"Write a short, exciting 3 to 4 sentence YouTube video description summary for this Chinese cultivation donghua episode.\n"
                f"Series: {series_label} (Season {season_num}, Part {part_num})\n"
                f"Transcript excerpt:\n{sample_text}\n\n"
                f"Rules:\n"
                f"- Summarize only what actually happens in the excerpt.\n"
                f"- Keep it engaging and spoiler-free for the ending.\n"
                f"- Output ONLY the 3-4 sentences of plain text (no headings, no hashtags, no quotes)."
            )
            resp = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
            )
            if resp.text and resp.text.strip():
                story_summary = resp.text.strip()
        except Exception as e:
            print(f"Story description generation skipped (using default): {e}")

    return (
        f"Realm of Legends presents {series_label} — Season {season_num} Part {part_num} (Full 90-Minute English Dub)!\n\n"
        f"{story_summary}\n\n"
        f"► Series: {series_label}\n"
        f"► Season: {season_num} | Part: {part_num}\n"
        f"► Format: Full English Dub (High Quality)\n"
        f"► Channel: Realm of Legends\n\n"
        f"Enjoying the story? Like the video, drop a comment with your favorite moment, and subscribe to Realm of Legends "
        f"so you never miss the next part!\n\n"
        f"#donghua #chineseanime #cultivation #englishdub #realmoflegends #martialarts"
    )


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
        f"You are organizing a YouTube channel for Chinese cultivation donghua dubs.\n"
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


def upload_video(youtube, file_path, title, description, thumb_path=None):
    youtube = get_youtube_client()
    body = {
        "snippet": {
            "title": title[:95],
            "description": description,
            "tags": ["donghua", "chinese anime", "cultivation", "realm of legends", "dubbed", "english dub"],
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
    print(f"Uploaded successfully! Video ID: {vid_id}")

    if thumb_path and os.path.exists(thumb_path):
        try:
            youtube.thumbnails().set(
                videoId=vid_id,
                media_body=MediaFileUpload(thumb_path, mimetype="image/jpeg"),
            ).execute()
            print(f"Thumbnail uploaded successfully for Video ID: {vid_id}")
        except Exception as e:
            print(f"Thumbnail upload skipped (channel verification may be needed): {e}")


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
    state["part"] = int(state.get("part", 0)) + 1

    raw_video = "raw_part.mp4"
    dub_audio = "dub_part.mp3"
    final_video = "final_part.mp4"
    thumb_path = "thumb_part.jpg"

    global_blocked_ids = set(state.get("done_ids", []))
    for s_name, s_data in progress.items():
        if s_name in SLOTS and isinstance(s_data, dict):
            global_blocked_ids.update(s_data.get("done_ids", []))
            if s_data.get("video_id"):
                global_blocked_ids.add(s_data["video_id"])

    collect_90min_video(state, SLOTS[slot]["query"], raw_video, global_blocked_ids)

    series_name = state.get("series_name")
    season_num = state.get("season", 1)
    if not series_name and state.get("title"):
        series_name, season_num = resolve_series_name_and_season(state["title"], series_map)
        state["series_name"] = series_name
        state["season"] = season_num
    series_label = series_name or "Chinese Cultivation Donghua"

    upload_title = f"{series_label} | Part {state['part']} (90 Min Full English Dub)"

    thumb_file = create_thumbnail(raw_video, thumb_path, series_label, state["part"])

    chunk_files = extract_original_audio_chunks(raw_video)
    english_text = translate_audio_chunks_to_english(chunk_files)
    upload_desc = generate_story_description(series_label, season_num, state["part"], english_text)

    asyncio.run(text_to_speech(english_text, dub_audio))
    merge_video_audio(raw_video, dub_audio, final_video)
    upload_video(youtube, final_video, upload_title, upload_desc, thumb_file)

    series_map[series_label] = season_num
    save_progress(progress)


if __name__ == "__main__":
    main()
