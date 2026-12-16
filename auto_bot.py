
import os
import re
import json
import time
import asyncio
import datetime
import subprocess
import requests
import edge_tts
from PIL import Image, ImageDraw, ImageFont
from youtube_transcript_api import YouTubeTranscriptApi
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

PROGRESS_FILE = "progress.json"

SLOTS = {
    "morning": {
        "label": "Morning Slot (Martial Arts / Murim CC Dub)",
        "query": "manhwa recap cultivation martial arts full",
        "voice": "en-US-AndrewNeural",
    },
    "afternoon": {
        "label": "Afternoon Slot (Dungeon / System CC Dub)",
        "query": "manhwa recap dungeon system level up full",
        "voice": "en-US-AvaNeural",
    },
    "evening": {
        "label": "Evening Slot (Reincarnation / Chinese Anime CC Dub)",
        "query": "chinese anime donghua reincarnation full story",
        "voice": "en-US-AndrewNeural",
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
        raise RuntimeError("TOKEN_JSON_2 secret is missing!")
    token_info = parse_token_json(token_str)
    creds = Credentials.from_authorized_user_info(token_info)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
    youtube = build("youtube", "v3", credentials=creds)
    ch_res = youtube.channels().list(part="snippet", mine=True).execute()
    items = ch_res.get("items", [])
    if not items:
        raise RuntimeError("No YouTube channel found on this token!")
    print(f"Connected to YouTube Channel: '{items[0]['snippet']['title']}'")
    return youtube


def load_progress():
    default_state = {
        slot: {
            "current_video_id": "",
            "current_title": "",
            "part": 1,
            "used_video_ids": [],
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
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def find_best_cc_video(youtube, query, used_ids):
    res = youtube.search().list(
        q=query,
        part="snippet",
        type="video",
        videoLicense="creativeCommon",
        videoDuration="long",
        videoDefinition="high",
        order="viewCount",
        maxResults=20,
    ).execute()

    for item in res.get("items", []):
        vid_id = item["id"].get("videoId")
        if not vid_id or vid_id in used_ids:
            continue
        title = item["snippet"].get("title", "Anime Story")
        print(f"Selected High-Quality CC Video: {title} ({vid_id})")
        return vid_id, title

    raise RuntimeError(f"No new HD Creative Commons video found for query: {query}")


def get_remote_duration(url):
    cmd = ["yt-dlp", "--get-duration", url]
    out = subprocess.check_output(cmd).decode().strip()
    parts = [float(p) for p in out.split(":")]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    elif len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0]


def get_media_duration(file_path):
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", file_path
    ]
    out = subprocess.check_output(cmd).decode().strip()
    return float(out)


def format_hhmmss(seconds):
    s = int(max(0, seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{sec:02d}"


def fetch_transcript_entries(video_id, start_sec, end_sec):
    try:
        t_list = YouTubeTranscriptApi.get_transcript(
            video_id, languages=["zh", "zh-Hans", "zh-Hant", "ko", "ja", "hi", "en"]
        )
        return [
            e for e in t_list
            if start_sec <= e["start"] < end_sec and e.get("text", "").strip()
        ]
    except Exception as e:
        print("Transcript fetch note:", e)
    return []


def call_gemini_translate_chunk(source_text, target_words):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return source_text

    prompt = (
        "Translate and rewrite this anime/manhwa story segment into smooth, dramatic, natural English narration. "
        f"IMPORTANT: Keep the length close to {target_words} English words so it fits the exact video timing without drifting. "
        "Do NOT add timestamps, emojis, stage directions, or markdown. Return ONLY the spoken English text.\n\n"
        f"Source text:\n{source_text}"
    )

    models = ["gemini-3.0-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash-lite"]
    base = "https://generativelanguage.googleapis.com/v1beta/models"
    for model in models:
        url = f"{base}/{model}:generateContent?key={api_key}"
        payload = {"contents": [{"parts": [{"text": prompt}]}]}
        try:
            r = requests.post(url, json=payload, timeout=60)
            res_json = r.json()
            if "candidates" in res_json:
                return res_json["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception as e:
            print(f"Gemini {model} error:", e)
            time.sleep(2)

    return source_text


async def generate_tts_audio(text, voice_name, out_path):
    voices = [voice_name, "en-US-GuyNeural", "en-GB-RyanNeural"]
    for attempt in range(4):
        v = voices[attempt % len(voices)]
        try:
            comm = edge_tts.Communicate(text, v, rate="+0%", pitch="+0Hz")
            await comm.save(out_path)
            if os.path.exists(out_path) and os.path.getsize(out_path) > 500:
                return True
        except Exception as e:
            print(f"TTS retry {attempt + 1}/4 ({v}):", e)
            await asyncio.sleep(2 + attempt * 2)
    raise RuntimeError("TTS failed after 4 retries")


def fit_audio_to_duration(in_mp3, out_wav, target_dur):
    actual_dur = get_media_duration(in_mp3)
    if target_dur <= 0.5:
        target_dur = actual_dur

    speed = actual_dur / target_dur
    filters = []
    if speed > 1.0:
        temp_s = speed
        while temp_s > 2.0:
            filters.append("atempo=2.0")
            temp_s /= 2.0
        filters.append(f"atempo={temp_s:.4f}")
    elif speed < 0.78:
        filters.append("atempo=0.88")
        filters.append("apad")
    else:
        filters.append(f"atempo={max(0.75, speed):.4f}")

    af_str = ",".join(filters)
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", in_mp3,
            "-af", af_str,
            "-t", f"{target_dur:.3f}",
            "-ar", "44100", "-ac", "2",
            out_wav,
        ],
        check=True,
    )


def build_synced_part_audio(video_id, part, start_sec, end_sec, voice_name, out_full_wav):
    entries = fetch_transcript_entries(video_id, start_sec, end_sec)
    part_dur = end_sec - start_sec
    chunk_len = 120.0  # 2-minute sync blocks to prevent drift & stay fast
    wav_list = []

    t_cur = start_sec
    idx = 0
    while t_cur < end_sec:
        t_next = min(t_cur + chunk_len, end_sec)
        slot_dur = t_next - t_cur
        block_lines = [e["text"] for e in entries if t_cur <= e["start"] < t_next]
        chunk_wav = f"sync_chunk_{part}_{idx}.wav"

        if block_lines:
            src_txt = " ".join(block_lines)
            target_words = max(25, int(slot_dur * 2.2))
            eng_txt = call_gemini_translate_chunk(src_txt, target_words)
            tmp_mp3 = f"sync_tmp_{part}_{idx}.mp3"
            asyncio.run(generate_tts_audio(eng_txt, voice_name, tmp_mp3))
            fit_audio_to_duration(tmp_mp3, chunk_wav, slot_dur)
        else:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-f", "lavfi",
                    "-i", "anullsrc=r=44100:cl=stereo",
                    "-t", f"{slot_dur:.3f}",
                    chunk_wav,
                ],
                check=True,
            )

        wav_list.append(chunk_wav)
        t_cur = t_next
        idx += 1

    concat_file = f"concat_{part}.txt"
    with open(concat_file, "w", encoding="utf-8") as cf:
        for wf in wav_list:
            cf.write(f"file '{wf}'\n")

    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", concat_file, "-c:a", "pcm_s16le",
            "-t", f"{part_dur:.3f}",
            out_full_wav,
        ],
        check=True,
    )


def make_thumbnail(video_path, title, part, out_thumb):
    raw_frame = "thumb_frame.jpg"
    subprocess.run(
        ["ffmpeg", "-y", "-i", video_path, "-ss", "00:00:15", "-vframes", "1", raw_frame],
        check=False,
    )
    try:
        img = Image.open(raw_frame).convert("RGBA").resize((1280, 720), Image.Resampling.LANCZOS)
    except Exception:
        img = Image.new("RGBA", (1280, 720), (20, 26, 52, 255))

    overlay = Image.new("RGBA", (1280, 720), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rectangle([0, 460, 1280, 720], fill=(8, 10, 20, 195))
    draw.rounded_rectangle([40, 36, 430, 100], radius=18, fill=(220, 38, 38, 235))
    draw.rounded_rectangle([40, 480, 300, 535], radius=14, fill=(255, 200, 40, 240))

    font_path = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
    try:
        tag_font = ImageFont.truetype(font_path, 34)
        ep_font = ImageFont.truetype(font_path, 30)
        title_font = ImageFont.truetype(font_path, 56)
    except Exception:
        tag_font = ep_font = title_font = ImageFont.load_default()

    draw.text((235, 68), "REALM OF LEGENDS", fill="#FFFFFF", font=tag_font, anchor="mm")
    draw.text((170, 507), f"PART {part} OF 5", fill="#111111", font=ep_font, anchor="mm")
    draw.text(
        (45, 610),
        title.upper()[:32],
        fill="#FFFFFF",
        font=title_font,
        anchor="lm",
        stroke_width=4,
        stroke_fill="#000000",
    )
    Image.alpha_composite(img, overlay).convert("RGB").save(out_thumb, quality=90)
    return out_thumb


def upload_video(youtube, video_path, thumb_path, title, description, tags):
    safe_title = re.sub(r"[<>]", "", title).strip()[:95]
    body = {
        "snippet": {
            "title": safe_title,
            "description": description[:4800],
            "tags": tags,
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
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    res = None
    while res is None:
        _, res = req.next_chunk()
    vid_id = res.get("id")
    print(f"Uploaded Public Video! ID: {vid_id}")

    if vid_id and os.path.exists(thumb_path):
        try:
            youtube.thumbnails().set(
                videoId=vid_id,
                media_body=MediaFileUpload(thumb_path, mimetype="image/jpeg"),
            ).execute()
            print("Thumbnail uploaded!")
        except Exception as e:
            print("Thumbnail note:", e)


def run_slot(youtube, slot_key, state):
    cfg = SLOTS[slot_key]
    slot_state = state[slot_key]
    print(f"\n=== Running {cfg['label']} ===")

    if not slot_state["current_video_id"]:
        vid_id, orig_title = find_best_cc_video(
            youtube, cfg["query"], slot_state["used_video_ids"]
        )
        slot_state["current_video_id"] = vid_id
        slot_state["current_title"] = orig_title
        slot_state["part"] = 1

    vid_id = slot_state["current_video_id"]
    orig_title = slot_state["current_title"]
    part = slot_state["part"]

    url = f"https://www.youtube.com/watch?v={vid_id}"
    total_dur = get_remote_duration(url)
    part_dur = total_dur / 5.0
    start_sec = (part - 1) * part_dur
    end_sec = part * part_dur

    print(f"Part {part}/5: {format_hhmmss(start_sec)} to {format_hhmmss(end_sec)} (Total: {format_hhmmss(total_dur)})")
    raw_part = f"{slot_key}_part_{part}.mp4"
    section_range = f"*{format_hhmmss(start_sec)}-{format_hhmmss(end_sec)}"

    subprocess.run(
        [
            "yt-dlp",
            "-f", "bestvideo[height<=1080][ext=mp4]/best[height<=1080][ext=mp4]/best",
            "--download-sections", section_range,
            "--force-keyframes-at-cuts",
            "-o", raw_part,
            url,
        ],
        check=True,
    )

    synced_wav = f"{slot_key}_synced_{part}.wav"
    build_synced_part_audio(vid_id, part, start_sec, end_sec, cfg["voice"], synced_wav)

    final_mp4 = f"{slot_key}_final_part{part}.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", raw_part,
            "-i", synced_wav,
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-shortest",
            final_mp4,
        ],
        check=True,
    )

    thumb_jpg = f"{slot_key}_thumb_part{part}.jpg"
    make_thumbnail(final_mp4, orig_title, part, thumb_jpg)

    yt_title = f"{orig_title[:60]} | English Dub Part {part}/5 | Realm of Legends"
    yt_desc = (
        f"{orig_title} — English Dub (Part {part} of 5)\n"
        f"Source: Creative Commons (CC BY) YouTube Video ({url})\n\n"
        "Time-synced English voiceover adaptation for Realm of Legends.\n"
        "#RealmOfLegends #ManhwaRecap #AnimeDub #CreativeCommons"
    )
    upload_video(
        youtube, final_mp4, thumb_jpg, yt_title, yt_desc,
        ["Realm of Legends", "English Dub", "Manhwa Recap", "Anime Story"]
    )

    if part >= 5:
        slot_state["used_video_ids"].append(vid_id)
        slot_state["current_video_id"] = ""
        slot_state["current_title"] = ""
        slot_state["part"] = 1
    else:
        slot_state["part"] = part + 1


def main():
    youtube = verify_youtube_token()
    mode = os.environ.get("RUN_MODE", "AUTO").strip().lower()
    state = load_progress()

    if mode == "all":
        slots_to_run = ["morning", "afternoon", "evening"]
    elif mode in SLOTS:
        slots_to_run = [mode]
    else:
        slots_to_run = [detect_slot_by_ist_time()]

    for slot_key in slots_to_run:
        print(f"Selected slot: {slot_key}")
        try:
            run_slot(youtube, slot_key, state)
        except Exception as e:
            print(f"Error in slot {slot_key}:", e)
        save_progress(state)


if __name__ == "__main__":
    main()
