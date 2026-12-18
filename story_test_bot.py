import os
import json
import time
import asyncio
import subprocess
import edge_tts
from google import genai
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# ====== VOICE & STYLE SETTINGS ======
VOICE_NAME = os.environ.get("VOICE_NAME", "en-US-ChristopherNeural")
VOICE_RATE = os.environ.get("VOICE_RATE", "+0%")
EXPLAIN_STYLE = os.environ.get(
    "EXPLAIN_STYLE",
    "smooth, engaging YouTube manhwa/donghua recap narrator style—clear, natural, dramatic, easy-to-follow English with zero filler."
)
# ====================================


def get_youtube_client():
    token_json = os.environ.get("TOKEN_JSON_2")
    if not token_json:
        raise ValueError("TOKEN_JSON_2 secret is missing!")
    creds = Credentials.from_authorized_user_info(json.loads(token_json))
    return build("youtube", "v3", credentials=creds)


def setup_cookies():
    """Create cookies.txt automatically from YT_COOKIES env var if provided."""
    cookie_path = "cookies.txt"
    yt_cookies = os.environ.get("YT_COOKIES", "").strip()
    if yt_cookies and not os.path.exists(cookie_path):
        with open(cookie_path, "w", encoding="utf-8") as f:
            f.write(yt_cookies + "\n")
    if os.path.exists(cookie_path) and os.path.getsize(cookie_path) > 50:
        print("Using cookies.txt for YouTube authentication...")
        return ["--cookies", cookie_path]
    print("No valid cookies.txt or YT_COOKIES found.")
    return []


def fetch_title_from_url(video_url, cookies_args):
    """Try to read the video title even if YouTube blocks the download."""
    try:
        cmd = ["yt-dlp", *cookies_args, "--get-title", "--no-playlist", video_url]
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=25,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return ""


def download_video(video_url, fallback_title="", out_video="work/source.mp4", out_audio="work/source.mp3"):
    os.makedirs("work", exist_ok=True)
    hd_format = "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=1080]+bestaudio/best[height<=1080]/best"
    cookies_args = setup_cookies()

    attempts = [
        # 1. Seedha diya gaya link + cookies (if available)
        [
            "yt-dlp",
            *cookies_args,
            "-f", hd_format,
            "--merge-output-format", "mp4",
            "--no-playlist",
            "-o", out_video,
            video_url,
        ],
        # 2. YouTube android/ios/mweb/web client fallback + cookies
        [
            "yt-dlp",
            *cookies_args,
            "--extractor-args", "youtube:player_client=android,ios,mweb,web",
            "-f", hd_format,
            "--merge-output-format", "mp4",
            "--no-playlist",
            "-o", out_video,
            video_url,
        ],
    ]

    # Agar YouTube se fail ho jaye to Dailymotion search ke liye title taiyar karo
    search_title = (fallback_title or "").strip()
    if not search_title or search_title.lower() == "english dubbed manhwa":
        print("Trying to auto-detect title from link for Dailymotion fallback...")
        auto_title = fetch_title_from_url(video_url, cookies_args)
        if auto_title:
            search_title = auto_title
            print(f"Auto-detected title: {search_title}")

    if search_title and search_title.lower() != "english dubbed manhwa":
        attempts.append([
            "yt-dlp",
            "-f", hd_format,
            "--merge-output-format", "mp4",
            "--max-downloads", "1",
            "-o", out_video,
            f"dmsearch1:{search_title}",
        ])

    downloaded = False
    for idx, cmd in enumerate(attempts, start=1):
        try:
            print(f"Download attempt {idx}/{len(attempts)} (High Quality up to 1080p)...")
            if os.path.exists(out_video):
                os.remove(out_video)
            subprocess.run(cmd, check=True)
            if os.path.exists(out_video) and os.path.getsize(out_video) > 100000:
                print(f"Video downloaded successfully on attempt {idx}!")
                downloaded = True
                break
        except Exception as e:
            print(f"Attempt {idx} failed: {e}")

    if not downloaded:
        raise RuntimeError(
            "Video download failed from all sources! Please make sure YT_COOKIES secret is set and passed to the workflow, or try a direct link from Dailymotion, Bilibili, or another site."
        )

    print("Extracting original audio...")
    cmd_audio = [
        "ffmpeg", "-y",
        "-i", out_video,
        "-vn",
        "-acodec", "libmp3lame",
        "-ar", "16000",
        "-ac", "1",
        "-b:a", "48k",
        out_audio,
    ]
    subprocess.run(cmd_audio, check=True)
    return out_video, out_audio


def translate_audio_with_gemini(audio_path, style_prompt):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY secret is missing!")
    client = genai.Client(api_key=api_key)

    print("Uploading audio to Gemini for transcription & English dub script...")
    uploaded_file = client.files.upload(file=audio_path)

    prompt = f"""
Listen carefully to this audio from a manhwa/donghua/anime video.
Translate and adapt what is being said into a clean, natural, spoken ENGLISH dub script matching this exact narration style:
"{style_prompt}"

Rules:
1. Keep the timing, story flow, and meaning faithful to the original audio.
2. Output ONLY the clean spoken English script text—no timestamps, no speaker labels, no stage directions, no markdown symbols (* or #).
3. Make the sentences flow smoothly for text-to-speech voiceover.
"""
    models_to_try = [
        "gemini-2.5-flash",
        "gemini-2.0-flash",
        "gemini-3.5-flash",
    ]
    resp = None
    last_err = None
    for m_name in models_to_try:
        try:
            print(f"Trying Gemini model: {m_name}...")
            resp = client.models.generate_content(
                model=m_name,
                contents=[uploaded_file, prompt],
            )
            print(f"Success with {m_name}!")
            break
        except Exception as e:
            print(f"{m_name} failed ({e}), trying next model...")
            last_err = e
            time.sleep(3)

    try:
        client.files.delete(name=uploaded_file.name)
    except Exception:
        pass

    if resp is None or not resp.text:
        raise RuntimeError(f"All Gemini models failed. Last error: {last_err}")

    script_text = resp.text.replace("*", "").replace("#", "").strip()
    with open("work/english_script.txt", "w", encoding="utf-8") as f:
        f.write(script_text)
    print(f"English dub script ready ({len(script_text.split())} words).")
    return script_text


async def generate_dub_voice(text, out_audio="work/dub_en.mp3"):
    print(f"Generating English voiceover with {VOICE_NAME}...")
    for attempt in range(4):
        try:
            communicate = edge_tts.Communicate(text, VOICE_NAME, rate=VOICE_RATE)
            await communicate.save(out_audio)
            if os.path.exists(out_audio) and os.path.getsize(out_audio) > 1000:
                print(f"Voiceover saved: {out_audio}")
                return out_audio
        except Exception as e:
            print(f"TTS retry {attempt + 1}/4: {e}")
            await asyncio.sleep(4)
    raise RuntimeError("Failed to generate English voiceover!")


def get_duration(file_path):
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def merge_video_and_dub(video_path, dub_audio_path, out_path="work/final_dubbed.mp4"):
    v_dur = get_duration(video_path)
    a_dur = get_duration(dub_audio_path)
    print(f"Video duration: {v_dur:.1f}s | Dub audio duration: {a_dur:.1f}s")

    cmd = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-i", dub_audio_path,
        "-c:v", "copy",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        out_path,
    ]
    subprocess.run(cmd, check=True)
    print(f"Final high-quality dubbed video ready: {out_path}")
    return out_path


def upload_private(youtube, video_path, title, description):
    body = {
        "snippet": {
            "title": title[:95],
            "description": description,
            "tags": ["manhwa", "donghua", "english dub", "recap", "explained"],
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
    print(f"Uploaded PRIVATE dubbed video! ID: {vid_id}")


def main():
    video_url = os.environ.get("VIDEO_URL", "").strip()
    custom_title = os.environ.get("VIDEO_TITLE", "").strip() or "English Dubbed Manhwa"

    if not video_url:
        raise ValueError("VIDEO_URL is empty! Please provide a video link.")

    src_video, src_audio = download_video(video_url, fallback_title=custom_title)
    english_script = translate_audio_with_gemini(src_audio, EXPLAIN_STYLE)
    dub_audio = asyncio.run(generate_dub_voice(english_script))
    final_video = merge_video_and_dub(src_video, dub_audio)

    youtube = get_youtube_client()
    desc = f"{custom_title}\n\nAuto-dubbed into English.\n#Manhwa #Donghua #EnglishDub #Recap"
    upload_private(youtube, final_video, custom_title, desc)


if __name__ == "__main__":
    main()
