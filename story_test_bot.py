import os
import sys
import subprocess
import json
import re
import math
import time
import shutil

# Auto-check: agar numpy missing ho to pehle install kar lo
try:
    import numpy
except ImportError:
    print("numpy missing hai, install kar raha hoon...")
    subprocess.run([sys.executable, "-m", "pip", "install", "numpy"], check=True)

import gdown
import edge_tts
import asyncio
from google import genai
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# ==========================================
# LANGUAGE OPTION: "hi" (Aasan Bolchal ki Hindi) ya "en" (English)
# ==========================================
TARGET_LANG = os.environ.get("TARGET_LANG", "hi").strip().lower()
if TARGET_LANG not in ("en", "hi"):
    TARGET_LANG = "hi"

if TARGET_LANG == "hi":
    PRIMARY_VOICE = "hi-IN-MadhurNeural"
    FALLBACK_VOICE = "hi-IN-SwaraNeural"
    LANG_NAME = (
        "very easy, everyday spoken Hindi (Hinglish-style in Devanagari script) that normal Indian youth speak in daily life. "
        "STRICTLY AVOID pure/shuddh or bookish Hindi words (do NOT use words like 'क्षमा', 'प्रतीक्षा', 'अत्यधिक', 'परंतु', 'किंतु', 'शीघ्र', 'संपन्न', 'विस्मय', 'आक्रमण'). "
        "Instead use simple everyday words like 'माफ़ करना', 'रुकना', 'बहुत ज़्यादा', 'लेकिन', 'जल्दी', 'ख़त्म', 'हैरान', 'हमला'. "
        "Keep common English/anime words naturally in Devanagari or English as spoken (e.g., सिस्टम, पावर, लेवल, बॉस, सेक्ट, मास्टर, मिशन, अटैक, भाई, यार)."
    )
    VIDEO_TITLE = "Hindi Dubbed Donghua"
    VIDEO_DESC = "Easy spoken Hindi dub with very low background music.\n#Donghua #HindiDub #AnimeHindi #Manhwa"
else:
    PRIMARY_VOICE = "en-US-AndrewMultilingualNeural"
    FALLBACK_VOICE = "en-US-GuyNeural"
    LANG_NAME = "concise, smooth, natural spoken English"
    VIDEO_TITLE = "English Dubbed Donghua"
    VIDEO_DESC = "Exact scene-synced English dub with very low background music.\n#Donghua #Manhwa #EnglishDub #Anime"

print(f"Selected Language: {TARGET_LANG.upper()} | Voice: {PRIMARY_VOICE}")

# 1. Input video handling (Local input.mp4 ya Google Drive link)
video_source = os.environ.get("VIDEO_SOURCE", "input.mp4").strip()
INPUT_VIDEO = "input.mp4"

if video_source.startswith("http"):
    print(f"Downloading large video from Google Drive: {video_source}")
    match = re.search(r"/d/([a-zA-Z0-9_-]+)", video_source)
    if match:
        file_id = match.group(1)
        gdown.download(id=file_id, output=INPUT_VIDEO, quiet=False)
    else:
        gdown.download(video_source, INPUT_VIDEO, quiet=False)
else:
    if video_source != INPUT_VIDEO and os.path.exists(video_source):
        os.rename(video_source, INPUT_VIDEO)

if not os.path.exists(INPUT_VIDEO):
    raise FileNotFoundError("input.mp4 nahi mili! File upload karo ya Google Drive link do.")

def get_duration(file_path):
    probe = subprocess.run([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        file_path
    ], capture_output=True, text=True, check=True)
    return float(probe.stdout.strip())

video_duration_sec = get_duration(INPUT_VIDEO)
print(f"Video duration: {video_duration_sec/60.0:.2f} minutes ({int(video_duration_sec)}s)")

# 2. Gemini setup
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.5-pro",
    "gemini-3.0-flash",
    "gemini-3.0-pro",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
]

def wait_for_file(uploaded_file):
    while uploaded_file.state.name == "PROCESSING":
        time.sleep(2)
        uploaded_file = client.files.get(name=uploaded_file.name)
    return uploaded_file

def parse_json_response(text):
    raw = text.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\[.*\]", raw, re.DOTALL)
        if m:
            return json.loads(m.group(0))
    return None

def call_gemini_video_json(video_chunk_path, prompt_text):
    uploaded = client.files.upload(file=video_chunk_path)
    uploaded = wait_for_file(uploaded)
    last_error = None

    for model_name in GEMINI_MODELS:
        try:
            res = client.models.generate_content(
                model=model_name,
                contents=[uploaded, prompt_text]
            )
            if res and res.text:
                parsed = parse_json_response(res.text)
                if parsed is not None:
                    return parsed
        except Exception as e:
            print(f"  Model {model_name} failed: {e}")
            last_error = e

    try:
        for m in client.models.list():
            m_name = getattr(m, "name", "")
            if "gemini" in m_name.lower() and ("flash" in m_name.lower() or "pro" in m_name.lower()):
                clean_name = m_name.replace("models/", "")
                if clean_name in GEMINI_MODELS:
                    continue
                try:
                    print(f"  Trying auto-detected model: {clean_name}...")
                    res = client.models.generate_content(
                        model=clean_name,
                        contents=[uploaded, prompt_text]
                    )
                    if res and res.text:
                        parsed = parse_json_response(res.text)
                        if parsed is not None:
                            return parsed
                except Exception as e:
                    print(f"  Auto-detected model {clean_name} failed: {e}")
                    last_error = e
    except Exception as e:
        last_error = e

    print(f"  Warning: could not parse JSON for chunk. Last error: {last_error}")
    return []

async def make_tts(text, out_file, voice=PRIMARY_VOICE, rate="+0%"):
    for attempt in range(1, 4):
        try:
            comm = edge_tts.Communicate(text, voice, rate=rate)
            await comm.save(out_file)
            if os.path.exists(out_file) and os.path.getsize(out_file) > 500:
                return
        except Exception as e:
            print(f"  TTS attempt {attempt} failed: {e}")
            await asyncio.sleep(2)
    comm = edge_tts.Communicate(text, FALLBACK_VOICE, rate=rate)
    await comm.save(out_file)

# 3. PART-PART PROCESSING (Har 45-second ke chunk par alag Demucs + Gemini + TTS)
# Is se 3-4 ghante ke bade video par bhi RAM nahi bharegi!
CHUNK_SEC = 45
num_chunks = math.ceil(video_duration_sec / CHUNK_SEC)
os.makedirs("final_parts", exist_ok=True)
final_audio_list = []

for i in range(num_chunks):
    start_t = i * CHUNK_SEC
    dur_t = min(CHUNK_SEC, video_duration_sec - start_t)
    if dur_t < 1:
        continue

    print(f"\n=== Processing Part {i+1}/{num_chunks} [{start_t}s - {int(start_t+dur_t)}s] ===")
    chunk_video = f"chunk_{i:04d}.mp4"
    chunk_wav = f"chunk_{i:04d}.wav"
    sep_dir = f"sep_{i:04d}"
    part_mixed_audio = f"final_parts/part_{i:04d}.wav"

    # 3a. Chhota 480p video chunk banao (Gemini ke liye)
    subprocess.run([
        "ffmpeg", "-y", "-ss", str(start_t), "-t", str(dur_t),
        "-i", INPUT_VIDEO,
        "-vf", "scale=-2:480",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "32",
        "-c:a", "aac", "-b:a", "64k",
        chunk_video
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 3b. Sirf is 45-second ka audio nikalo aur Demucs chalao (low RAM)
    subprocess.run([
        "ffmpeg", "-y", "-ss", str(start_t), "-t", str(dur_t),
        "-i", INPUT_VIDEO,
        "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
        chunk_wav
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    subprocess.run([
        "demucs", "--two-stems=vocals", chunk_wav, "-o", sep_dir
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    bg_chunk_path = f"{sep_dir}/htdemucs/chunk_{i:04d}/no_vocals.wav"

    # 3c. Gemini se is chunk ke exact subtitle/dialogue timestamps lo
    prompt = (
        f"Watch and listen carefully to this {int(dur_t)}-second anime/donghua video clip (0.0 to {dur_t:.1f}s). "
        f"Translate EVERY spoken dialogue / on-screen subtitle line into {LANG_NAME}.\n"
        "Return ONLY a valid JSON array (no markdown fences, no extra text). Each object must have:\n"
        '- "start": number (exact second the subtitle/speech starts in this clip)\n'
        '- "end": number (exact second the subtitle/speech ends in this clip)\n'
        '- "text": string (short, easy, natural everyday spoken line matching that exact scene)\n\n'
        "STRICT RULES:\n"
        "1. Translate ONLY what is actually spoken/shown on screen. NO extra filler, NO moral lessons.\n"
        "2. Match start and end timestamps precisely to the speech/subtitles in this clip.\n"
        "3. Keep each line short enough to be spoken smoothly within (end - start) seconds.\n"
        "4. If Hindi is requested, write ONLY simple everyday bolchal Hindi in Devanagari (NO shuddh/heavy bookish Hindi).\n"
        "5. If there is no speech in this clip, return []"
    )

    lines = call_gemini_video_json(chunk_video, prompt)
    chunk_tts_files = []

    if lines:
        for j, line in enumerate(lines):
            text = str(line.get("text", "")).strip()
            rel_start = max(0.0, float(line.get("start", 0.0)))
            rel_end = min(dur_t, float(line.get("end", rel_start + 2.0)))
            if not text or rel_end <= rel_start:
                continue

            slot_len = max(0.5, rel_end - rel_start)
            raw_mp3 = f"tts_{i:04d}_{j:03d}_raw.mp3"
            fit_mp3 = f"tts_{i:04d}_{j:03d}_fit.mp3"

            print(f"  [{start_t+rel_start:.1f}s] {text}")
            asyncio.run(make_tts(text, raw_mp3))

            actual_len = get_duration(raw_mp3)
            if actual_len > slot_len:
                speed = min(1.4, actual_len / slot_len)
                subprocess.run([
                    "ffmpeg", "-y", "-i", raw_mp3,
                    "-filter:a", f"atempo={speed:.3f}", fit_mp3
                ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                os.remove(raw_mp3)
            else:
                fit_mp3 = raw_mp3

            chunk_tts_files.append((rel_start, fit_mp3))

    # 3d. Is 45s chunk ke background music (0.15) aur TTS ko mix karo
    if not chunk_tts_files:
        subprocess.run([
            "ffmpeg", "-y", "-i", bg_chunk_path,
            "-filter:a", "volume=0.15",
            "-ar", "44100", "-ac", "2", part_mixed_audio
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        mix_cmd = ["ffmpeg", "-y", "-i", bg_chunk_path]
        for _, mp3_file in chunk_tts_files:
            mix_cmd.extend(["-i", mp3_file])

        filter_parts = ["[0:a]volume=0.15[bg]"]
        mix_inputs = ["[bg]"]
        for idx, (rel_s, _) in enumerate(chunk_tts_files):
            delay_ms = int(rel_s * 1000)
            filter_parts.append(f"[{idx+1}:a]volume=1.5,adelay={delay_ms}|{delay_ms}[v{idx}]")
            mix_inputs.append(f"[v{idx}]")

        filter_parts.append(
            f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:dropout_transition=0:normalize=0[aout]"
        )
        mix_cmd.extend([
            "-filter_complex", ";".join(filter_parts),
            "-map", "[aout]", "-ar", "44100", "-ac", "2", part_mixed_audio
        ])
        subprocess.run(mix_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    final_audio_list.append(part_mixed_audio)

    # 3e. Temp files delete karo taaki disk aur RAM bilkul saaf rahe
    for _, mp3_file in chunk_tts_files:
        if os.path.exists(mp3_file):
            os.remove(mp3_file)
    for f in (chunk_video, chunk_wav):
        if os.path.exists(f):
            os.remove(f)
    if os.path.exists(sep_dir):
        shutil.rmtree(sep_dir, ignore_errors=True)

# 4. Saare mixed audio parts ko ek saath jodo (concat) aur original video mein lagao
print("\nJoining all audio parts together...")
with open("concat_list.txt", "w") as f:
    for p in final_audio_list:
        f.write(f"file '{p}'\n")

subprocess.run([
    "ffmpeg", "-y", "-f", "concat", "-safe", "0",
    "-i", "concat_list.txt",
    "-c:a", "aac", "-b:a", "192k",
    "final_full_audio.m4a"
], check=True)

print("Merging final dubbed audio with original video...")
subprocess.run([
    "ffmpeg", "-y", "-i", INPUT_VIDEO, "-i", "final_full_audio.m4a",
    "-map", "0:v", "-map", "1:a",
    "-c:v", "copy", "-c:a", "copy",
    "output_dubbed.mp4"
], check=True)

# 5. YouTube par Private upload karo
print("Uploading to YouTube (Private)...")
token_info = json.loads(os.environ["TOKEN_JSON_2"])
creds = Credentials.from_authorized_user_info(token_info)
youtube = build("youtube", "v3", credentials=creds)

body = {
    "snippet": {
        "title": VIDEO_TITLE,
        "description": VIDEO_DESC,
        "categoryId": "1"
    },
    "status": {
        "privacyStatus": "private"
    }
}

media = MediaFileUpload("output_dubbed.mp4", chunksize=-1, resumable=True)
request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
res = request.execute()
print(f"Done! Uploaded Video ID: {res.get('id')}")

