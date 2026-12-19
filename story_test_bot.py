import os
import sys
import subprocess
import json
import re
import time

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
video_minutes = video_duration_sec / 60.0
print(f"Video duration: {video_minutes:.2f} minutes ({int(video_duration_sec)}s)")

# 2. Video se original audio nikalo
print("Extracting audio from video...")
subprocess.run([
    "ffmpeg", "-y", "-i", INPUT_VIDEO,
    "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
    "original_audio.wav"
], check=True)

# 3. Demucs se sirf Korean/Chinese voice (vocals) hatao, Background Music + SFX bachao
print("Separating vocals and background music using Demucs...")
subprocess.run([
    "demucs", "--two-stems=vocals", "original_audio.wav", "-o", "separated"
], check=True)

bg_music_path = "separated/htdemucs/original_audio/no_vocals.wav"
vocals_path = "separated/htdemucs/original_audio/vocals.wav"

# Vocals ko Gemini ke liye chhote mp3 mein convert karo
subprocess.run([
    "ffmpeg", "-y", "-i", vocals_path, "-b:a", "64k", "vocals.mp3"
], check=True)

# 4. Gemini se TIMESTAMPED JSON script banao taaki har scene sync rahe
print("Creating timestamp-synced English narration script using Gemini...")
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
audio_file = client.files.upload(file="vocals.mp3")

prompt = (
    f"Listen carefully to this entire {video_minutes:.1f}-minute anime/donghua audio ({int(video_duration_sec)} seconds total). "
    "Break the narration into chronological segments that STRICTLY MATCH the exact timestamps of what is being spoken in each scene.\n"
    "Return ONLY a valid JSON array (no markdown fences, no extra text). Each object must have:\n"
    '- "start": number (start time in seconds, e.g. 0.0)\n'
    '- "end": number (end time in seconds, e.g. 12.5)\n'
    '- "text": string (smooth, engaging, simple English narration matching that exact scene—no filler, punchy and easy to understand)\n\n'
    "Rules:\n"
    "1. Keep each segment around 10 to 25 seconds long so narration stays tightly synced with the visuals.\n"
    "2. Keep the spoken English concise enough to fit comfortably within (end - start) seconds (about 2.2 words per second).\n"
    "3. Cover the ENTIRE audio from 0 seconds all the way to the end without skipping major scenes.\n"
    "4. Output ONLY the raw JSON array."
)

GEMINI_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.5-pro",
    "gemini-3.0-flash",
    "gemini-3.0-pro",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
]

response = None
last_error = None
for model_name in GEMINI_MODELS:
    try:
        print(f"Trying model: {model_name}...")
        response = client.models.generate_content(
            model=model_name,
            contents=[audio_file, prompt]
        )
        print(f"Success with model: {model_name}")
        break
    except Exception as e:
        print(f"Model {model_name} failed: {e}")
        last_error = e

# Auto-detect fallback
if response is None:
    print("Trying auto-detected available models...")
    try:
        for m in client.models.list():
            m_name = getattr(m, "name", "")
            if "gemini" in m_name.lower() and ("flash" in m_name.lower() or "pro" in m_name.lower()):
                clean_name = m_name.replace("models/", "")
                if clean_name in GEMINI_MODELS:
                    continue
                try:
                    print(f"Trying auto-detected model: {clean_name}...")
                    response = client.models.generate_content(
                        model=clean_name,
                        contents=[audio_file, prompt]
                    )
                    print(f"Success with auto-detected model: {clean_name}")
                    break
                except Exception as e:
                    print(f"Auto-detected model {clean_name} failed: {e}")
                    last_error = e
    except Exception as e:
        last_error = e

if response is None:
    raise RuntimeError(f"Saare Gemini models fail ho gaye! Last error: {last_error}")

raw_text = response.text.strip()
# Agar markdown ```json ... ``` aa jaye to saaf karo
raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
raw_text = re.sub(r"\s*```$", "", raw_text)

try:
    segments = json.loads(raw_text)
except json.JSONDecodeError as e:
    match = re.search(r"\[.*\]", raw_text, re.DOTALL)
    if match:
        segments = json.loads(match.group(0))
    else:
        raise RuntimeError(f"Gemini ne valid JSON nahi diya: {e}\nOutput:\n{raw_text[:500]}")

print(f"Total synced segments generated: {len(segments)}")

# 5. Har segment ka alag TTS audio banao (retry + fallback voice ke saath)
async def make_tts_chunk(text, out_file, voice="en-US-AndrewMultilingualNeural", rate="-2%"):
    for attempt in range(1, 4):
        try:
            communicate = edge_tts.Communicate(text, voice, rate=rate)
            await communicate.save(out_file)
            if os.path.exists(out_file) and os.path.getsize(out_file) > 500:
                return
        except Exception as e:
            print(f"  TTS attempt {attempt} failed: {e}")
            await asyncio.sleep(3)
    communicate = edge_tts.Communicate(text, "en-US-GuyNeural", rate=rate)
    await communicate.save(out_file)

async def generate_all_segments(segs):
    valid_parts = []
    for i, seg in enumerate(segs):
        text = str(seg.get("text", "")).strip()
        start = max(0.0, float(seg.get("start", 0.0)))
        end = float(seg.get("end", start + 5.0))
        if not text or start >= video_duration_sec:
            continue

        raw_mp3 = f"seg_{i:03d}_raw.mp3"
        print(f"  Segment {i+1}/{len(segs)} [{start:.1f}s - {end:.1f}s]: {text[:50]}...")
        await make_tts_chunk(text, raw_mp3)

        # Agar aawaz agle segment se zyada lambi hai to halki speed badha kar fit karo
        slot_len = max(1.0, (end - start) - 0.15)
        actual_len = get_duration(raw_mp3)
        final_mp3 = f"seg_{i:03d}_fit.mp3"

        if actual_len > slot_len:
            speed = min(1.35, actual_len / slot_len)
            subprocess.run([
                "ffmpeg", "-y", "-i", raw_mp3,
                "-filter:a", f"atempo={speed:.3f}",
                final_mp3
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            final_mp3 = raw_mp3

        valid_parts.append((start, final_mp3))
    return valid_parts

print("Generating synced voiceover segments...")
parts = asyncio.run(generate_all_segments(segments))

if not parts:
    raise RuntimeError("Koi bhi valid audio segment nahi bana!")

# 6. Har audio segment ko uske exact timestamp (adelay) par video + background music ke saath mix karo
print(f"Mixing {len(parts)} synced narration segments with low background music...")
ffmpeg_cmd = ["ffmpeg", "-y", "-i", INPUT_VIDEO, "-i", bg_music_path]
for _, mp3_file in parts:
    ffmpeg_cmd.extend(["-i", mp3_file])

filter_parts = ["[1:a]volume=0.15[bg]"]
mix_inputs = ["[bg]"]

for idx, (start_sec, _) in enumerate(parts):
    input_idx = idx + 2
    delay_ms = int(start_sec * 1000)
    label = f"v{idx}"
    filter_parts.append(f"[{input_idx}:a]volume=1.45,adelay={delay_ms}|{delay_ms}[{label}]")
    mix_inputs.append(f"[{label}]")

total_inputs = len(mix_inputs)
filter_parts.append(
    f"{''.join(mix_inputs)}amix=inputs={total_inputs}:duration=first:dropout_transition=0:normalize=0[aout]"
)

ffmpeg_cmd.extend([
    "-filter_complex", ";".join(filter_parts),
    "-map", "0:v",
    "-map", "[aout]",
    "-c:v", "copy",
    "-c:a", "aac", "-b:a", "192k",
    "output_dubbed.mp4"
])

subprocess.run(ffmpeg_cmd, check=True)

# 7. YouTube par Private upload karo (TOKEN_JSON_2 use karke)
print("Uploading to YouTube (Private)...")
token_info = json.loads(os.environ["TOKEN_JSON_2"])
creds = Credentials.from_authorized_user_info(token_info)
youtube = build("youtube", "v3", credentials=creds)

body = {
    "snippet": {
        "title": "English Explained Donghua (Synced)",
        "description": "Timestamp-synced smooth English narration with low background music.\n#Donghua #Manhwa #EnglishRecap #Anime",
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
