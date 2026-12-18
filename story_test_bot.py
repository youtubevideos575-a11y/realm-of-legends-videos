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

# Video ki exact length (duration) nikalo
probe = subprocess.run([
    "ffprobe", "-v", "error",
    "-show_entries", "format=duration",
    "-of", "default=noprint_wrappers=1:nokey=1",
    INPUT_VIDEO
], capture_output=True, text=True, check=True)
video_duration_sec = float(probe.stdout.strip())
video_minutes = video_duration_sec / 60.0
target_words = max(250, int(video_minutes * 140))
print(f"Video duration: {video_minutes:.2f} minutes ({int(video_duration_sec)}s) | Target narration: ~{target_words} words")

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

# 4. Gemini se FULL-LENGTH smooth storytelling script banao
print("Creating full-length English narration script using Gemini...")
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
audio_file = client.files.upload(file="vocals.mp3")

prompt = (
    f"Listen carefully to this entire {video_minutes:.1f}-minute anime/donghua audio from start to finish. "
    f"Write a COMPLETE, detailed, smooth, binge-worthy English storytelling narration script that matches the full length of the video.\n"
    f"CRITICAL LENGTH REQUIREMENT: You MUST write approximately {target_words} words (around 135–145 spoken words per minute of video). "
    f"Do NOT give a short 2-minute summary. Cover EVERY scene, dialogue exchange, reaction, fight beat, system notification, "
    f"and plot twist in chronological order all the way to the very end of the audio.\n"
    "Style rules:\n"
    "1. Start immediately with the strongest hook, conflict, or challenge—no boring intros.\n"
    "2. Use short, simple, everyday English sentences that flow smoothly when spoken aloud.\n"
    "3. Keep system notifications, rewards, breakthroughs, and crowd reactions clear and exciting.\n"
    "4. Output ONLY the spoken English narration script—no timestamps, no speaker labels, no stage directions, no extra commentary."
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

english_script = response.text.strip()
print(f"Generated Script Word Count: {len(english_script.split())} words (Target: {target_words})")
print("English Narration Script:\n", english_script)

# 5. Edge-TTS se chhote chunks + retry ke saath voiceover generate karo
def split_text_chunks(text, max_chars=450):
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks = []
    for p in paragraphs:
        if len(p) <= max_chars:
            chunks.append(p)
        else:
            sentences = re.split(r'(?<=[.!?])\s+', p)
            curr = ""
            for s in sentences:
                if len(curr) + len(s) + 1 <= max_chars:
                    curr = (curr + " " + s).strip()
                else:
                    if curr:
                        chunks.append(curr)
                    curr = s
            if curr:
                chunks.append(curr)
    return chunks

async def make_tts_chunk(text, out_file, voice="en-US-AndrewMultilingualNeural", rate="-2%"):
    for attempt in range(1, 4):
        try:
            communicate = edge_tts.Communicate(text, voice, rate=rate)
            await communicate.save(out_file)
            if os.path.exists(out_file) and os.path.getsize(out_file) > 1000:
                return
        except Exception as e:
            print(f"TTS chunk attempt {attempt} failed: {e}")
            await asyncio.sleep(3)
    # Fallback voice agar primary voice baar-baar close ho
    communicate = edge_tts.Communicate(text, "en-US-GuyNeural", rate=rate)
    await communicate.save(out_file)

async def make_tts(text, out_file):
    chunks = split_text_chunks(text)
    print(f"Generating voiceover in {len(chunks)} chunks...")
    part_files = []
    for i, chunk in enumerate(chunks):
        part_name = f"tts_part_{i:03d}.mp3"
        print(f"  Chunk {i+1}/{len(chunks)} ({len(chunk)} chars)...")
        await make_tts_chunk(chunk, part_name)
        part_files.append(part_name)

    with open("tts_list.txt", "w", encoding="utf-8") as f:
        for pf in part_files:
            f.write(f"file '{pf}'\n")

    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", "tts_list.txt", "-c", "copy", out_file
    ], check=True)

print("Generating English voiceover...")
asyncio.run(make_tts(english_script, "english_dub.mp3"))

# 6. Halka background music (0.15) + Saaf English narration (1.45) mix karo
print("Merging English narration + low background music into video...")
subprocess.run([
    "ffmpeg", "-y",
    "-i", INPUT_VIDEO,
    "-i", bg_music_path,
    "-i", "english_dub.mp3",
    "-filter_complex",
    "[1:a]volume=0.15[bg];[2:a]volume=1.45[dub];[bg][dub]amix=inputs=2:duration=first:dropout_transition=2[aout]",
    "-map", "0:v",
    "-map", "[aout]",
    "-c:v", "copy",
    "-c:a", "aac", "-b:a", "192k",
    "output_dubbed.mp4"
], check=True)

# 7. YouTube par Private upload karo (TOKEN_JSON_2 use karke)
print("Uploading to YouTube (Private)...")
token_info = json.loads(os.environ["TOKEN_JSON_2"])
creds = Credentials.from_authorized_user_info(token_info)
youtube = build("youtube", "v3", credentials=creds)

body = {
    "snippet": {
        "title": "English Explained Donghua",
        "description": "Smooth English narration with background music.\n#Donghua #Manhwa #EnglishRecap #Anime",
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

