import os
import sys
import subprocess
import json
import re
import math
import time
import shutil
import urllib.parse
import urllib.request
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
    FALLBACK_VOICE = "hi-IN-MadhurNeural"
    LANG_NAME = (
        "very easy, everyday spoken Hindi (Hinglish-style in Devanagari script) that normal Indian youth speak in daily life. "
        "STRICTLY AVOID pure/shuddh or bookish Hindi words (do NOT use words like 'क्षमा', 'प्रतीक्षा', 'अत्यधिक', 'परंतु', 'किंतु', 'शीघ्र', 'संपन्न', 'विस्मय', 'आक्रमण'). "
        "Instead use simple everyday words like 'माफ़ करना', 'रुकना', 'बहुत ज़्यादा', 'लेकिन', 'जल्दी', 'ख़त्म', 'हैरान', 'हमला'. "
        "Keep common English/anime words naturally in Devanagari or English as spoken (e.g., सिस्टम, पावर, लेवल, बॉस, सेक्ट, मास्टर, मिशन, अटैक, भाई, यार)."
    )
    DEFAULT_TITLE = "Survival System Awakens | Season 1 Full Story (Hindi Dub)"
    DEFAULT_DESC = "Full story recap with clean smooth Hindi voiceover.\n#Donghua #HindiDub #AnimeHindi #Manhwa"
else:
    PRIMARY_VOICE = "en-US-AndrewMultilingualNeural"
    FALLBACK_VOICE = "en-US-AndrewMultilingualNeural"
    LANG_NAME = "concise, smooth, natural spoken English"
    DEFAULT_TITLE = "Survival System Awakens | Season 1 Full Story (English Dub)"
    DEFAULT_DESC = "Full story recap with clean smooth English voiceover.\n#Donghua #Manhwa #EnglishDub #Anime"

print(f"Selected Language: {TARGET_LANG.upper()} | Voice: {PRIMARY_VOICE}")

# 1. Input video handling
video_source = os.environ.get("VIDEO_SOURCE", "input.mp4").strip()
INPUT_VIDEO = "input.mp4"
SOURCE_HINT = os.path.basename(video_source)

if video_source.startswith("http"):
    print(f"Downloading video from Google Drive: {video_source}")
    match = re.search(r"/d/([a-zA-Z0-9_-]+)", video_source)
    if match:
        gdown.download(id=match.group(1), output=INPUT_VIDEO, quiet=False)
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
video_size_gb = os.path.getsize(INPUT_VIDEO) / (1024 ** 3)
print(f"Video duration: {video_duration_sec/60.0:.2f} min ({int(video_duration_sec)}s) | Size: {video_size_gb:.2f} GB")

# 2. Gemini setup
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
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
        m = re.search(r"[\{\[].*[\}\]]", raw, re.DOTALL)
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

    print(f"  Warning: could not parse JSON for chunk. Last error: {last_error}")
    return []

def detect_season_label(source_hint, story_text):
    combined = f"{source_hint} {story_text[:3000]}"
    m = re.search(r"(?:season|s)\s*0*(\d+)", combined, re.IGNORECASE)
    if m:
        return f"Season {int(m.group(1))}"
    return "Season 1"

def generate_seo_and_thumbnail_plan(story_notes_text, source_hint):
    sample_story = story_notes_text[:8000]
    season_label = detect_season_label(source_hint, sample_story)
    dub_tag = "Hindi Dub" if TARGET_LANG == "hi" else "English Dub"

    seo_prompt = (
        "You are a viral YouTube Manhwa/Donghua Recap packaging expert (like Lumos Manhwa Recap). "
        f"The user's video is {season_label} ({dub_tag}). Source file hint: '{source_hint}'.\n"
        "Based ONLY on the story dialogues below, generate a JSON object with:\n"
        f'- "title": a VERY catchy, clickable story-based YouTube title (max 95 chars) that clearly describes the plot hook and INCLUDES "{season_label}" and "({dub_tag})". '
        f'NEVER use generic titles like "Hindi Dubbed Donghua" or "English Dubbed Donghua". '
        f'Example style: "Everyone Starved While He Awakened a Cheat System | {season_label} ({dub_tag})"\n'
        '- "description": useful 2-paragraph YouTube description summarizing the plot hook, key powers/events, call to action (Like/Subscribe), and 6 relevant hashtags (#Donghua #ManhwaRecap etc.)\n'
        '- "tags": array of 10 relevant short tags\n'
        '- "thumb_badge": very short 2-3 word English punchy badge for the thumbnail (e.g., "LEVEL UP!", "+999 POWER", "GOD SYSTEM", "SEASON 1")\n'
        '- "image_prompt": detailed English prompt for generating a vivid, dramatic, high-contrast 16:9 anime/manhwa thumbnail art (glowing aura, epic action pose, vibrant colors, expressive main character, NO text inside the image)\n\n'
        "Return ONLY valid JSON (no markdown).\n\n"
        f"STORY DIALOGUES:\n{sample_story}"
    )

    for model_name in GEMINI_MODELS:
        try:
            res = client.models.generate_content(model=model_name, contents=seo_prompt)
            if res and res.text:
                parsed = parse_json_response(res.text)
                if isinstance(parsed, dict) and parsed.get("title"):
                    if "season" not in parsed["title"].lower():
                        parsed["title"] = f"{parsed['title'].strip()} | {season_label}"
                    return parsed
        except Exception as e:
            print(f"  SEO model {model_name} failed: {e}")

    return {
        "title": DEFAULT_TITLE,
        "description": DEFAULT_DESC,
        "tags": ["Donghua", "Manhwa", "Recap", season_label],
        "thumb_badge": season_label.upper(),
        "image_prompt": "Epic anime manhwa protagonist awakening a glowing golden system power in a dark fantasy dungeon, vibrant high contrast dramatic lighting, 16:9 widescreen, no text"
    }

def create_catching_thumbnail(image_prompt, badge_text, input_video_path, out_thumb="thumbnail.jpg"):
    raw_img = "thumb_raw.jpg"
    got_ai_img = False
    try:
        encoded = urllib.parse.quote(image_prompt)
        url = f"https://image.pollinations.ai/prompt/{encoded}?width=1280&height=720&nologo=true&seed={int(time.time()) % 99999}"
        print(f"Generating catching thumbnail via AI: {badge_text}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            with open(raw_img, "wb") as f:
                f.write(resp.read())
        if os.path.exists(raw_img) and os.path.getsize(raw_img) > 15000:
            got_ai_img = True
    except Exception as e:
        print(f"  AI thumbnail failed ({e}), falling back to video frame.")

    if not got_ai_img:
        snap_sec = min(120, max(5, int(video_duration_sec * 0.1)))
        subprocess.run([
            "ffmpeg", "-y", "-ss", str(snap_sec),
            "-i", input_video_path,
            "-frames:v", "1", "-q:v", "2", raw_img
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    safe_badge = re.sub(r"[^A-Za-z0-9+!% ]", "", str(badge_text)).strip().upper() or "SEASON 1"
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    if os.path.exists(font_path):
        draw_filter = (
            f"scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,"
            f"eq=contrast=1.12:saturation=1.22,"
            f"drawtext=fontfile={font_path}:text='{safe_badge}':"
            f"fontcolor=yellow:fontsize=84:borderw=8:bordercolor=black:"
            f"box=1:boxcolor=black@0.45:boxborderw=18:x=50:y=45"
        )
    else:
        draw_filter = "scale=1280:720:force_original_aspect_ratio=increase,crop=1280:720,eq=contrast=1.12:saturation=1.22"

    subprocess.run([
        "ffmpeg", "-y", "-i", raw_img,
        "-vf", draw_filter,
        "-q:v", "2", out_thumb
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if os.path.exists(raw_img):
        os.remove(raw_img)
    return out_thumb if os.path.exists(out_thumb) else None

async def make_tts(text, out_file, voice=PRIMARY_VOICE, rate="+0%"):
    # FAST RETRY: sirf 2 baar aur 1.0s sleep taaki 6h timeout na ho, aur aawaz ek hi rahe
    for attempt in range(1, 3):
        try:
            comm = edge_tts.Communicate(text, voice, rate=rate)
            await comm.save(out_file)
            if os.path.exists(out_file) and os.path.getsize(out_file) > 400:
                return True
        except Exception as e:
            print(f"  TTS retry {attempt}: {e}")
            await asyncio.sleep(1.0)
    return False

# 3. FAST & CLEAN PROCESSING (180s chunks + 0% background bleed + SINGLE voice)
CHUNK_SEC = 180  # 3-minute chunks -> 2x faster processing under 6h limit
num_chunks = math.ceil(video_duration_sec / CHUNK_SEC)
os.makedirs("final_parts", exist_ok=True)
final_audio_list = []
collected_dialogues = []

for i in range(num_chunks):
    start_t = i * CHUNK_SEC
    dur_t = min(CHUNK_SEC, video_duration_sec - start_t)
    if dur_t < 1:
        continue

    print(f"\n=== Processing Fast Clean Part {i+1}/{num_chunks} [{int(start_t)}s - {int(start_t+dur_t)}s] ===")
    chunk_video = f"chunk_{i:04d}.mp4"
    silent_base_path = f"bg_{i:04d}.wav"
    part_mixed_audio = f"final_parts/part_{i:04d}.wav"

    subprocess.run([
        "ffmpeg", "-y", "-ss", str(start_t), "-t", str(dur_t),
        "-i", INPUT_VIDEO,
        "-vf", "scale=-2:360",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "35",
        "-c:a", "aac", "-b:a", "48k",
        chunk_video
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    subprocess.run([
        "ffmpeg", "-y", "-f", "lavfi",
        "-i", "anullsrc=r=44100:cl=stereo",
        "-t", str(dur_t),
        silent_base_path
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    prompt = (
        f"Watch and listen carefully to this {int(dur_t)}-second anime/donghua video clip (0.0 to {dur_t:.1f}s). "
        f"Translate EVERY spoken dialogue / on-screen subtitle line into {LANG_NAME}.\n"
        "Return ONLY a valid JSON array (no markdown fences, no extra text). Each object must have:\n"
        '- "start": number (exact second the subtitle/speech starts in this clip)\n'
        '- "end": number (exact second the subtitle/speech ends in this clip)\n'
        '- "text": string (short, smooth, natural everyday spoken line matching that exact scene)\n\n'
        "STRICT RULES:\n"
        "1. Translate ONLY what is actually spoken/shown. NO filler and NO repeating lines.\n"
        "2. Timestamps MUST match when the character speaks or the subtitle appears.\n"
        "3. Keep each line short enough to be spoken smoothly within (end - start) seconds.\n"
        "4. Combine very quick consecutive phrases of the same speaker into 1 natural sentence to reduce TTS calls.\n"
        "5. If Hindi is requested, write ONLY simple everyday bolchal Hindi in Devanagari.\n"
        "6. If there is no speech, return []"
    )

    lines = call_gemini_video_json(chunk_video, prompt)
    chunk_tts_files = []
    last_end_time = 0.0

    if isinstance(lines, list) and lines:
        lines = sorted(lines, key=lambda x: float(x.get("start", 0.0)))
        for j, line in enumerate(lines):
            text = str(line.get("text", "")).strip()
            rel_start = max(0.0, float(line.get("start", 0.0)))
            rel_end = min(dur_t, float(line.get("end", rel_start + 2.0)))
            if not text or rel_end <= rel_start:
                continue

            if len(collected_dialogues) < 250:
                collected_dialogues.append(text)

            if rel_start < last_end_time:
                rel_start = last_end_time + 0.05
            if rel_start >= dur_t - 0.3:
                continue

            slot_len = max(0.6, rel_end - rel_start)
            raw_mp3 = f"tts_{i:04d}_{j:03d}_raw.mp3"
            fit_mp3 = f"tts_{i:04d}_{j:03d}_fit.mp3"

            print(f"  [{int(start_t+rel_start)}s] {text}")
            ok = asyncio.run(make_tts(text, raw_mp3))
            if not ok:
                continue

            actual_len = get_duration(raw_mp3)
            if actual_len > slot_len:
                speed = min(1.15, actual_len / slot_len)
                subprocess.run([
                    "ffmpeg", "-y", "-i", raw_mp3,
                    "-filter:a", f"atempo={speed:.3f}", fit_mp3
                ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                os.remove(raw_mp3)
                final_len = get_duration(fit_mp3)
            else:
                fit_mp3 = raw_mp3
                final_len = actual_len

            last_end_time = rel_start + final_len
            chunk_tts_files.append((rel_start, fit_mp3))

    if not chunk_tts_files:
        shutil.move(silent_base_path, part_mixed_audio)
    else:
        mix_cmd = ["ffmpeg", "-y", "-i", silent_base_path]
        for _, mp3_file in chunk_tts_files:
            mix_cmd.extend(["-i", mp3_file])

        filter_parts = ["[0:a]anull[bg]"]
        mix_inputs = ["[bg]"]
        for idx, (rel_s, _) in enumerate(chunk_tts_files):
            delay_ms = int(rel_s * 1000)
            filter_parts.append(f"[{idx+1}:a]volume=1.0,adelay={delay_ms}|{delay_ms}[v{idx}]")
            mix_inputs.append(f"[v{idx}]")

        filter_parts.append(
            f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:dropout_transition=0:normalize=0,alimiter=limit=0.95[aout]"
        )
        mix_cmd.extend([
            "-filter_complex", ";".join(filter_parts),
            "-map", "[aout]", "-ar", "44100", "-ac", "2", part_mixed_audio
        ])
        subprocess.run(mix_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(silent_base_path):
            os.remove(silent_base_path)

    final_audio_list.append(part_mixed_audio)

    for _, mp3_file in chunk_tts_files:
        if os.path.exists(mp3_file):
            os.remove(mp3_file)
    if os.path.exists(chunk_video):
        os.remove(chunk_video)

# 4. Saare audio parts ko jodo aur purani bhari WAV files TURANT delete karo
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

if os.path.exists("final_parts"):
    shutil.rmtree("final_parts", ignore_errors=True)
if os.path.exists("concat_list.txt"):
    os.remove("concat_list.txt")

print("Merging final dubbed audio with original video...")
subprocess.run([
    "ffmpeg", "-y", "-i", INPUT_VIDEO, "-i", "final_full_audio.m4a",
    "-map", "0:v", "-map", "1:a",
    "-c:v", "copy", "-c:a", "copy",
    "-movflags", "+faststart",
    "output_dubbed.mp4"
], check=True)

# 5. Sabse last mein: Story ke hisaab se Title (with Season), Description, Tags aur Catching Thumbnail banao
print("\nGenerating catchy Title (with Season), Description & Thumbnail from story...")
story_summary_input = "\n".join(collected_dialogues) if collected_dialogues else "Fantasy survival manhwa donghua recap."
seo_data = generate_seo_and_thumbnail_plan(story_summary_input, SOURCE_HINT)

video_title = str(seo_data.get("title", DEFAULT_TITLE)).strip()[:98]
video_desc = str(seo_data.get("description", DEFAULT_DESC)).strip()
video_tags = seo_data.get("tags", ["Donghua", "Manhwa", "Recap"])
thumb_badge = seo_data.get("thumb_badge", "SEASON 1")
image_prompt = seo_data.get("image_prompt", "Epic anime manhwa hero awakening glowing power, high contrast 16:9, no text")

thumb_path = create_catching_thumbnail(image_prompt, thumb_badge, INPUT_VIDEO, "thumbnail.jpg")
print(f"Final YouTube Title: {video_title}")
print(f"Thumbnail created: {thumb_path}")

# 6. YouTube par Private upload karo + Thumbnail set karo
print("Uploading to YouTube (Private)...")
token_info = json.loads(os.environ["TOKEN_JSON_2"])
creds = Credentials.from_authorized_user_info(token_info)
youtube = build("youtube", "v3", credentials=creds)

body = {
    "snippet": {
        "title": video_title,
        "description": video_desc,
        "tags": video_tags[:12] if isinstance(video_tags, list) else ["Donghua", "Manhwa"],
        "categoryId": "1"
    },
    "status": {
        "privacyStatus": "private"
    }
}

media = MediaFileUpload("output_dubbed.mp4", chunksize=-1, resumable=True)
request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
res = request.execute()
video_id = res.get("id")
print(f"Done! Uploaded Video ID: {video_id}")

if thumb_path and os.path.exists(thumb_path) and video_id:
    try:
        print("Setting custom catching thumbnail on YouTube...")
        youtube.thumbnails().set(
            videoId=video_id,
            media_body=MediaFileUpload(thumb_path, mimetype="image/jpeg")
        ).execute()
        print("Thumbnail uploaded successfully!")
    except Exception as e:
        print(f"Thumbnail upload warning (verify channel phone if needed): {e}")

