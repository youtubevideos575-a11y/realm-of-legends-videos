import os
import json
import base64
import asyncio
import subprocess
import requests
import edge_tts
from google import genai
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

# GitHub Secrets
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
CF_ACCOUNT_ID = os.environ.get("CF_ACCOUNT_ID")
CF_API_TOKEN = os.environ.get("CF_API_TOKEN")
HF_TOKEN = os.environ.get("HF_TOKEN")
TOKEN_JSON_2 = os.environ.get("TOKEN_JSON_2")

os.makedirs("scenes", exist_ok=True)
os.makedirs("audio", exist_ok=True)
os.makedirs("clips", exist_ok=True)
VIDEO_FILE = "final_donghua_long.mp4"

DONGHUA_STYLE_SUFFIX = (
    ", widescreen 16:9 aspect ratio, Chinese 3D Donghua CGI animation style like Battle Through the Heavens "
    "and Renegade Immortal, Unreal Engine 5 render, dramatic volumetric lighting, glowing qi energy, "
    "ultra detailed silk robes and hair, sharp cinematic depth of field, 8k masterpiece, no text, no watermark"
)


def call_gemini(prompt):
    client = genai.Client(api_key=GEMINI_API_KEY)
    models = [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
    ]
    for model_name in models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
            )
            text = response.text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            print(f"   Story generated using: {model_name}")
            return json.loads(text)
        except Exception as e:
            print(f"   {model_name} failed, trying next... ({e})")
    raise RuntimeError("Koi bhi Gemini model kaam nahi kiya.")


def generate_beat_story():
    print("1. Gemini se Exact Beat-by-Beat story (har line ki alag photo + exact sync) bana rahe hain...")
    prompt = """
    Create an epic 10 to 12 minute 3D Chinese Donghua / cultivation story (like Battle Through the Heavens or Renegade Immortal) for a widescreen 16:9 YouTube video.
    First define consistent visual descriptions for the main characters (e.g., "hero", "heroine", "villain") so their faces, hair, robes, and weapons stay consistent throughout the story.

    CRITICAL SYNC RULE:
    Break the story into EXACT visual beats. Each beat MUST have:
    - "narration": Only 1 to 2 short spoken sentences (~20 to 30 words, ~6 to 10 seconds spoken) describing ONE single action or moment.
    - "subject": Who/what is the main focus of this exact line (e.g. "hero", "heroine", "villain", "fight", "landscape").
    - "image_prompt": An EXACT visual description matching ONLY that 1-2 sentence narration line. If the line talks about the girl, show the girl. If the next line talks about the boy, show the boy. If the next line talks about a sword clash or explosion, show that exact fight.

    Return ONLY valid JSON (no markdown) with this exact structure:
    {
      "title": "Epic YouTube title (max 90 chars) | Cultivation Donghua Story",
      "description": "Engaging 2-3 paragraph description with #donghua #cultivation #wuxia #xianxia",
      "characters": {
        "hero": "Exact consistent description of male protagonist face, hair, robes, weapon",
        "heroine": "Exact consistent description of female lead face, hair, robes",
        "villain": "Exact consistent description of main antagonist face, hair, robes, weapon"
      },
      "beats": [
        {
          "narration": "1-2 short sentences (~20-30 words) describing one exact moment.",
          "subject": "hero",
          "image_prompt": "Exact visual scene matching only those 1-2 sentences."
        }
      ]
    }
    Create around 65 to 75 beats total so the full narration naturally reaches ~10 to 12 minutes while EVERY SINGLE LINE switches to its exact matching photo.
    """
    return call_gemini(prompt)


def generate_image_hf(prompt, out_path):
    headers = {"Authorization": f"Bearer {HF_TOKEN}"}
    payload = {"inputs": prompt}
    for model in [
        "black-forest-labs/FLUX.1-dev",
        "black-forest-labs/FLUX.1-schnell",
    ]:
        url = f"https://router.huggingface.co/hf-inference/models/{model}"
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=120)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
                with open(out_path, "wb") as f:
                    f.write(r.content)
                return True
            print(f"   HF {model} failed ({r.status_code})")
        except Exception as e:
            print(f"   HF {model} error: {e}")
    return False


def generate_image_cloudflare(prompt, out_path):
    url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    headers = {
        "Authorization": f"Bearer {CF_API_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {"prompt": prompt, "steps": 8}
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=90)
        if r.status_code == 200:
            img_b64 = r.json().get("result", {}).get("image")
            if img_b64:
                with open(out_path, "wb") as f:
                    f.write(base64.b64decode(img_b64))
                return True
        print(f"   Cloudflare failed ({r.status_code})")
    except Exception as e:
        print(f"   Cloudflare error: {e}")
    return False


def generate_image(beat, characters, out_path):
    subj = beat.get("subject", "").lower()
    char_desc = ""
    if subj in characters:
        char_desc = f", character look: {characters[subj]}"
    elif subj == "fight" and characters.get("hero"):
        char_desc = f", hero look: {characters['hero']}"

    full_prompt = f"{beat['image_prompt']}{char_desc}{DONGHUA_STYLE_SUFFIX}"
    if HF_TOKEN and generate_image_hf(full_prompt, out_path):
        return out_path
    if CF_ACCOUNT_ID and CF_API_TOKEN and generate_image_cloudflare(full_prompt, out_path):
        return out_path
    raise RuntimeError(f"Image generate nahi ho saki: {out_path}")


async def make_audio(text, out_path):
    communicate = edge_tts.Communicate(text, "en-US-ChristopherNeural")
    await communicate.save(out_path)


def get_duration(path):
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def build_beat_clip(img_path, audio_path, out_clip):
    dur = get_duration(audio_path)
    fps = 25
    frames = max(1, int(dur * fps))
    vf = (
        f"scale=2304:1296:force_original_aspect_ratio=increase,"
        f"crop=2304:1296,"
        f"zoompan=z='min(zoom+0.0006,1.10)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1920x1080:fps={fps},"
        f"setsar=1,format=yuv420p"
    )
    cmd = [
        "ffmpeg", "-y",
        "-loop", "1", "-t", f"{dur:.3f}", "-i", img_path,
        "-i", audio_path,
        "-vf", vf,
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", out_clip
    ]
    subprocess.run(cmd, check=True)


def concat_videos(file_list, out_path):
    list_file = out_path + ".txt"
    with open(list_file, "w") as f:
        for p in file_list:
            f.write(f"file '{os.path.abspath(p)}'\n")
    cmd = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", list_file, "-c", "copy", out_path
    ]
    subprocess.run(cmd, check=True)


def upload_to_youtube(title, description):
    print("4. YouTube par Private long video upload kar rahe hain...")
    token_info = json.loads(TOKEN_JSON_2)
    creds = Credentials.from_authorized_user_info(token_info)
    youtube = build("youtube", "v3", credentials=creds)

    body = {
        "snippet": {
            "title": title[:100],
            "description": description,
            "categoryId": "24",
        },
        "status": {
            "privacyStatus": "private",
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(VIDEO_FILE, chunksize=5 * 1024 * 1024, resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = request.execute()
    print(f"   Uploaded! Video ID: {response.get('id')}")


def main():
    story = generate_beat_story()
    characters = story.get("characters", {})
    beats = story.get("beats", [])
    if not beats:
        raise RuntimeError("Story mein koi beats nahi mile.")

    clip_files = []
    print(f"2. Total {len(beats)} exact-synced beats bana rahe hain (har line ki apni photo + apna audio)...")
    for i, beat in enumerate(beats, start=1):
        print(f"   Beat {i}/{len(beats)} [{beat.get('subject', 'scene')}]")
        img_out = f"scenes/beat_{i:03d}.png"
        audio_out = f"audio/beat_{i:03d}.mp3"
        clip_out = f"clips/beat_{i:03d}.mp4"

        generate_image(beat, characters, img_out)
        asyncio.run(make_audio(beat["narration"], audio_out))
        build_beat_clip(img_out, audio_out, clip_out)
        clip_files.append(clip_out)

    print("3. Saare exact-synced beats ko jodkar final video bana rahe hain...")
    concat_videos(clip_files, VIDEO_FILE)
    total_min = get_duration(VIDEO_FILE) / 60.0
    print(f"   Final video ready: {VIDEO_FILE} ({total_min:.1f} minutes)")

    upload_to_youtube(story["title"], story["description"])


if __name__ == "__main__":
    main()

