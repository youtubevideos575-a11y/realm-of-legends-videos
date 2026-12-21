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
VIDEO_FILE = "final_donghua_long.mp4"

# Master style tag taaki har photo ek hi movie jaisi ultra high-quality lage
DONGHUA_STYLE_SUFFIX = (
    ", widescreen 16:9 aspect ratio, Chinese 3D Donghua CGI animation style like Battle Through the Heavens "
    "and Renegade Immortal, Unreal Engine 5 render, dramatic volumetric lighting, glowing qi energy particles, "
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


def generate_long_story():
    print("1. Gemini se 10-15 min ki story + 24 scene-matched prompts bana rahe hain...")
    prompt = """
    Create an epic 10 to 15 minute 3D Chinese Donghua / cultivation story (like Battle Through the Heavens or Renegade Immortal) for a widescreen 16:9 YouTube video.
    First define a consistent main character appearance (exact hair color, eye color, robe colors, weapon) and reuse that exact description inside EVERY image prompt so the character stays consistent across the entire video.

    Return ONLY valid JSON with this exact structure (no markdown):
    {
      "title": "Epic YouTube title (max 90 chars) | Cultivation Donghua Story",
      "description": "Engaging 2-3 paragraph description with #donghua #cultivation #wuxia #xianxia",
      "character_look": "Exact consistent description of the protagonist's face, hair, and robes",
      "chapters": [
        {
          "chapter_num": 1,
          "narration": "Write 190 to 220 words of dramatic, immersive English storytelling for this chapter. Clean spoken narration only, no stage directions or tags.",
          "scene_1_prompt": "Detailed visual scene matching the exact opening moment of this chapter, including the character_look",
          "scene_2_prompt": "Detailed visual scene matching the exact middle action or turning point of this chapter, including the character_look",
          "scene_3_prompt": "Detailed visual scene matching the exact ending climax of this chapter, including the character_look"
        }
      ]
    }
    Create exactly 8 chapters so the full narration totals around 1,600 to 1,800 words (~11-13 minutes spoken). Make every single scene prompt visually concrete and directly tied to what is being narrated in that part of the chapter.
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
        r = requests.post(url, headers=headers, json=payload, timeout=120)
        if r.status_code == 200 and r.headers.get("content-type", "").startswith("image"):
            with open(out_path, "wb") as f:
                f.write(r.content)
            print(f"   HF ({model}) saved: {out_path}")
            return True
        print(f"   HF {model} failed ({r.status_code})")
    return False


def generate_image_cloudflare(prompt, out_path):
    url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    headers = {
        "Authorization": f"Bearer {CF_API_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {"prompt": prompt, "steps": 8}
    r = requests.post(url, headers=headers, json=payload, timeout=90)
    if r.status_code == 200:
        img_b64 = r.json().get("result", {}).get("image")
        if img_b64:
            with open(out_path, "wb") as f:
                f.write(base64.b64decode(img_b64))
            print(f"   Cloudflare (steps=8) saved: {out_path}")
            return True
    print(f"   Cloudflare failed ({r.status_code})")
    return False


def generate_image(raw_prompt, character_look, out_path):
    full_prompt = f"{raw_prompt}, {character_look}{DONGHUA_STYLE_SUFFIX}"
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


def build_chapter_video(img_paths, audio_path, out_mp4):
    dur = get_duration(audio_path)
    part_dur = dur / len(img_paths)
    fps = 25
    frames = max(1, int(part_dur * fps))

    inputs = []
    filter_parts = []
    for i, img in enumerate(img_paths):
        inputs.extend(["-loop", "1", "-t", str(part_dur), "-i", img])
        # Smooth slow zoom-in (Ken Burns) effect har scene par
        filter_parts.append(
            f"[{i}:v]scale=2304:1296:force_original_aspect_ratio=increase,"
            f"crop=2304:1296,"
            f"zoompan=z='min(zoom+0.0005,1.12)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1920x1080:fps={fps},"
            f"setsar=1,format=yuv420p[v{i}];"
        )

    concat_inputs = "".join(f"[v{i}]" for i in range(len(img_paths)))
    filter_complex = (
        "".join(filter_parts)
        + f"{concat_inputs}concat=n={len(img_paths)}:v=1:a=0[outv]"
    )

    cmd = [
        "ffmpeg", "-y", *inputs, "-i", audio_path,
        "-filter_complex", filter_complex,
        "-map", "[outv]", "-map", f"{len(img_paths)}:a",
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-c:a", "aac", "-shortest", out_mp4
    ]
    subprocess.run(cmd, check=True)


def concat_videos(part_files, final_out):
    list_file = "concat_list.txt"
    with open(list_file, "w") as f:
        for p in part_files:
            f.write(f"file '{os.path.abspath(p)}'\n")
    cmd = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", list_file, "-c", "copy", final_out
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
    story = generate_long_story()
    character_look = story.get("character_look", "")
    chapters = story["chapters"]
    part_files = []

    print(f"2. Total {len(chapters)} chapters (24 high-quality scenes) bana rahe hain...")
    for i, ch in enumerate(chapters, start=1):
        print(f"--- Chapter {i}/{len(chapters)} ---")
        img1 = generate_image(ch["scene_1_prompt"], character_look, f"scenes/ch{i}_1.png")
        img2 = generate_image(ch["scene_2_prompt"], character_look, f"scenes/ch{i}_2.png")
        img3 = generate_image(ch["scene_3_prompt"], character_look, f"scenes/ch{i}_3.png")

        audio_path = f"audio/ch{i}.mp3"
        asyncio.run(make_audio(ch["narration"], audio_path))

        part_mp4 = f"part_{i}.mp4"
        build_chapter_video([img1, img2, img3], audio_path, part_mp4)
        part_files.append(part_mp4)

    print("3. Saare chapters ko jodkar final 10-15 min video bana rahe hain...")
    concat_videos(part_files, VIDEO_FILE)
    total_min = get_duration(VIDEO_FILE) / 60.0
    print(f"   Final video ready: {VIDEO_FILE} ({total_min:.1f} minutes)")

    upload_to_youtube(story["title"], story["description"])


if __name__ == "__main__":
    main()

