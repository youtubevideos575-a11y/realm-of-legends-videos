
def upload_video(youtube, file_path, title, description):
    body = {
        "snippet": {
            "title": title[:95],
            "description": description,
            "tags": ["manhwa recap", "anime recap", "realm of legends", "dubbed"],
            "categoryId": "24",
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(file_path, chunksize=-1, resumable=True)
    req = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    res = req.execute()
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
