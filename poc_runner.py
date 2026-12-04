"""Minimal Proof-of-Concept cloud runner for Cutline on GitHub Actions.

Runs the exact existing SupoClips + Whisper base + local_highlights pipeline
on a Linux runner and emits a single rendered MP4 for storage/preview testing.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
WORK_DIR = ROOT_DIR / "_poc_work"
TEMP_DIR = WORK_DIR / "temp"
OUTPUT_DIR = WORK_DIR / "clips"


def _log(stage: str, msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] [{stage}] {msg}", flush=True)


def _configure_env() -> None:
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Force 100% local/zero-LLM SupoClips configuration
    for key in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "OPENAI_API_KEY",
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "ASSEMBLY_AI_API_KEY",
        "SONIOX_API_KEY",
        "PEXELS_API_KEY",
        "APIFY_API_TOKEN",
        "OLLAMA_API_KEY",
        "OLLAMA_BASE_URL",
        "RAPIDAPI_YOUTUBE_API_KEY",
        "LLM",
    ):
        os.environ.pop(key, None)

    os.environ["SELF_HOST"] = "true"
    os.environ["TRANSCRIPTION_PROVIDER"] = "whisper"
    os.environ["WHISPER_MODEL_SIZE"] = "base"
    os.environ["YOUTUBE_DOWNLOAD_PROVIDER"] = "yt_dlp"
    os.environ["YOUTUBE_METADATA_PROVIDER"] = "yt_dlp"
    os.environ["YOUTUBE_SOURCE_CACHE"] = "off"
    os.environ["TEMP_DIR"] = str(TEMP_DIR)
    os.environ["OUTPUT_DIR"] = str(OUTPUT_DIR)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))


async def run_poc(
    url: str,
    *,
    output_format: str = "vertical",
    caption_template: str = "default",
    clip_length: str = "short",
    add_subtitles: bool = True,
) -> Path:
    _configure_env()

    from app.local_highlights import select_local_highlights
    from supoclip.broll import BRollSession
    from supoclip.clip_duration import clip_duration
    from supoclip.config import get_config
    from supoclip.services.video_service import VideoService
    from supoclip.stream_source import (
        PREFLIGHT_DEADLINE_SECONDS,
        cleanup_stream_task,
        download_stream_video,
        fetch_stream_info,
    )
    from supoclip.stream_transfer import run_stream_download
    from supoclip.utils.async_helpers import run_in_thread
    from supoclip.video_utils import load_cached_transcript_data
    from supoclip.youtube_source import ByteBudget, load_time_map, localize_segment
    from supoclip.youtube_utils import (
        async_get_youtube_video_info,
        canonical_youtube_url,
        cleanup_downloaded_files,
        get_youtube_video_id,
        has_verified_duration,
    )

    task_id = f"poc-{uuid.uuid4().hex[:10]}"
    clips_dir = OUTPUT_DIR / task_id
    clips_dir.mkdir(parents=True, exist_ok=True)
    video_path: Path | None = None
    source_type = VideoService.determine_source_type(url)
    if source_type == "video_url":
        raise ValueError("Only YouTube, Twitch VOD/clip, or Kick VOD/clip URLs are supported.")

    _log("preflight", f"Detected source={source_type}")
    cfg = get_config()
    canonical = url
    source_duration: float | None = None

    try:
        if source_type == "youtube":
            canonical = canonical_youtube_url(url) or url
            meta = await asyncio.wait_for(
                async_get_youtube_video_info(canonical, deadline=time.monotonic() + cfg.youtube_preflight_timeout_seconds),
                timeout=cfg.youtube_preflight_timeout_seconds,
            )
            if not meta or not has_verified_duration(meta):
                raise RuntimeError("Could not verify YouTube video duration.")
            source_duration = float(meta["duration"])
            _log("preflight", f"Title: {meta.get('title')} ({source_duration:.1f}s)")
        else:
            meta = await run_in_thread(fetch_stream_info, url, deadline_seconds=PREFLIGHT_DEADLINE_SECONDS)
            if not meta or not has_verified_duration(meta):
                raise RuntimeError(f"Could not verify {source_type} duration.")
            source_duration = float(meta["duration"])
            _log("preflight", f"Title: {meta.get('title')} ({source_duration:.1f}s)")

        async def progress_cb(pct: int, msg: str, _status: str = "processing") -> None:
            _log("progress", f"{pct}% - {msg}")

        _log("download", "Downloading source video on cloud runner...")
        if source_type == "youtube":
            budget = ByteBudget(getattr(cfg, "youtube_download_max_bytes", 2_000_000_000))
            video_path = await VideoService.download_video(
                canonical,
                task_id=task_id,
                budget=budget,
                progress_callback=progress_cb,
            )
        else:
            async def never_cancel() -> bool:
                return False

            video_path = await run_stream_download(
                download_stream_video,
                canonical,
                source_duration,
                task_id,
                operation="processing",
                progress_callback=None,
                should_cancel=never_cancel,
            )

        if not video_path or not video_path.is_file():
            raise RuntimeError("Source video download failed.")
        _log("download", f"Downloaded {video_path.stat().st_size / (1024 * 1024):.1f} MB")

        _log("prepare", "Preparing source video...")
        video_path = await VideoService.prepare_source(video_path)

        _log("transcribe", "Transcribing with Whisper (base)...")
        transcript_text = await VideoService.generate_transcript(
            video_path,
            processing_mode="fast",
            source_url=canonical if source_type == "youtube" else None,
        )
        transcript_data = await run_in_thread(load_cached_transcript_data, video_path)
        _log("transcribe", f"Transcript ready ({len(transcript_text or '')} chars)")

        _log("analyze", "Selecting highlights with local_highlights.py...")
        file_duration = VideoService._get_file_duration(video_path) or float(source_duration or 0.0)
        segments = await run_in_thread(
            select_local_highlights,
            video_path=video_path,
            transcript_data=transcript_data,
            transcript_text=transcript_text or "",
            duration_seconds=file_duration,
            clip_length=clip_length,
        )
        if not segments:
            raise RuntimeError("No usable clip moments found.")
        _log("analyze", f"Selected {len(segments)} highlight(s); rendering first clip for PoC")

        time_map = await run_in_thread(load_time_map, video_path)
        segment = localize_segment(segments[0], time_map) if time_map else segments[0]
        max_clip_seconds = clip_duration(clip_length).maximum

        _log("render", "Rendering clip 1 with SupoClips + FFmpeg...")
        clip_info = await VideoService.create_single_clip(
            video_path=video_path,
            segment=segment,
            clip_index=0,
            output_dir=clips_dir,
            caption_template=caption_template,
            output_format=output_format,
            add_subtitles=add_subtitles,
            max_clip_seconds=max_clip_seconds,
            include_broll=False,
            broll_session=BRollSession(),
        )
        if not clip_info or not Path(clip_info["path"]).is_file():
            raise RuntimeError("Clip rendering failed.")

        out_path = Path(clip_info["path"])
        _log("render", f"Clip ready: {out_path.name} ({out_path.stat().st_size / (1024 * 1024):.2f} MB)")
        return out_path
    finally:
        try:
            if source_type == "youtube" and video_path is not None:
                vid = get_youtube_video_id(canonical)
                if vid:
                    cleanup_downloaded_files(vid, source_path=video_path)
            elif source_type in {"twitch", "kick"}:
                cleanup_stream_task(task_id)
        except Exception:
            pass
        shutil.rmtree(TEMP_DIR, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Cutline Cloud Worker PoC")
    parser.add_argument("--url", required=True, help="YouTube, Twitch, or Kick video URL")
    parser.add_argument("--output-format", default="vertical", choices=["vertical", "original"])
    parser.add_argument("--caption-template", default="default")
    parser.add_argument("--clip-length", default="short")
    parser.add_argument("--no-subtitles", action="store_true")
    args = parser.parse_args()

    clip_path = asyncio.run(
        run_poc(
            args.url,
            output_format=args.output_format,
            caption_template=args.caption_template,
            clip_length=args.clip_length,
            add_subtitles=not args.no_subtitles,
        )
    )

    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as fh:
            fh.write(f"clip_path={clip_path}\n")
            fh.write(f"clip_filename={clip_path.name}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
