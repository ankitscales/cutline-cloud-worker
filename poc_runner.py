"""Cloud worker runner for Cutline on GitHub Actions.

Implements an audio-first + section-download pipeline over SupoClips:
1. Extract metadata & verify runner disk space.
2. Download audio-only (or lowest-bitrate HLS rendition on Kick).
3. Transcribe with cached Whisper `base` model.
4. Select highlights with `local_highlights.py` (heuristic selector).
5. Download ONLY the video sections surrounding selected timestamps
   (HLS segment slicing on Twitch/Kick; section download or full fallback on YouTube).
6. Render clips using SupoClips' reframing, face tracking, and captioning.
7. Emit `manifest.json` with clip metadata & measured timing/byte metrics.
8. Clean up all temporary audio/video/cache files.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

ROOT_DIR = Path(__file__).resolve().parent
WORK_DIR = ROOT_DIR / "_poc_work"
TEMP_DIR = WORK_DIR / "temp"
OUTPUT_DIR = WORK_DIR / "clips"

DEFAULT_MAX_SOURCE_BYTES = 8_589_934_592  # 8 GiB
GITHUB_RELEASE_MAX_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB per GitHub Release asset
PROCESSING_HEADROOM_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB for Whisper, FFmpeg temp & output
MIN_RUNNER_FREE_BYTES = 3 * 1024 * 1024 * 1024  # Absolute minimum free disk to start


def _log(stage: str, msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] [{stage}] {msg}", flush=True)


def _fmt_gib(num_bytes: int | float) -> str:
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def _fmt_mib(num_bytes: int | float) -> str:
    return f"{num_bytes / (1024 ** 2):.2f} MiB"


def _format_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 ** 3:
        return f"{num_bytes / (1024 ** 3):.2f} GB"
    if num_bytes >= 1024 ** 2:
        return f"{num_bytes / (1024 ** 2):.1f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.0f} KB"
    return f"{num_bytes} B"


def _format_stream_progress(info: dict[str, Any], label: str, base_pct: int, span_pct: int) -> tuple[int, str]:
    downloaded = int(info.get("downloaded_bytes") or 0)
    total = info.get("total_bytes") or info.get("total_bytes_estimate")
    frag_idx = info.get("fragment_index")
    frag_cnt = info.get("fragment_count")

    dl_pct: Optional[int] = None
    if isinstance(total, (int, float)) and total > 0:
        dl_pct = max(0, min(100, int(round((downloaded / float(total)) * 100))))
    elif isinstance(frag_idx, (int, float)) and isinstance(frag_cnt, (int, float)) and frag_cnt > 0:
        dl_pct = max(0, min(100, int(round((float(frag_idx) / float(frag_cnt)) * 100))))

    overall_pct = base_pct + (int(round((dl_pct / 100.0) * span_pct)) if dl_pct is not None else 0)
    parts: list[str] = []
    if frag_idx is not None:
        parts.append(f"frag {int(frag_idx)}/{int(frag_cnt)}" if frag_cnt else f"frag {int(frag_idx)}")
    if downloaded > 0:
        parts.append(f"{_format_bytes(downloaded)} / {_format_bytes(int(total))}" if total else _format_bytes(downloaded))
    spd = info.get("speed")
    if isinstance(spd, (int, float)) and spd > 0:
        parts.append(f"{_format_bytes(int(spd))}/s")
    eta = info.get("eta")
    if isinstance(eta, (int, float)) and eta >= 0:
        m, s = divmod(int(round(eta)), 60)
        h, m = divmod(m, 60)
        parts.append(f"ETA {h}h {m:02d}m" if h > 0 else f"ETA {m:02d}:{s:02d}")

    prefix = f"{label}... {dl_pct}%" if dl_pct is not None else f"{label}..."
    detail = f" ({' · '.join(parts)})" if parts else ""
    return overall_pct, f"{prefix}{detail}"


class _StatusPublisher:
    """Publishes live stage/progress/logs to `status.json` and optionally syncs to GitHub Release."""

    def __init__(self, status_path: Path, release_tag: str | None = None):
        self.status_path = status_path
        self.release_tag = release_tag
        self._lock = threading.Lock()
        self._logs: list[dict[str, str]] = []
        self._state: dict[str, Any] = {
            "stage": "preparing",
            "progress": 10,
            "progress_message": "Preparing cloud worker...",
            "logs": self._logs,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        self._last_upload = 0.0
        self._last_log_msg = ""

    def update(self, stage: str, progress: int, message: str, *, log_message: str | None = None, force_sync: bool = False) -> None:
        now = time.monotonic()
        with self._lock:
            self._state["stage"] = stage
            self._state["progress"] = max(0, min(100, int(progress)))
            self._state["progress_message"] = message
            self._state["updated_at"] = datetime.now(timezone.utc).isoformat()
            if log_message and log_message != self._last_log_msg:
                self._last_log_msg = log_message
                self._logs.append(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "level": "info",
                        "stage": stage,
                        "message": log_message,
                    }
                )
                if len(self._logs) > 200:
                    del self._logs[:-200]
            self.status_path.parent.mkdir(parents=True, exist_ok=True)
            self.status_path.write_text(json.dumps(self._state), encoding="utf-8")

        if self.release_tag and os.getenv("GH_TOKEN") and (force_sync or (now - self._last_upload) >= 8.0):
            self._last_upload = now
            if stage == "error":
                self._upload_status()
            else:
                threading.Thread(target=self._upload_status, daemon=True).start()

    def _upload_status(self) -> None:
        if not self.release_tag:
            return
        try:
            subprocess.run(
                ["gh", "release", "upload", self.release_tag, str(self.status_path), "--clobber"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
                check=False,
            )
        except Exception:
            pass


def _get_max_source_bytes() -> int:
    raw = os.getenv("CUTLINE_MAX_SOURCE_BYTES", "").strip()
    if not raw:
        return DEFAULT_MAX_SOURCE_BYTES
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid CUTLINE_MAX_SOURCE_BYTES={raw!r}: must be an integer.") from exc
    if val <= 0:
        raise ValueError(f"Invalid CUTLINE_MAX_SOURCE_BYTES={raw!r}: must be positive.")
    return val


def _extract_expected_bytes(meta: dict | None) -> int | None:
    if not isinstance(meta, dict):
        return None
    for key in ("filesize", "filesize_approx"):
        val = meta.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return int(val)
    return None


def _check_disk_space(max_source_bytes: int, expected_bytes: int | None = None) -> int:
    """Verify runner disk space before downloading. Returns available free bytes."""
    free_bytes = shutil.disk_usage(WORK_DIR).free
    _log(
        "preflight",
        f"Configured source limit: {_fmt_gib(max_source_bytes)} ({max_source_bytes:,} bytes) | "
        f"Runner free disk: {_fmt_gib(free_bytes)} ({free_bytes:,} bytes)",
    )

    if expected_bytes is not None:
        _log("preflight", f"Reported source size: {_fmt_gib(expected_bytes)} ({expected_bytes:,} bytes)")
        if expected_bytes > max_source_bytes:
            raise RuntimeError(
                f"Source video ({_fmt_gib(expected_bytes)}) exceeds CUTLINE_MAX_SOURCE_BYTES "
                f"({_fmt_gib(max_source_bytes)})."
            )
        needed = expected_bytes + PROCESSING_HEADROOM_BYTES
        if free_bytes < needed:
            raise RuntimeError(
                f"Insufficient runner disk space: {_fmt_gib(free_bytes)} free, but "
                f"{_fmt_gib(needed)} is needed ({_fmt_gib(expected_bytes)} source + "
                f"{_fmt_gib(PROCESSING_HEADROOM_BYTES)} processing headroom)."
            )
    else:
        if free_bytes < MIN_RUNNER_FREE_BYTES:
            raise RuntimeError(
                f"Insufficient runner disk space: only {_fmt_gib(free_bytes)} free "
                f"(minimum {_fmt_gib(MIN_RUNNER_FREE_BYTES)} required)."
            )
        recommended = max_source_bytes + PROCESSING_HEADROOM_BYTES
        if free_bytes < recommended:
            _log(
                "preflight",
                f"Warning: {_fmt_gib(free_bytes)} free is below full {_fmt_gib(recommended)} "
                f"headroom (8 GiB max + 2 GiB temp/model/clip); download will abort if disk fills.",
            )
    return free_bytes


def _configure_env() -> int:
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    max_source_bytes = _get_max_source_bytes()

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
    os.environ["CUTLINE_MAX_SOURCE_BYTES"] = str(max_source_bytes)
    os.environ["YOUTUBE_DOWNLOAD_MAX_BYTES"] = str(max_source_bytes)
    os.environ["TEMP_DIR"] = str(TEMP_DIR)
    os.environ["OUTPUT_DIR"] = str(OUTPUT_DIR)
    # Keep single-thread BLAS/OMP: 4-thread OpenMP/OpenBLAS regressed Whisper;
    # Faster-Whisper manages its own CTranslate2 thread pool via CUTLINE_WHISPER_THREADS.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    cpu_count = os.cpu_count() or 4
    os.environ.setdefault("CUTLINE_WHISPER_THREADS", str(max(1, min(4, cpu_count))))
    os.environ.setdefault("FFMPEG_ENCODE_THREADS", str(max(1, cpu_count // 2)))

    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))

    if sys.platform == "win32" and "fcntl" not in sys.modules:
        import types
        mod = types.ModuleType("fcntl")
        mod.LOCK_SH, mod.LOCK_EX, mod.LOCK_NB, mod.LOCK_UN = 1, 2, 4, 8
        mod.F_SETPIPE_SZ = 1031
        mod.flock = lambda *_a, **_kw: None  # type: ignore[attr-defined]
        mod.fcntl = lambda *_a, **_kw: None  # type: ignore[attr-defined]
        sys.modules["fcntl"] = mod

    return max_source_bytes


def _download_youtube_audio_only(url: str, dest_dir: Path, max_bytes: int, cookiefile: Path | None = None) -> Path:
    """Download audio-only track for YouTube via yt-dlp to avoid full video before transcription."""
    import yt_dlp

    dest_dir.mkdir(parents=True, exist_ok=True)
    template = str(dest_dir / "audio.%(ext)s")
    opts = {
        "format": "bestaudio[ext=m4a]/bestaudio/best",
        "outtmpl": template,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "max_filesize": max_bytes,
    }
    if cookiefile and cookiefile.is_file():
        opts["cookiefile"] = str(cookiefile)
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])

    files = [p for p in dest_dir.iterdir() if p.is_file() and not p.name.endswith(".part")]
    if not files:
        raise RuntimeError("yt-dlp did not produce an audio file for YouTube.")
    return max(files, key=lambda p: p.stat().st_size)


async def run_job(
    url: str,
    *,
    job_id: str | None = None,
    output_format: str = "vertical",
    caption_template: str = "default",
    clip_length: str = "auto",
    add_subtitles: bool = True,
    max_clips: int = 3,
) -> dict[str, Any]:
    max_source_bytes = _configure_env()
    t_job_start = time.monotonic()

    from app.local_highlights import _extract_audio_energy_per_second, select_local_highlights
    from supoclip.broll import BRollSession
    from supoclip.clip_duration import clip_duration
    from supoclip.config import get_config
    from supoclip.services.video_service import VideoService
    from supoclip.stream_source import (
        PREFLIGHT_DEADLINE_SECONDS,
        PROCESSING_OPERATION,
        StreamSourceError,
        cleanup_stream_task,
        download_stream_audio,
        download_stream_sections,
        download_stream_video,
        fetch_stream_info,
    )
    from supoclip.stream_transfer import run_stream_download
    from supoclip.utils.async_helpers import run_in_thread
    from supoclip.video_utils import load_cached_transcript_data
    from supoclip.youtube_source import (
        ByteBudget,
        copy_transcript_sidecar,
        load_time_map,
        localize_segment,
        materialize_clip_source,
        restore_clip_timeline,
    )
    from supoclip.youtube_utils import (
        async_get_youtube_video_info,
        canonical_youtube_url,
        cleanup_downloaded_files,
        get_youtube_video_id,
        has_verified_duration,
    )

    task_id = job_id or f"job-{uuid.uuid4().hex[:10]}"
    clips_dir = OUTPUT_DIR / task_id
    clips_dir.mkdir(parents=True, exist_ok=True)
    release_tag = os.getenv("CUTLINE_RELEASE_TAG", "").strip() or None
    publisher = _StatusPublisher(clips_dir / "status.json", release_tag=release_tag)
    audio_path: Path | None = None
    video_path: Path | None = None
    audio_first = False
    section_mode = "unknown"

    def _dir_bytes(path: Path) -> int:
        total = 0
        if not path.exists():
            return 0
        for p in path.rglob("*"):
            if p.is_file():
                try:
                    total += p.stat().st_size
                except OSError:
                    pass
        return total

    async def _run_with_heartbeat(coro, *, stage: str, base_pct: int, label: str, interval: float = 8.0, watch_dir: Path | None = None):
        started = time.monotonic()
        task = asyncio.ensure_future(coro)
        while not task.done():
            await asyncio.sleep(interval)
            if task.done():
                break
            elapsed = int(round(time.monotonic() - started))
            m, s = divmod(elapsed, 60)
            elapsed_str = f"{m}m {s:02d}s" if m > 0 else f"{s}s"
            size_part = ""
            if watch_dir is not None:
                b = _dir_bytes(watch_dir)
                if b > 0:
                    size_part = f" · {_format_bytes(b)} downloaded"
            msg = f"{label} ({elapsed_str} elapsed{size_part})"
            publisher.update(stage, base_pct, msg, log_message=msg)
        return await task

    source_type = VideoService.determine_source_type(url)
    if source_type == "video_url":
        raise ValueError("Only YouTube, Twitch VOD/clip, or Kick VOD/clip URLs are supported.")

    _log("preflight", f"Detected source={source_type} | job_id={task_id} | cpu_threads={os.environ.get('OMP_NUM_THREADS', '1')}")
    cfg = get_config()
    canonical = url
    source_duration: float | None = None
    source_title = f"{source_type.title()} Video"
    thumbnail: str | None = None

    metrics: dict[str, Any] = {
        "source_type": source_type,
        "cpu_threads": int(os.environ.get("OMP_NUM_THREADS") or 1),
        "audio_download_seconds": 0.0,
        "audio_bytes": 0,
        "transcribe_seconds": 0.0,
        "highlight_seconds": 0.0,
        "section_download_seconds": 0.0,
        "section_bytes": 0,
        "render_seconds": 0.0,
        "total_seconds": 0.0,
        "total_downloaded_bytes": 0,
        "estimated_full_bytes": None,
        "section_mode": "unknown",
    }

    try:
        # 1. Metadata & disk preflight
        if source_type == "youtube":
            canonical = canonical_youtube_url(url) or url
            meta = await asyncio.wait_for(
                async_get_youtube_video_info(canonical, deadline=time.monotonic() + cfg.youtube_preflight_timeout_seconds),
                timeout=cfg.youtube_preflight_timeout_seconds,
            )
            if not meta or not has_verified_duration(meta):
                raise RuntimeError("Could not verify YouTube video duration.")
        else:
            meta = await run_in_thread(fetch_stream_info, url, deadline_seconds=PREFLIGHT_DEADLINE_SECONDS)
            if not meta or not has_verified_duration(meta):
                raise RuntimeError(f"Could not verify {source_type} duration.")

        source_duration = float(meta["duration"])
        source_title = str(meta.get("title") or source_title)
        thumbnail = meta.get("thumbnail")
        expected_full = _extract_expected_bytes(meta)
        metrics["estimated_full_bytes"] = expected_full
        _log("preflight", f"Title: {source_title} ({source_duration:.1f}s)")
        _check_disk_space(max_source_bytes, expected_full)

        async def never_cancel() -> bool:
            return False

        async def progress_cb(pct: int, msg: str, _status: str = "processing") -> None:
            _log("progress", f"{pct}% - {msg}")

        # 2. Audio-first download
        t_audio_start = time.monotonic()
        audio_msg = f"Downloading audio ({source_type})..."
        _log("audio_download", audio_msg)
        publisher.update("downloading", 18, audio_msg, log_message=audio_msg, force_sync=True)
        stream_task_dir = TEMP_DIR / "stream-work" / task_id
        if source_type in {"twitch", "kick"}:
            try:
                audio_path = await _run_with_heartbeat(
                    run_stream_download(
                        download_stream_audio,
                        canonical,
                        source_duration,
                        task_id,
                        operation=PROCESSING_OPERATION,
                        should_cancel=never_cancel,
                    ),
                    stage="downloading",
                    base_pct=22,
                    label="Downloading audio",
                    interval=8.0,
                    watch_dir=stream_task_dir,
                )
                audio_first = True
            except StreamSourceError:
                raise
            except Exception as exc:
                _log("audio_download", f"Audio-only stream failed ({exc}); falling back to full stream download.")
                video_path = await _run_with_heartbeat(
                    run_stream_download(
                        download_stream_video,
                        canonical,
                        source_duration,
                        task_id,
                        operation=PROCESSING_OPERATION,
                        should_cancel=never_cancel,
                    ),
                    stage="downloading",
                    base_pct=22,
                    label="Downloading video (fallback)",
                    interval=8.0,
                    watch_dir=stream_task_dir,
                )
                audio_path = video_path
                audio_first = False
        else:
            try:
                audio_dir = TEMP_DIR / task_id / "yt-audio"
                audio_path = await _run_with_heartbeat(
                    run_in_thread(_download_youtube_audio_only, canonical, audio_dir, max_source_bytes),
                    stage="downloading",
                    base_pct=22,
                    label="Downloading audio",
                    interval=8.0,
                    watch_dir=audio_dir,
                )
                audio_first = True
            except Exception as exc:
                _log("audio_download", f"YouTube audio-only failed ({exc}); falling back to full video download.")
                budget = ByteBudget(getattr(cfg, "youtube_download_max_bytes", max_source_bytes))
                video_path = await VideoService.download_video(
                    canonical, task_id=task_id, budget=budget, progress_callback=progress_cb
                )
                audio_path = video_path
                audio_first = False

        if not audio_path or not audio_path.is_file():
            raise RuntimeError("Failed to download analysis audio.")
        metrics["audio_download_seconds"] = round(time.monotonic() - t_audio_start, 2)
        metrics["audio_bytes"] = audio_path.stat().st_size
        audio_done_msg = f"Audio ready ({_fmt_mib(metrics['audio_bytes'])} in {metrics['audio_download_seconds']}s)"
        _log("audio_download", audio_done_msg)
        publisher.update("downloading", 30, audio_done_msg, log_message=audio_done_msg, force_sync=True)

        # 3. Transcribe with cached Whisper base model + overlap audio energy extraction
        t_tx_start = time.monotonic()
        _log("transcribe", "Transcribing audio with cached Whisper (base)...")
        publisher.update("transcribing", 35, "Transcribing with Whisper (base)...", log_message="Transcription started (Whisper base)", force_sync=True)
        transcript_coro = _run_with_heartbeat(
            VideoService.generate_transcript(
                audio_path,
                processing_mode="fast",
                source_url=canonical if source_type == "youtube" else None,
            ),
            stage="transcribing",
            base_pct=42,
            label="Transcribing with Whisper (base)",
            interval=10.0,
        )
        energy_coro = run_in_thread(_extract_audio_energy_per_second, audio_path)
        transcript_text, precomputed_energy = await asyncio.gather(transcript_coro, energy_coro)
        transcript_data = await run_in_thread(load_cached_transcript_data, audio_path)
        metrics["transcribe_seconds"] = round(time.monotonic() - t_tx_start, 2)
        tx_done_msg = f"Transcription completed ({len(transcript_text or '')} chars in {metrics['transcribe_seconds']}s)"
        _log("transcribe", tx_done_msg)
        publisher.update("transcribing", 52, tx_done_msg, log_message=tx_done_msg, force_sync=True)

        # 4. Highlight selection using existing local heuristic selector
        t_hl_start = time.monotonic()
        _log("analyze", "Selecting highlights with local_highlights.py (transcript + audio energy heuristic)...")
        publisher.update("analyzing", 55, "Finding highlights...", log_message="Finding highlights...", force_sync=True)
        file_duration = VideoService._get_file_duration(audio_path) or float(source_duration or 0.0)
        segments = await run_in_thread(
            select_local_highlights,
            video_path=audio_path,
            transcript_data=transcript_data,
            transcript_text=transcript_text or "",
            duration_seconds=file_duration,
            clip_length=clip_length,
            precomputed_energy=precomputed_energy,
        )
        if not segments:
            raise RuntimeError("No usable clip moments found.")
        if max_clips > 0:
            segments = segments[:max_clips]
        metrics["highlight_seconds"] = round(time.monotonic() - t_hl_start, 2)
        hl_done_msg = f"Selected {len(segments)} highlight(s) in {metrics['highlight_seconds']}s"
        _log("analyze", hl_done_msg)
        publisher.update("analyzing", 62, hl_done_msg, log_message=hl_done_msg, force_sync=True)

        # 5. Section-only video download for selected timestamps
        t_sec_start = time.monotonic()
        if audio_first:
            sec_msg = f"Downloading selected video sections ({len(segments)} window(s))..."
            _log("section_download", sec_msg)
            publisher.update("downloading_sections", 65, sec_msg, log_message=sec_msg, force_sync=True)
            if source_type in {"twitch", "kick"}:
                try:
                    video_path = await _run_with_heartbeat(
                        run_stream_download(
                            download_stream_sections,
                            canonical,
                            segments,
                            file_duration,
                            task_id,
                            operation=PROCESSING_OPERATION,
                            should_cancel=never_cancel,
                        ),
                        stage="downloading_sections",
                        base_pct=68,
                        label="Downloading selected video sections",
                        interval=8.0,
                        watch_dir=stream_task_dir,
                    )
                    await run_in_thread(
                        copy_transcript_sidecar,
                        audio_path,
                        video_path,
                        await run_in_thread(load_time_map, video_path),
                    )
                    section_mode = "hls_sections"
                except Exception as exc:
                    _log("section_download", f"HLS section download failed ({exc}); falling back to full stream download.")
                    video_path = await run_stream_download(
                        download_stream_video,
                        canonical,
                        file_duration,
                        task_id,
                        operation=PROCESSING_OPERATION,
                        should_cancel=never_cancel,
                    )
                    section_mode = "full_fallback"
            else:
                # YouTube: SupoClips' materialize_clip_source requires YOUTUBE_PROXY_URL for section slicing;
                # without a proxy, fall back cleanly to full download and record the reason.
                try:
                    vid = get_youtube_video_id(canonical)
                    if not vid:
                        raise RuntimeError("Missing YouTube video ID")
                    budget = ByteBudget(getattr(cfg, "youtube_download_max_bytes", max_source_bytes))
                    video_path = await run_in_thread(
                        materialize_clip_source,
                        canonical,
                        vid,
                        segments,
                        task_id=task_id,
                        budget=budget,
                        duration=file_duration,
                        audio_path=audio_path,
                    )
                    section_mode = "youtube_sections"
                except Exception as exc:
                    _log("section_download", f"YouTube section download unavailable ({exc}); falling back to full video.")
                    budget = ByteBudget(getattr(cfg, "youtube_download_max_bytes", max_source_bytes))
                    video_path = await VideoService.download_video(
                        canonical, task_id=task_id, budget=budget, progress_callback=progress_cb
                    )
                    section_mode = "full_fallback"
        else:
            section_mode = "full_fallback"

        if not video_path or not video_path.is_file():
            raise RuntimeError("Video download failed before rendering.")

        # Remove separate audio-only file once sections are ready to free disk space
        if audio_path and audio_path != video_path and audio_path.exists():
            try:
                audio_path.unlink(missing_ok=True)
            except OSError:
                pass

        metrics["section_download_seconds"] = round(time.monotonic() - t_sec_start, 2)
        metrics["section_bytes"] = video_path.stat().st_size if section_mode != "full_fallback" else 0
        metrics["total_downloaded_bytes"] = metrics["audio_bytes"] + (
            metrics["section_bytes"] if section_mode != "full_fallback" else video_path.stat().st_size
        )
        metrics["section_mode"] = section_mode
        _log(
            "section_download",
            f"Render source ready ({section_mode}): {_fmt_mib(video_path.stat().st_size)} "
            f"in {metrics['section_download_seconds']}s",
        )

        t_prep_start = time.monotonic()
        if section_mode == "full_fallback":
            video_path = await VideoService.prepare_source(video_path)
        metrics["prepare_seconds"] = round(time.monotonic() - t_prep_start, 2)

        # 6. Adaptive parallel clip rendering (pins FFmpeg threads to avoid 4-vCPU oversubscription)
        t_render_start = time.monotonic()
        time_map = await run_in_thread(load_time_map, video_path)
        max_clip_seconds = clip_duration(clip_length).maximum
        broll_session = BRollSession()
        cpu_count = os.cpu_count() or 4
        max_workers = 1 if cpu_count <= 2 else (2 if cpu_count <= 5 else 3)
        render_workers = max(1, min(max_workers, len(segments)))
        ffmpeg_threads = max(1, cpu_count // render_workers)
        try:
            import supoclip.media.common as _sc_common
            import supoclip.media.ffmpeg as _sc_ffmpeg

            _sc_common.FFMPEG_ENCODE_THREADS = ffmpeg_threads
            _sc_ffmpeg.FFMPEG_ENCODE_THREADS = ffmpeg_threads
        except Exception:
            pass
        metrics["render_workers"] = render_workers
        metrics["ffmpeg_encode_threads"] = ffmpeg_threads
        _log("render", f"Render plan: workers={render_workers}, ffmpeg_threads={ffmpeg_threads}, cpu_count={cpu_count}")
        render_sem = asyncio.Semaphore(render_workers)
        completed_renders = 0

        async def _render_one(index: int, segment: dict[str, Any]) -> dict[str, Any] | None:
            nonlocal completed_renders
            async with render_sem:
                render_msg = f"Rendering clip {index + 1} of {len(segments)}..."
                _log("render", render_msg)
                render_pct = 75 + int(((index + 0.2) / max(1, len(segments))) * 18)
                publisher.update("rendering", render_pct, render_msg, log_message=render_msg, force_sync=True)

                render_segment = localize_segment(segment, time_map) if time_map else segment
                clip_info = await VideoService.create_single_clip(
                    video_path=video_path,
                    segment=render_segment,
                    clip_index=index,
                    output_dir=clips_dir,
                    caption_template=caption_template,
                    output_format=output_format,
                    add_subtitles=add_subtitles,
                    max_clip_seconds=max_clip_seconds,
                    include_broll=False,
                    broll_session=broll_session,
                )
                if not clip_info or not Path(clip_info["path"]).is_file():
                    _log("render", f"Clip {index + 1} failed to render and was skipped.")
                    return None

                if time_map:
                    clip_info = await run_in_thread(restore_clip_timeline, clip_info, time_map, segment)

                out_path = Path(clip_info["path"])
                out_size = out_path.stat().st_size
                if out_size >= GITHUB_RELEASE_MAX_BYTES:
                    raise RuntimeError(
                        f"Rendered clip {out_path.name} is {_fmt_gib(out_size)}, exceeding GitHub Releases' 2 GiB limit."
                    )

                completed_renders += 1
                done_clip_msg = f"Clip {index + 1} of {len(segments)} ready: {out_path.name} ({_fmt_mib(out_size)})"
                _log("render", done_clip_msg)
                done_pct = 75 + int((completed_renders / max(1, len(segments))) * 18)
                publisher.update("rendering", done_pct, done_clip_msg, log_message=done_clip_msg, force_sync=True)

                return {
                    "id": uuid.uuid4().hex[:16],
                    "clip_order": index + 1,
                    "filename": out_path.name,
                    "size_bytes": out_size,
                    "start_time": clip_info["start_time"],
                    "end_time": clip_info["end_time"],
                    "duration": round(float(clip_info["duration"]), 2),
                    "text": clip_info.get("text", ""),
                    "hook_title": clip_info.get("hook_title"),
                    "reasoning": clip_info.get("reasoning", ""),
                    "virality_score": int(clip_info.get("virality_score") or 0),
                    "hook_score": int(clip_info.get("hook_score") or 0),
                    "engagement_score": int(clip_info.get("engagement_score") or 0),
                    "value_score": int(clip_info.get("value_score") or 0),
                    "shareability_score": int(clip_info.get("shareability_score") or 0),
                }

        rendered_results = await asyncio.gather(*[_render_one(i, seg) for i, seg in enumerate(segments)])
        clips_meta = [r for r in rendered_results if r is not None]
        for order, rec in enumerate(clips_meta, start=1):
            rec["clip_order"] = order

        if not clips_meta:
            raise RuntimeError("All selected clips failed to render.")

        publisher.update("uploading", 95, f"Uploading {len(clips_meta)} clip(s)...", log_message=f"Uploading {len(clips_meta)} clip(s)...", force_sync=True)

        metrics["render_seconds"] = round(time.monotonic() - t_render_start, 2)
        metrics["total_seconds"] = round(time.monotonic() - t_job_start, 2)

        manifest = {
            "job_id": task_id,
            "source_type": source_type,
            "source_title": source_title,
            "source_duration": source_duration,
            "thumbnail": thumbnail,
            "clips": clips_meta,
            "metrics": metrics,
        }
        manifest_path = clips_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        _log(
            "metrics",
            f"Done in {metrics['total_seconds']}s | audio={metrics['audio_download_seconds']}s "
            f"({_fmt_mib(metrics['audio_bytes'])}), tx={metrics['transcribe_seconds']}s, "
            f"hl={metrics['highlight_seconds']}s, sections={metrics['section_download_seconds']}s "
            f"({_fmt_mib(metrics['section_bytes'])}), render={metrics['render_seconds']}s, "
            f"total_dl={_fmt_mib(metrics['total_downloaded_bytes'])}",
        )
        return {"clips_dir": str(clips_dir), "manifest_path": str(manifest_path), "manifest": manifest}
    except Exception as exc:
        err_msg = str(exc) or type(exc).__name__
        _log("error", err_msg)
        publisher.update("error", 0, err_msg, log_message=err_msg, force_sync=True)
        raise
    finally:
        try:
            if source_type == "youtube" and video_path is not None:
                vid = get_youtube_video_id(canonical)
                if vid:
                    cleanup_downloaded_files(vid, source_path=video_path)
            elif source_type in {"twitch", "kick"}:
                cleanup_stream_task(task_id, operation=PROCESSING_OPERATION)
        except Exception:
            pass
        shutil.rmtree(TEMP_DIR, ignore_errors=True)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Cutline Cloud Worker")
    parser.add_argument("--url", required=True, help="YouTube, Twitch, or Kick video URL")
    parser.add_argument("--job-id", default="", help="Optional Cutline job ID")
    parser.add_argument("--output-format", default="vertical", choices=["vertical", "original"])
    parser.add_argument("--caption-template", default="default")
    parser.add_argument("--clip-length", default="auto")
    parser.add_argument("--max-clips", type=int, default=3)
    parser.add_argument("--no-subtitles", action="store_true")
    args = parser.parse_args()

    result = asyncio.run(
        run_job(
            args.url,
            job_id=args.job_id.strip() or None,
            output_format=args.output_format,
            caption_template=args.caption_template,
            clip_length=args.clip_length,
            add_subtitles=not args.no_subtitles,
            max_clips=args.max_clips,
        )
    )

    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with open(github_output, "a", encoding="utf-8") as fh:
            fh.write(f"clips_dir={result['clips_dir']}\n")
            fh.write(f"manifest_path={result['manifest_path']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
