"""Fast local transcript + audio highlight selector (zero-LLM, zero-API)."""

from __future__ import annotations

import logging
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from supoclip.clip_duration import clip_duration

logger = logging.getLogger("cutline.local_highlights")

_HOOK_WORDS = frozenset(
    {
        "why",
        "how",
        "what",
        "secret",
        "never",
        "always",
        "actually",
        "truth",
        "mistake",
        "wrong",
        "best",
        "worst",
        "stop",
        "wait",
        "look",
        "nobody",
        "everyone",
        "everything",
        "nothing",
        "crazy",
        "insane",
        "literally",
        "honestly",
        "important",
        "problem",
        "reason",
        "trick",
        "hack",
        "learn",
        "money",
        "time",
    }
)

_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "and",
        "or",
        "but",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "to",
        "of",
        "in",
        "on",
        "for",
        "with",
        "at",
        "by",
        "from",
        "that",
        "this",
        "it",
        "i",
        "you",
        "we",
        "they",
        "he",
        "she",
        "so",
        "just",
    }
)


@dataclass
class _Utterance:
    start: float
    end: float
    text: str
    word_count: int
    avg_confidence: float


def format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS for SupoClips segment bounds."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _extract_audio_energy_per_second(video_path: Path) -> list[float]:
    """Return normalized [0..1] per-second RMS audio energy using ffmpeg."""
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "8000",
                "-f",
                "s16le",
                "pipe:1",
            ],
            capture_output=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return []
        samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32)
        if samples.size < 8000:
            return []
        n_secs = samples.size // 8000
        if n_secs <= 0:
            return []
        trimmed = samples[: n_secs * 8000].reshape(n_secs, 8000)
        rms = np.sqrt(np.mean(trimmed * trimmed, axis=1)) / 32768.0
        p95 = float(np.percentile(rms, 95)) if rms.size > 0 else 1.0
        scale = max(p95, 1e-4)
        normalized = np.clip(rms / scale, 0.0, 1.0)
        return [float(x) for x in normalized]
    except Exception as exc:
        logger.debug("Audio energy extraction skipped: %s", exc)
        return []


def _extract_utterances(transcript_data: Optional[dict[str, Any]]) -> list[_Utterance]:
    """Build clean sentence/utterance units in seconds from cached transcript data."""
    if not isinstance(transcript_data, dict):
        return []

    raw_utterances = transcript_data.get("utterances") or []
    utterances: list[_Utterance] = []

    if raw_utterances:
        for item in raw_utterances:
            text = (item.get("text") or "").strip()
            if not text:
                continue
            start = float(item.get("start") or 0.0) / 1000.0
            end = float(item.get("end") or 0.0) / 1000.0
            if end <= start:
                continue
            words = item.get("words") or []
            confs = [float(w.get("confidence", 0.8)) for w in words if isinstance(w, dict)]
            avg_conf = sum(confs) / len(confs) if confs else 0.8
            wc = max(len(words), len(text.split()))
            utterances.append(_Utterance(start=start, end=end, text=text, word_count=wc, avg_confidence=avg_conf))
        if utterances:
            return utterances

    # Fallback: group word timings by sentence punctuation or >0.7s pauses
    words = transcript_data.get("words") or []
    if not words:
        return []

    buf_words: list[str] = []
    buf_confs: list[float] = []
    seg_start: Optional[float] = None
    prev_end: Optional[float] = None

    def _flush() -> None:
        nonlocal buf_words, buf_confs, seg_start, prev_end
        if buf_words and seg_start is not None and prev_end is not None and prev_end > seg_start:
            text = re.sub(r"\s+", " ", "".join(buf_words)).strip()
            if text:
                avg_conf = sum(buf_confs) / len(buf_confs) if buf_confs else 0.8
                utterances.append(
                    _Utterance(
                        start=seg_start,
                        end=prev_end,
                        text=text,
                        word_count=len(text.split()),
                        avg_confidence=avg_conf,
                    )
                )
        buf_words = []
        buf_confs = []
        seg_start = None

    for w in words:
        if not isinstance(w, dict):
            continue
        tok = str(w.get("text") or "")
        w_start = float(w.get("start") or 0.0) / 1000.0
        w_end = float(w.get("end") or 0.0) / 1000.0
        if seg_start is None:
            seg_start = w_start
        elif prev_end is not None and (w_start - prev_end) > 0.75:
            _flush()
            seg_start = w_start

        buf_words.append(tok)
        buf_confs.append(float(w.get("confidence", 0.8)))
        prev_end = max(w_end, w_start + 0.05)

        if tok.rstrip().endswith((".", "?", "!")):
            _flush()

    _flush()
    return utterances


def _window_audio_stats(energy: list[float], start: float, end: float) -> tuple[float, float]:
    """Return (mean_energy, peak_contrast) in [0..1] for [start, end]."""
    if not energy:
        return 0.5, 0.35
    i0 = max(0, int(math.floor(start)))
    i1 = min(len(energy), int(math.ceil(end)))
    if i1 <= i0:
        return 0.5, 0.35
    slice_e = energy[i0:i1]
    mean_e = sum(slice_e) / len(slice_e)
    peak_e = max(slice_e)
    contrast = max(0.0, peak_e - mean_e)
    return mean_e, contrast


def _make_title(utterances: list[_Utterance], fallback_index: int) -> str:
    """Derive a clean, punchy title directly from the segment's transcript."""
    if not utterances:
        return f"Highlight Clip {fallback_index}"

    # Prefer an opening or early question / punchy sentence (4-12 words)
    best_line = utterances[0].text
    for utt in utterances[:4]:
        words = utt.text.split()
        if ("?" in utt.text or "!" in utt.text) and 3 <= len(words) <= 14:
            best_line = utt.text
            break
        if 5 <= len(words) <= 12 and len(best_line.split()) < 4:
            best_line = utt.text

    cleaned = re.sub(r"\s+", " ", best_line).strip()
    if len(cleaned) > 58:
        truncated = cleaned[:55].rsplit(" ", 1)[0].rstrip(",;:-")
        cleaned = f"{truncated}..." if truncated else cleaned[:55]
    if cleaned and cleaned[0].islower():
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned or f"Highlight Clip {fallback_index}"


def _token_set(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9']+", text.lower())
    return {t for t in tokens if t not in _STOPWORDS and len(t) > 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _score_candidate(
    utterances: list[_Utterance],
    start: float,
    end: float,
    energy: list[float],
    total_duration: float,
) -> dict[str, Any]:
    """Compute local engagement/hook/audio scores (0..100) for a candidate window."""
    dur = max(1.0, end - start)
    text = " ".join(u.text for u in utterances).strip()
    words = text.split()
    wc = len(words)
    wps = wc / dur

    # Speech pacing: ~2.2 - 3.6 words/sec is lively conversational delivery
    if wps <= 0.4:
        pacing_norm = 0.15
    elif wps < 2.2:
        pacing_norm = 0.35 + 0.55 * (wps / 2.2)
    elif wps <= 3.8:
        pacing_norm = 0.92 + 0.08 * (1.0 - abs(wps - 3.0) / 0.8)
    else:
        pacing_norm = max(0.65, 1.0 - (wps - 3.8) * 0.15)

    # Opening hook cues (first 2 utterances) + questions/exclamations
    opening_text = " ".join(u.text for u in utterances[:2]).lower()
    opening_tokens = set(re.findall(r"[a-z0-9']+", opening_text))
    hook_hits = len(opening_tokens & _HOOK_WORDS)
    questions = text.count("?")
    exclamations = text.count("!")
    has_numbers = bool(re.search(r"\b\d+\b", opening_text))

    hook_raw = 0.38 + min(0.28, hook_hits * 0.09) + min(0.20, (questions + exclamations) * 0.08) + (0.08 if has_numbers else 0.0)
    hook_norm = min(1.0, hook_raw)

    # Audio energy & dynamic range
    mean_e, contrast_e = _window_audio_stats(energy, start, end)
    audio_norm = min(1.0, 0.65 * mean_e + 0.35 * min(1.0, contrast_e * 2.0))

    # Whisper confidence
    avg_conf = sum(u.avg_confidence for u in utterances) / len(utterances) if utterances else 0.75
    conf_norm = max(0.3, min(1.0, avg_conf))

    # Slight preference for avoiding the very end credits if long video
    pos_bonus = 0.04 if (total_duration > 90 and 0.05 * total_duration <= start <= 0.85 * total_duration) else 0.0

    combined = min(
        0.98,
        0.34 * pacing_norm + 0.30 * hook_norm + 0.24 * audio_norm + 0.12 * conf_norm + pos_bonus,
    )

    virality = max(45, min(97, int(round(combined * 100))))
    hook_score = max(40, min(98, int(round(hook_norm * 100))))
    engagement_score = max(40, min(98, int(round(pacing_norm * 100))))
    value_score = max(40, min(98, int(round((0.5 * audio_norm + 0.5 * conf_norm) * 100))))
    shareability_score = max(40, min(98, int(round((0.5 * hook_norm + 0.5 * audio_norm) * 100))))

    reasons: list[str] = []
    if hook_hits > 0 or questions > 0:
        reasons.append("Strong opening hook")
    if wps >= 2.1:
        reasons.append(f"Lively pacing ({wps:.1f} words/s)")
    if mean_e >= 0.55 or contrast_e >= 0.28:
        reasons.append("High vocal energy")
    if not reasons:
        reasons.append("Clean self-contained segment")

    return {
        "virality_score": virality,
        "hook_score": hook_score,
        "engagement_score": engagement_score,
        "value_score": value_score,
        "shareability_score": shareability_score,
        "reasoning": " · ".join(reasons),
    }


def select_local_highlights(
    *,
    video_path: Path,
    transcript_data: Optional[dict[str, Any]],
    transcript_text: str,
    duration_seconds: float,
    clip_length: str = "auto",
    max_clips: int = 5,
) -> list[dict[str, Any]]:
    """Select ranked, non-overlapping highlight segments using local transcript + audio analysis."""
    bounds = clip_duration(clip_length)
    min_dur = float(bounds.minimum)
    max_dur = float(bounds.maximum)
    ideal_min = float(bounds.ideal_minimum)
    ideal_max = float(bounds.ideal_maximum)

    energy = _extract_audio_energy_per_second(video_path)
    utterances = _extract_utterances(transcript_data)

    # Determine effective video duration
    effective_dur = float(duration_seconds or 0.0)
    if effective_dur <= 0 and energy:
        effective_dur = float(len(energy))
    if effective_dur <= 0 and utterances:
        effective_dur = max(u.end for u in utterances)
    if effective_dur <= 0:
        raise RuntimeError("Could not determine video duration for local highlight selection.")

    # Very short video: return a single clean clip of the whole video
    if effective_dur <= max(min_dur + 3.0, 20.0):
        start_s = 0.0
        end_s = max(3.0, min(effective_dur, max_dur))
        text = " ".join(u.text for u in utterances).strip() or transcript_text.strip()
        scores = _score_candidate(utterances, start_s, end_s, energy, effective_dur) if utterances else {
            "virality_score": 78,
            "hook_score": 75,
            "engagement_score": 78,
            "value_score": 76,
            "shareability_score": 75,
            "reasoning": "Full short-form video",
        }
        return [
            {
                "start_time": format_timestamp(start_s),
                "end_time": format_timestamp(end_s),
                "text": text,
                "hook_title": _make_title(utterances, 1),
                "relevance_score": round(scores["virality_score"] / 100.0, 3),
                **scores,
            }
        ]

    target_clips = max(1, min(max_clips, int(effective_dur // max(25.0, ideal_min)) + 1))
    candidates: list[dict[str, Any]] = []

    if utterances:
        n_utt = len(utterances)
        for i in range(n_utt):
            start_s = utterances[i].start
            # Skip tiny trailing tail that can't reach min_dur
            if effective_dur - start_s < min_dur * 0.8:
                break

            window_utts: list[_Utterance] = []
            j = i
            while j < n_utt:
                cand_end = utterances[j].end
                cand_dur = cand_end - start_s
                if cand_dur > max_dur and window_utts:
                    break
                window_utts.append(utterances[j])
                j += 1
                if cand_dur >= ideal_min:
                    # Record a candidate at ideal_min..ideal_max boundaries
                    if cand_dur <= max_dur:
                        end_s = cand_end
                        text = " ".join(u.text for u in window_utts).strip()
                        scores = _score_candidate(window_utts, start_s, end_s, energy, effective_dur)
                        candidates.append(
                            {
                                "start": start_s,
                                "end": end_s,
                                "utterances": list(window_utts),
                                "text": text,
                                "tokens": _token_set(text),
                                **scores,
                            }
                        )
                    if cand_dur >= ideal_max:
                        break

            # If we exited without reaching ideal_min (e.g. near end of video) but reached min_dur
            if window_utts:
                end_s = window_utts[-1].end
                dur = end_s - start_s
                if min_dur <= dur < ideal_min and dur <= max_dur:
                    text = " ".join(u.text for u in window_utts).strip()
                    scores = _score_candidate(window_utts, start_s, end_s, energy, effective_dur)
                    candidates.append(
                        {
                            "start": start_s,
                            "end": end_s,
                            "utterances": list(window_utts),
                            "text": text,
                            "tokens": _token_set(text),
                            **scores,
                        }
                    )

    # Fallback if no timed utterances or no valid utterance windows (e.g., music/no-speech)
    if not candidates:
        step = max(ideal_min, min(ideal_max, effective_dur / target_clips))
        cursor = 0.0
        idx = 1
        while cursor + min_dur <= effective_dur and len(candidates) < target_clips * 2:
            end_s = min(effective_dur, cursor + step)
            mean_e, contrast_e = _window_audio_stats(energy, cursor, end_s)
            score = max(55, min(92, int(round((0.55 + 0.35 * mean_e + 0.1 * contrast_e) * 100))))
            candidates.append(
                {
                    "start": cursor,
                    "end": end_s,
                    "utterances": [],
                    "text": transcript_text.strip()[:300],
                    "tokens": set(),
                    "virality_score": score,
                    "hook_score": score,
                    "engagement_score": score,
                    "value_score": score,
                    "shareability_score": score,
                    "reasoning": "Audio energy peak window",
                    "fallback_title": f"Highlight Clip {idx}",
                }
            )
            cursor = end_s + 2.0
            idx += 1

    # Rank by score descending and greedily pick non-overlapping, non-repetitive clips
    candidates.sort(key=lambda c: c["virality_score"], reverse=True)
    selected: list[dict[str, Any]] = []
    min_gap = 2.0

    for cand in candidates:
        if len(selected) >= target_clips:
            break
        overlaps = any(
            not (cand["end"] + min_gap <= s["start"] or cand["start"] >= s["end"] + min_gap)
            for s in selected
        )
        if overlaps:
            continue
        repetitive = any(_jaccard(cand["tokens"], s["tokens"]) > 0.65 for s in selected if cand["tokens"] and s["tokens"])
        if repetitive:
            continue
        selected.append(cand)

    results: list[dict[str, Any]] = []
    for idx, item in enumerate(selected, start=1):
        title = item.get("fallback_title") or _make_title(item["utterances"], idx)
        results.append(
            {
                "start_time": format_timestamp(item["start"]),
                "end_time": format_timestamp(item["end"]),
                "text": item["text"],
                "hook_title": title,
                "reasoning": item["reasoning"],
                "relevance_score": round(item["virality_score"] / 100.0, 3),
                "virality_score": item["virality_score"],
                "hook_score": item["hook_score"],
                "engagement_score": item["engagement_score"],
                "value_score": item["value_score"],
                "shareability_score": item["shareability_score"],
            }
        )

    return results
