"""Multi-signal local transcript + audio highlight selector (zero-LLM, zero-API).

Prioritizes transcript semantics (sentence boundaries, hooks, questions,
reactions, storytelling density, and payoff endings), boosted by FFmpeg RMS
audio energy and dynamic contrast.
"""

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
        "imagine",
        "remember",
        "listen",
        "watch",
        "first",
        "million",
        "story",
    }
)

_REACTION_WORDS = frozenset(
    {
        "bro",
        "dude",
        "man",
        "omg",
        "wtf",
        "what",
        "wait",
        "no",
        "way",
        "insane",
        "crazy",
        "unbelievable",
        "seriously",
        "hilarious",
        "funny",
        "dead",
        "cooked",
        "won",
        "win",
        "lost",
        "clutch",
        "finally",
        "literally",
        "actually",
        "shocked",
        "wow",
        "yo",
    }
)

_WEAK_OPENERS = frozenset(
    {
        "and",
        "but",
        "so",
        "or",
        "because",
        "then",
        "uh",
        "um",
        "yeah",
        "okay",
        "ok",
        "anyway",
        "anyways",
        "mean",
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
            timeout=45,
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


def _merge_fragmented_utterances(raw: list[_Utterance]) -> list[_Utterance]:
    """Merge mid-sentence fragments across short pauses (<0.45s) into complete thoughts."""
    if len(raw) <= 1:
        return raw

    merged: list[_Utterance] = [raw[0]]
    for cur in raw[1:]:
        prev = merged[-1]
        gap = cur.start - prev.end
        prev_ends_sentence = prev.text.rstrip().endswith((".", "?", "!"))
        if not prev_ends_sentence and 0.0 <= gap <= 0.45 and (prev.word_count + cur.word_count) <= 28:
            combined_text = f"{prev.text} {cur.text}".strip()
            total_wc = prev.word_count + cur.word_count
            weighted_conf = (
                (prev.avg_confidence * prev.word_count + cur.avg_confidence * cur.word_count) / max(1, total_wc)
            )
            merged[-1] = _Utterance(
                start=prev.start,
                end=max(prev.end, cur.end),
                text=combined_text,
                word_count=total_wc,
                avg_confidence=weighted_conf,
            )
        else:
            merged.append(cur)
    return merged


def _extract_utterances(transcript_data: Optional[dict[str, Any]]) -> list[_Utterance]:
    """Build clean sentence/utterance units in seconds from cached transcript data."""
    if not isinstance(transcript_data, dict):
        return []

    raw_utterances = transcript_data.get("utterances") or []
    utterances: list[_Utterance] = []

    if raw_utterances:
        for item in raw_utterances:
            text = re.sub(r"\s+", " ", (item.get("text") or "")).strip()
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
            return _merge_fragmented_utterances(utterances)

    # Fallback: group word timings by sentence punctuation or >0.65s pauses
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
        elif prev_end is not None and (w_start - prev_end) > 0.65:
            _flush()
            seg_start = w_start

        buf_words.append(tok)
        buf_confs.append(float(w.get("confidence", 0.8)))
        prev_end = max(w_end, w_start + 0.05)

        if tok.rstrip().endswith((".", "?", "!")):
            _flush()

    _flush()
    return _merge_fragmented_utterances(utterances)


def _window_audio_stats(energy: list[float], start: float, end: float) -> tuple[float, float, float]:
    """Return (mean_energy, peak_contrast, second_half_lift) in [0..1] for [start, end]."""
    if not energy:
        return 0.5, 0.35, 0.0
    i0 = max(0, int(math.floor(start)))
    i1 = min(len(energy), int(math.ceil(end)))
    if i1 <= i0:
        return 0.5, 0.35, 0.0
    slice_e = energy[i0:i1]
    mean_e = sum(slice_e) / len(slice_e)
    peak_e = max(slice_e)
    contrast = max(0.0, peak_e - mean_e)
    mid = len(slice_e) // 2
    if mid > 0 and len(slice_e) > mid:
        first_mean = sum(slice_e[:mid]) / mid
        second_mean = sum(slice_e[mid:]) / (len(slice_e) - mid)
        lift = max(0.0, min(1.0, (second_mean - first_mean) * 2.5))
    else:
        lift = 0.0
    return mean_e, contrast, lift


def _make_title(utterances: list[_Utterance], fallback_index: int) -> str:
    """Derive a clean, punchy title directly from the segment's transcript."""
    if not utterances:
        return f"Highlight Clip {fallback_index}"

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
    """Compute multi-signal highlight scores (0..100) for a candidate window."""
    dur = max(1.0, end - start)
    text = " ".join(u.text for u in utterances).strip()
    words = text.split()
    wc = len(words)
    wps = wc / dur

    # 1. Speech pacing & dead-air rejection
    speech_time = sum(max(0.05, u.end - u.start) for u in utterances)
    speech_ratio = min(1.0, speech_time / dur)
    if wps <= 0.5 or speech_ratio < 0.35:
        pacing_norm = 0.12
    elif wps < 2.1:
        pacing_norm = 0.35 + 0.52 * (wps / 2.1)
    elif wps <= 3.9:
        pacing_norm = 0.90 + 0.10 * (1.0 - abs(wps - 3.0) / 0.9)
    else:
        pacing_norm = max(0.65, 1.0 - (wps - 3.9) * 0.15)
    if speech_ratio < 0.55:
        pacing_norm *= 0.72

    # 2. Opening hook + sentence completeness
    opening_text = " ".join(u.text for u in utterances[:2]).lower()
    opening_tokens = set(re.findall(r"[a-z0-9']+", opening_text))
    first_word = re.sub(r"[^a-z0-9']", "", words[0].lower()) if words else ""
    weak_start_penalty = 0.14 if first_word in _WEAK_OPENERS else 0.0

    hook_hits = len(opening_tokens & _HOOK_WORDS)
    questions = text.count("?")
    exclamations = text.count("!")
    has_numbers = bool(re.search(r"\b\d+\b", opening_text))

    hook_raw = (
        0.38
        + min(0.26, hook_hits * 0.085)
        + min(0.22, (questions + exclamations) * 0.075)
        + (0.08 if has_numbers else 0.0)
        - weak_start_penalty
    )
    hook_norm = max(0.15, min(1.0, hook_raw))

    # 3. Reactions, storytelling density & payoff ending
    all_tokens = re.findall(r"[a-z0-9']+", text.lower())
    content_tokens = [t for t in all_tokens if t not in _STOPWORDS and len(t) > 2]
    vocab_richness = len(set(content_tokens)) / max(1, len(content_tokens)) if content_tokens else 0.3
    reaction_hits = len(set(all_tokens) & _REACTION_WORDS)

    tail_text = " ".join(u.text for u in utterances[-2:]).strip()
    clean_ending_bonus = 0.08 if tail_text.endswith((".", "?", "!")) else -0.06
    payoff_text_bonus = 0.07 if ("!" in tail_text or "?" in tail_text) else 0.0

    # 4. Audio energy & payoff lift
    mean_e, contrast_e, lift_e = _window_audio_stats(energy, start, end)
    audio_norm = min(1.0, 0.55 * mean_e + 0.30 * min(1.0, contrast_e * 2.0) + 0.15 * lift_e)

    # 5. Whisper confidence
    avg_conf = sum(u.avg_confidence for u in utterances) / len(utterances) if utterances else 0.75
    conf_norm = max(0.3, min(1.0, avg_conf))

    story_norm = min(
        1.0,
        0.42 * vocab_richness
        + min(0.30, reaction_hits * 0.07)
        + (0.14 if questions > 0 and len(utterances) >= 3 else 0.0)
        + clean_ending_bonus
        + payoff_text_bonus,
    )

    pos_bonus = 0.03 if (total_duration > 90 and 0.04 * total_duration <= start <= 0.88 * total_duration) else 0.0

    combined = max(
        0.20,
        min(
            0.98,
            0.28 * pacing_norm
            + 0.27 * hook_norm
            + 0.20 * story_norm
            + 0.17 * audio_norm
            + 0.08 * conf_norm
            + pos_bonus,
        ),
    )

    virality = max(40, min(97, int(round(combined * 100))))
    hook_score = max(35, min(98, int(round(hook_norm * 100))))
    engagement_score = max(35, min(98, int(round((0.55 * pacing_norm + 0.45 * story_norm) * 100))))
    value_score = max(35, min(98, int(round((0.5 * story_norm + 0.5 * conf_norm) * 100))))
    shareability_score = max(35, min(98, int(round((0.5 * hook_norm + 0.5 * audio_norm) * 100))))

    reasons: list[str] = []
    if hook_hits > 0 or questions > 0:
        reasons.append("Strong opening hook")
    if reaction_hits >= 2 or exclamations > 0:
        reasons.append("High reaction / payoff")
    if wps >= 2.1 and speech_ratio >= 0.65:
        reasons.append(f"Lively pacing ({wps:.1f} words/s)")
    if mean_e >= 0.55 or contrast_e >= 0.28:
        reasons.append("Vocal energy peak")
    if not reasons:
        reasons.append("Clean self-contained moment")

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
    precomputed_energy: Optional[list[float]] = None,
) -> list[dict[str, Any]]:
    """Select ranked, non-overlapping highlight segments using multi-signal local analysis."""
    bounds = clip_duration(clip_length)
    min_dur = float(bounds.minimum)
    max_dur = float(bounds.maximum)
    ideal_min = float(bounds.ideal_minimum)
    ideal_max = float(bounds.ideal_maximum)

    energy = precomputed_energy if precomputed_energy is not None else _extract_audio_energy_per_second(video_path)
    utterances = _extract_utterances(transcript_data)

    effective_dur = float(duration_seconds or 0.0)
    if effective_dur <= 0 and energy:
        effective_dur = float(len(energy))
    if effective_dur <= 0 and utterances:
        effective_dur = max(u.end for u in utterances)
    if effective_dur <= 0:
        raise RuntimeError("Could not determine video duration for local highlight selection.")

    if effective_dur <= max(min_dur + 3.0, 20.0):
        start_s = 0.0
        end_s = max(3.0, min(effective_dur, max_dur))
        text = " ".join(u.text for u in utterances).strip() or transcript_text.strip()
        scores = (
            _score_candidate(utterances, start_s, end_s, energy, effective_dur)
            if utterances
            else {
                "virality_score": 78,
                "hook_score": 75,
                "engagement_score": 78,
                "value_score": 76,
                "shareability_score": 75,
                "reasoning": "Full short-form video",
            }
        )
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

    if not candidates:
        step = max(ideal_min, min(ideal_max, effective_dur / target_clips))
        cursor = 0.0
        idx = 1
        while cursor + min_dur <= effective_dur and len(candidates) < target_clips * 2:
            end_s = min(effective_dur, cursor + step)
            mean_e, contrast_e, _ = _window_audio_stats(energy, cursor, end_s)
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

    candidates.sort(key=lambda c: c["virality_score"], reverse=True)
    selected: list[dict[str, Any]] = []
    min_gap = 45.0 if effective_dur > 600 else 2.0

    for cand in candidates:
        if len(selected) >= target_clips:
            break
        overlaps = any(
            not (cand["end"] + min_gap <= s["start"] or cand["start"] >= s["end"] + min_gap)
            for s in selected
        )
        if overlaps:
            continue
        repetitive = any(
            _jaccard(cand["tokens"], s["tokens"]) > 0.60
            for s in selected
            if cand["tokens"] and s["tokens"]
        )
        if repetitive:
            continue
        selected.append(cand)

    # Relax min_gap to 2s if long-VOD spread left fewer than target_clips
    if len(selected) < target_clips and min_gap > 2.0:
        for cand in candidates:
            if len(selected) >= target_clips:
                break
            overlaps = any(
                not (cand["end"] + 2.0 <= s["start"] or cand["start"] >= s["end"] + 2.0)
                for s in selected
            )
            if overlaps:
                continue
            repetitive = any(
                _jaccard(cand["tokens"], s["tokens"]) > 0.60
                for s in selected
                if cand["tokens"] and s["tokens"]
            )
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
