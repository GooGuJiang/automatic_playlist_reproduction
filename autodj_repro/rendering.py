from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .audio_io import load_audio
from .features import TrackAnalysis
from .transition import TransitionResult


def _fit_length(y: np.ndarray, length: int) -> np.ndarray:
    if y.size >= length:
        return y[:length]
    return np.pad(y, (0, length - y.size))


def _stretch_to_length(segment: np.ndarray, target_length: int) -> np.ndarray:
    target_length = max(1, int(target_length))
    segment = np.asarray(segment, dtype=float)
    if segment.size < 64:
        x_old = np.linspace(0.0, 1.0, max(segment.size, 2))
        x_new = np.linspace(0.0, 1.0, target_length)
        source = segment if segment.size >= 2 else np.repeat(segment, 2)
        return np.interp(x_new, x_old, source)
    rate = segment.size / target_length
    stretched = librosa.effects.time_stretch(segment, rate=rate)
    return _fit_length(stretched, target_length)


def _join_with_microfades(segments: list[np.ndarray], fade_samples: int) -> np.ndarray:
    if not segments:
        return np.asarray([], dtype=float)
    out = segments[0].copy()
    for seg in segments[1:]:
        overlap = min(fade_samples, out.size, seg.size)
        if overlap <= 0:
            out = np.concatenate([out, seg])
            continue
        alpha = np.linspace(0.0, 1.0, overlap, endpoint=False)
        mixed = out[-overlap:] * np.cos(alpha * np.pi / 2.0) + seg[:overlap] * np.sin(alpha * np.pi / 2.0)
        out = np.concatenate([out[:-overlap], mixed, seg[overlap:]])
    return out


def _build_warped_transition_regions(
    y1: np.ndarray,
    y2: np.ndarray,
    sr: int,
    beats1: np.ndarray,
    beats2: np.ndarray,
    i: int,
    j: int,
    n_beats: int,
) -> tuple[np.ndarray, np.ndarray]:
    pieces1: list[np.ndarray] = []
    pieces2: list[np.ndarray] = []
    for k in range(n_beats):
        a1, b1 = int(round(beats1[i + k] * sr)), int(round(beats1[i + k + 1] * sr))
        a2, b2 = int(round(beats2[j + k] * sr)), int(round(beats2[j + k + 1] * sr))
        seg1, seg2 = y1[a1:b1], y2[a2:b2]
        d1, d2 = max(b1 - a1, 1), max(b2 - a2, 1)
        alpha = 0.5 if n_beats == 1 else k / (n_beats - 1)
        target = int(round((1.0 - alpha) * d1 + alpha * d2))
        pieces1.append(_stretch_to_length(seg1, target))
        pieces2.append(_stretch_to_length(seg2, target))
    fade_samples = max(1, int(round(0.005 * sr)))
    return (
        _join_with_microfades(pieces1, fade_samples),
        _join_with_microfades(pieces2, fade_samples),
    )


def render_transition(
    track1: TrackAnalysis,
    track2: TrackAnalysis,
    selection: TransitionResult,
    output_path: str | Path,
    sr: int = 44100,
    peak: float = 0.99,
) -> Path:
    """Render a beat-aligned, tempo-morphed equal-power crossfade."""
    y1, _ = load_audio(track1.path, sr=sr)
    y2, _ = load_audio(track2.path, sr=sr)
    i, j, n = (
        selection.track1_start_index,
        selection.track2_start_index,
        selection.n_beats,
    )
    warped1, warped2 = _build_warped_transition_regions(
        y1, y2, sr, track1.beat_times, track2.beat_times, i, j, n
    )
    length = min(warped1.size, warped2.size)
    warped1, warped2 = warped1[:length], warped2[:length]
    alpha = np.linspace(0.0, 1.0, length, endpoint=True)
    mixed = warped1 * np.cos(alpha * np.pi / 2.0) + warped2 * np.sin(alpha * np.pi / 2.0)

    start1 = int(round(selection.track1_start_time * sr))
    end2 = int(round(selection.track2_end_time * sr))
    output = np.concatenate([y1[:start1], mixed, y2[end2:]])
    current_peak = float(np.max(np.abs(output))) if output.size else 0.0
    if current_peak > peak:
        output = output * (peak / current_peak)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, output.astype(np.float32), sr)
    return output_path
