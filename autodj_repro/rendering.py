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


def _apply_time_varying_lowpass(
    signal: np.ndarray,
    sr: int,
    *,
    start_hz: float,
    end_hz: float,
    curve: float,
    order: int,
) -> np.ndarray:
    """Apply a logarithmic time-varying low-pass sweep.

    ``start_hz`` may be above or below ``end_hz``. This allows the same DSP
    core to implement both a closing filter on the outgoing track and an
    opening filter on the incoming track.
    """
    x = np.asarray(signal, dtype=float)
    if x.size == 0:
        return x.copy()
    if sr <= 0:
        raise ValueError("sr must be positive")
    if start_hz <= 0 or end_hz <= 0:
        raise ValueError("filter cutoff frequencies must be positive")
    if curve <= 0:
        raise ValueError("filter curve must be positive")
    if order < 1:
        raise ValueError("filter order must be at least 1")

    nyquist_safe = 0.45 * float(sr)
    start = min(float(start_hz), nyquist_safe)
    end = min(float(end_hz), nyquist_safe)
    progress = np.linspace(0.0, 1.0, x.size, endpoint=True) ** float(curve)
    cutoff = np.exp((1.0 - progress) * np.log(start) + progress * np.log(end))
    pole = np.exp(-2.0 * np.pi * cutoff / float(sr))

    y = x.copy()
    for _ in range(int(order)):
        filtered = np.empty_like(y)
        state = float(y[0])
        filtered[0] = state
        for index in range(1, y.size):
            coefficient = float(pole[index])
            state = (1.0 - coefficient) * float(y[index]) + coefficient * state
            filtered[index] = state
        y = filtered
    return y


def _apply_progressive_lowpass(
    signal: np.ndarray,
    sr: int,
    *,
    start_hz: float = 16000.0,
    end_hz: float = 900.0,
    curve: float = 0.70,
    order: int = 2,
) -> np.ndarray:
    """Make the outgoing track progressively darker/more muffled."""
    start, end = float(start_hz), float(end_hz)
    # Keep this public helper's historical closing-filter behavior.
    if end > start:
        start, end = end, start
    return _apply_time_varying_lowpass(
        signal,
        sr,
        start_hz=start,
        end_hz=end,
        curve=curve,
        order=order,
    )


def _apply_progressive_reveal(
    signal: np.ndarray,
    sr: int,
    *,
    start_hz: float = 700.0,
    end_hz: float = 16000.0,
    curve: float = 1.25,
    order: int = 2,
) -> np.ndarray:
    """Make the incoming track start blurred and gradually become clear.

    The opening low-pass complements the outgoing closing filter. It hides
    beat-warping and edit-boundary artifacts while the incoming track is
    quiet, then restores the full spectrum as its crossfade gain increases.
    ``curve > 1`` keeps the incoming track soft for longer before opening.
    """
    start, end = float(start_hz), float(end_hz)
    if end < start:
        start, end = end, start
    return _apply_time_varying_lowpass(
        signal,
        sr,
        start_hz=start,
        end_hz=end,
        curve=curve,
        order=order,
    )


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
    *,
    outgoing_blur: bool = True,
    blur_start_hz: float = 16000.0,
    blur_end_hz: float = 900.0,
    blur_curve: float = 0.70,
    blur_order: int = 2,
    incoming_reveal: bool = True,
    reveal_start_hz: float = 700.0,
    reveal_end_hz: float = 16000.0,
    reveal_curve: float = 1.25,
    reveal_order: int = 2,
) -> Path:
    """Render a beat-aligned, tempo-morphed equal-power crossfade.

    When ``outgoing_blur`` is enabled, Track 1 passes through a progressively
    closing low-pass filter. When ``incoming_reveal`` is enabled, Track 2 uses
    the inverse sweep: it starts muffled and gradually opens to full clarity.
    Together they mask time-stretch and edit-boundary imperfections.
    """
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
    if outgoing_blur:
        warped1 = _apply_progressive_lowpass(
            warped1,
            sr,
            start_hz=blur_start_hz,
            end_hz=blur_end_hz,
            curve=blur_curve,
            order=blur_order,
        )
    if incoming_reveal:
        warped2 = _apply_progressive_reveal(
            warped2,
            sr,
            start_hz=reveal_start_hz,
            end_hz=reveal_end_hz,
            curve=reveal_curve,
            order=reveal_order,
        )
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
