from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Sequence

import librosa
import numpy as np

from .audio_io import load_audio
from .beat_tracking import BeatTracker, make_beat_tracker
from scipy.ndimage import median_filter
from scipy.signal import find_peaks
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

EPS = np.finfo(float).eps

# Krumhansl-Schmuckler key profiles.
_MAJOR_PROFILE = np.asarray([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR_PROFILE = np.asarray([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


@dataclass(frozen=True)
class SequencingTrackFeatures:
    path: str
    tempo_bpm: float
    key_tonic: int
    mode: Literal["major", "minor"]
    raw_timbre: np.ndarray
    timbre_embedding: np.ndarray | None = None


@dataclass(frozen=True)
class TrackAnalysis:
    path: str
    duration: float
    tempo_bpm: float
    beat_times: np.ndarray
    downbeats: np.ndarray
    sections: np.ndarray
    drops: np.ndarray
    timbre: np.ndarray  # shape: (12, n_beats)
    chroma: np.ndarray  # shape: (12, n_beats)
    loudness: np.ndarray  # shape: (n_beats,), normalized to [0, 1]
    vocalness: np.ndarray  # shape: (n_beats,), proxy or supplied, [0, 1]
    meter: int = 4
    beat_backend: str = "librosa"

    @property
    def n_beats(self) -> int:
        return int(self.beat_times.size)


def _safe_zscore_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    mean = np.nanmean(x, axis=1, keepdims=True)
    std = np.nanstd(x, axis=1, keepdims=True)
    return np.nan_to_num((x - mean) / np.maximum(std, EPS))


def _beat_sync(feature: np.ndarray, beat_frames: np.ndarray) -> np.ndarray:
    if beat_frames.size == 0:
        raise ValueError("No beats were detected.")
    return librosa.util.sync(feature, beat_frames, aggregate=np.mean, pad=False)


def estimate_key_mode(chroma: np.ndarray) -> tuple[int, Literal["major", "minor"]]:
    """Estimate key and mode from a chromagram using rotated key profiles."""
    profile = np.nanmean(chroma, axis=1)
    profile = (profile - profile.mean()) / max(profile.std(), EPS)
    best_score = -np.inf
    best: tuple[int, Literal["major", "minor"]] = (0, "major")
    for tonic in range(12):
        for mode, template in (("major", _MAJOR_PROFILE), ("minor", _MINOR_PROFILE)):
            rotated = np.roll(template, tonic)
            rotated = (rotated - rotated.mean()) / max(rotated.std(), EPS)
            score = float(np.dot(profile, rotated))
            if score > best_score:
                best_score = score
                best = (tonic, mode)
    return best


def key_mode_embedding(tonic: int, mode: str, radius: float = 1.0) -> np.ndarray:
    """Map key/mode into R^3 as described around Fig. 2 of the paper.

    Major keys are positioned on a circle of fifths. A minor key is aligned
    with its relative major. The vertical offset h is selected so that the
    distance between relative major/minor keys equals the distance between
    adjacent keys on the circle of fifths.
    """
    tonic = int(tonic) % 12
    if mode not in {"major", "minor"}:
        raise ValueError("mode must be 'major' or 'minor'")

    relative_major_tonic = tonic if mode == "major" else (tonic + 3) % 12
    fifth_index = (7 * relative_major_tonic) % 12  # C=0, G=1, D=2, ...
    theta = 2.0 * np.pi * fifth_index / 12.0
    h = radius * np.sin(np.pi / 12.0)
    z = h if mode == "major" else -h
    return np.asarray([radius * np.cos(theta), radius * np.sin(theta), z], dtype=float)


def tempo_embedding(
    bpm: float,
    octave_invariant: bool = False,
    reference_bpm: float = 60.0,
) -> np.ndarray:
    """Represent tempo on a base-2 log scale or an octave-invariant circle."""
    bpm = float(bpm)
    if bpm <= 0:
        raise ValueError("bpm must be positive")
    log_tempo = np.log2(bpm)
    if not octave_invariant:
        return np.asarray([log_tempo], dtype=float)
    phase = (np.log2(bpm / reference_bpm) % 1.0) * 2.0 * np.pi
    return np.asarray([np.cos(phase), np.sin(phase)], dtype=float)


def _estimate_sections(beat_features: np.ndarray, downbeats: np.ndarray, duration: float) -> np.ndarray:
    n_beats = beat_features.shape[1]
    if n_beats < 16:
        return np.asarray([0], dtype=int)
    n_segments = int(np.clip(round(duration / 30.0), 2, max(2, n_beats // 8)))
    try:
        boundaries = librosa.segment.agglomerative(_safe_zscore_rows(beat_features), k=n_segments)
    except Exception:
        boundaries = np.linspace(0, n_beats - 1, n_segments, dtype=int)
    boundaries = np.unique(np.concatenate(([0], np.asarray(boundaries, dtype=int))))
    if downbeats.size:
        boundaries = np.asarray(
            [downbeats[np.argmin(np.abs(downbeats - b))] for b in boundaries], dtype=int
        )
    return np.unique(boundaries)


def detect_drops_from_scrub_ratio(
    scrub_ratio: np.ndarray,
    scrub_times: np.ndarray,
    beat_times: np.ndarray,
    downbeats: np.ndarray,
    median_seconds: float = 15.0,
    min_time: float = 15.0,
    prominence: float = 0.05,
) -> np.ndarray:
    """Reproduce the paper's crowd-sourced drop detector when scrub data exists."""
    scrub_ratio = np.asarray(scrub_ratio, dtype=float)
    scrub_times = np.asarray(scrub_times, dtype=float)
    if scrub_ratio.ndim != 1 or scrub_ratio.size != scrub_times.size:
        raise ValueError("scrub_ratio and scrub_times must be aligned 1-D arrays")
    if scrub_ratio.size < 3:
        return np.asarray([], dtype=int)
    x = scrub_ratio - np.nanmin(scrub_ratio)
    x = x / max(float(np.nanmax(x)), EPS)
    dt = max(float(np.median(np.diff(scrub_times))), EPS)
    width = max(3, int(round(median_seconds / dt)))
    if width % 2 == 0:
        width += 1
    threshold = median_filter(x, size=width, mode="nearest")
    detection = np.maximum(0.0, x - threshold)
    peaks, _ = find_peaks(detection, prominence=prominence)
    peak_times = scrub_times[peaks]
    peak_times = peak_times[peak_times >= min_time]
    return _snap_times_to_previous_downbeats(peak_times, beat_times, downbeats)


def _snap_times_to_previous_downbeats(
    times: np.ndarray, beat_times: np.ndarray, downbeats: np.ndarray
) -> np.ndarray:
    result: list[int] = []
    for time in np.asarray(times, dtype=float):
        eligible = downbeats[beat_times[downbeats] <= time]
        if eligible.size:
            result.append(int(eligible[-1]))
    return np.unique(np.asarray(result, dtype=int))


def _estimate_audio_drop_proxy(
    loudness: np.ndarray,
    onset_sync: np.ndarray,
    beat_times: np.ndarray,
    downbeats: np.ndarray,
) -> np.ndarray:
    """Fallback for missing Spotify scrub data; this is not part of the exact paper."""
    n = loudness.size
    if n < 24:
        return np.asarray([], dtype=int)
    novelty = np.zeros(n, dtype=float)
    for i in range(8, n):
        baseline = np.median(loudness[max(0, i - 8) : i])
        novelty[i] = max(0.0, loudness[i] - baseline) + 0.5 * onset_sync[i]
    novelty = novelty / max(float(np.max(novelty)), EPS)
    peaks, _ = find_peaks(novelty, prominence=0.25, distance=16)
    times = beat_times[peaks]
    times = times[times >= 15.0]
    return _snap_times_to_previous_downbeats(times, beat_times, downbeats)


def _estimate_vocalness_proxy(y: np.ndarray, sr: int, hop_length: int, beat_frames: np.ndarray) -> np.ndarray:
    """A lightweight proxy; use supplied vocal probabilities for serious evaluation."""
    harmonic, _ = librosa.effects.hpss(y)
    rms_h = librosa.feature.rms(y=harmonic, hop_length=hop_length)[0]
    rms_all = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    centroid = librosa.feature.spectral_centroid(y=harmonic, sr=sr, hop_length=hop_length)[0]
    harmonic_ratio = np.clip(rms_h / np.maximum(rms_all, EPS), 0.0, 1.0)
    mid_band = np.exp(-0.5 * ((centroid - 1800.0) / 1400.0) ** 2)
    frame_proxy = harmonic_ratio * mid_band
    synced = _beat_sync(frame_proxy[np.newaxis, :], beat_frames)[0]
    lo, hi = np.percentile(synced, [5, 95])
    return np.clip((synced - lo) / max(hi - lo, EPS), 0.0, 1.0)


def analyze_track_for_transition(
    path: str | Path,
    sr: int = 22050,
    hop_length: int = 512,
    vocalness: np.ndarray | None = None,
    scrub_ratio: np.ndarray | None = None,
    scrub_times: np.ndarray | None = None,
    beat_tracker: BeatTracker | None = None,
    beat_backend: str = "auto",
) -> TrackAnalysis:
    path = str(path)
    y, _ = load_audio(path, sr=sr)
    if y.size == 0:
        raise ValueError(f"Empty audio: {path}")
    duration = float(librosa.get_duration(y=y, sr=sr))
    tracker = beat_tracker or make_beat_tracker(beat_backend, hop_length=hop_length)
    beat_grid = tracker(y, sr)
    tempo = beat_grid.tempo_bpm
    beat_times = beat_grid.beat_times
    beat_frames = librosa.time_to_frames(beat_times, sr=sr, hop_length=hop_length)
    beat_frames = np.asarray(beat_frames, dtype=int)
    downbeats = beat_grid.downbeat_indices

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=12, hop_length=hop_length)
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]

    timbre_sync = _beat_sync(mfcc, beat_frames)
    chroma_sync = _beat_sync(chroma, beat_frames)
    loudness_sync = _beat_sync(rms[np.newaxis, :], beat_frames)[0]
    loudness_db = librosa.amplitude_to_db(np.maximum(loudness_sync, EPS), ref=np.max)
    loudness_norm = np.clip((loudness_db + 60.0) / 60.0, 0.0, 1.0)

    n_beats = min(timbre_sync.shape[1], chroma_sync.shape[1], loudness_norm.size, beat_times.size)
    beat_times = beat_times[:n_beats]
    timbre_sync = timbre_sync[:, :n_beats]
    chroma_sync = chroma_sync[:, :n_beats]
    loudness_norm = loudness_norm[:n_beats]
    downbeats = downbeats[downbeats < n_beats]

    onset_sync = _beat_sync(onset_env[np.newaxis, :], beat_frames)[0][:n_beats]
    onset_sync = onset_sync / max(float(np.max(onset_sync)), EPS)
    sections = _estimate_sections(np.vstack([timbre_sync, chroma_sync]), downbeats, duration)
    sections = sections[sections < n_beats]

    if vocalness is None:
        vocalness_sync = _estimate_vocalness_proxy(y, sr, hop_length, beat_frames)[:n_beats]
    else:
        vocalness_sync = np.asarray(vocalness, dtype=float)
        if vocalness_sync.size != n_beats:
            raise ValueError(f"vocalness must have {n_beats} beat-synchronous values")
        vocalness_sync = np.clip(vocalness_sync, 0.0, 1.0)

    if scrub_ratio is not None or scrub_times is not None:
        if scrub_ratio is None or scrub_times is None:
            raise ValueError("scrub_ratio and scrub_times must be provided together")
        drops = detect_drops_from_scrub_ratio(
            scrub_ratio, scrub_times, beat_times, downbeats
        )
    else:
        drops = _estimate_audio_drop_proxy(loudness_norm, onset_sync, beat_times, downbeats)

    return TrackAnalysis(
        path=path,
        duration=duration,
        tempo_bpm=tempo,
        beat_times=beat_times,
        downbeats=downbeats,
        sections=sections,
        drops=drops,
        timbre=timbre_sync,
        chroma=chroma_sync,
        loudness=loudness_norm,
        vocalness=vocalness_sync,
        meter=beat_grid.meter,
        beat_backend=beat_grid.backend,
    )


def _raw_track_timbre(y: np.ndarray, sr: int, hop_length: int) -> np.ndarray:
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, hop_length=hop_length)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, hop_length=hop_length)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop_length)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=hop_length)
    matrix = np.vstack([mfcc, contrast, centroid, rolloff])
    return np.concatenate([np.mean(matrix, axis=1), np.std(matrix, axis=1)])


def analyze_playlist_for_sequencing(
    paths: Iterable[str | Path],
    sr: int = 22050,
    hop_length: int = 512,
    beat_tracker: BeatTracker | None = None,
    beat_backend: str = "auto",
) -> list[SequencingTrackFeatures]:
    results: list[SequencingTrackFeatures] = []
    tracker = beat_tracker or make_beat_tracker(beat_backend, hop_length=hop_length)
    for item in paths:
        path = str(item)
        y, _ = load_audio(path, sr=sr)
        if y.size == 0:
            raise ValueError(f"Empty audio: {path}")
        tempo = tracker(y, sr).tempo_bpm
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
        tonic, mode = estimate_key_mode(chroma)
        results.append(
            SequencingTrackFeatures(
                path=path,
                tempo_bpm=tempo,
                key_tonic=tonic,
                mode=mode,
                raw_timbre=_raw_track_timbre(y, sr, hop_length),
            )
        )
    return results


def _scale_component(x: np.ndarray) -> np.ndarray:
    if x.shape[0] <= 1:
        return np.zeros_like(x, dtype=float)
    return StandardScaler().fit_transform(x)


def build_playlist_feature_matrix(
    tracks: Sequence[SequencingTrackFeatures],
    timbre_weight: float = 1.0,
    key_weight: float = 1.0,
    tempo_weight: float = 1.0,
    octave_invariant_tempo: bool = False,
    supplied_timbre_embeddings: np.ndarray | None = None,
) -> np.ndarray:
    """Create the concatenated, weighted Euclidean feature vectors.

    The paper's 8-D CNN embedding is proprietary. By default this function
    obtains an 8-D playlist-relative PCA embedding from open audio features.
    Pass `supplied_timbre_embeddings` with shape (n_tracks, 8) to substitute
    a learned embedding.
    """
    if not tracks:
        raise ValueError("tracks cannot be empty")
    n = len(tracks)

    if supplied_timbre_embeddings is not None:
        timbre = np.asarray(supplied_timbre_embeddings, dtype=float)
        if timbre.shape[0] != n:
            raise ValueError("supplied_timbre_embeddings has the wrong number of rows")
    else:
        raw = np.vstack([track.raw_timbre for track in tracks])
        raw_scaled = _scale_component(raw)
        if n == 1:
            timbre = np.zeros((1, 8), dtype=float)
        else:
            n_components = min(8, n - 1, raw_scaled.shape[1])
            reduced = PCA(n_components=n_components, random_state=0).fit_transform(raw_scaled)
            timbre = np.pad(reduced, ((0, 0), (0, 8 - n_components)))

    key = np.vstack([key_mode_embedding(t.key_tonic, t.mode) for t in tracks])
    tempo = np.vstack(
        [tempo_embedding(t.tempo_bpm, octave_invariant_tempo) for t in tracks]
    )

    parts: list[np.ndarray] = []
    if timbre_weight != 0:
        parts.append(_scale_component(timbre) * float(timbre_weight))
    if key_weight != 0:
        parts.append(_scale_component(key) * float(key_weight))
    if tempo_weight != 0:
        parts.append(_scale_component(tempo) * float(tempo_weight))
    if not parts:
        raise ValueError("At least one feature weight must be non-zero")
    return np.hstack(parts)
