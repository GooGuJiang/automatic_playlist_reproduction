from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol
import warnings

import librosa
import numpy as np

EPS = np.finfo(float).eps
BeatBackend = Literal["auto", "beat_this", "librosa"]


class BeatTrackerUnavailable(RuntimeError):
    """Raised when a requested beat-tracking backend is not installed."""


class BeatTrackerModelError(RuntimeError):
    """Raised when a Beat This! checkpoint cannot be loaded."""


@dataclass(frozen=True)
class BeatGrid:
    beat_times: np.ndarray
    downbeat_times: np.ndarray
    downbeat_indices: np.ndarray
    tempo_bpm: float
    meter: int
    backend: str


class BeatTracker(Protocol):
    backend_name: str

    def __call__(self, y: np.ndarray, sr: int) -> BeatGrid: ...


def _deduplicate_sorted_times(times: np.ndarray, min_separation: float = 0.04) -> np.ndarray:
    values = np.asarray(times, dtype=float).reshape(-1)
    values = values[np.isfinite(values) & (values >= 0.0)]
    if values.size == 0:
        return np.asarray([], dtype=float)
    values = np.unique(np.sort(values))
    kept = [float(values[0])]
    for value in values[1:]:
        if float(value) - kept[-1] >= min_separation:
            kept.append(float(value))
    return np.asarray(kept, dtype=float)


def map_downbeats_to_beat_indices(
    beat_times: np.ndarray,
    downbeat_times: np.ndarray,
    tolerance_seconds: float | None = None,
) -> np.ndarray:
    beats = _deduplicate_sorted_times(beat_times)
    downs = _deduplicate_sorted_times(downbeat_times)
    if beats.size == 0 or downs.size == 0:
        return np.asarray([], dtype=int)
    if tolerance_seconds is None:
        median_period = float(np.median(np.diff(beats))) if beats.size > 1 else 0.5
        tolerance_seconds = max(0.08, 0.35 * median_period)
    result: list[int] = []
    for downbeat in downs:
        index = int(np.argmin(np.abs(beats - downbeat)))
        if abs(float(beats[index] - downbeat)) <= tolerance_seconds:
            result.append(index)
    return np.unique(np.asarray(result, dtype=int))


def estimate_tempo_from_beats(beat_times: np.ndarray) -> float:
    beats = _deduplicate_sorted_times(beat_times)
    if beats.size < 2:
        raise ValueError("At least two beats are required to estimate tempo.")
    intervals = np.diff(beats)
    intervals = intervals[(intervals >= 0.20) & (intervals <= 2.0)]
    if intervals.size == 0:
        raise ValueError("Beat intervals are outside the supported tempo range.")
    median = float(np.median(intervals))
    mad = float(np.median(np.abs(intervals - median)))
    if mad > EPS:
        intervals = intervals[np.abs(intervals - median) <= 3.5 * mad]
    return float(60.0 / np.median(intervals))


def infer_meter(downbeat_indices: np.ndarray, default: int = 4) -> int:
    indices = np.unique(np.asarray(downbeat_indices, dtype=int))
    if indices.size < 2:
        return int(default)
    differences = np.diff(indices)
    differences = differences[differences > 0]
    if differences.size == 0:
        return int(default)

    # Beat This is trained for common 3/4 and 4/4 meters. Missing downbeats often
    # produce multiples of the true bar length, so divisibility is more robust
    # than merely taking the median distance.
    scores: dict[int, tuple[float, float]] = {}
    for meter in (3, 4):
        remainder = differences % meter
        residual = np.minimum(remainder, meter - remainder)
        exact_fraction = float(np.mean(residual == 0))
        mean_residual = float(np.mean(residual))
        scores[meter] = (exact_fraction, -mean_residual)
    return max((3, 4), key=lambda meter: (scores[meter], meter == default))


def _build_grid(
    beat_times: np.ndarray,
    downbeat_times: np.ndarray,
    backend: str,
) -> BeatGrid:
    beats = _deduplicate_sorted_times(beat_times)
    if beats.size < 8:
        raise ValueError("Too few beats detected; at least 8 are required.")
    downs = _deduplicate_sorted_times(downbeat_times)
    downbeat_indices = map_downbeats_to_beat_indices(beats, downs)
    meter = infer_meter(downbeat_indices, default=4)
    if downbeat_indices.size == 0:
        downbeat_indices = np.arange(0, beats.size, meter, dtype=int)
        downs = beats[downbeat_indices]
    else:
        downs = beats[downbeat_indices]
    return BeatGrid(
        beat_times=beats,
        downbeat_times=downs,
        downbeat_indices=downbeat_indices,
        tempo_bpm=estimate_tempo_from_beats(beats),
        meter=meter,
        backend=backend,
    )


class LibrosaBeatTracker:
    backend_name = "librosa"

    def __init__(self, hop_length: int = 512, meter: int = 4):
        self.hop_length = int(hop_length)
        self.meter = int(meter)

    def __call__(self, y: np.ndarray, sr: int) -> BeatGrid:
        onset_env = librosa.onset.onset_strength(
            y=np.asarray(y, dtype=float), sr=sr, hop_length=self.hop_length
        )
        _, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=self.hop_length,
            units="frames",
        )
        beat_frames = np.asarray(beat_frames, dtype=int)
        if beat_frames.size < 8:
            raise ValueError("Too few beats detected; at least 8 are required.")
        beat_times = librosa.frames_to_time(
            beat_frames, sr=sr, hop_length=self.hop_length
        )
        beat_strength = onset_env[np.clip(beat_frames, 0, len(onset_env) - 1)]
        scores = [float(np.sum(beat_strength[phase:: self.meter])) for phase in range(self.meter)]
        phase = int(np.argmax(scores))
        downbeat_indices = np.arange(phase, beat_frames.size, self.meter, dtype=int)
        return BeatGrid(
            beat_times=np.asarray(beat_times, dtype=float),
            downbeat_times=np.asarray(beat_times, dtype=float)[downbeat_indices],
            downbeat_indices=downbeat_indices,
            tempo_bpm=estimate_tempo_from_beats(beat_times),
            meter=self.meter,
            backend=self.backend_name,
        )


class BeatThisBeatTracker:
    backend_name = "beat_this"

    def __init__(
        self,
        checkpoint_path: str | None = "final0",
        device: str = "auto",
        float16: bool = False,
        dbn: bool = False,
    ):
        try:
            import torch
            from beat_this.inference import Audio2Beats
        except ImportError as exc:
            raise BeatTrackerUnavailable(
                "Beat This! is not installed. Install the integration with "
                "`pip install -e \".[beat-this]\"`, or use `--beat-backend librosa`."
            ) from exc

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if float16 and not str(device).startswith("cuda"):
            warnings.warn("--beat-float16 is ignored on CPU.", RuntimeWarning, stacklevel=2)
            float16 = False
        self.checkpoint_path = checkpoint_path
        self.device = str(device)
        self.float16 = bool(float16)
        self.dbn = bool(dbn)
        try:
            self._tracker = Audio2Beats(
                checkpoint_path=self.checkpoint_path,
                device=self.device,
                float16=self.float16,
                dbn=self.dbn,
            )
        except ModuleNotFoundError as exc:
            if exc.name == "madmom":
                raise BeatTrackerModelError(
                    "Beat This! DBN postprocessing requires madmom. "
                    "Install the compatible GitHub version or remove --beat-dbn."
                ) from exc
            raise
        except Exception as exc:
            raise BeatTrackerModelError(
                f"Could not load Beat This! checkpoint {self.checkpoint_path!r}. "
                "On first use the official package downloads the model; when offline, "
                "download a checkpoint in advance and pass its local path with --beat-model."
            ) from exc

    def __call__(self, y: np.ndarray, sr: int) -> BeatGrid:
        beats, downbeats = self._tracker(np.asarray(y, dtype=np.float32), int(sr))
        return _build_grid(beats, downbeats, backend=self.backend_name)


def make_beat_tracker(
    backend: BeatBackend = "auto",
    *,
    checkpoint_path: str = "final0",
    device: str = "auto",
    float16: bool = False,
    dbn: bool = False,
    hop_length: int = 512,
) -> BeatTracker:
    if backend == "librosa":
        return LibrosaBeatTracker(hop_length=hop_length)
    if backend == "beat_this":
        return BeatThisBeatTracker(
            checkpoint_path=checkpoint_path,
            device=device,
            float16=float16,
            dbn=dbn,
        )
    if backend != "auto":
        raise ValueError("backend must be 'auto', 'beat_this', or 'librosa'")
    try:
        return BeatThisBeatTracker(
            checkpoint_path=checkpoint_path,
            device=device,
            float16=float16,
            dbn=dbn,
        )
    except BeatTrackerUnavailable:
        warnings.warn(
            "Beat This! is unavailable; falling back to librosa beat tracking.",
            RuntimeWarning,
            stacklevel=2,
        )
        return LibrosaBeatTracker(hop_length=hop_length)
