"""Synthetic smoke demo; it does not assess perceptual DJ quality."""
from pathlib import Path

import numpy as np
import soundfile as sf

from autodj_repro.features import analyze_playlist_for_sequencing, build_playlist_feature_matrix
from autodj_repro.sequencing import order_playlist


def make_click_tone(path: Path, bpm: float, frequency: float, duration: float = 24.0, sr: int = 22050) -> None:
    t = np.arange(int(duration * sr)) / sr
    y = 0.15 * np.sin(2 * np.pi * frequency * t)
    beat_period = 60.0 / bpm
    for bt in np.arange(0.0, duration, beat_period):
        start = int(bt * sr)
        n = min(int(0.03 * sr), y.size - start)
        if n > 0:
            y[start : start + n] += 0.8 * np.hanning(2 * n)[:n]
    sf.write(path, y.astype(np.float32), sr)


def main() -> None:
    out = Path("synthetic_audio")
    out.mkdir(exist_ok=True)
    specs = [(90, 220), (96, 246.94), (124, 329.63), (128, 349.23)]
    paths = []
    for index, (bpm, freq) in enumerate(specs):
        path = out / f"track_{index}_{bpm}bpm.wav"
        make_click_tone(path, bpm, freq)
        paths.append(path)
    tracks = analyze_playlist_for_sequencing(paths)
    matrix = build_playlist_feature_matrix(tracks, timbre_weight=1, key_weight=1, tempo_weight=2)
    result = order_playlist(matrix, method="ham2", seed="best")
    print([paths[i].name for i in result.order], result.cost)


if __name__ == "__main__":
    main()
