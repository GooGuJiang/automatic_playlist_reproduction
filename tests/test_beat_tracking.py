from __future__ import annotations

import numpy as np

from autodj_repro.beat_tracking import estimate_tempo_from_beats, infer_meter
from autodj_repro.features import TrackAnalysis
from autodj_repro.transition import select_transition_points_auto


def _track(path: str, bpm: float = 120.0, n_beats: int = 160) -> TrackAnalysis:
    period = 60.0 / bpm
    beat_times = np.arange(n_beats, dtype=float) * period
    downbeats = np.arange(0, n_beats, 4, dtype=int)
    zeros12 = np.zeros((12, n_beats), dtype=float)
    zeros = np.zeros(n_beats, dtype=float)
    return TrackAnalysis(
        path=path,
        duration=float(beat_times[-1] + period),
        tempo_bpm=bpm,
        beat_times=beat_times,
        downbeats=downbeats,
        sections=np.asarray([0, 32, 64, 96, 128], dtype=int),
        drops=np.asarray([64, 128], dtype=int),
        timbre=zeros12,
        chroma=zeros12,
        loudness=np.ones(n_beats, dtype=float),
        vocalness=zeros,
        meter=4,
        beat_backend="beat_this",
    )


def test_robust_tempo_from_beat_times():
    beat_times = np.arange(64, dtype=float) * 0.5
    beat_times[20:] += 0.01  # small local timing perturbation
    assert np.isclose(estimate_tempo_from_beats(beat_times), 120.0, atol=1.0)


def test_meter_inference_handles_missing_downbeats():
    assert infer_meter(np.asarray([0, 4, 12, 16, 24])) == 4
    assert infer_meter(np.asarray([0, 3, 9, 12, 18])) == 3


def test_auto_transition_selects_8_bars_near_16_seconds():
    result = select_transition_points_auto(
        _track("a.mp3"),
        _track("b.mp3"),
        target_seconds=16.0,
        bar_options=(2, 4, 8, 16),
    )
    assert result.selection_mode == "auto"
    assert result.meter == 4
    assert result.bars == 8.0
    assert result.n_beats == 32
    assert result.objective is not None


def test_beat_this_adapter_uses_official_audio2beats_api(monkeypatch):
    import sys
    import types

    calls = {"init": 0, "call": 0}

    class FakeAudio2Beats:
        def __init__(self, checkpoint_path, device, float16, dbn):
            calls["init"] += 1
            assert checkpoint_path == "fake-model"
            assert device == "cpu"
            assert float16 is False
            assert dbn is False

        def __call__(self, signal, sr):
            calls["call"] += 1
            assert signal.dtype == np.float32
            assert sr == 22050
            beats = np.arange(0.5, 8.5, 0.5)
            downbeats = beats[::4]
            return beats, downbeats

    fake_package = types.ModuleType("beat_this")
    fake_inference = types.ModuleType("beat_this.inference")
    fake_inference.Audio2Beats = FakeAudio2Beats
    monkeypatch.setitem(sys.modules, "beat_this", fake_package)
    monkeypatch.setitem(sys.modules, "beat_this.inference", fake_inference)

    from autodj_repro.beat_tracking import BeatThisBeatTracker

    tracker = BeatThisBeatTracker("fake-model", device="cpu")
    grid = tracker(np.zeros(22050, dtype=np.float32), 22050)
    assert calls == {"init": 1, "call": 1}
    assert grid.backend == "beat_this"
    assert np.isclose(grid.tempo_bpm, 120.0)
    assert grid.meter == 4


def test_auto_transition_shortens_large_tempo_gap():
    result = select_transition_points_auto(
        _track("fast.flac", bpm=142.857),
        _track("slow.flac", bpm=111.111),
        target_seconds=16.0,
        bar_options=(2, 4, 8, 16),
    )
    assert result.auto_max_bars == 2
    assert result.bars == 2.0
    assert result.n_beats == 8
    assert result.rendered_duration_seconds is not None
    assert result.rendered_duration_seconds < 6.0


def test_auto_transition_never_exceeds_hard_duration_cap():
    result = select_transition_points_auto(
        _track("a.flac", bpm=90.0),
        _track("b.flac", bpm=90.0),
        target_seconds=16.0,
        bar_options=(2, 4, 8, 16),
        max_seconds=20.0,
    )
    assert result.rendered_duration_seconds is not None
    assert result.rendered_duration_seconds <= 20.0
    assert result.bars != 16.0
