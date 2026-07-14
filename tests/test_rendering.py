import numpy as np
import pytest

from autodj_repro.rendering import _apply_progressive_lowpass


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def test_progressive_lowpass_darkens_high_frequency_end():
    sr = 8000
    duration = 2.0
    time = np.arange(int(sr * duration)) / sr
    signal = np.sin(2 * np.pi * 2400 * time)
    filtered = _apply_progressive_lowpass(
        signal, sr, start_hz=3500, end_hz=300, curve=0.7, order=2
    )
    quarter = filtered.size // 4
    assert _rms(filtered[-quarter:]) < 0.35 * _rms(filtered[:quarter])


def test_progressive_lowpass_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        _apply_progressive_lowpass(np.ones(100), 44100, end_hz=0)
    with pytest.raises(ValueError):
        _apply_progressive_lowpass(np.ones(100), 44100, curve=0)
    with pytest.raises(ValueError):
        _apply_progressive_lowpass(np.ones(100), 44100, order=0)


def test_progressive_reveal_restores_high_frequency_end():
    from autodj_repro.rendering import _apply_progressive_reveal

    sr = 8000
    duration = 2.0
    time = np.arange(int(sr * duration)) / sr
    signal = np.sin(2 * np.pi * 2400 * time)
    filtered = _apply_progressive_reveal(
        signal, sr, start_hz=300, end_hz=3500, curve=1.25, order=2
    )
    quarter = filtered.size // 4
    assert _rms(filtered[-quarter:]) > 3.0 * _rms(filtered[:quarter])


def test_progressive_reveal_rejects_invalid_parameters():
    from autodj_repro.rendering import _apply_progressive_reveal

    with pytest.raises(ValueError):
        _apply_progressive_reveal(np.ones(100), 44100, start_hz=0)
    with pytest.raises(ValueError):
        _apply_progressive_reveal(np.ones(100), 44100, curve=0)
    with pytest.raises(ValueError):
        _apply_progressive_reveal(np.ones(100), 44100, order=0)
