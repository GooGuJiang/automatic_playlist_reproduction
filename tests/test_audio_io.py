from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from autodj_repro.audio_io import load_audio


def test_load_wav(tmp_path):
    sr = 16000
    t = np.arange(sr, dtype=float) / sr
    source = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    wav_path = tmp_path / "测试 音频.wav"
    sf.write(wav_path, source, sr)

    audio, loaded_sr = load_audio(wav_path, sr=8000)
    assert loaded_sr == 8000
    assert audio.dtype == np.float32
    assert 7900 <= audio.size <= 8100


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is unavailable")
def test_load_mp3_with_unicode_path(tmp_path):
    sr = 16000
    duration = 2.0
    t = np.arange(int(sr * duration), dtype=float) / sr
    source = 0.2 * np.sin(2 * np.pi * 220.0 * t)
    wav_path = tmp_path / "source.wav"
    mp3_path = tmp_path / "歌曲 输入.mp3"
    sf.write(wav_path, source, sr)
    subprocess.run(
        [
            shutil.which("ffmpeg"),
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(wav_path),
            str(mp3_path),
        ],
        check=True,
    )

    audio, loaded_sr = load_audio(mp3_path, sr=22050)
    assert loaded_sr == 22050
    assert audio.dtype == np.float32
    assert audio.size > 40000
    assert np.max(np.abs(audio)) > 0.01
