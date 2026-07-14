from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import librosa
import numpy as np

# Common formats accepted by the loader. MP3 and other compressed formats are
# decoded through FFmpeg so the project does not depend on how libsndfile was
# compiled on a particular machine.
SUPPORTED_AUDIO_EXTENSIONS = frozenset(
    {".mp3", ".wav", ".flac", ".ogg", ".oga", ".m4a", ".aac", ".opus", ".aiff", ".aif"}
)
_FFMPEG_PREFERRED_EXTENSIONS = frozenset({".mp3", ".m4a", ".aac", ".opus"})


class AudioDecodeError(RuntimeError):
    """Raised when an audio file cannot be decoded."""


def _ffmpeg_executable() -> str:
    """Return an FFmpeg executable from env, PATH, or imageio-ffmpeg."""
    configured = os.environ.get("FFMPEG_BINARY")
    if configured:
        return configured

    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg

    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - depends on local installation
        raise AudioDecodeError(
            "找不到 FFmpeg。请运行 `pip install imageio-ffmpeg`，"
            "或安装 FFmpeg 并将其加入 PATH。"
        ) from exc


def _load_with_ffmpeg(path: Path, sr: int) -> tuple[np.ndarray, int]:
    executable = _ffmpeg_executable()
    command = [
        executable,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(int(sr)),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except OSError as exc:
        raise AudioDecodeError(f"无法启动 FFmpeg ({executable}): {exc}") from exc
    if completed.returncode != 0:
        details = completed.stderr.decode("utf-8", errors="replace").strip()
        raise AudioDecodeError(f"FFmpeg 无法解码音频 {path}: {details or 'unknown error'}")

    audio = np.frombuffer(completed.stdout, dtype="<f4").astype(np.float32, copy=False)
    if audio.size == 0:
        raise AudioDecodeError(f"FFmpeg 解码后没有得到音频样本: {path}")
    return np.ascontiguousarray(audio), int(sr)


def _load_with_librosa(path: Path, sr: int) -> tuple[np.ndarray, int]:
    try:
        audio, loaded_sr = librosa.load(path, sr=int(sr), mono=True)
    except Exception as exc:
        raise AudioDecodeError(f"librosa 无法解码音频 {path}: {exc}") from exc
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        raise AudioDecodeError(f"解码后没有得到音频样本: {path}")
    return np.ascontiguousarray(audio), int(loaded_sr)


def load_audio(path: str | Path, sr: int = 22050) -> tuple[np.ndarray, int]:
    """Load an audio file as mono float32 PCM at ``sr``.

    MP3/M4A/AAC/Opus files are decoded with FFmpeg first. WAV/FLAC/OGG and
    other formats use librosa first, with FFmpeg as a fallback. This makes MP3
    input reliable even when the local libsndfile build has no MPEG support.

    Parameters
    ----------
    path:
        Input audio path. Unicode paths and spaces are supported.
    sr:
        Target sampling rate. Must be a positive integer.
    """
    audio_path = Path(path).expanduser()
    if not audio_path.is_file():
        raise FileNotFoundError(f"音频文件不存在: {audio_path}")
    if int(sr) <= 0:
        raise ValueError("sr must be a positive integer")

    extension = audio_path.suffix.lower()
    attempts = (
        (_load_with_ffmpeg, _load_with_librosa)
        if extension in _FFMPEG_PREFERRED_EXTENSIONS
        else (_load_with_librosa, _load_with_ffmpeg)
    )

    errors: list[str] = []
    for loader in attempts:
        try:
            return loader(audio_path, int(sr))
        except AudioDecodeError as exc:
            errors.append(str(exc))

    supported = ", ".join(sorted(SUPPORTED_AUDIO_EXTENSIONS))
    raise AudioDecodeError(
        f"无法读取音频文件 {audio_path}。支持的常见扩展名包括: {supported}. "
        f"解码器错误: {' | '.join(errors)}"
    )
