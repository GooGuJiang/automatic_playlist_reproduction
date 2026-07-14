# Implementation-to-paper mapping

- Paper §3.1.1 -> `features.py`: `key_mode_embedding`, `tempo_embedding`, `build_playlist_feature_matrix`.
- Paper §3.1.2 -> `sequencing.py`: `ham1`, `ham2`, `mst_tsp_cycle_2approx`.
- Paper §4.1.1 -> `features.py`: `analyze_track_for_transition`.
- Paper §4.1.2 -> `features.py`: `detect_drops_from_scrub_ratio` plus an explicitly labeled audio fallback.
- Paper Algorithm 1 -> `transition.py`: `transition_candidates`, `select_transition_points`.
- Paper §4.2 -> `rendering.py`: `_build_warped_transition_regions`, `render_transition`.

Known ambiguity: Algorithm 1 in the PDF contains an apparent notation typo on the timbre line (`T1 - S2`); this implementation compares `T1` with `T2`, consistent with the prose.


## MP3 decoding

Version 0.2 adds a central `load_audio` function. MP3/M4A/AAC/Opus are decoded with FFmpeg first, while WAV/FLAC/OGG use librosa first and fall back to FFmpeg. `imageio-ffmpeg` is included as a dependency so MP3 input does not rely on the local libsndfile build having MPEG enabled.

## Beat This! integration (version 0.3)

- `beat_tracking.py` wraps the official `beat_this.inference.Audio2Beats` API and reuses one model instance across all files in a command.
- The neural backend returns beat/downbeat times. BPM is derived robustly from beat intervals, and meter is inferred from downbeat-index differences (3/4 or 4/4, with a paper-compatible 4/4 fallback).
- `transition.py::select_transition_points_auto` evaluates whole-bar lengths (2/4/8/16 bars by default), runs the paper transition optimizer for every feasible length, and adds a configurable duration preference around 16 seconds. This length-selection layer is an engineering extension; the original paper treats transition length as given.
- `--beat-backend auto` prefers Beat This! and falls back to librosa only when the package is absent. Use `--beat-backend beat_this` for reproducible experiments that must not fall back.
- Beat This! does not estimate the six Algorithm 1 feature weights; these remain user-configurable.
