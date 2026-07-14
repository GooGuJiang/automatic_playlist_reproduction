from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .beat_tracking import make_beat_tracker
from .features import (
    analyze_playlist_for_sequencing,
    analyze_track_for_transition,
    build_playlist_feature_matrix,
)
from .rendering import render_transition
from .sequencing import order_playlist
from .transition import (
    TransitionWeights,
    select_transition_points,
    select_transition_points_auto,
)

KEY_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


def _build_tracker(args: argparse.Namespace):
    return make_beat_tracker(
        args.beat_backend,
        checkpoint_path=args.beat_model,
        device=args.beat_device,
        float16=args.beat_float16,
        dbn=args.beat_dbn,
    )


def _sequence(args: argparse.Namespace) -> None:
    tracker = _build_tracker(args)
    tracks = analyze_playlist_for_sequencing(args.tracks, beat_tracker=tracker)
    presets = {
        "paper_eval": (1.0, 0.0, 0.0),
        "balanced": (1.0, 1.0, 1.0),
        "dance": (1.0, 1.0, 2.0),
    }
    tw, kw, pw = presets[args.preset]
    features = build_playlist_feature_matrix(
        tracks,
        timbre_weight=tw,
        key_weight=kw,
        tempo_weight=pw,
        octave_invariant_tempo=args.octave_invariant_tempo,
    )
    seed = "best" if args.seed == "best" else int(args.seed)
    result = order_playlist(features, method=args.method, seed=seed)
    rows = []
    for rank, index in enumerate(result.order, 1):
        track = tracks[index]
        rows.append(
            {
                "rank": rank,
                "index": index,
                "path": track.path,
                "tempo_bpm": round(track.tempo_bpm, 3),
                "key": f"{KEY_NAMES[track.key_tonic]} {track.mode}",
            }
        )
    payload = {
        "method": result.method,
        "cost": result.cost,
        "is_cycle": result.is_cycle,
        "preset": args.preset,
        "beat_backend": tracker.backend_name,
        "tracks": rows,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _transition(args: argparse.Namespace) -> None:
    tracker = _build_tracker(args)
    track1 = analyze_track_for_transition(args.track1, beat_tracker=tracker)
    track2 = analyze_track_for_transition(args.track2, beat_tracker=tracker)
    weights = TransitionWeights(
        timbre=args.w_timbre,
        chroma=args.w_chroma,
        loudness=args.w_loudness,
        vocalness=args.w_vocalness,
        drop=args.w_drop,
        section=args.w_section,
    )
    if args.beats == "auto":
        result = select_transition_points_auto(
            track1,
            track2,
            weights=weights,
            target_seconds=args.target_transition_seconds,
            bar_options=tuple(args.auto_bars),
            duration_weight=args.auto_duration_weight,
            cost_weight=args.auto_cost_weight,
            timing_weight=args.auto_timing_weight,
            min_seconds=args.min_transition_seconds,
            max_seconds=args.max_transition_seconds,
            max_tempo_ratio=args.auto_max_tempo_ratio,
            max_tracking_drift=args.auto_max_tracking_drift,
            max_interval_ratio=args.auto_max_interval_ratio,
            adaptive_tempo_cap=not args.no_adaptive_tempo_cap,
        )
    else:
        result = select_transition_points(
            track1, track2, n_beats=int(args.beats), weights=weights
        )
    output = render_transition(
        track1,
        track2,
        result,
        args.output,
        sr=args.sr,
        outgoing_blur=args.outgoing_blur,
        blur_start_hz=args.blur_start_hz,
        blur_end_hz=args.blur_end_hz,
        blur_curve=args.blur_curve,
        blur_order=args.blur_order,
        incoming_reveal=args.incoming_reveal,
        reveal_start_hz=args.reveal_start_hz,
        reveal_end_hz=args.reveal_end_hz,
        reveal_curve=args.reveal_curve,
        reveal_order=args.reveal_order,
    )
    info = {
        "output": str(output),
        "track1_start": result.track1_start_time,
        "track1_end": result.track1_end_time,
        "track2_start": result.track2_start_time,
        "track2_end": result.track2_end_time,
        "transition_seconds_track1": result.track1_end_time - result.track1_start_time,
        "transition_seconds_track2": result.track2_end_time - result.track2_start_time,
        "rendered_transition_seconds": result.rendered_duration_seconds,
        "cost": result.total_cost,
        "objective": result.objective,
        "selection_mode": result.selection_mode,
        "beats": result.n_beats,
        "bars": result.bars,
        "meter": result.meter,
        "beat_backend": track1.beat_backend,
        "track1_tempo_bpm": track1.tempo_bpm,
        "track2_tempo_bpm": track2.tempo_bpm,
        "tempo_ratio": result.tempo_ratio,
        "auto_max_bars": result.auto_max_bars,
        "outgoing_blur": args.outgoing_blur,
        "blur_start_hz": args.blur_start_hz if args.outgoing_blur else None,
        "blur_end_hz": args.blur_end_hz if args.outgoing_blur else None,
        "blur_curve": args.blur_curve if args.outgoing_blur else None,
        "blur_order": args.blur_order if args.outgoing_blur else None,
        "incoming_reveal": args.incoming_reveal,
        "reveal_start_hz": args.reveal_start_hz if args.incoming_reveal else None,
        "reveal_end_hz": args.reveal_end_hz if args.incoming_reveal else None,
        "reveal_curve": args.reveal_curve if args.incoming_reveal else None,
        "reveal_order": args.reveal_order if args.incoming_reveal else None,
        "warning": (
            "Tempo difference is large; automatic mode shortened the transition. "
            "For best quality, sequence tracks with closer tempos."
            if result.tempo_ratio is not None and result.tempo_ratio > 1.20
            else None
        ),
        "track1_candidates": int(result.candidates1.size),
        "track2_candidates": int(result.candidates2.size),
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))
    if args.cost_plot:
        fig, ax = plt.subplots(figsize=(8, 5))
        image = ax.imshow(result.combined_cost, origin="lower", aspect="auto")
        ax.set_xlabel("Track 2 candidate index")
        ax.set_ylabel("Track 1 candidate index")
        ax.set_title("Combined transition cost")
        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        fig.savefig(args.cost_plot, dpi=160)
        plt.close(fig)
    if args.cost_npz:
        np.savez_compressed(
            args.cost_npz,
            combined=result.combined_cost,
            candidates1=result.candidates1,
            candidates2=result.candidates2,
            **result.component_costs,
        )


def _parse_beats(value: str) -> str | int:
    if value.lower() == "auto":
        return "auto"
    try:
        beats = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--beats must be a positive integer or 'auto'") from exc
    if beats <= 0:
        raise argparse.ArgumentTypeError("--beats must be positive")
    return beats


def _add_beat_tracker_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--beat-backend",
        choices=["auto", "beat_this", "librosa"],
        default="auto",
        help="Use Beat This! when available, or force a backend",
    )
    parser.add_argument("--beat-model", default="final0", help="Beat This! checkpoint name/path")
    parser.add_argument("--beat-device", default="auto", help="auto, cpu, cuda, cuda:1, ...")
    parser.add_argument("--beat-float16", action="store_true", help="Use FP16 on CUDA")
    parser.add_argument("--beat-dbn", action="store_true", help="Use Beat This! DBN postprocessing")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reproduction of Automatic Playlist Sequencing and Transitions")
    sub = parser.add_subparsers(dest="command", required=True)

    seq = sub.add_parser("sequence", help="Order a fixed set of tracks")
    seq.add_argument("tracks", nargs="+", help="Audio files (MP3/WAV/FLAC/M4A/OGG/...)")
    seq.add_argument("--method", choices=["ham1", "ham2", "tsp_cycle", "tsp_path"], default="ham2")
    seq.add_argument("--seed", default="0", help="Integer seed index or 'best'")
    seq.add_argument("--preset", choices=["paper_eval", "balanced", "dance"], default="paper_eval")
    seq.add_argument("--octave-invariant-tempo", action="store_true")
    seq.add_argument("--output", help="Optional output JSON")
    _add_beat_tracker_args(seq)
    seq.set_defaults(func=_sequence)

    tr = sub.add_parser("transition", help="Select and render one song-to-song transition")
    tr.add_argument("track1", help="First audio file, including MP3")
    tr.add_argument("track2", help="Second audio file, including MP3")
    tr.add_argument(
        "--beats",
        type=_parse_beats,
        default="auto",
        help="Positive beat count, or 'auto' to choose a whole-bar length",
    )
    tr.add_argument("--target-transition-seconds", type=float, default=16.0)
    tr.add_argument("--min-transition-seconds", type=float, default=3.0)
    tr.add_argument("--max-transition-seconds", type=float, default=20.0)
    tr.add_argument("--auto-bars", type=int, nargs="+", default=[2, 4, 8])
    tr.add_argument("--auto-duration-weight", type=float, default=1.0)
    tr.add_argument("--auto-cost-weight", type=float, default=0.20)
    tr.add_argument("--auto-timing-weight", type=float, default=0.25)
    tr.add_argument("--auto-max-tempo-ratio", type=float, default=1.35)
    tr.add_argument("--auto-max-tracking-drift", type=float, default=1.35)
    tr.add_argument("--auto-max-interval-ratio", type=float, default=1.80)
    tr.add_argument(
        "--no-adaptive-tempo-cap",
        action="store_true",
        help="Do not shorten the allowed bar count when track tempos differ",
    )
    tr.add_argument("--output", required=True)
    tr.add_argument("--sr", type=int, default=44100)
    blur_group = tr.add_mutually_exclusive_group()
    blur_group.add_argument(
        "--outgoing-blur",
        dest="outgoing_blur",
        action="store_true",
        help="Progressively low-pass Track 1 during the crossfade (default)",
    )
    blur_group.add_argument(
        "--no-outgoing-blur",
        dest="outgoing_blur",
        action="store_false",
        help="Disable the outgoing muffled/blur effect",
    )
    tr.set_defaults(outgoing_blur=True)
    tr.add_argument(
        "--blur-start-hz",
        type=float,
        default=16000.0,
        help="Outgoing low-pass cutoff at transition start",
    )
    tr.add_argument(
        "--blur-end-hz",
        type=float,
        default=900.0,
        help="Outgoing low-pass cutoff near transition end; lower is more muffled",
    )
    tr.add_argument(
        "--blur-curve",
        type=float,
        default=0.70,
        help="Filter sweep curve; lower than 1 makes the blur arrive earlier",
    )
    tr.add_argument(
        "--blur-order",
        type=int,
        default=2,
        help="Number of cascaded low-pass stages; higher is darker",
    )
    reveal_group = tr.add_mutually_exclusive_group()
    reveal_group.add_argument(
        "--incoming-reveal",
        dest="incoming_reveal",
        action="store_true",
        help="Start Track 2 muffled, then gradually restore clarity (default)",
    )
    reveal_group.add_argument(
        "--no-incoming-reveal",
        dest="incoming_reveal",
        action="store_false",
        help="Disable the incoming inverse/opening filter",
    )
    tr.set_defaults(incoming_reveal=True)
    tr.add_argument(
        "--reveal-start-hz",
        type=float,
        default=700.0,
        help="Incoming low-pass cutoff at transition start; lower hides more detail",
    )
    tr.add_argument(
        "--reveal-end-hz",
        type=float,
        default=16000.0,
        help="Incoming low-pass cutoff near transition end",
    )
    tr.add_argument(
        "--reveal-curve",
        type=float,
        default=1.25,
        help="Opening sweep curve; above 1 keeps Track 2 muffled longer",
    )
    tr.add_argument(
        "--reveal-order",
        type=int,
        default=2,
        help="Incoming low-pass stages; higher hides more high-frequency artifacts",
    )
    tr.add_argument("--cost-plot")
    tr.add_argument("--cost-npz")
    tr.add_argument("--w-timbre", type=float, default=1.0)
    tr.add_argument("--w-chroma", type=float, default=1.0)
    tr.add_argument("--w-loudness", type=float, default=1.0)
    tr.add_argument("--w-vocalness", type=float, default=1.0)
    tr.add_argument("--w-drop", type=float, default=1.0)
    tr.add_argument("--w-section", type=float, default=1.0)
    _add_beat_tracker_args(tr)
    tr.set_defaults(func=_transition)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
