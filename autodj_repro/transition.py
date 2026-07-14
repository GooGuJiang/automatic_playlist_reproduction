from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .features import TrackAnalysis

EPS = np.finfo(float).eps


@dataclass(frozen=True)
class TransitionWeights:
    timbre: float = 1.0
    chroma: float = 1.0
    loudness: float = 1.0
    vocalness: float = 1.0
    drop: float = 1.0
    section: float = 1.0


@dataclass(frozen=True)
class TransitionResult:
    track1_start_index: int
    track2_start_index: int
    n_beats: int
    track1_start_time: float
    track1_end_time: float
    track2_start_time: float
    track2_end_time: float
    total_cost: float
    candidates1: np.ndarray
    candidates2: np.ndarray
    component_costs: dict[str, np.ndarray]
    combined_cost: np.ndarray
    selection_mode: str = "fixed"
    meter: int = 4
    bars: float | None = None
    objective: float | None = None
    rendered_duration_seconds: float | None = None
    tempo_ratio: float | None = None
    auto_max_bars: int | None = None


def transition_candidates(
    track: TrackAnalysis,
    n_beats: int,
    role: str,
    track1_end_fraction: float = 0.75,
    track2_start_fraction: float = 0.20,
) -> np.ndarray:
    """Prune downbeat candidates according to Section 4.1.3."""
    if n_beats <= 0:
        raise ValueError("n_beats must be positive")
    n = track.n_beats
    candidates = track.downbeats[track.downbeats + n_beats < n]
    if role == "outgoing":
        candidates = candidates[candidates + n_beats >= int(np.floor(track1_end_fraction * n))]
    elif role == "incoming":
        candidates = candidates[candidates <= int(np.floor(track2_start_fraction * n))]
    else:
        raise ValueError("role must be 'outgoing' or 'incoming'")
    return np.asarray(candidates, dtype=int)


def _region_distance(a: np.ndarray, b: np.ndarray) -> float:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return float(np.linalg.norm(diff) / np.sqrt(max(diff.size, 1)))


def _minmax_standardize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    lo = float(np.min(matrix))
    hi = float(np.max(matrix))
    if hi - lo <= EPS:
        return np.zeros_like(matrix)
    return (matrix - lo) / (hi - lo)


def select_transition_points(
    track1: TrackAnalysis,
    track2: TrackAnalysis,
    n_beats: int = 32,
    weights: TransitionWeights | None = None,
) -> TransitionResult:
    weights = weights or TransitionWeights()
    c1 = transition_candidates(track1, n_beats, "outgoing")
    c2 = transition_candidates(track2, n_beats, "incoming")
    if c1.size == 0:
        raise ValueError("Track 1 has no valid outgoing transition candidate.")
    if c2.size == 0:
        raise ValueError("Track 2 has no valid incoming transition candidate.")

    shape = (c1.size, c2.size)
    costs = {
        "timbre": np.zeros(shape),
        "chroma": np.zeros(shape),
        "loudness": np.zeros(shape),
        "vocalness": np.zeros(shape),
        "drop": np.zeros(shape),
        "section": np.zeros(shape),
    }
    drops1, drops2 = set(track1.drops.tolist()), set(track2.drops.tolist())
    sections1, sections2 = set(track1.sections.tolist()), set(track2.sections.tolist())

    for a, i in enumerate(c1):
        i_end = int(i + n_beats)
        for b, j in enumerate(c2):
            j_end = int(j + n_beats)
            sl1, sl2 = slice(i, i_end), slice(j, j_end)
            costs["timbre"][a, b] = _region_distance(
                track1.timbre[:, sl1], track2.timbre[:, sl2]
            )
            costs["chroma"][a, b] = _region_distance(
                track1.chroma[:, sl1], track2.chroma[:, sl2]
            )
            costs["loudness"][a, b] = float(
                np.mean(2.0 - (track1.loudness[sl1] + track2.loudness[sl2]))
            )
            costs["vocalness"][a, b] = float(
                np.mean(track1.vocalness[sl1]) + np.mean(track2.vocalness[sl2])
            )
            costs["drop"][a, b] = float((i_end not in drops1) + (j_end not in drops2))
            costs["section"][a, b] = float(
                (i_end not in sections1) + (j_end not in sections2)
            )

    standardized = {name: _minmax_standardize(value) for name, value in costs.items()}
    weight_map = {
        "timbre": weights.timbre,
        "chroma": weights.chroma,
        "loudness": weights.loudness,
        "vocalness": weights.vocalness,
        "drop": weights.drop,
        "section": weights.section,
    }
    denominator = sum(abs(float(v)) for v in weight_map.values())
    if denominator <= EPS:
        raise ValueError("At least one transition weight must be non-zero")
    combined = sum(standardized[k] * float(weight_map[k]) for k in standardized) / denominator
    a_star, b_star = np.unravel_index(int(np.argmin(combined)), combined.shape)
    i_star, j_star = int(c1[a_star]), int(c2[b_star])
    i_end, j_end = i_star + n_beats, j_star + n_beats

    meter = int(track1.meter) if track1.meter == track2.meter else 4
    bars = float(n_beats / meter) if meter > 0 and n_beats % meter == 0 else None
    return TransitionResult(
        track1_start_index=i_star,
        track2_start_index=j_star,
        n_beats=n_beats,
        track1_start_time=float(track1.beat_times[i_star]),
        track1_end_time=float(track1.beat_times[i_end]),
        track2_start_time=float(track2.beat_times[j_star]),
        track2_end_time=float(track2.beat_times[j_end]),
        total_cost=float(combined[a_star, b_star]),
        candidates1=c1,
        candidates2=c2,
        component_costs=standardized,
        combined_cost=combined,
        meter=meter,
        bars=bars,
    )


def _common_meter(track1: TrackAnalysis, track2: TrackAnalysis) -> int:
    if track1.meter == track2.meter and track1.meter in {3, 4}:
        return int(track1.meter)
    # The reproduced paper method assumes quadruple meter. When estimators
    # disagree, 4/4 is the safest paper-compatible fallback.
    return 4


def _tempo_ratio(bpm1: float, bpm2: float) -> float:
    low = max(min(float(bpm1), float(bpm2)), EPS)
    high = max(float(bpm1), float(bpm2))
    return float(high / low)


def _adaptive_bar_cap(tempo_ratio: float) -> int:
    """Reduce transition length as the tempo gap grows.

    Long beat-by-beat tempo morphs are usually objectionable when the tracks
    differ substantially in tempo. This engineering constraint is deliberately
    conservative and sits on top of the paper's fixed-length optimizer.
    """
    if tempo_ratio > 1.25:
        return 2
    if tempo_ratio > 1.12:
        return 4
    return 8


def _candidate_timing_matrices(
    track1: TrackAnalysis,
    track2: TrackAnalysis,
    candidates1: np.ndarray,
    candidates2: np.ndarray,
    n_beats: int,
) -> dict[str, np.ndarray]:
    """Compute actual candidate-region timing diagnostics.

    Beat trackers can occasionally skip or double beats. Whole-track BPM alone
    does not reveal those local errors, so automatic length selection must use
    the actual beat timestamps in every candidate region.
    """
    alpha = np.linspace(0.0, 1.0, n_beats, endpoint=True)

    duration1 = np.empty(candidates1.size, dtype=float)
    duration2 = np.empty(candidates2.size, dtype=float)
    rendered_part1 = np.empty(candidates1.size, dtype=float)
    rendered_part2 = np.empty(candidates2.size, dtype=float)
    local_period1 = np.empty(candidates1.size, dtype=float)
    local_period2 = np.empty(candidates2.size, dtype=float)
    drift1 = np.empty(candidates1.size, dtype=float)
    drift2 = np.empty(candidates2.size, dtype=float)
    irregularity1 = np.empty(candidates1.size, dtype=float)
    irregularity2 = np.empty(candidates2.size, dtype=float)

    expected1 = n_beats * 60.0 / max(float(track1.tempo_bpm), EPS)
    expected2 = n_beats * 60.0 / max(float(track2.tempo_bpm), EPS)

    for index, start in enumerate(candidates1):
        intervals = np.diff(track1.beat_times[start : start + n_beats + 1])
        duration = float(np.sum(intervals))
        median = max(float(np.median(intervals)), EPS)
        duration1[index] = duration
        rendered_part1[index] = float(np.sum((1.0 - alpha) * intervals))
        local_period1[index] = median
        drift1[index] = max(duration / max(expected1, EPS), expected1 / max(duration, EPS))
        irregularity1[index] = float(np.percentile(intervals, 90) / max(np.percentile(intervals, 10), EPS))

    for index, start in enumerate(candidates2):
        intervals = np.diff(track2.beat_times[start : start + n_beats + 1])
        duration = float(np.sum(intervals))
        median = max(float(np.median(intervals)), EPS)
        duration2[index] = duration
        rendered_part2[index] = float(np.sum(alpha * intervals))
        local_period2[index] = median
        drift2[index] = max(duration / max(expected2, EPS), expected2 / max(duration, EPS))
        irregularity2[index] = float(np.percentile(intervals, 90) / max(np.percentile(intervals, 10), EPS))

    rendered = rendered_part1[:, None] + rendered_part2[None, :]
    period_ratio = np.maximum(
        local_period1[:, None] / np.maximum(local_period2[None, :], EPS),
        local_period2[None, :] / np.maximum(local_period1[:, None], EPS),
    )
    tracking_drift = np.maximum(drift1[:, None], drift2[None, :])
    irregularity = np.maximum(irregularity1[:, None], irregularity2[None, :])

    return {
        "duration1": duration1[:, None],
        "duration2": duration2[None, :],
        "rendered": rendered,
        "period_ratio": period_ratio,
        "tracking_drift": tracking_drift,
        "irregularity": irregularity,
    }


def select_transition_points_auto(
    track1: TrackAnalysis,
    track2: TrackAnalysis,
    weights: TransitionWeights | None = None,
    *,
    target_seconds: float = 16.0,
    bar_options: tuple[int, ...] = (2, 4, 8),
    duration_weight: float = 1.0,
    cost_weight: float = 0.20,
    timing_weight: float = 0.25,
    min_seconds: float = 3.0,
    max_seconds: float = 20.0,
    max_tempo_ratio: float = 1.35,
    max_tracking_drift: float = 1.35,
    max_interval_ratio: float = 1.80,
    adaptive_tempo_cap: bool = True,
) -> TransitionResult:
    """Automatically choose transition length and transition points.

    The paper optimizes transition points for a *given* beat length. This
    extension chooses that length safely by prioritizing actual rendered
    duration, local beat-grid quality and tempo compatibility. The paper cost
    remains responsible for choosing the musical transition point, but it is
    intentionally given a smaller cross-length weight because each length's
    feature matrices are min-max normalized independently and are therefore not
    directly comparable across lengths.
    """
    if target_seconds <= 0:
        raise ValueError("target_seconds must be positive")
    if min_seconds <= 0 or max_seconds <= 0 or min_seconds >= max_seconds:
        raise ValueError("Require 0 < min_seconds < max_seconds")
    if duration_weight < 0 or cost_weight < 0 or timing_weight < 0:
        raise ValueError("automatic objective weights must be non-negative")
    if max_tempo_ratio < 1.0 or max_tracking_drift < 1.0 or max_interval_ratio < 1.0:
        raise ValueError("timing ratio limits must be at least 1.0")

    meter = _common_meter(track1, track2)
    global_tempo_ratio = _tempo_ratio(track1.tempo_bpm, track2.tempo_bpm)
    automatic_cap = _adaptive_bar_cap(global_tempo_ratio) if adaptive_tempo_cap else None

    options = sorted({int(bars) for bars in bar_options if int(bars) > 0})
    if automatic_cap is not None:
        options = [bars for bars in options if bars <= automatic_cap]
    if not options:
        raise ValueError(
            "No automatic bar option remains after tempo-gap limiting; "
            "include a shorter value such as --auto-bars 2 4."
        )

    evaluated: list[tuple[float, int, TransitionResult]] = []
    errors: list[str] = []
    for bars in options:
        n_beats = meter * bars
        try:
            base = select_transition_points(track1, track2, n_beats=n_beats, weights=weights)
        except ValueError as exc:
            errors.append(f"{bars} bars ({n_beats} beats): {exc}")
            continue

        timing = _candidate_timing_matrices(
            track1, track2, base.candidates1, base.candidates2, n_beats
        )
        rendered = timing["rendered"]
        valid = (
            (rendered >= min_seconds)
            & (rendered <= max_seconds)
            & (timing["duration1"] <= max_seconds)
            & (timing["duration2"] <= max_seconds)
            & (timing["period_ratio"] <= max_tempo_ratio)
            & (timing["tracking_drift"] <= max_tracking_drift)
            & (timing["irregularity"] <= max_interval_ratio)
        )
        if not np.any(valid):
            errors.append(
                f"{bars} bars ({n_beats} beats): no candidate satisfies "
                "duration/tempo/beat-grid safety limits"
            )
            continue

        duration_penalty = np.abs(np.log(np.maximum(rendered, EPS) / target_seconds))
        tempo_penalty = np.abs(np.log(np.maximum(timing["period_ratio"], 1.0)))
        drift_penalty = np.abs(np.log(np.maximum(timing["tracking_drift"], 1.0)))
        irregularity_penalty = np.abs(np.log(np.maximum(timing["irregularity"], 1.0)))
        objective_matrix = (
            cost_weight * base.combined_cost
            + duration_weight * duration_penalty
            + timing_weight * (tempo_penalty + drift_penalty + 0.5 * irregularity_penalty)
        )
        objective_matrix = np.where(valid, objective_matrix, np.inf)
        a_star, b_star = np.unravel_index(int(np.argmin(objective_matrix)), objective_matrix.shape)
        objective = float(objective_matrix[a_star, b_star])
        i_star = int(base.candidates1[a_star])
        j_star = int(base.candidates2[b_star])
        i_end = i_star + n_beats
        j_end = j_star + n_beats

        selected = replace(
            base,
            track1_start_index=i_star,
            track2_start_index=j_star,
            track1_start_time=float(track1.beat_times[i_star]),
            track1_end_time=float(track1.beat_times[i_end]),
            track2_start_time=float(track2.beat_times[j_star]),
            track2_end_time=float(track2.beat_times[j_end]),
            total_cost=float(base.combined_cost[a_star, b_star]),
            selection_mode="auto",
            meter=meter,
            bars=float(bars),
            objective=objective,
            rendered_duration_seconds=float(rendered[a_star, b_star]),
            tempo_ratio=global_tempo_ratio,
            auto_max_bars=automatic_cap,
        )
        evaluated.append((objective, bars, selected))

    if not evaluated:
        details = "; ".join(errors) if errors else "no candidate lengths"
        raise ValueError(f"No feasible automatic transition length: {details}")

    # Objective is now primarily duration/timing based and comparable across
    # lengths. Prefer the shorter transition when scores are exactly tied.
    _, _, best = min(evaluated, key=lambda item: (item[0], item[1]))
    return best
