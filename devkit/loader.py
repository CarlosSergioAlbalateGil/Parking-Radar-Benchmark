"""Standalone NumPy-only loader and causal sequential replay engine for IRS 2027 benchmark."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np

CLASSES: tuple[str, ...] = ("car", "person", "motorcycle", "column", "wall")
FEATURES9: tuple[str, ...] = (
    "point_count",
    "horizontal_major_extent_m",
    "horizontal_minor_extent_m",
    "vertical_extent_m",
    "horizontal_to_vertical_ratio",
    "horizontal_aspect_ratio",
    "mean_range_m",
    "range_spread_m",
    "volumetry_3d",
)


def world_to_radar(points_world: np.ndarray, pose_matrix: np.ndarray) -> np.ndarray:
    """Transform (N, 3) world XYZ points into the query radar pose frame."""
    pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
    res = (pts - pose_matrix[:3, 3]) @ pose_matrix[:3, :3]
    res[:, 1] *= -1.0
    return res


def extract_descriptors9(radar_xyz: np.ndarray, min_points: int = 8) -> np.ndarray | None:
    """Extract the exact 9 geometric descriptors (O9) from one radar crop in radar frame.

    Returns a (9,) float64 array matching FEATURES9, or None if degenerate / < min_points.
    """
    p = np.asarray(radar_xyz, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < min_points or not np.isfinite(p).all():
        return None

    # 2D horizontal PCA extents (2nd-98th percentiles)
    xy = p[:, :2]
    centered_xy = xy - xy.mean(axis=0)
    cov_xy = (centered_xy.T @ centered_xy) / max(len(p) - 1, 1)
    evals_xy, evecs_xy = np.linalg.eigh(cov_xy)
    axes = evecs_xy[:, np.argsort(evals_xy)[::-1]]
    proj = centered_xy @ axes

    xlow, xhigh = np.percentile(proj[:, 0], [2, 98])
    ylow, yhigh = np.percentile(proj[:, 1], [2, 98])
    zlow, zhigh = np.percentile(p[:, 2], [2, 98])
    major = max(0.0, float(xhigh - xlow))
    minor = max(0.0, float(yhigh - ylow))
    vertical = max(0.0, float(zhigh - zlow))
    rng = np.linalg.norm(p, axis=1)

    # 3D covariance volumetry v = lambda_min / trace(cov(X))
    centered_3d = p - p.mean(axis=0)
    cov_3d = (centered_3d.T @ centered_3d) / len(p)
    evals_3d = np.linalg.eigvalsh(cov_3d)
    tol = 1e-12 * max(float(np.trace(cov_3d)), 1.0)
    if evals_3d[0] < -tol:
        return None
    evals_3d = np.maximum(evals_3d, 0.0)
    total_var = float(evals_3d.sum())
    if total_var <= 1e-12:
        return None
    volumetry = float(evals_3d[0] / total_var)

    return np.array([
        float(len(p)),
        round(major, 3),
        round(minor, 3),
        round(vertical, 3),
        round(major / max(vertical, 0.001), 3),
        round(major / max(minor, 0.001), 3),
        round(float(rng.mean()), 3),
        round(float(np.percentile(rng, 98) - np.percentile(rng, 2)), 3),
        volumetry,
    ], dtype=np.float64)


def load_synthetic_npz(root: Path | str) -> dict[str, np.ndarray]:
    """Load fast-access NumPy feature/label arrays for all 5 synthetic O9 splits."""
    path = Path(root) / "synthetic" / "o9_features.npz"
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load_synthetic_csv(root: Path | str, split_name: str) -> list[dict[str, str]]:
    """Load one synthetic split CSV.GZ (e.g. 'o9_strong_h_train', 'o9_val')."""
    path = Path(root) / "synthetic" / f"{split_name}.csv.gz"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_objects_manifest(root: Path | str) -> list[dict[str, str]]:
    """Load the unified 456-object measured benchmark manifest."""
    path = Path(root) / "measured" / "objects_manifest.csv"
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_outside_box(root: Path | str, seq_id: str) -> dict[str, np.ndarray]:
    """Load all unused / out-of-box radar returns ('outside_box') for one sequence."""
    path = Path(root) / "measured" / "sequences" / seq_id / "outside_box25.npz"
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load_sequence(
    root: Path | str,
    seq_id: str,
    method: str = "box25",
    include_outside_box: bool = False,
) -> dict[str, Any]:
    """Load one measured sequence (crops NPZ, trajectory NPZ, metadata, and optional outside_box25)."""
    sdir = Path(root) / "measured" / "sequences" / seq_id
    meta = json.loads((sdir / "sequence_meta.json").read_text(encoding="utf-8"))
    with np.load(sdir / f"crops_{method}.npz", allow_pickle=False) as zc:
        crops = {k: zc[k] for k in zc.files}
    with np.load(sdir / "trajectory.npz", allow_pickle=False) as zt:
        traj = {k: zt[k] for k in zt.files}
    out: dict[str, Any] = {"seq_id": seq_id, "method": method, "meta": meta, "crops": crops, "trajectory": traj}
    if include_outside_box:
        out["outside_box"] = load_outside_box(root, seq_id)
    return out


def replay_sequence_box25(
    seq_bundle: dict[str, Any],
    window_s: float = 3.0,
    min_points: int = 8,
) -> list[dict[str, Any]]:
    """Run exact retrospective causal sliding-window replay (t_k - W, t_k] for one sequence."""
    crops = seq_bundle["crops"]
    traj = seq_bundle["trajectory"]

    pose_t = traj["pose_t_rel_s"]
    pose_mats = traj["pose_matrices"]
    replay_pose_ids = traj["replay_pose_indices"]
    step_times = pose_t[replay_pose_ids]

    obj_ids = crops["object_instance_ids"]
    obj_labels = crops["object_labels"]
    offsets = crops["object_offsets"]
    w_xyz_all = crops["return_world_xyz"]
    r_t_all = crops["return_t_rel_s"]
    r_row_all = crops["return_row_id"]
    r_cok_all = crops["return_clock_ok"]

    results: list[dict[str, Any]] = []
    for i in range(len(obj_ids)):
        s0, s1 = int(offsets[i]), int(offsets[i + 1])
        cok = r_cok_all[s0:s1]
        r_xyz = w_xyz_all[s0:s1][cok]
        r_t = r_t_all[s0:s1][cok]
        r_row = r_row_all[s0:s1][cok]

        if len(r_t):
            order = np.lexsort((r_row, r_t))
            r_xyz = r_xyz[order]
            r_t = r_t[order]
            r_row = r_row[order]
            raw_visits = np.zeros(len(r_t), dtype=np.int64)
            if len(r_t) > 1:
                raw_visits[1:] = np.cumsum(np.diff(r_t) > window_s)
        else:
            raw_visits = np.empty(0, dtype=np.int64)

        left = np.searchsorted(r_t, step_times - window_s, side="right")
        right = np.searchsorted(r_t, step_times, side="right")
        counts = right - left

        steps: list[dict[str, Any]] = []
        cur_visit: int | None = None
        seen_in_visit: set[int] = set()

        for pos in np.flatnonzero(counts >= min_points):
            lo, hi = int(left[pos]), int(right[pos])
            pid = int(replay_pose_ids[pos])
            t_k = float(step_times[pos])
            radar_xyz = world_to_radar(r_xyz[lo:hi], pose_mats[pid])
            feats = extract_descriptors9(radar_xyz, min_points=min_points)
            if feats is None:
                continue

            vid = int(raw_visits[hi - 1])
            if vid != cur_visit:
                cur_visit = vid
                seen_in_visit = set()

            win_rows = set(int(x) for x in r_row[lo:hi].tolist())
            new_rows = win_rows - seen_in_visit
            n_new = len(new_rows)
            if n_new > 0:
                seen_in_visit.update(win_rows)
            weight = float(n_new / len(win_rows)) if n_new > 0 else 0.0

            steps.append({
                "pose_id": pid,
                "t_rel_s": t_k,
                "visit_id": vid,
                "num_points": len(win_rows),
                "new_evidence_count": n_new,
                "novelty_weight": weight,
                "features9": feats,
            })

        results.append({
            "instance_id": int(obj_ids[i]),
            "label": str(obj_labels[i]),
            "first_visit_supported": any(s["visit_id"] == 0 for s in steps),
            "all_visits_supported": len(steps) > 0,
            "steps": steps,
        })
    return results


def new_evidence_consensus(steps: list[dict[str, Any]], step_probs: np.ndarray, visit_id: int | None = 0) -> np.ndarray | None:
    """Compute new-evidence-weighted mean probability consensus for one visit (or all visits if visit_id=None)."""
    probs = np.asarray(step_probs, dtype=np.float64)
    idx = [
        i for i, s in enumerate(steps)
        if (visit_id is None or s["visit_id"] == visit_id) and s["novelty_weight"] > 0.0
    ]
    if not idx:
        return None
    w = np.array([steps[i]["novelty_weight"] for i in idx], dtype=np.float64)
    return (probs[idx] * w[:, None]).sum(axis=0) / w.sum()
