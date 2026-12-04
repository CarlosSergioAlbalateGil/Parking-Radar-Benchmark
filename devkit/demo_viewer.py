"""Standalone Demo Viewer for the IRS 2027 Parking Radar-LiDAR Benchmark (v1.0.0).

Usage:
  # Generate the 3 preview PNGs into docs/demo/
  python devkit/demo_viewer.py --seq seq_01_single_01 --save docs/demo

  # Open an interactive Matplotlib viewer (zoom/rotate 3D scene + outside_box returns)
  python devkit/demo_viewer.py --seq seq_01_single_01 --show
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from devkit.loader import (
    CLASSES,
    load_outside_box,
    load_sequence,
    load_synthetic_npz,
    replay_sequence_box25,
    world_to_radar,
)

PALETTE = {
    "car": "#167971",
    "wall": "#315d90",
    "column": "#9a5e27",
    "person": "#7c3aed",
    "motorcycle": "#d97706",
    "outside_box": "#b8c2cc",
    "trajectory": "#bc3f29",
}


def _setup_plt(interactive: bool):
    import matplotlib
    if not interactive:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
    })
    return plt


def plot_scene_overview(plt, seq_bundle: dict, out_box: dict, seq_id: str):
    """Plot BEV + 3D perspective showing both in-box labeled crops AND outside_box unused returns."""
    from matplotlib.lines import Line2D

    crops = seq_bundle["crops"]
    traj = seq_bundle["trajectory"]
    pose_xyz = traj["pose_matrices"][:, :3, 3]

    out_xyz = out_box["return_world_xyz"]
    n_out = len(out_xyz)

    # Collect per-class in-box world XYZ
    offsets = crops["object_offsets"]
    labels = crops["object_labels"]
    w_xyz = crops["return_world_xyz"]
    by_cls = {"car": [], "wall": [], "column": []}
    for i, lbl in enumerate(labels):
        s0, s1 = int(offsets[i]), int(offsets[i + 1])
        if s1 > s0 and str(lbl) in by_cls:
            by_cls[str(lbl)].append(w_xyz[s0:s1])
    by_cls = {k: (np.concatenate(v, axis=0) if v else np.zeros((0, 3))) for k, v in by_cls.items()}

    # Deterministic stride for crisp fast plotting when >80k points
    def subsample(pts, max_pts=60000):
        if len(pts) <= max_pts:
            return pts
        step = max(1, len(pts) // max_pts)
        return pts[::step]

    out_s = subsample(out_xyz, 75000)

    fig = plt.figure(figsize=(13.2, 5.4), dpi=200)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.05], wspace=0.14)

    # Panel (a): Bird's-Eye View (BEV)
    ax1 = fig.add_subplot(gs[0, 0])
    if len(out_s):
        ax1.scatter(out_s[:, 0], out_s[:, 1], s=0.6, c=PALETTE["outside_box"], alpha=0.45, linewidths=0, rasterized=True, zorder=1)
    for cls_name, zord, sz in (("wall", 2, 1.1), ("car", 3, 1.3), ("column", 4, 2.2)):
        pts = subsample(by_cls[cls_name], 45000)
        if len(pts):
            ax1.scatter(pts[:, 0], pts[:, 1], s=sz, c=PALETTE[cls_name], alpha=0.82, linewidths=0, rasterized=True, zorder=zord)

    ax1.plot(pose_xyz[:, 0], pose_xyz[:, 1], color="white", lw=3.2, zorder=5)
    ax1.plot(pose_xyz[:, 0], pose_xyz[:, 1], color=PALETTE["trajectory"], lw=1.8, zorder=6)
    ax1.scatter([pose_xyz[0, 0]], [pose_xyz[0, 1]], s=48, c=PALETTE["trajectory"], edgecolors="white", lw=0.9, zorder=7)
    ax1.scatter([pose_xyz[-1, 0]], [pose_xyz[-1, 1]], s=44, marker="s", c=PALETTE["trajectory"], edgecolors="white", lw=0.9, zorder=7)
    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel("World X (m)", fontsize=10)
    ax1.set_ylabel("World Y (m)", fontsize=10)
    ax1.set_title(f"(a) Full Radar Scene BEV — {seq_id} (in-box + outside_box)", fontsize=10.5, fontweight="bold", pad=8)
    ax1.grid(True, linestyle=":", alpha=0.35)

    # Panel (b): 3D Perspective View
    ax2 = fig.add_subplot(gs[0, 1], projection="3d")
    out_3d = subsample(out_xyz, 28000)
    if len(out_3d):
        ax2.scatter(out_3d[:, 0], out_3d[:, 1], out_3d[:, 2], s=0.45, c=PALETTE["outside_box"], alpha=0.28, linewidths=0, depthshade=False)
    for cls_name, sz in (("wall", 0.9), ("car", 1.1), ("column", 1.8)):
        pts = subsample(by_cls[cls_name], 20000)
        if len(pts):
            ax2.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=sz, c=PALETTE[cls_name], alpha=0.78, linewidths=0, depthshade=False)
    ax2.plot(pose_xyz[:, 0], pose_xyz[:, 1], pose_xyz[:, 2], color=PALETTE["trajectory"], lw=2.0)
    ax2.scatter([pose_xyz[0, 0]], [pose_xyz[0, 1]], [pose_xyz[0, 2]], s=38, c=PALETTE["trajectory"])
    ax2.scatter([pose_xyz[-1, 0]], [pose_xyz[-1, 1]], [pose_xyz[-1, 2]], s=34, marker="s", c=PALETTE["trajectory"])
    ax2.view_init(elev=30, azim=-118)
    ax2.set_xlabel("X (m)", fontsize=9, labelpad=4)
    ax2.set_ylabel("Y (m)", fontsize=9, labelpad=4)
    ax2.set_zlabel("Z (m)", fontsize=9, labelpad=2)
    ax2.set_zlim(-0.5, 3.6)
    ax2.set_title("(b) 3D Perspective (Labeled Crops + Unused Background Returns)", fontsize=10.5, fontweight="bold", pad=8)
    ax2.xaxis.pane.fill = False
    ax2.yaxis.pane.fill = False
    ax2.zaxis.pane.fill = False

    # Shared top legend with exact return counts
    handles = [
        Line2D([0], [0], marker="o", linestyle="None", markersize=7, markerfacecolor=PALETTE["car"], markeredgecolor="none",
               label=f"Car ({len(by_cls['car']):,} pts)"),
        Line2D([0], [0], marker="o", linestyle="None", markersize=7, markerfacecolor=PALETTE["wall"], markeredgecolor="none",
               label=f"Wall ({len(by_cls['wall']):,} pts)"),
        Line2D([0], [0], marker="o", linestyle="None", markersize=7, markerfacecolor=PALETTE["column"], markeredgecolor="none",
               label=f"Column ({len(by_cls['column']):,} pts)"),
        Line2D([0], [0], marker="o", linestyle="None", markersize=7, markerfacecolor=PALETTE["outside_box"], markeredgecolor="#94a3b8",
               label=f"Outside-box / unused ({n_out:,} pts)"),
        Line2D([0], [0], color=PALETTE["trajectory"], lw=2.0, label="Summit trajectory (● start, ■ finish)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.2, bbox_to_anchor=(0.5, 0.01))
    fig.subplots_adjust(left=0.05, right=0.98, top=0.91, bottom=0.17)
    return fig


def plot_sequential_replay(plt, seq_bundle: dict, seq_id: str, window_s: float = 3.0):
    """Visualize causal W=3 s sliding-window accumulation for one car crop in radar frame."""
    replayed = replay_sequence_box25(seq_bundle, window_s=window_s, min_points=8)
    # Choose a first-visit supported car with rich step progression
    car_objs = [o for o in replayed if o["label"] == "car" and o["first_visit_supported"]]
    car_objs.sort(key=lambda o: sum(1 for s in o["steps"] if s["visit_id"] == 0), reverse=True)
    target = car_objs[0]
    v0_steps = [s for s in target["steps"] if s["visit_id"] == 0]

    # Pick 3 chronological snapshots: early (15%), mid (50%), peak-point window
    idx_early = max(0, int(0.15 * (len(v0_steps) - 1)))
    idx_mid = max(idx_early + 1, int(0.50 * (len(v0_steps) - 1)))
    idx_peak = int(np.argmax([s["num_points"] for s in v0_steps]))
    picks = [
        ("Early detection", v0_steps[idx_early]),
        ("Mid-visit accumulation", v0_steps[idx_mid]),
        ("Peak-evidence window", v0_steps[idx_peak]),
    ]

    # Slice this car's raw returns so we can render exact radar-frame XYZ per window
    crops = seq_bundle["crops"]
    traj = seq_bundle["trajectory"]
    obj_idx = int(np.flatnonzero(crops["object_instance_ids"] == target["instance_id"])[0])
    s0, s1 = int(crops["object_offsets"][obj_idx]), int(crops["object_offsets"][obj_idx + 1])
    cok = crops["return_clock_ok"][s0:s1]
    w_xyz = crops["return_world_xyz"][s0:s1][cok]
    r_t = crops["return_t_rel_s"][s0:s1][cok]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), dpi=200)
    sc = None
    for ax, (stage, step) in zip(axes, picks):
        t_k = step["t_rel_s"]
        mask = (r_t > (t_k - window_s)) & (r_t <= t_k)
        M = traj["pose_matrices"][step["pose_id"]]
        r_xyz = world_to_radar(w_xyz[mask], M)
        f9 = step["features9"]

        # Center square window around crop centroid so all 3 panels share identical metric scale
        cx, cy = float(np.median(r_xyz[:, 0])), float(np.median(r_xyz[:, 1]))
        half_span = 3.2
        sc = ax.scatter(r_xyz[:, 0], r_xyz[:, 1], c=r_xyz[:, 2], cmap="viridis", s=11, alpha=0.88, vmin=0.0, vmax=2.0)
        ax.set_xlim(cx - half_span, cx + half_span)
        ax.set_ylim(cy - half_span, cy + half_span)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle=":", alpha=0.35)
        ax.set_xlabel("Radar X (m)", fontsize=9.5)
        ax.set_ylabel("Radar Y (m)", fontsize=9.5)
        ax.set_title(f"{stage}\n$t_{{rel}}={t_k:.2f}$ s  ($W={window_s:.0f}$ s)", fontsize=9.8, fontweight="bold")
        info = (
            f"N={int(f9[0])} pts | Range={f9[6]:.1f} m\n"
            f"L_maj={f9[1]:.2f} m | H={f9[3]:.2f} m\n"
            f"v={f9[8]:.3f} | w_k={step['novelty_weight']:.2f}"
        )
        ax.text(
            0.03, 0.97, info, transform=ax.transAxes, va="top", ha="left",
            fontsize=8.2, family="monospace",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#94a3b8", alpha=0.92),
        )

    fig.subplots_adjust(left=0.06, right=0.89, top=0.80, bottom=0.14, wspace=0.26)
    cax = fig.add_axes([0.91, 0.14, 0.016, 0.66])
    cbar = fig.colorbar(sc, cax=cax)
    cbar.set_label("Radar Z height (m)", fontsize=9.5)
    fig.suptitle(
        f"Causal Sliding-Window Replay Demo — {seq_id}, Car Instance #{target['instance_id']} (Radar Pose Frame, 6.4 m x 6.4 m crop view)",
        fontsize=10.8, fontweight="bold", y=0.97,
    )
    return fig


def plot_synthetic_vs_measured(plt):
    """Compare Synthetic O9 descriptor geometry vs Measured W=3 s crops across all 14 sequences."""
    synth = load_synthetic_npz(ROOT)
    X_s = synth["o9_strong_h_train_X"]
    y_s = synth["o9_strong_h_train_y"]

    # Gather measured W=3s first-visit median descriptors across all 14 sequences
    seqs_meta = json.loads((ROOT / "measured" / "sequences.json").read_text(encoding="utf-8"))["sequences"]
    meas_pts = {"car": [], "column": [], "wall": []}
    for sm in seqs_meta:
        bundle = load_sequence(ROOT, sm["seq_id"], method="box25")
        replayed = replay_sequence_box25(bundle, window_s=3.0, min_points=8)
        for obj in replayed:
            v0 = [s["features9"] for s in obj["steps"] if s["visit_id"] == 0]
            if v0 and obj["label"] in meas_pts:
                arr = np.asarray(v0)
                meas_pts[obj["label"]].append(np.median(arr, axis=0))
    meas_pts = {k: np.asarray(v) for k, v in meas_pts.items()}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=200, sharex=True, sharey=True)

    # Panel (a): Synthetic O9 Strong+H (subsampled for crisp display)
    rng = np.random.default_rng(42)
    for cid, cname in enumerate(CLASSES):
        sub = X_s[y_s == cid]
        pick = rng.choice(len(sub), size=min(1200, len(sub)), replace=False)
        ax1.scatter(sub[pick, 3], sub[pick, 8], s=7, alpha=0.40, c=PALETTE[cname], linewidths=0, label=f"{cname.title()} (synth)")
    ax1.set_title("(a) Synthetic O9 Strong+H Training Space (5 Classes)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Vertical extent $H$ (m)", fontsize=10)
    ax1.set_ylabel("3D Volumetry $v = \\lambda_{\\min}/\\mathrm{tr}(\\mathrm{cov}\\,X)$", fontsize=10)
    ax1.set_xlim(0.0, 4.2)
    ax1.set_ylim(-0.005, 0.24)
    ax1.grid(True, linestyle=":", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=8.8, markerscale=2.2, frameon=True)

    # Panel (b): Measured W=3s first-visit crops across all 14 sequences
    for cname, mk, sz in (("car", "o", 22), ("column", "^", 34), ("wall", "s", 34)):
        pts = meas_pts[cname]
        ax2.scatter(pts[:, 3], pts[:, 8], s=sz, marker=mk, alpha=0.82, c=PALETTE[cname], edgecolors="white", lw=0.4,
                    label=f"{cname.title()} (n={len(pts)} measured)")
    ax2.set_title("(b) Measured Parking Archive (14 Seqs, First-Visit W=3 s)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Vertical extent $H$ (m)", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.4)
    ax2.legend(loc="upper right", fontsize=8.8, frameon=True)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.89, bottom=0.14, wspace=0.08)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description="IRS 2027 Parking Radar Benchmark Demo Viewer")
    parser.add_argument("--seq", default="seq_01_single_01", help="Sequence ID (e.g. seq_01_single_01 .. seq_14_dual_04)")
    parser.add_argument("--save", type=Path, default=None, help="Directory to save PNG demo renders")
    parser.add_argument("--show", action="store_true", help="Open interactive Matplotlib windows")
    args = parser.parse_args()

    if not args.show and args.save is None:
        args.save = ROOT / "docs" / "demo"

    plt = _setup_plt(interactive=args.show)
    seq_bundle = load_sequence(ROOT, args.seq, method="box25")
    out_box = load_outside_box(ROOT, args.seq)

    fig1 = plot_scene_overview(plt, seq_bundle, out_box, args.seq)
    fig2 = plot_sequential_replay(plt, seq_bundle, args.seq, window_s=3.0)
    fig3 = plot_synthetic_vs_measured(plt)

    if args.save is not None:
        args.save.mkdir(parents=True, exist_ok=True)
        p1 = args.save / "demo_scene_overview.png"
        p2 = args.save / "demo_sequential_replay.png"
        p3 = args.save / "demo_synthetic_vs_measured.png"
        fig1.savefig(p1, bbox_inches="tight", dpi=200)
        fig2.savefig(p2, bbox_inches="tight", dpi=200)
        fig3.savefig(p3, bbox_inches="tight", dpi=200)
        print(f"Saved demo figures to {args.save}:")
        for p in (p1, p2, p3):
            print(f"  - {p.name} ({p.stat().st_size/1e6:.2f} MB)")

    if args.show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
