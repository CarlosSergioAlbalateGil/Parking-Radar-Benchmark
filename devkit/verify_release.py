"""Standalone end-to-end verification suite for IRS 2027 Parking Radar Benchmark (v1.0.0).

Checks:
1. Cryptographic SHA-256 integrity of every file listed in SHA256SUMS.txt.
2. Zero leakage: no local Windows paths, no internal test sequences, no raw Unix calendar epochs.
3. Synthetic Table 1 parity & strict mesh disjointness (261 / 56 / 58 meshes).
4. Measured 14-sequence manifest parity (352 cars, 77 columns, 27 walls).
5. Standalone causal sliding-window replay parity:
   - W = 3 s: exactly 277 first-visit supported cars, 34 columns, 22 walls (337 all-visits cars).
   - W = 1, 2, 3, 5 s car first-visit support sweep: 146, 250, 277, 300.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from devkit.loader import (
    load_objects_manifest,
    load_sequence,
    load_synthetic_npz,
    replay_sequence_box25,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_sha256() -> int:
    sums_path = ROOT / "SHA256SUMS.txt"
    assert sums_path.is_file(), "Missing SHA256SUMS.txt"
    checked = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split("  ", 1)
        target = ROOT / rel
        assert target.is_file(), f"Missing file in SHA256SUMS: {rel}"
        actual = sha256_file(target)
        assert actual == expected, f"SHA-256 mismatch for {rel}: {actual} != {expected}"
        checked += 1
    print(f"[PASS] SHA-256 integrity verified for {checked} files.")
    return checked


def check_hygiene() -> None:
    forbidden_patterns = [
        (r"[A-Za-z]:\\carlos", "local Windows path"),
        (r"C:/Users/|D:/carlos/", "local POSIX path"),
        (r"\b17[0-9]{8}\.[0-9]+\b", "raw Unix epoch timestamp"),
        (r"aggregation_test", "internal test sequence"),
    ]
    text_exts = {".json", ".csv", ".md", ".cff", ".txt", ".py"}
    for p in ROOT.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in text_exts:
            continue
        if p.name == "verify_release.py":
            continue
        content = p.read_text(encoding="utf-8", errors="ignore")
        for pat, desc in forbidden_patterns:
            m = re.search(pat, content, flags=re.IGNORECASE)
            assert m is None, f"Hygiene violation ({desc}) in {p.relative_to(ROOT)}: {m.group(0)}"
    print("[PASS] Hygiene scan passed (zero local paths, zero Unix epoch leaks, zero internal test sequences).")


def check_synthetic() -> None:
    summary = json.loads((ROOT / "synthetic" / "splits_summary.json").read_text(encoding="utf-8"))
    npz = load_synthetic_npz(ROOT)
    expected = {
        "o9_control_train": (46065, 261),
        "o9_strong_h_train": (46065, 261),
        "o9_val": (19330, 56),
        "o9_test_original": (9670, 58),
        "o9_test_adapted": (9670, 58),
    }
    for key, (exp_rows, exp_meshes) in expected.items():
        assert summary["splits"][key]["rows"] == exp_rows, f"{key} rows mismatch"
        assert summary["splits"][key]["unique_meshes"] == exp_meshes, f"{key} meshes mismatch"
        X = npz[f"{key}_X"]
        y = npz[f"{key}_y"]
        assert X.shape == (exp_rows, 9), f"{key}_X shape {X.shape}"
        assert y.shape == (exp_rows,), f"{key}_y shape {y.shape}"
        assert np.isfinite(X).all(), f"Non-finite values in {key}_X"
    disj = summary["mesh_disjointness_verified"]
    assert disj["train_val_overlap"] == 0 and disj["train_test_overlap"] == 0 and disj["val_test_overlap"] == 0
    print("[PASS] Synthetic O9 Table 1 parity & strict mesh disjointness (261/56/58) verified.")


def check_measured_and_replay() -> None:
    seqs = json.loads((ROOT / "measured" / "sequences.json").read_text(encoding="utf-8"))
    manifest = load_objects_manifest(ROOT)
    assert seqs["num_sequences"] == 14
    assert len(manifest) == 456
    cls_counts = Counter(r["label"] for r in manifest)
    assert cls_counts == {"car": 352, "column": 77, "wall": 27}, f"Unexpected counts: {cls_counts}"

    w3_first: Counter[str] = Counter()
    w3_all: Counter[str] = Counter()
    sweep_cars: dict[int, int] = {1: 0, 2: 0, 3: 0, 5: 0}

    for sm in seqs["sequences"]:
        seq_id = sm["seq_id"]
        bundle = load_sequence(ROOT, seq_id, method="box25")
        pt = bundle["trajectory"]["pose_t_rel_s"]
        assert abs(float(pt[0])) < 1e-9 and float(pt[-1]) < 1000.0, f"Unexpected clock in {seq_id}"

        for W in (1, 2, 3, 5):
            replayed = replay_sequence_box25(bundle, window_s=float(W), min_points=8)
            for obj in replayed:
                if obj["label"] == "car" and obj["first_visit_supported"]:
                    sweep_cars[W] += 1
                if W == 3:
                    if obj["first_visit_supported"]:
                        w3_first[obj["label"]] += 1
                    if obj["all_visits_supported"]:
                        w3_all[obj["label"]] += 1

    assert dict(w3_first) == {"car": 277, "column": 34, "wall": 22}, f"W=3s first-visit mismatch: {dict(w3_first)}"
    assert w3_all["car"] == 337, f"W=3s all-visits car mismatch: {w3_all['car']}"
    assert sweep_cars == {1: 146, 2: 250, 3: 277, 5: 300}, f"Window sweep mismatch: {sweep_cars}"
    print(f"[PASS] Standalone sequential replay verified: W=3s first-visit={dict(w3_first)}, all-visits cars={w3_all['car']}, sweep={sweep_cars}.")


def main() -> None:
    check_sha256()
    check_hygiene()
    check_synthetic()
    check_measured_and_replay()
    print("\nALL RELEASE VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
