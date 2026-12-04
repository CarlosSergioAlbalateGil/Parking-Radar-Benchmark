# IRS 2027 Parking Radar–LiDAR Geometric Classification Benchmark (v1.0.0)

[![License: CC BY 4.0](https://img.shields.io/badge/Data_License-CC_BY_4.0-lightgrey.svg)](LICENSE)
[![License: MIT](https://img.shields.io/badge/Code_License-MIT-blue.svg)](LICENSE)
[![FAIR](https://img.shields.io/badge/Metadata-FAIR_%2B_Croissant_1.0-green.svg)](croissant.json)

Compact, self-contained, FAIR-compliant benchmark accompanying the IRS 2027 paper:

> **Synthetic-to-Measured Sequential Classification of LiDAR-Localized Parking Radar Crops with Geometric Descriptors**  
> Carlos Albalate, Carlos Villena-Jiménez, Saúl Fenollosa, Narcis Cardona  
> Institute of Telecommunications and Multimedia Applications (iTEAM), Universitat Politècnica de València, Valencia, Spain  
> Correspondence: `csalbgil@iteam.upv.es`

---

## 1. Demo Preview (What You See Once Cloned & Processed)

Run `python devkit/demo_viewer.py --seq seq_01_single_01 --show` (or `--save docs/demo`) to inspect any of the 14 sequences interactively. Every sequence includes **both** the labeled in-box object crops (`car`, `column`, `wall`) **and** all unused out-of-box background radar returns (`outside_box`, `2,465,798` returns total across the 14 sequences) so you can view the complete fused garage radar map.

### Full Radar Scene (In-Box Labeled Crops + Out-of-Box Unused Returns)
![Full Radar Scene BEV and 3D](docs/demo/demo_scene_overview.png)

### Animated Trajectory Replay Example (`seq_08_single_08`, Reference Baseline: Laya O9 Strong+H)
*Illustration of how the sequential dataset is consumed during causal `W = 3 s` replay along a dense multi-row garage aisle: radar returns are colored by height `Z` (meters, `turbo` colormap), showing ground/cars (blue–green) and noisy overhead garage ceiling clutter (orange–red) as the 3-second sliding window sweeps across both in-box cars and unused `outside_box` background points, overlaid with reference predictions from the IRS 2027 Laya O9 Strong+H baseline (seed 42).*

![Animated Causal Replay on seq_08_single_08](docs/demo/demo_replay_seq_08.gif)

### Causal `W = 3 s` Sequential Sliding-Window Replay (Radar Frame)
![Causal Sequential Replay Demo](docs/demo/demo_sequential_replay.png)

### Synthetic O9 vs. Measured Geometric Descriptor Space
![Synthetic vs Measured Descriptor Space](docs/demo/demo_synthetic_vs_measured.png)

---

## 2. Copy-Paste Prompt for Any AI Assistant

Give this prompt to **any AI coding assistant** (ChatGPT / Codex, Claude, Gemini, Cursor, GitHub Copilot, Antigravity, etc.) to automatically clone, verify, and visualize the dataset (also saved in [AI_QUICKSTART_PROMPT.md](AI_QUICKSTART_PROMPT.md)):

```text
Clone the IRS 2027 Parking Radar-LiDAR Geometric Classification Benchmark from:
https://github.com/CarlosSergioAlbalateGil/Parking-Radar-Benchmark.git

Once cloned, please do the following steps:
1. Create or use a Python 3.10+ environment and install numpy and matplotlib (`pip install -r devkit/requirements.txt matplotlib`).
2. Run `python devkit/verify_release.py` to verify all SHA-256 checksums, dataset hygiene, synthetic O9 mesh-disjoint splits (46,065 train / 19,330 val / 9,670 test), and standalone causal W=3 s sequential replay across all 14 sequences (352 cars, 277 first-visit supported; 77 columns; 27 walls; plus 2.47M outside_box background returns).
3. Inspect `README.md`, `measured/sequences.json`, `measured/ontology.json`, and `measured/objects_manifest.csv` and summarize the dataset structure for me.
4. Run `python devkit/demo_viewer.py --seq seq_01_single_01 --show` (or `--save ./demo_out` if running headless) so I can visualize:
   - the full parking scene in BEV and 3D (showing labeled `car`, `wall`, `column` crops together with the unused `outside_box` background radar returns and the robot trajectory),
   - causal W=3 s sliding-window accumulation of a car crop in the radar frame with live O9 geometric descriptors, and
   - the synthetic O9 vs. measured descriptor distribution.
5. Let me know which sequence I should explore next (`seq_01_single_01` through `seq_14_dual_04`) or help me train a baseline classifier on `synthetic/o9_features.npz` and evaluate it on the measured sequences using `devkit/loader.py`.
```

---

## 3. Dataset Overview

- **Measured Underground-Parking Sequential Radar Archive (`measured/`):**
  - **14 sequences** (`10` single-cascade + `4` dual-cascade, TI AWR2243-2X-CAS-EVM) totaling **`3,354,957` fused 3D radar returns**:
    - **In-box labeled object crops (`crops_box25.npz` & `crops_surface25.npz`):** `889,159` exclusively assigned returns across **456 localized objects** (`352` candidate cars, `77` columns, `27` walls). Six sequences (`seq_01..02`, `seq_11..14`) carry reviewed 3-class LiDAR instances; eight sequences (`seq_03..10`) carry historical-join car-only candidates.
    - **Out-of-box / unused background returns (`outside_box25.npz`, class `outside_box`):** `2,465,798` returns (`73.5%` of all returns — ground, ceiling, unannotated structures, clutter, and overlap-excluded points) forming a 100% disjoint full-scene partition with `crops_box25.npz`. Note: **the underground garage ceiling produces very noisy radar returns** (strong overhead reflections, multipath, and pipe/beam clutter in upper `Z` coordinates); users visualizing or training on `outside_box` background points should account for or height-filter the ceiling region if desired.
  - **Trajectories & anonymized clocks:** Full 6-DoF radar poses (`trajectory.npz`, `trajectory.csv`) with relative timestamps (`t_rel_s >= 0.0`, raw calendar dates removed) for bit-exact causal sliding-window replay (`W = 1, 2, 3, 5 s`).
- **Synthetic Training/Validation/Test Corpus (`synthetic/`):**
  - Nine geometric descriptors (**O9**) extracted from first-hit raycasting of 375 mesh-disjoint 3D models across 5 classes (`car`, `person`, `motorcycle`, `column`, `wall`).
  - **O9 Control** (`46,065` rows) and **O9 Strong+H** (`46,065` rows; 10% car/wall geometric stress perturbation + `1.10x` vertical car scaling), plus mesh-disjoint validation (`19,330` rows, `56` meshes) and original/adapted test splits (`9,670 / 9,670` rows, `58` meshes).

---

## 4. Repository Structure

```text
Parking-Radar-Benchmark/
├── README.md                    # Benchmark overview, demo previews & AI prompt
├── AI_QUICKSTART_PROMPT.md      # Standalone copy-paste prompt for any AI assistant
├── DATASHEET.md                 # Gebru et al. (2021) 7-section Datasheet for Datasets
├── LICENSE                      # CC-BY-4.0 (data) + MIT (devkit code)
├── CITATION.cff                 # Machine-readable citation metadata
├── metadata.json                # Global FAIR / DataCite metadata
├── croissant.json               # MLCommons Croissant v1.0 JSON-LD
├── SHA256SUMS.txt               # Cryptographic integrity manifest
├── docs/demo/                   # Pre-rendered demo visuals from devkit/demo_viewer.py
├── schemas/
│   ├── synthetic_schema.json    # Column types & constraints for synthetic splits
│   └── measured_schema.json     # Array & CSV schema for measured sequences
├── synthetic/
│   ├── o9_control_train.csv.gz  # 46,065 rows (261 meshes)
│   ├── o9_strong_h_train.csv.gz # 46,065 rows (Strong+H geometric stress)
│   ├── o9_val.csv.gz            # 19,330 rows (56 disjoint meshes)
│   ├── o9_test_original.csv.gz  #  9,670 rows (58 disjoint meshes)
│   ├── o9_test_adapted.csv.gz   #  9,670 rows (58 disjoint meshes)
│   ├── o9_features.npz          # Fast-load NumPy arrays for all 5 splits
│   └── splits_summary.json      # Split accounting & disjointness verification
├── measured/
│   ├── sensors.json             # TI AWR2243-2X-CAS-EVM specs & frame definitions
│   ├── ontology.json            # 5-class classifier ontology + outside_box background class
│   ├── sequences.json           # 14-sequence summary, object counts & return totals
│   ├── objects_manifest.csv     # Unified 456-object benchmark table
│   └── sequences/
│       └── seq_01_single_01/    # ... through seq_14_dual_04
│           ├── crops_box25.npz      # Exclusive in-box radar returns + O9 descriptors
│           ├── crops_surface25.npz  # Surface25 sensitivity-crop radar returns
│           ├── outside_box25.npz    # All out-of-box / unused background radar returns
│           ├── trajectory.npz       # Exact 4x4 radar poses & replay pose indices
│           ├── trajectory.csv       # Human-readable 6-DoF radar trajectory
│           └── sequence_meta.json   # Per-sequence metadata & counts
└── devkit/
    ├── loader.py                # Standalone NumPy-only loader & causal replay engine
    ├── demo_viewer.py           # Interactive & headless BEV/3D scene + replay demo viewer
    ├── verify_release.py        # End-to-end SHA-256, leakage, outside_box & paper-parity verifier
    └── requirements.txt         # Minimal dependencies (numpy, matplotlib for viewer)
```

---

## 5. Quickstart (Python)

```python
from pathlib import Path
from devkit.loader import (
    load_synthetic_npz,
    load_sequence,
    replay_sequence_box25,
)

root = Path(".")

# 1. Load synthetic O9 training & validation matrices (46,065 x 9)
synth = load_synthetic_npz(root)
X_train, y_train = synth["o9_strong_h_train_X"], synth["o9_strong_h_train_y"]

# 2. Load a measured sequence WITH both labeled crops and outside_box background points
seq = load_sequence(root, "seq_01_single_01", method="box25", include_outside_box=True)
print("In-box returns:", len(seq["crops"]["return_world_xyz"]))
print("Outside-box (unused) returns:", len(seq["outside_box"]["return_world_xyz"]))

# 3. Run exact causal W = 3.0 s sliding-window replay
replayed = replay_sequence_box25(seq, window_s=3.0, min_points=8)
for obj in replayed[:3]:
    print(obj["instance_id"], obj["label"], "valid W=3s windows:", len(obj["steps"]))
```

### Verify Archive Integrity & Launch Demo Viewer

```bash
python devkit/verify_release.py
python devkit/demo_viewer.py --seq seq_01_single_01 --show
```

---

## 6. Benchmark Reference Results (IRS 2027 Paper)

- **Measured Objects:** `352` cars (`277` first-visit supported at `W=3 s`, `337` all-visit supported), `77` columns (`34` supported), `27` walls (`22` supported), plus `2,465,798` `outside_box` background returns.
- **Primary 5-Seed Result (`W=3 s` Box First-Visit Consensus):**
  - Augmented Laya O9 (`Strong+H`): `69.8 ± 3.6%` overall car recall (`88.7 ± 4.5%` supported), `96.8%` 6-sequence car precision (`2.0 ± 0.7` FP).
  - Random Forest (`Control`): `68.5 ± 0.5%` overall car recall (`87.1 ± 0.6%` supported), `100.0%` 6-sequence car precision (`0.0 ± 0.0` FP).
  - MLP (`Strong+H`): `55.6 ± 5.5%` overall car recall (`70.6 ± 6.9%` supported), `99.3%` 6-sequence car precision (`0.4 ± 0.5` FP).

---

## 7. License & Citation

- **Data (`synthetic/`, `measured/`):** Creative Commons Attribution 4.0 International (**CC-BY-4.0**).
- **Code (`devkit/`):** **MIT License**.
- See [CITATION.cff](CITATION.cff) and [DATASHEET.md](DATASHEET.md) for full provenance, limitations, and citation details.
