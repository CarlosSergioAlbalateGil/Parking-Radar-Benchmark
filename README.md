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

## 1. Overview

This benchmark enables exact, zero-dependency reproduction of synthetic-to-measured sequential radar crop classification using **purely 3D spatial geometry (XYZ)** without measured radar training data:

- **Synthetic Training/Validation/Test Corpus (`synthetic/`):**
  - Nine geometric descriptors (**O9**) extracted from first-hit raycasting of 375 disjoint 3D meshes across 5 classes (`car`, `person`, `motorcycle`, `column`, `wall`).
  - Both **O9 Control** (`46,065` rows) and **O9 Strong+H** (`46,065` rows; 10% car/wall geometric stress perturbation + `1.10x` vertical car scaling), plus mesh-disjoint validation (`19,330` rows, `56` meshes) and original/adapted test splits (`9,670 / 9,670` rows, `58` meshes).
  - Third-party `.obj`/`.blend` source meshes are intentionally omitted; only derived numerical geometric features and content hashes are distributed.
- **Measured Underground-Parking Sequential Archive (`measured/`):**
  - **14 sequences** (`10` single-cascade + `4` dual-cascade, TI AWR2243-2X-CAS-EVM) containing **456 localized objects**: **352 candidate cars**, **77 columns**, and **27 walls**.
  - Six sequences (`seq_01_single_01..02`, `seq_11_dual_01..14`) carry reviewed three-class LiDAR instance references (`78` cars, `77` columns, `27` walls); eight sequences (`seq_03_single_03..10`) carry historical-join car-only candidates (`274` cars).
  - Every sequence provides compressed per-return radar crops (`crops_box25.npz` and `crops_surface25.npz`) with world XYZ coordinates, return row indices, pose IDs, observation counts, and **anonymized relative timestamps** (`t_rel_s >= 0.0`), alongside deduplicated radar trajectories (`trajectory.npz` and `trajectory.csv`) for bit-exact causal sliding-window replay (`W = 1, 2, 3, 5 s`).

---

## 2. Repository Structure

```text
irs2027_parking_radar_benchmark_v1/
├── README.md                    # Benchmark overview & quickstart
├── DATASHEET.md                 # Gebru et al. (2021) 7-section Datasheet for Datasets
├── LICENSE                      # CC-BY-4.0 (data) + MIT (devkit code)
├── CITATION.cff                 # Machine-readable citation metadata
├── metadata.json                # Global FAIR / DataCite metadata
├── croissant.json               # MLCommons Croissant v1.0 JSON-LD
├── SHA256SUMS.txt               # Cryptographic integrity manifest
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
│   ├── ontology.json            # 5-class classifier ontology & measured coverage
│   ├── sequences.json           # 14-sequence summary & support counts
│   ├── objects_manifest.csv     # Unified 456-object benchmark table
│   └── sequences/
│       └── seq_01_single_01/    # ... through seq_14_dual_04
│           ├── crops_box25.npz
│           ├── crops_surface25.npz
│           ├── trajectory.npz
│           ├── trajectory.csv
│           └── sequence_meta.json
└── devkit/
    ├── loader.py                # Standalone NumPy-only loader & causal replay engine
    ├── verify_release.py        # End-to-end SHA-256, leakage & paper-parity verifier
    └── requirements.txt         # numpy>=1.24
```

---

## 3. Quickstart

Requires only Python 3.10+ and NumPy (`pip install -r devkit/requirements.txt`).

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
X_val, y_val = synth["o9_val_X"], synth["o9_val_y"]

# 2. Load one measured sequence and run exact causal W = 3.0 s replay
seq = load_sequence(root, "seq_01_single_01", method="box25")
replayed = replay_sequence_box25(seq, window_s=3.0, min_points=8)
for obj in replayed[:3]:
    print(obj["instance_id"], obj["label"], "valid W=3s windows:", len(obj["steps"]))
```

### Verify Archive Integrity & Paper Parity

```bash
python devkit/verify_release.py
```

This checks all SHA-256 digests in `SHA256SUMS.txt`, scans for path/date leakage, verifies synthetic mesh disjointness (`261 / 56 / 58`), and runs standalone causal sliding-window replay across all 14 sequences to confirm exact support counts (`277 / 352` first-visit supported cars, `34 / 77` columns, `22 / 27` walls at `W = 3 s`; `146, 250, 277, 300` cars across `W = 1, 2, 3, 5 s`).

---

## 4. Benchmark Summary (Paper Reference Numbers)

- **Measured Objects:** `352` cars (`277` first-visit supported at `W=3 s`, `337` all-visit supported), `77` columns (`34` supported), `27` walls (`22` supported).
- **Primary 5-Seed Result (`W=3 s` Box First-Visit Consensus):**
  - Augmented Laya O9 (`Strong+H`): `69.8 ± 3.6%` overall car recall (`88.7 ± 4.5%` supported), `96.8%` 6-sequence car precision (`2.0 ± 0.7` FP).
  - Random Forest (`Control`): `68.5 ± 0.5%` overall car recall (`87.1 ± 0.6%` supported), `100.0%` 6-sequence car precision (`0.0 ± 0.0` FP).
  - MLP (`Strong+H`): `55.6 ± 5.5%` overall car recall (`70.6 ± 6.9%` supported), `99.3%` 6-sequence car precision (`0.4 ± 0.5` FP).

---

## 5. License & Citation

- **Data (`synthetic/`, `measured/`):** Creative Commons Attribution 4.0 International (**CC-BY-4.0**).
- **Code (`devkit/`):** **MIT License**.
- See [CITATION.cff](CITATION.cff) and [DATASHEET.md](DATASHEET.md) for full provenance, limitations, and citation details.
