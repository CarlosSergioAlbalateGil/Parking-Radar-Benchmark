# AI Assistant Quickstart Prompt

Copy and paste the prompt below into **any AI coding assistant** (ChatGPT / Codex, Claude, Gemini, Cursor, GitHub Copilot, Antigravity, etc.) to automatically clone, verify, and visualize the **IRS 2027 Parking Radar–LiDAR Geometric Classification Benchmark**—including both the labeled in-box object crops (`car`, `column`, `wall`) and the unused out-of-box background radar returns (`outside_box`):

---

```text
Clone the IRS 2027 Parking Radar-LiDAR Geometric Classification Benchmark from:
https://github.com/CarlosSergioAlbalateGil/Parking-Radar-Benchmark.git

Once cloned, please do the following steps:
1. Create or use a Python 3.10+ environment and install `numpy` and `matplotlib` (`pip install -r devkit/requirements.txt matplotlib`).
2. Run `python devkit/verify_release.py` to verify all SHA-256 checksums, dataset hygiene, synthetic O9 mesh-disjoint splits (46,065 train / 19,330 val / 9,670 test), and standalone causal W=3 s sequential replay across all 14 sequences (352 cars, 277 first-visit supported; 77 columns; 27 walls; plus 2.47M outside_box background returns).
3. Inspect `README.md`, `measured/sequences.json`, `measured/ontology.json`, and `measured/objects_manifest.csv` and summarize the dataset structure for me.
4. Run `python devkit/demo_viewer.py --seq seq_01_single_01 --show` (or `--save ./demo_out` if running headless) so I can visualize:
   - the full parking scene in BEV and 3D (showing labeled `car`, `wall`, `column` crops together with the unused `outside_box` background radar returns and the robot trajectory),
   - causal W=3 s sliding-window accumulation of a car crop in the radar frame with live O9 geometric descriptors, and
   - the synthetic O9 vs. measured descriptor distribution.
5. Let me know which sequence I should explore next (`seq_01_single_01` through `seq_14_dual_04`) or help me train a baseline classifier on `synthetic/o9_features.npz` and evaluate it on the measured sequences using `devkit/loader.py`.
```
