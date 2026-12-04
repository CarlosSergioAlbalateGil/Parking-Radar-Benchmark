# Datasheet for Datasets: IRS 2027 Parking Radar–LiDAR Geometric Classification Benchmark

Following Gebru et al., *"Datasheets for Datasets"*, Communications of the ACM, 64(12), 2021.

---

## 1. Motivation

- **For what purpose was the dataset created?**  
  To benchmark whether purely spatial 3D geometry learned exclusively from synthetic raycast meshes (zero measured radar training data) transfers to retrospective causal sequential classification of LiDAR-localized automotive radar crops in an underground parking garage.
- **Who created the dataset and on behalf of which entity?**  
  Created by Carlos Albalate, Carlos Villena-Jiménez, Saúl Fenollosa, and Narcis Cardona at the Institute of Telecommunications and Multimedia Applications (iTEAM), Universitat Politècnica de València (UPV), Spain.
- **Who funded the creation of the dataset?**  
  Academic research conducted at iTEAM, Universitat Politècnica de València.

---

## 2. Composition

- **What do the instances represent?**  
  Two paired benchmark components:
  1. **Synthetic splits (`synthetic/`):** Individual synthetic radar-like point-cloud observations parameterized by nine geometric descriptors (O9) across 5 object classes (`car`, `person`, `motorcycle`, `column`, `wall`). Total rows: `46,065` train (`Control` and `Strong+H`), `19,330` validation, `9,670` original test, and `9,670` adapted test, derived from `375` mesh-disjoint 3D models (`261` train, `56` val, `58` test).
  2. **Measured sequences (`measured/`):** `14` underground-parking mobile-robot trajectories (`10` single-cascade, `4` dual-cascade) containing `456` LiDAR-localized object crops (`352` candidate cars, `77` columns, `27` walls) with full per-return 3D world coordinates, return row IDs, observation counts, and relative timestamps (`t_rel_s >= 0.0`) synchronized to archived radar poses, plus full-resolution unused/out-of-box background returns (`outside_box25.npz`, `2,465,798` returns labeled `outside_box`) forming a 100% disjoint full-scene partition of every fused radar map.
- **Are there missing data, noise, or known artifacts?**  
  - Two classifier classes (`person`, `motorcycle`) are present in the synthetic corpus and active as 5-way classifier outputs, but **absent** from the measured garage references (`0` measured references).
  - Across all `352` measured candidate cars, `75` cars (`21.3%`) lack at least one valid `W=3 s` window with `>= 8` distinct exclusively assigned returns during their first visit (`277` first-visit supported; `337` all-visit supported).
  - Radar returns exhibit real-world sparsity, range-dependent dispersion, multipath, and occlusion typical of 77 GHz indoor garages. In particular, **the garage ceiling is very noisy**, generating dense overhead clutter and multipath reflections in the upper vertical (`Z`) portion of `outside_box25.npz`.
  - Because `14` trajectories traverse the same physical underground parking facility, physical vehicles and structures may recur across different sequences; instance IDs are scoped per sequence.
- **Does the dataset contain confidential or personally identifiable information (PII)?**  
  No. No RGB camera images, license plates, human faces, or raw calendar recording timestamps are included. All timestamps are shifted to relative seconds starting at `0.0 s` per sequence, and all internal filesystem paths have been removed.

---

## 3. Collection Process

- **How was the measured data acquired?**  
  Recorded on a mobile robotic platform (Summit) navigating an underground parking garage equipped with a synchronized 3D LiDAR and a Texas Instruments **AWR2243-2X-CAS-EVM** 76.0–80.92 GHz automotive cascade radar (`4.00 GHz` effective bandwidth, `6 TX x 8 RX` TDM MIMO 38-position virtual aperture, `~3.0 deg` nominal azimuth resolution, `5.71 Hz` frame rate, `19.2 m` unambiguous range, `±2.42 m/s` unambiguous velocity).
- **How was the synthetic data generated?**  
  Blender first-hit raycasting (`110 deg x 90 deg` FoV, `0.5 deg–1.0 deg` angular steps, `12 m` range cap) over `375` meshes (`50` cars, `100` people, `75` motorcycles, `75` columns, `75` walls) without RF propagation, material response, antenna gain, RCS, Doppler, or multipath simulation.

---

## 4. Preprocessing, Cleaning, and Labeling

- **Cropping & Exclusivity:**  
  Each measured object uses its LiDAR bounding box padded by `0.25 m` per face (`box25`, primary protocol) with **exclusive** radar-point assignment (returns inside overlapping car–wall or car–column boxes are excluded). A surface-proximity sensitivity variant (`surface25`, within `0.25 m` of LiDAR surface points) is also provided.
- **Reference Annotation Tiers:**  
  - `reviewed_3class` (`6` sequences: `seq_01_single_01`, `seq_02_single_02`, `seq_11_dual_01..14`): Reviewed 3-class LiDAR instances (`78` cars, `77` columns, `27` walls) used for car recall, car precision, false-positive counts, and structure recall.
  - `historical_car_only` (`8` sequences: `seq_03_single_03..10`): `274` unreviewed historical-join car-only candidates mapped onto canonical LiDAR car semantics; used for car recall evaluation only (non-car structures are not annotated in these 8 sequences).
- **Synthetic Augmentation (`Strong+H`):**  
  Replaces `921` car and `921` wall training rows (`10%` per class) with multiview clouds perturbed before fusion by Gaussian noise (`sigma_r = 0.40 m`, `sigma_az = 1.1 deg`, `sigma_el = 2.0 deg`) plus `1.10x` vertical car-mesh scaling. These represent uncalibrated geometric stress perturbations rather than calibrated sensor noise.
- **Cleaning Performed for Public Release:**  
  Excluded internal non-benchmark test acquisitions, raw multi-gigabyte duplicate PLYs, internal build audits, third-party `.obj`/`.blend` meshes, local paths, and raw Unix epoch calendar dates.

---

## 5. Uses

- **Recommended Tasks:**  
  1. Synthetic-to-measured domain transfer using geometric point-cloud descriptors.
  2. Causal sliding-window sequential aggregation (`W = 1, 2, 3, 5 s`), lock-on latency benchmarking, and visit-level consensus design.
  3. Ablations on crop exclusivity (`box25` vs. `surface25`) and coordinate re-anchoring stability.
- **Out-of-Scope / Non-Recommended Uses:**  
  - **Not** an end-to-end radar-only 3D object detection benchmark (object localization relies on LiDAR bounding boxes).
  - **Not** suitable for evaluating pedestrian or motorcycle recall on measured data (both classes have zero measured references).
  - **Not** sufficient alone to certify multi-site or outdoor dynamic-traffic generalization (single indoor garage, predominantly parked vehicles).

---

## 6. Distribution

- **Distribution Format:** Compact (~78 MB) self-contained archive using open, dependency-light formats (`.csv.gz`, `.csv`, `.npz`, `.json`) with `SHA256SUMS.txt` and MLCommons Croissant v1.0 (`croissant.json`).
- **License:** Data released under **CC-BY-4.0**; standalone devkit code under **MIT License**.

---

## 7. Maintenance

- **Maintainer:** Carlos Albalate (`csalbgil@iteam.upv.es`), iTEAM, Universitat Politècnica de València.
- **Versioning:** Semantic versioning (`v1.0.0`). Any future revisions to labels, splits, or schemas will increment the minor/major version and publish a new persistent DOI.
