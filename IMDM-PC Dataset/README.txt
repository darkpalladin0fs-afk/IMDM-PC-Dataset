IMDM-PC Public Dataset
================================

This folder accompanies the paper:

  IMDM-PC: Incremental Multi-Scale Decomposition-Mixing with Physics
  Consistency for LLM-Based ADS-B Trajectory Anomaly Detection

It provides ADS-B attack-dataset format description, public sample
inputs, and scripts for sample export, attack visualization, and
demo attack-data generation.

Release scope
-------------
- This release contains sample input files and generation/utility scripts.
- Trajectory metadata in sample files is anonymized.

Directory structure
-------------------
scripts/
  · export_h5_subset.py             — Extract the first N trajectories from a
                                       full HDF5 file to produce a smaller sample
  · visualize_individual_attacks.py — Synthesize illustrative figures for the
                                       nine attack patterns
  · generate_demo_attack_dataset.py — Generate demo attacked datasets with
                                       configurable ratio / subtype / strength

raw_data_partial/
  · sample_binary_a1_first25.h5
  · sample_binary_a2_first25.h5
  · sample_multiclass_first25.h5

Dataset files (full version, released separately)
-------------------------------------------------
- binary_dataset_normal_vs_a1.h5  — Normal vs A1 (trajectory-modification attacks)
- binary_dataset_normal_vs_a2.h5  — Normal vs A2 (message-modification attacks)
- multiclass_dataset.h5           — Multi-class dataset

Data organization
-----------------
Each trajectory is stored as an independent HDF5 Group.

Per-trajectory structure:
  <track_key>/points
    fields: latitude, longitude, altitude, velocity, heading, timestamp, is_attacked
  <track_key>/trajectory_meta
    metadata group (anonymized in public sample files)

Nine attack patterns
-------------------------------------------------
A1 — Trajectory-modification attacks:
  1.1  Latitude Random Perturbation Attack
  1.2  Latitude Linear Drift Attack
  1.3  Position Random Perturbation Attack
  1.4  Position Linear Drift Attack
  1.5  Velocity-Altitude Random Perturbation Attack
  1.6  Velocity-Altitude Linear Drift Attack

A2 — Message-modification attacks:
  2.1  Message Random Spike Injection Attack
  2.2  Message Maximum Value Flip Attack
  2.3  Message Fixed Jump Attack

Input features used by model (D = 7)
------------------------------------
delta_lon, delta_lat, delta_altitude, sin_heading, cos_heading, speed,
vertical_speed

Data split used in paper setting
--------------------------------
Training / Validation / Test = 65% / 20% / 15% (chronological split)

Usage
-----
1) Export a smaller sample
  python scripts/export_h5_subset.py \
      --src /path/to/binary_dataset_normal_vs_a1.h5 \
      --dst sample_a1_first20.h5 --n 20

2) Generate attack-pattern figures
  python scripts/visualize_individual_attacks.py

3) Generate demo attacked dataset (multiclass)
  python scripts/generate_demo_attack_dataset.py \
      --src /path/to/source_normal_tracks.h5 \
      --dst demo_multiclass_generated.h5 \
      --mode multiclass \
      --attack-ratio 0.40 \
      --attack-types all \
      --seed 42

4) Generate demo attacked dataset (binary, A1 family)
  python scripts/generate_demo_attack_dataset.py \
      --src /path/to/source_normal_tracks.h5 \
      --dst demo_binary_a1_generated.h5 \
      --mode binary --binary-family a1 \
      --attack-ratio 0.20 \
      --attack-types a1 \
      --seed 42

5) Subtype constraints + weights example
  python scripts/generate_demo_attack_dataset.py \
      --src /path/to/source_normal_tracks.h5 \
      --dst demo_custom_generated.h5 \
      --mode multiclass \
      --attack-ratio 0.35 \
      --attack-types 1.2,1.5,2.1,2.2 \
      --type-weights 1.2=1,1.5=1,2.1=2,2.2=2 \
      --segment-ratio 0.20 \
      --segment-position middle \
      --strength 0.50 \
      --spike-count 2 \
      --flip-quantile 0.995 \
      --fixed-jump-ratio 0.08 \
      --seed 42
