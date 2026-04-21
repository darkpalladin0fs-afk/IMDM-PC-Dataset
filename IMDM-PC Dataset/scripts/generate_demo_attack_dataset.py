#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate demo ADS-B attacked dataset aligned with IMDM-PC paper attack taxonomy.

Features:
1) Supports 9 representative attack subtypes (1.1~1.6, 2.1~2.3).
2) Supports controllable attack ratio and selectable attack subtypes.
3) Supports multiclass/binary-style generation from a source HDF5 file.
4) Writes trajectory-level metadata and point-level is_attacked mask.

Expected source HDF5 structure (per trajectory group):
  <track_key>/points           structured array with common fields:
                               latitude, longitude, altitude, velocity, heading, timestamp
                               (is_attacked optional)
  <track_key>/trajectory_meta  optional group

Example:
  python scripts/generate_demo_attack_dataset.py \
    --src raw_data_partial/sample_binary_a1_first25.h5 \
    --dst raw_data_partial/demo_multiclass_generated.h5 \
    --mode multiclass \
    --attack-ratio 0.4 \
    --attack-types 1.1,1.2,1.3,1.4,1.5,1.6,2.1,2.2,2.3 \
    --seed 42
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, Iterable, List, Sequence, Tuple

import h5py
import numpy as np


SCRIPT_VERSION = "0.1.0-demo"

SUBTYPE_TO_NAME = {
    1.1: "Latitude Random Perturbation Attack",
    1.2: "Latitude Linear Drift Attack",
    1.3: "Position Random Perturbation Attack",
    1.4: "Position Linear Drift Attack",
    1.5: "Velocity-Altitude Random Perturbation Attack",
    1.6: "Velocity-Altitude Linear Drift Attack",
    2.1: "Message Random Spike Injection Attack",
    2.2: "Message Maximum Value Flip Attack",
    2.3: "Message Fixed Jump Attack",
}

SUBTYPE_TO_FAMILY = {
    1.1: 1,
    1.2: 1,
    1.3: 1,
    1.4: 1,
    1.5: 1,
    1.6: 1,
    2.1: 2,
    2.2: 2,
    2.3: 2,
}

FAMILY_ALIAS = {
    "a1": [1.1, 1.2, 1.3, 1.4, 1.5, 1.6],
    "a2": [2.1, 2.2, 2.3],
    "all": sorted(SUBTYPE_TO_NAME.keys()),
}


@dataclass
class AttackConfig:
    segment_ratio: float
    segment_position: str
    strength: float
    spike_count: int
    flip_quantile: float
    fixed_jump_ratio: float


def file_sha256(path: str, block_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(block_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def ensure_parent(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def parse_attack_types(spec: str) -> List[float]:
    spec = spec.strip().lower()
    if spec in FAMILY_ALIAS:
        return list(FAMILY_ALIAS[spec])

    values: List[float] = []
    for token in spec.split(","):
        token = token.strip().lower()
        if not token:
            continue
        if token in FAMILY_ALIAS:
            values.extend(FAMILY_ALIAS[token])
            continue
        try:
            subtype = round(float(token), 1)
        except ValueError as e:
            raise ValueError(f"Invalid attack subtype token: {token}") from e
        if subtype not in SUBTYPE_TO_NAME:
            raise ValueError(f"Unsupported attack subtype: {subtype}")
        values.append(subtype)
    values = sorted(set(values))
    if not values:
        raise ValueError("No valid attack subtype selected.")
    return values


def parse_type_weights(spec: str, selected_subtypes: Sequence[float]) -> np.ndarray:
    if not spec.strip():
        return np.ones(len(selected_subtypes), dtype=float)

    weight_map: Dict[float, float] = {}
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if "=" not in token:
            raise ValueError(f"Invalid --type-weights token (expect k=v): {token}")
        k, v = token.split("=", 1)
        subtype = round(float(k.strip()), 1)
        weight = float(v.strip())
        if subtype not in SUBTYPE_TO_NAME:
            raise ValueError(f"Unsupported subtype in --type-weights: {subtype}")
        if weight < 0:
            raise ValueError("Weights must be non-negative")
        weight_map[subtype] = weight

    weights = np.array([weight_map.get(st, 0.0) for st in selected_subtypes], dtype=float)
    if float(weights.sum()) <= 0:
        raise ValueError("All subtype weights are zero after filtering selected attack types")
    return weights


def get_segment(n_points: int, ratio: float, position: str, rng: np.random.Generator) -> Tuple[int, int]:
    seg_len = max(2, int(round(n_points * ratio)))
    seg_len = min(seg_len, n_points)
    if n_points - seg_len <= 0:
        return 0, n_points
    if position == "middle":
        start = (n_points - seg_len) // 2
    else:
        start = int(rng.integers(0, n_points - seg_len + 1))
    end = start + seg_len
    return start, end


def field_range(values: np.ndarray) -> float:
    v = values.astype(np.float64)
    finite = v[np.isfinite(v)]
    if finite.size == 0:
        return 1.0
    r = float(np.max(finite) - np.min(finite))
    return r if r > 1e-9 else max(abs(float(np.mean(finite))), 1.0)


def with_is_attacked(points: np.ndarray) -> np.ndarray:
    names = points.dtype.names or ()
    if "is_attacked" in names:
        out = points.copy()
        out["is_attacked"] = 0
        return out

    new_dtype = np.dtype(list(points.dtype.descr) + [("is_attacked", "i1")])
    out = np.empty(points.shape, dtype=new_dtype)
    for n in names:
        out[n] = points[n]
    out["is_attacked"] = 0
    return out


def apply_subtype_attack(
    points: np.ndarray,
    subtype: float,
    cfg: AttackConfig,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, str]]:
    out = with_is_attacked(points)
    n = len(out)
    start, end = get_segment(n, cfg.segment_ratio, cfg.segment_position, rng)
    mask = np.zeros(n, dtype=np.int8)

    def random_noise(arr: np.ndarray, ratio: float) -> np.ndarray:
        return rng.normal(0.0, ratio * field_range(arr), size=(end - start,))

    def linear_drift(arr: np.ndarray, ratio: float) -> np.ndarray:
        amp = ratio * field_range(arr)
        return np.linspace(0.0, amp, end - start, dtype=np.float64)

    details: Dict[str, str] = {"attack_start": str(start), "attack_end": str(end)}

    if subtype == 1.1:
        out["latitude"][start:end] += random_noise(out["latitude"], cfg.strength)
        mask[start:end] = 1
        details["fields"] = "latitude"
    elif subtype == 1.2:
        out["latitude"][start:end] += linear_drift(out["latitude"], cfg.strength)
        mask[start:end] = 1
        details["fields"] = "latitude"
    elif subtype == 1.3:
        for f in ("latitude", "longitude", "altitude"):
            out[f][start:end] += random_noise(out[f], cfg.strength)
        mask[start:end] = 1
        details["fields"] = "latitude,longitude,altitude"
    elif subtype == 1.4:
        for f in ("latitude", "longitude", "altitude"):
            out[f][start:end] += linear_drift(out[f], cfg.strength)
        mask[start:end] = 1
        details["fields"] = "latitude,longitude,altitude"
    elif subtype == 1.5:
        for f in ("velocity", "altitude"):
            out[f][start:end] += random_noise(out[f], cfg.strength)
        mask[start:end] = 1
        details["fields"] = "velocity,altitude"
    elif subtype == 1.6:
        for f in ("velocity", "altitude"):
            out[f][start:end] += linear_drift(out[f], cfg.strength)
        mask[start:end] = 1
        details["fields"] = "velocity,altitude"
    elif subtype == 2.1:
        spike_count = max(1, min(cfg.spike_count, end - start))
        spike_idx = rng.choice(np.arange(start, end), size=spike_count, replace=False)
        for idx in spike_idx:
            target_field = "velocity" if rng.random() < 0.5 else "altitude"
            out[target_field][idx] += rng.normal(0.0, 2.5 * cfg.strength * field_range(out[target_field]))
            mask[idx] = 1
        details["fields"] = "velocity|altitude"
        details["spike_count"] = str(spike_count)
    elif subtype == 2.2:
        plateau_len = max(2, min(end - start, int(round((end - start) * 0.25))))
        plateau_start = start + max(0, (end - start - plateau_len) // 2)
        plateau_end = plateau_start + plateau_len
        max_val = np.quantile(out["altitude"].astype(np.float64), cfg.flip_quantile)
        out["altitude"][plateau_start:plateau_end] = max_val
        mask[plateau_start:plateau_end] = 1
        details["fields"] = "altitude"
        details["plateau"] = f"{plateau_start}:{plateau_end}"
    elif subtype == 2.3:
        jump_idx = start + max(1, (end - start) // 2)
        jump_mag = cfg.fixed_jump_ratio * field_range(out["altitude"])
        out["altitude"][jump_idx:end] += jump_mag
        mask[jump_idx:end] = 1
        details["fields"] = "altitude"
        details["jump_idx"] = str(jump_idx)
    else:
        raise ValueError(f"Unsupported subtype: {subtype}")

    out["is_attacked"] = mask
    return out, mask, details


def copy_supporting_datasets(src_group: h5py.Group, dst_group: h5py.Group) -> None:
    for key in src_group.keys():
        if key in ("points", "trajectory_meta"):
            continue
        item = src_group[key]
        if isinstance(item, h5py.Dataset):
            dst_group.create_dataset(key, data=item[()])
        elif isinstance(item, h5py.Group):
            sub = dst_group.create_group(key)
            for sk, sv in item.attrs.items():
                sub.attrs[sk] = sv


def choose_subtypes_for_attacked_tracks(
    attacked_count: int,
    selected_subtypes: Sequence[float],
    weights: np.ndarray,
    rng: np.random.Generator,
) -> List[float]:
    p = weights / weights.sum()
    picked = rng.choice(np.array(selected_subtypes), size=attacked_count, replace=True, p=p)
    return [float(x) for x in picked.tolist()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate demo attacked ADS-B dataset (IMDM-PC style)")
    parser.add_argument("--src", required=True, help="Source HDF5 path")
    parser.add_argument("--dst", required=True, help="Output HDF5 path")
    parser.add_argument("--mode", choices=["multiclass", "binary"], default="multiclass")
    parser.add_argument("--binary-family", choices=["a1", "a2"], default="a1",
                        help="Used when --mode=binary")
    parser.add_argument("--attack-ratio", type=float, default=0.2,
                        help="Track-level attacked trajectory ratio (0~1)")
    parser.add_argument("--attack-types", type=str, default="all",
                        help="Selected attack subtypes, e.g. all | a1 | a2 | 1.1,1.2,2.1")
    parser.add_argument("--type-weights", type=str, default="",
                        help="Optional subtype weights, e.g. 1.1=2,1.2=1,2.1=3")
    parser.add_argument("--segment-ratio", type=float, default=0.2)
    parser.add_argument("--segment-position", choices=["middle", "random"], default="middle")
    parser.add_argument("--strength", type=float, default=0.5)
    parser.add_argument("--spike-count", type=int, default=2)
    parser.add_argument("--flip-quantile", type=float, default=0.995)
    parser.add_argument("--fixed-jump-ratio", type=float, default=0.08)
    parser.add_argument("--max-tracks", type=int, default=0,
                        help="0 means all tracks")
    parser.add_argument("--allow-attacked-source", action="store_true",
                        help="If set, source tracks with existing is_attacked=1 can be reused")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not (0.0 <= args.attack_ratio <= 1.0):
        raise ValueError("--attack-ratio must be in [0,1]")
    if not (0.01 <= args.segment_ratio <= 0.9):
        raise ValueError("--segment-ratio must be in [0.01,0.9]")
    if args.spike_count < 1:
        raise ValueError("--spike-count must be >= 1")
    if not (0.5 <= args.flip_quantile < 1.0):
        raise ValueError("--flip-quantile must be in [0.5,1.0)")

    selected_subtypes = parse_attack_types(args.attack_types)
    if args.mode == "binary":
        family_subtypes = set(FAMILY_ALIAS[args.binary_family])
        selected_subtypes = sorted([st for st in selected_subtypes if st in family_subtypes])
        if not selected_subtypes:
            raise ValueError(
                f"Selected attack types do not include family {args.binary_family}. "
                f"Please include one of {sorted(family_subtypes)}"
            )

    subtype_weights = parse_type_weights(args.type_weights, selected_subtypes)
    cfg = AttackConfig(
        segment_ratio=args.segment_ratio,
        segment_position=args.segment_position,
        strength=args.strength,
        spike_count=args.spike_count,
        flip_quantile=args.flip_quantile,
        fixed_jump_ratio=args.fixed_jump_ratio,
    )
    rng = np.random.default_rng(args.seed)

    ensure_parent(args.dst)

    with h5py.File(args.src, "r") as src, h5py.File(args.dst, "w") as dst:
        all_keys = sorted(list(src.keys()))
        if args.max_tracks > 0:
            all_keys = all_keys[:args.max_tracks]

        usable_keys: List[str] = []
        skipped_non_normal = 0
        for k in all_keys:
            grp = src[k]
            if "points" not in grp:
                continue
            pts = grp["points"][:]
            names = pts.dtype.names or ()
            if not args.allow_attacked_source and "is_attacked" in names and np.any(pts["is_attacked"] > 0):
                skipped_non_normal += 1
                continue
            usable_keys.append(k)

        if not usable_keys:
            raise RuntimeError("No usable tracks found in source file.")

        total_tracks = len(usable_keys)
        attacked_count = int(round(total_tracks * args.attack_ratio))
        attacked_count = max(0, min(attacked_count, total_tracks))

        attacked_keys = set(rng.choice(np.array(usable_keys), size=attacked_count, replace=False).tolist())
        attacked_subtypes = choose_subtypes_for_attacked_tracks(
            attacked_count=attacked_count,
            selected_subtypes=selected_subtypes,
            weights=subtype_weights,
            rng=rng,
        )

        attacked_key_to_subtype: Dict[str, float] = {}
        for idx, key in enumerate(sorted(attacked_keys)):
            attacked_key_to_subtype[key] = attacked_subtypes[idx]

        subtype_counter: Dict[float, int] = {st: 0 for st in selected_subtypes}
        family_counter: Dict[int, int] = {0: 0, 1: 0, 2: 0}

        for key in usable_keys:
            src_group = src[key]
            src_points = src_group["points"][:]
            dst_group = dst.create_group(key)
            copy_supporting_datasets(src_group, dst_group)

            if key in attacked_key_to_subtype:
                subtype = attacked_key_to_subtype[key]
                family = SUBTYPE_TO_FAMILY[subtype]
                details: Dict[str, str]

                attacked_points, _, details = apply_subtype_attack(
                    points=src_points,
                    subtype=subtype,
                    cfg=cfg,
                    rng=rng,
                )
                subtype_counter[subtype] = subtype_counter.get(subtype, 0) + 1
                family_counter[family] += 1
            else:
                subtype = 0.0
                family = 0
                attacked_points = with_is_attacked(src_points)
                details = {"attack_start": "-1", "attack_end": "-1"}
                family_counter[0] += 1

            dst_group.create_dataset("points", data=attacked_points, compression="gzip", compression_opts=4)
            meta_group = dst_group.create_group("trajectory_meta")
            meta_group.attrs["attack_type"] = int(family)
            meta_group.attrs["attack_subtype"] = float(subtype)
            meta_group.attrs["attack_name"] = SUBTYPE_TO_NAME.get(subtype, "Normal")
            meta_group.attrs["source_track_key"] = key
            for dk, dv in details.items():
                meta_group.attrs[dk] = dv

        realized_attack_ratio = float(attacked_count / total_tracks)
        selected_str = ",".join([str(x) for x in selected_subtypes])

        dst.attrs["generator_script"] = "scripts/generate_demo_attack_dataset.py"
        dst.attrs["generator_version"] = SCRIPT_VERSION
        dst.attrs["paper_reference"] = "IMDM-PC Section 4.1 attack taxonomy"
        dst.attrs["mode"] = args.mode
        dst.attrs["binary_family"] = args.binary_family
        dst.attrs["selected_attack_types"] = selected_str
        dst.attrs["target_attack_ratio"] = float(args.attack_ratio)
        dst.attrs["realized_attack_ratio"] = realized_attack_ratio
        dst.attrs["seed"] = int(args.seed)
        dst.attrs["segment_ratio"] = float(args.segment_ratio)
        dst.attrs["segment_position"] = args.segment_position
        dst.attrs["strength"] = float(args.strength)
        dst.attrs["spike_count"] = int(args.spike_count)
        dst.attrs["flip_quantile"] = float(args.flip_quantile)
        dst.attrs["fixed_jump_ratio"] = float(args.fixed_jump_ratio)
        dst.attrs["source_sha256"] = file_sha256(args.src)
        dst.attrs["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
        dst.attrs["usable_tracks"] = int(total_tracks)
        dst.attrs["skipped_non_normal_tracks"] = int(skipped_non_normal)
        dst.attrs["attack_family_counts_json"] = json.dumps(family_counter, ensure_ascii=False)
        dst.attrs["attack_subtype_counts_json"] = json.dumps(
            {str(k): int(v) for k, v in sorted(subtype_counter.items())},
            ensure_ascii=False,
        )

    print("=" * 72)
    print("Demo attack dataset generated successfully")
    print(f"src: {args.src}")
    print(f"dst: {args.dst}")
    print(f"mode: {args.mode}")
    print(f"selected attack types: {selected_subtypes}")
    print(f"target attack ratio: {args.attack_ratio:.4f}")
    print(f"realized attack ratio: {realized_attack_ratio:.4f}")
    print("=" * 72)


if __name__ == "__main__":
    main()
