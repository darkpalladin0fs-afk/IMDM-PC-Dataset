#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从完整攻击 HDF5 数据集中导出前 N 条轨迹，生成体积较小的示例文件，便于公开分发。

用法（在「IMDM-PC公开数据集」目录下）:
  python scripts/export_h5_subset.py --src /path/to/binary_dataset_normal_vs_a1.h5 \\
      --dst raw_data_partial/sample_binary_a1_first20.h5 --n 20
"""

import argparse
import os
import h5py


def copy_group_recursive(src_group, dst_group, name):
    """递归复制 HDF5 group / dataset."""
    item = src_group[name]
    if isinstance(item, h5py.Group):
        g = dst_group.create_group(name)
        for k in item.keys():
            copy_group_recursive(item, g, k)
    else:
        dst_group.create_dataset(name, data=item[:], compression="gzip", compression_opts=4)


def export_subset(src_path: str, dst_path: str, n_tracks: int) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)) or ".", exist_ok=True)
    with h5py.File(src_path, "r") as src, h5py.File(dst_path, "w") as dst:
        keys = sorted(src.keys())[:n_tracks]
        for k in keys:
            copy_group_recursive(src, dst, k)
    print(f"Exported {len(keys)} tracks: {src_path} -> {dst_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="源 .h5 完整路径")
    p.add_argument("--dst", required=True, help="输出 .h5 路径")
    p.add_argument("--n", type=int, default=20, help="导出轨迹条数")
    args = p.parse_args()
    export_subset(args.src, args.dst, args.n)


if __name__ == "__main__":
    main()
