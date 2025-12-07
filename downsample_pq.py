#!/usr/bin/env python3
"""
Downsample parquet files to target FPS.

Usage:
    python downsample_pq.py --data-dir /path/to/dataset --original-hz 30 --target-hz 10
"""

from pathlib import Path
import argparse
import shutil
import pyarrow.parquet as pq
import pyarrow as pa
import numpy as np


def downsample_parquet(input_path: Path, output_path: Path, start_index: int, factor: int = 3):
    """
    Downsample a parquet file by keeping every `factor`-th frame.
    
    Args:
        input_path: Source parquet file
        output_path: Destination parquet file
        start_index: Starting index for the 'index' column (None for 0)
        factor: Keep every factor-th frame (e.g., 3 means keep 1/3 of frames)
    
    Returns:
        Next start index for the following file
    """
    table = pq.read_table(input_path)
    if 'frame_index' not in table.column_names:
        raise RuntimeError(f"Missing frame_index in {input_path}")
    
    frame_indices = table['frame_index'].to_numpy()
    mask = frame_indices % factor == 0
    filtered_table = table.filter(pa.array(mask))

    num_rows = filtered_table.num_rows
    
    # 处理空表情况
    if num_rows == 0:
        print(f"[WARN] Empty table after filtering: {input_path}")
        pq.write_table(filtered_table, output_path)
        return start_index if start_index is not None else 0

    # Update frame_index
    new_frame_index = pa.array(np.arange(num_rows, dtype=np.int64))
    col_frame_index = filtered_table.schema.get_field_index('frame_index')
    filtered_table = filtered_table.set_column(col_frame_index, 'frame_index', new_frame_index)

    # Update index
    if start_index is None:
        start_index = 0
    new_index = pa.array(np.arange(start_index, start_index + num_rows, dtype=np.int64))
    col_index = filtered_table.schema.get_field_index('index')
    filtered_table = filtered_table.set_column(col_index, 'index', new_index)

    pq.write_table(filtered_table, output_path)
    return start_index + num_rows


def main():
    parser = argparse.ArgumentParser(description="Downsample parquet files to target FPS")
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Dataset root directory (contains data/ folder)")
    parser.add_argument("--chunk", type=int, default=0,
                        help="Chunk id (default: 0)")
    parser.add_argument("--original-hz", type=int, default=30,
                        help="Original frame rate (default: 30)")
    parser.add_argument("--target-hz", type=int, default=10,
                        help="Target frame rate (default: 10)")
    parser.add_argument("--no-backup", action="store_true",
                        help="Skip backup of original files")
    args = parser.parse_args()

    data_dir = args.data_dir
    if not data_dir.is_dir():
        raise ValueError(f"Data directory does not exist: {data_dir}")

    # 计算降采样因子
    if args.original_hz % args.target_hz != 0:
        raise ValueError(f"original_hz ({args.original_hz}) must be divisible by target_hz ({args.target_hz})")
    factor = args.original_hz // args.target_hz

    # 路径设置
    chunk_name = f"chunk-{args.chunk:03d}"
    pq_path = data_dir / "data" / chunk_name
    
    if not pq_path.exists():
        raise FileNotFoundError(f"Parquet directory not found: {pq_path}")

    # 备份原始数据到 data_bak
    if not args.no_backup:
        bak_path = data_dir / "data_bak" / chunk_name
        if bak_path.exists():
            print(f"[WARN] Backup already exists: {bak_path}, skipping backup")
        else:
            print(f"[INFO] Backing up {pq_path} -> {bak_path}")
            bak_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(pq_path, bak_path)
            print(f"[INFO] Backup complete")

    # 创建临时输出目录
    temp_output_path = data_dir / "data" / f"{chunk_name}_temp"
    temp_output_path.mkdir(parents=True, exist_ok=True)

    # 处理所有 parquet 文件
    parquet_files = sorted(pq_path.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {pq_path}")

    print(f"[INFO] Processing {len(parquet_files)} parquet files with factor={factor}")
    
    start_index = None
    for path in parquet_files:
        out_file = temp_output_path / path.name
        start_index = downsample_parquet(path, out_file, start_index, factor)
        print(f"[INFO] Processed {path.name}")

    # 替换原目录：删除原文件，移动新文件
    for pq_file in pq_path.glob("*.parquet"):
        pq_file.unlink()
    
    for new_file in temp_output_path.glob("*.parquet"):
        shutil.move(str(new_file), pq_path / new_file.name)
    
    temp_output_path.rmdir()

    print(f"[INFO] Downsampling complete. Output in {pq_path}")
    print(f"[INFO] Original files backed up to {data_dir / 'data_bak' / chunk_name}")


if __name__ == "__main__":
    main()