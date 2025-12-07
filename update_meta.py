#!/usr/bin/env python3
"""
Update LeRobot dataset meta files after downsampling.
Reads actual frame counts from parquet files instead of estimating.

Usage:
    python update_meta.py --data-dir /path/to/dataset --target-hz 10
"""

import json
from pathlib import Path
import argparse

import pyarrow.parquet as pq


def get_parquet_stats(data_dir: Path, chunk: int = 0) -> dict:
    """
    Read actual statistics from parquet files.
    Episode index is extracted from filename (e.g., episode_000087.parquet -> 87)
    
    Returns:
        dict with:
            - total_frames: int
            - total_episodes: int  
            - episode_frames: dict[episode_index -> num_frames]
    """
    chunk_name = f"chunk-{chunk:03d}"
    pq_path = data_dir / "data" / chunk_name
    
    if not pq_path.exists():
        raise FileNotFoundError(f"Parquet directory not found: {pq_path}")
    
    episode_frames = {}
    total_frames = 0
    
    parquet_files = sorted(pq_path.glob("episode_*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found in {pq_path}")
    
    for pq_file in parquet_files:
        # 从文件名提取 episode_index: episode_000087.parquet -> 87
        filename = pq_file.stem  # episode_000087
        ep_idx = int(filename.split("_")[1])  # 87
        
        table = pq.read_table(pq_file)
        num_rows = table.num_rows
        
        total_frames += num_rows
        episode_frames[ep_idx] = num_rows
    
    return {
        "total_frames": total_frames,
        "total_episodes": len(episode_frames),
        "episode_frames": episode_frames,
    }


def update_meta(data_dir: Path, target_hz: int, chunk: int = 0):
    """Update meta files in data_dir/meta/ based on actual parquet data."""
    
    meta_dir = data_dir / "meta"
    info_path = meta_dir / "info.json"
    episodes_json_path = meta_dir / "episodes.json"
    episodes_jsonl_path = meta_dir / "episodes.jsonl"
    episodes_stats_path = meta_dir / "episodes_stats.json"

    # 从 parquet 读取实际统计数据
    print("[1] Reading parquet statistics...")
    pq_stats = get_parquet_stats(data_dir, chunk)
    print(f"    Total frames: {pq_stats['total_frames']}")
    print(f"    Total episodes: {pq_stats['total_episodes']}")

    # ========== 更新 info.json ==========
    print("\n[2] Updating info.json...")
    if not info_path.exists():
        raise FileNotFoundError(f"Cannot find {info_path}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    
    # 备份
    backup_path = info_path.with_name("info.json.bak")
    backup_path.write_text(json.dumps(info, indent=2), encoding="utf-8")

    # 更新字段
    old_fps = info.get('fps')
    old_total_frames = info.get('total_frames')
    old_total_episodes = info.get('total_episodes')
    
    info['fps'] = target_hz
    info['total_frames'] = pq_stats['total_frames']
    info['total_episodes'] = pq_stats['total_episodes']

    # 更新每个 video feature 的 fps
    for feat_name, feat in info.get('features', {}).items():
        if isinstance(feat, dict):
            info_block = feat.get('info')
            if isinstance(info_block, dict) and 'video.fps' in info_block:
                info_block['video.fps'] = target_hz

    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"    fps: {old_fps} -> {target_hz}")
    print(f"    total_frames: {old_total_frames} -> {pq_stats['total_frames']}")
    print(f"    total_episodes: {old_total_episodes} -> {pq_stats['total_episodes']}")

    # ========== 更新 episodes.json ==========
    if episodes_json_path.exists():
        print("\n[3] Updating episodes.json...")
        episodes = json.loads(episodes_json_path.read_text(encoding="utf-8"))
        
        # 备份
        backup_path = episodes_json_path.with_name("episodes.json.bak")
        backup_path.write_text(json.dumps(episodes, indent=2), encoding="utf-8")
        
        updated_count = 0
        valid_episodes = []
        
        for ep in episodes:
            ep_idx = ep.get("episode_index")
            
            # 只保留 parquet 中存在的 episode
            if ep_idx not in pq_stats["episode_frames"]:
                continue
            
            # 从 parquet 获取实际帧数
            actual_frames = pq_stats["episode_frames"][ep_idx]
            
            ep["num_frames"] = actual_frames
            if "duration" in ep or actual_frames > 0:
                ep["duration"] = round(actual_frames / target_hz, 6)
            if "end_timestamp" in ep or actual_frames > 0:
                ep["end_timestamp"] = round((actual_frames - 1) / target_hz, 6)
            
            valid_episodes.append(ep)
            updated_count += 1
        
        episodes_json_path.write_text(json.dumps(valid_episodes, indent=2), encoding="utf-8")
        print(f"    Updated {updated_count} episodes")
        if len(episodes) != len(valid_episodes):
            print(f"    Removed {len(episodes) - len(valid_episodes)} invalid episodes")

    # ========== 更新 episodes.jsonl ==========
    if episodes_jsonl_path.exists():
        print("\n[4] Updating episodes.jsonl...")
        
        # 读取 jsonl
        episodes = []
        with open(episodes_jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    episodes.append(json.loads(line))
        
        # 备份
        backup_path = episodes_jsonl_path.with_name("episodes.jsonl.bak")
        with open(backup_path, "w", encoding="utf-8") as f:
            for ep in episodes:
                f.write(json.dumps(ep) + "\n")
        
        updated_count = 0
        valid_episodes = []
        
        for ep in episodes:
            ep_idx = ep.get("episode_index")
            
            # 只保留 parquet 中存在的 episode
            if ep_idx not in pq_stats["episode_frames"]:
                continue
            
            # 从 parquet 获取实际帧数，只更新 length 字段
            actual_frames = pq_stats["episode_frames"][ep_idx]
            ep["length"] = actual_frames
            
            valid_episodes.append(ep)
            updated_count += 1
        
        # 写回 jsonl
        with open(episodes_jsonl_path, "w", encoding="utf-8") as f:
            for ep in valid_episodes:
                f.write(json.dumps(ep) + "\n")
        
        print(f"    Updated {updated_count} episodes")
        if len(episodes) != len(valid_episodes):
            print(f"    Removed {len(episodes) - len(valid_episodes)} invalid episodes")

    # ========== 更新 episodes_stats.json ==========
    if episodes_stats_path.exists():
        print("\n[5] Updating episodes_stats.json...")
        stats = json.loads(episodes_stats_path.read_text(encoding="utf-8"))
        
        # 备份
        backup_path = episodes_stats_path.with_name("episodes_stats.json.bak")
        backup_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        
        # 更新统计信息（如果有的话）
        if "total_frames" in stats:
            stats["total_frames"] = pq_stats["total_frames"]
        if "total_episodes" in stats:
            stats["total_episodes"] = pq_stats["total_episodes"]
        
        episodes_stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(f"    Updated (you may need to recompute aggregates)")

    print("\n" + "=" * 50)
    print("UPDATE COMPLETE")
    print("=" * 50)
    print(f"Dataset: {data_dir}")
    print(f"FPS: {target_hz}")
    print(f"Total frames: {pq_stats['total_frames']}")
    print(f"Total episodes: {pq_stats['total_episodes']}")


def main():
    parser = argparse.ArgumentParser(
        description="Update LeRobot dataset meta files after downsampling (reads actual data from parquet)"
    )
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Dataset root directory (contains meta/ and data/ folders)")
    parser.add_argument("--target-hz", type=int, default=10,
                        help="Target frame rate (default: 10)")
    parser.add_argument("--chunk", type=int, default=0,
                        help="Chunk id to read from (default: 0)")
    args = parser.parse_args()

    if not args.data_dir.is_dir():
        raise ValueError(f"Data directory does not exist: {args.data_dir}")

    update_meta(args.data_dir, args.target_hz, args.chunk)


if __name__ == "__main__":
    main()