#!/usr/bin/env python3
"""
Batch downsample videos to target FPS.

Usage:
    python downsample_video.py --data-dir /path/to/dataset --target-hz 10
"""

import argparse
import subprocess
import shutil
from pathlib import Path
import json
from tqdm import tqdm

CAM_KEYS = [
    "observation.images.chest_rgb",
    "observation.images.right_wrist_rgb",
    # "observation.images.left_wrist_rgb",
    # "observation.images.head_left_rgb",
    # "observation.images.head_right_rgb",
    # "observation.images.chest_depth",
]
VIDEO_PATH_TPL = "videos/chunk-{chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def load_info(data_dir: Path):
    """Load meta/info.json from dataset directory."""
    info_path = data_dir / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Cannot find meta/info.json at {info_path}")
    return json.loads(info_path.read_text(encoding="utf-8"))


def downsample_video(src: Path, dst: Path, fps: int, overwrite: bool = True):
    """Downsample a single video file using ffmpeg."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y" if overwrite else "-n",
        "-i", str(src),
        "-vf", f"fps={fps}:round=up:eof_action=round,setpts=PTS-STARTPTS",
        "-an",
        "-c:v", "libx264",
        "-crf", "0",            # lossless
        "-preset", "slow",
        "-pix_fmt", "yuv420p",
        str(dst)
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def backup_videos(data_dir: Path, chunk: int, episode_indices: list, cam_keys: list):
    """Backup original videos to video_bak directory."""
    bak_dir = data_dir / "video_bak"
    backed_up = 0
    
    for ep in episode_indices:
        for cam_key in cam_keys:
            src_rel = VIDEO_PATH_TPL.format(chunk=chunk, video_key=cam_key, episode_index=ep)
            src = data_dir / src_rel
            if not src.is_file():
                continue
            
            dst = bak_dir / src_rel
            if dst.exists():
                continue
            
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            backed_up += 1
    
    return backed_up


def main():
    parser = argparse.ArgumentParser(description="Batch downsample videos to target FPS")
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Dataset root directory (contains meta/, videos/ ...)")
    parser.add_argument("--chunk", type=int, default=0,
                        help="Chunk id (matches videos/chunk-XXX)")
    parser.add_argument("--target-hz", type=int, default=10,
                        help="Target frame rate (default: 10)")
    parser.add_argument("--total-episodes", type=int, default=None,
                        help="Total episode count (optional, reads from meta/info.json if not provided)")
    parser.add_argument("--start-ep", type=int, default=0,
                        help="Start episode index (default: 0)")
    parser.add_argument("--end-ep", type=int, default=None,
                        help="End episode index (exclusive, default: total_episodes)")
    parser.add_argument("--no-backup", action="store_true",
                        help="Skip backup of original files")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print actions without executing")
    args = parser.parse_args()

    data_dir = args.data_dir
    if not data_dir.is_dir():
        raise ValueError(f"Data directory does not exist: {data_dir}")

    # 获取 episode 数量
    if args.total_episodes is None:
        info = load_info(data_dir)
        total_episodes = int(info.get("total_episodes"))
    else:
        total_episodes = args.total_episodes

    start = args.start_ep
    end = args.end_ep if args.end_ep is not None else total_episodes
    episode_indices = list(range(start, end))

    print(f"[INFO] Processing episodes {start} to {end-1} (total: {len(episode_indices)})")
    print(f"[INFO] Target FPS: {args.target_hz}")

    # 备份原始视频到 video_bak
    if not args.no_backup and not args.dry_run:
        print(f"[INFO] Backing up original videos to {data_dir / 'video_bak'}")
        backed_up = backup_videos(data_dir, args.chunk, episode_indices, CAM_KEYS)
        print(f"[INFO] Backed up {backed_up} video files")

    # 创建临时输出目录
    temp_dir = data_dir / "videos_temp"

    # 处理所有视频
    for ep in tqdm(episode_indices, desc="Episodes", unit="ep"):
        for cam_key in CAM_KEYS:
            src_rel = VIDEO_PATH_TPL.format(chunk=args.chunk, video_key=cam_key, episode_index=ep)
            src = data_dir / src_rel
            
            if not src.is_file():
                if args.dry_run:
                    print(f"[WARN] Missing source: {src} (skip)")
                continue

            # 输出到临时目录
            dst = temp_dir / src_rel

            if args.dry_run:
                print(f"[DRY-RUN] {src} -> {dst}")
                continue

            try:
                downsample_video(src, dst, args.target_hz)
            except subprocess.CalledProcessError as e:
                print(f"[ERROR] ffmpeg failed for {src}: {e}")

    if args.dry_run:
        print("[DRY-RUN] Complete (no files modified)")
        return

    # 替换原视频：将临时目录中的文件移动到原位置
    print("[INFO] Replacing original videos with downsampled versions...")
    for ep in episode_indices:
        for cam_key in CAM_KEYS:
            src_rel = VIDEO_PATH_TPL.format(chunk=args.chunk, video_key=cam_key, episode_index=ep)
            temp_file = temp_dir / src_rel
            orig_file = data_dir / src_rel
            
            if temp_file.is_file():
                orig_file.unlink(missing_ok=True)
                shutil.move(str(temp_file), orig_file)

    # 清理临时目录
    if temp_dir.exists():
        shutil.rmtree(temp_dir)

    print(f"[INFO] Downsampling complete. Videos updated in {data_dir / 'videos'}")
    if not args.no_backup:
        print(f"[INFO] Original files backed up to {data_dir / 'video_bak'}")


if __name__ == "__main__":
    main()