#!/usr/bin/env python3
"""
Multiprocessing script to run demo_video.py on all JRDB scenes.
Each process gets assigned one GPU via CUDA_VISIBLE_DEVICES.
"""

import os
import glob
import multiprocessing as mp
import subprocess
import sys
from typing import List, Tuple
import argparse


def get_all_scene_paths(base_dir: str) -> List[Tuple[str, str]]:
    """
    Get all scene paths from train and test sets.
    Returns list of (split, scene_path) tuples.
    """
    scene_paths = []

    for split in ['train', 'test']:
        pattern = os.path.join(base_dir, split, 'images', 'image_stitched', '*')
        scene_dirs = glob.glob(pattern)
        for scene_dir in sorted(scene_dirs):
            if os.path.isdir(scene_dir):
                scene_name = os.path.basename(scene_dir)
                scene_paths.append((split, scene_dir))

    return scene_paths


def process_scene(args_tuple):
    """
    Process a single scene with demo_video.py
    Args: (gpu_id, split, scene_path, base_args)
    """
    gpu_id, split, scene_path, base_args = args_tuple
    scene_name = os.path.basename(scene_path)

    # Set GPU for this process
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

    # Create output directory
    output_dir = os.path.join(base_args.output_base, f"{scene_name}")
    os.makedirs(output_dir, exist_ok=True)

    # Build command
    cmd = [
        sys.executable,
        'scripts/demo_video.py',
        '--input_video', scene_path,
        '--output_folder', output_dir,
        '--static_camera', str(base_args.static_camera).lower(),
        '--run_viser', 'false',  # Disable viser for batch processing
    ]

    # Add optional visualization flag
    if base_args.visualize_first_frame_kp:
        cmd.append('--visualize_first_frame_kp')

    # Add custom camera parameters if provided
    if base_args.focal_length is not None:
        cmd.extend(['--focal_length', str(base_args.focal_length)])
    if base_args.principal_point is not None:
        cmd.extend(['--principal_point', str(base_args.principal_point)])
    if base_args.camera_intrinsics is not None:
        cmd.extend(['--camera_intrinsics', str(base_args.camera_intrinsics)])
    if base_args.bbox_file is not None:
        cmd.extend(['--bbox_file', base_args.bbox_file])

    print(f"[GPU {gpu_id}] Processing {split}/{scene_name}")
    print(f"[GPU {gpu_id}] Command: {' '.join(cmd)}")

    try:
        # Run the command
        result = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=3600  # 1 hour timeout per scene
        )

        if result.returncode == 0:
            print(f"[GPU {gpu_id}] ✓ Completed {split}/{scene_name}")
            return (split, scene_name, True, "Success")
        else:
            print(f"[GPU {gpu_id}] ✗ Failed {split}/{scene_name}")
            print(f"[GPU {gpu_id}] STDERR: {result.stderr}")
            return (split, scene_name, False, result.stderr)

    except subprocess.TimeoutExpired:
        print(f"[GPU {gpu_id}] ⏰ Timeout {split}/{scene_name}")
        return (split, scene_name, False, "Timeout")
    except Exception as e:
        print(f"[GPU {gpu_id}] 💥 Error {split}/{scene_name}: {e}")
        return (split, scene_name, False, str(e))


def main():
    parser = argparse.ArgumentParser(description="Process all JRDB scenes with PromptHMR")
    parser.add_argument('--data_dir', default='/root/code/human-scene-transformer/human_scene_transformer/hst_jrdb_data',
                       help='Base directory containing train/test splits')
    parser.add_argument('--output_base', default='/root/code/human-scene-transformer/human_scene_transformer/hst_jrdb_data/jrdb_phmr_raw_stitched',
                       help='Base output directory')
    parser.add_argument('--num_gpus', type=int, default=4, help='Number of GPUs to use')
    parser.add_argument('--max_workers', type=int, default=None, help='Max number of parallel processes (default: num_gpus)')
    parser.add_argument('--static_camera', action='store_true', help='Use static camera assumption')
    parser.add_argument('--visualize_first_frame_kp', action='store_true', help='Save keypoint visualization for first frame')

    # Camera parameters
    parser.add_argument('--focal_length', type=float, default=None, help='Custom focal length')
    parser.add_argument('--principal_point', nargs=2, type=float, default=None, help='Custom principal point [cx, cy]')
    parser.add_argument('--camera_intrinsics', nargs=4, type=float, default=None, help='Custom camera intrinsics [fx, fy, cx, cy]')
    parser.add_argument('--bbox_file', type=str, default=None, help='Custom bounding box file')

    # Testing options
    parser.add_argument('--test_run', action='store_true', help='Only process first 2 scenes for testing')
    parser.add_argument('--scene_filter', type=str, default=None, help='Only process scenes matching this substring')

    args = parser.parse_args()

    # Get all scene paths
    scene_paths = get_all_scene_paths(args.data_dir)

    # Apply filters
    if args.scene_filter:
        scene_paths = [(split, path) for split, path in scene_paths
                      if args.scene_filter in os.path.basename(path)]

    if args.test_run:
        scene_paths = scene_paths[:2]
        print(f"Test run: processing only {len(scene_paths)} scenes")

    print(f"Found {len(scene_paths)} scenes to process")

    # Set up multiprocessing
    max_workers = args.max_workers or args.num_gpus

    # Create argument tuples for worker processes
    worker_args = []
    for i, (split, scene_path) in enumerate(scene_paths):
        gpu_id = i % args.num_gpus  # Cycle through available GPUs
        worker_args.append((gpu_id, split, scene_path, args))

    # Create output base directory
    os.makedirs(args.output_base, exist_ok=True)

    # Process scenes in parallel
    print(f"Starting processing with {max_workers} workers on {args.num_gpus} GPUs")

    results = []
    with mp.Pool(processes=max_workers) as pool:
        try:
            results = pool.map(process_scene, worker_args)
        except KeyboardInterrupt:
            print("Interrupted by user")
            pool.terminate()
            pool.join()
            return

    # Print summary
    successes = [r for r in results if r[2]]  # r[2] is success flag
    failures = [r for r in results if not r[2]]

    print(f"\n{'='*60}")
    print(f"SUMMARY: {len(successes)}/{len(results)} scenes processed successfully")
    print(f"{'='*60}")

    if failures:
        print("Failed scenes:")
        for split, scene_name, _, error in failures:
            print(f"  ✗ {split}/{scene_name}: {error}")

    if successes:
        print(f"\nSuccessfully processed {len(successes)} scenes:")
        for split, scene_name, _, _ in successes:
            print(f"  ✓ {split}/{scene_name}")


if __name__ == "__main__":
    main()