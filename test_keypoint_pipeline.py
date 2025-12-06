#!/usr/bin/env python3
"""
Test script to verify the keypoint extraction and visualization pipeline works.
"""

import os
import sys
import subprocess

def test_single_scene():
    """Test processing a single scene"""

    # Find a test scene
    test_scene = None
    data_dir = '/root/code/human-scene-transformer/human_scene_transformer/hst_jrdb_data'

    for split in ['train', 'test']:
        scene_dir = os.path.join(data_dir, split, 'images', 'image_stitched')
        if os.path.exists(scene_dir):
            scenes = os.listdir(scene_dir)
            if scenes:
                test_scene = os.path.join(scene_dir, scenes[0])
                break

    if not test_scene:
        print("No test scenes found")
        return False

    print(f"Testing with scene: {test_scene}")

    # Run demo_video.py
    cmd = [
        sys.executable,
        'scripts/demo_video.py',
        '--input_video', test_scene,
        '--output_folder', 'test_output',
        '--static_camera', 'true',
        '--run_viser', 'false',
        '--visualize_first_frame_kp'
    ]

    print(f"Running: {' '.join(cmd)}")

    try:
        result = subprocess.run(cmd,
                              capture_output=True,
                              text=True,
                              timeout=600)

        if result.returncode == 0:
            print("✓ Script ran successfully")

            # Check if keypoint files were created
            scene_name = os.path.basename(test_scene)
            save_dir = '/root/code/human-scene-transformer/human_scene_transformer/hst_jrdb_data/jrdb_phmr_raw_stitched'

            keypoint_files = []
            for kp_type in ['body', 'hand', 'face', 'feet', 'all']:
                kp_file = os.path.join(save_dir, f"{scene_name}_{kp_type}.npz")
                if os.path.exists(kp_file):
                    keypoint_files.append(kp_file)
                    print(f"✓ Found keypoint file: {kp_file}")
                else:
                    print(f"✗ Missing keypoint file: {kp_file}")

            # Check if visualization was created
            viz_dir = os.path.join('results', 'viz', scene_name)
            if os.path.exists(viz_dir):
                viz_files = os.listdir(viz_dir)
                print(f"✓ Visualization directory created with {len(viz_files)} files")
                for f in viz_files:
                    print(f"  - {f}")
            else:
                print("✗ No visualization directory found")

            print(f"Test completed successfully! Processed scene: {scene_name}")
            return True

        else:
            print("✗ Script failed")
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
            return False

    except subprocess.TimeoutExpired:
        print("✗ Script timed out")
        return False
    except Exception as e:
        print(f"✗ Error running script: {e}")
        return False

def test_multiprocessing():
    """Test the multiprocessing script with a small subset"""

    cmd = [
        sys.executable,
        'process_all_scenes.py',
        '--test_run',  # Only process first 2 scenes
        '--num_gpus', '1',
        '--static_camera',
        '--visualize_first_frame_kp'
    ]

    print(f"Testing multiprocessing with: {' '.join(cmd)}")

    try:
        result = subprocess.run(cmd,
                              capture_output=True,
                              text=True,
                              timeout=1200)  # 20 minute timeout

        if result.returncode == 0:
            print("✓ Multiprocessing test completed successfully")
            print("STDOUT:", result.stdout[-1000:])  # Last 1000 chars
            return True
        else:
            print("✗ Multiprocessing test failed")
            print("STDOUT:", result.stdout)
            print("STDERR:", result.stderr)
            return False

    except subprocess.TimeoutExpired:
        print("✗ Multiprocessing test timed out")
        return False
    except Exception as e:
        print(f"✗ Error running multiprocessing test: {e}")
        return False

def main():
    print("=" * 60)
    print("Testing PromptHMR Keypoint Pipeline")
    print("=" * 60)

    # Test 1: Single scene processing
    print("\nTest 1: Single scene processing")
    print("-" * 40)
    success1 = test_single_scene()

    # Test 2: Multiprocessing (optional)
    print("\nTest 2: Multiprocessing (subset)")
    print("-" * 40)
    success2 = test_multiprocessing()

    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    print(f"Single scene test: {'✓ PASS' if success1 else '✗ FAIL'}")
    print(f"Multiprocessing test: {'✓ PASS' if success2 else '✗ FAIL'}")

    if success1 and success2:
        print("\n🎉 All tests passed! Pipeline is ready to use.")
        print("\nNext steps:")
        print("1. Run full processing: python process_all_scenes.py")
        print("2. Check keypoint files in: /root/code/human-scene-transformer/human_scene_transformer/hst_jrdb_data/jrdb_phmr_raw_stitched/")
        print("3. Check visualizations in: results/viz/")
    else:
        print("\n❌ Some tests failed. Please check the errors above.")

if __name__ == "__main__":
    main()