# PromptHMR Keypoint Processing Pipeline

This document describes the enhanced PromptHMR pipeline for batch processing JRDB scenes with keypoint extraction and visualization.

## Overview

The pipeline processes JRDB scenes to extract 3D human keypoints and save them in structured NPZ files. It also provides optional visualization of the first frame keypoints.

## New Features

### 1. Batch Processing Script (`process_all_scenes.py`)
- **Multiprocessing**: Processes multiple scenes in parallel using multiple GPUs
- **GPU Assignment**: Each process gets assigned one GPU via `CUDA_VISIBLE_DEVICES`
- **Flexible Configuration**: Supports custom camera parameters and bounding boxes
- **Robust Error Handling**: Continues processing even if individual scenes fail

### 2. Enhanced `demo_video.py`
- **Keypoint Extraction**: Extracts body, hand, face, and feet keypoints
- **NPZ Export**: Saves keypoints in structured format for downstream use
- **Visualization**: Optional first-frame keypoint visualization using temp.py functions

### 3. Keypoint Data Format

Keypoints are saved to:
```
../human-scene-transformer/human_scene_transformer/hst_jrdb_data/jrdb_phmr_raw_stitched/[scene_name]_[type].npz
```

Where `[type]` is one of:
- `body`: Body keypoints (25 joints, shape: N x 25 x 3)
- `hand`: Hand keypoints (42 joints, shape: N x 42 x 3)
- `face`: Face keypoints (5 joints, shape: N x 5 x 3)
- `feet`: Feet keypoints (6 joints, shape: N x 6 x 3)
- `all`: All keypoints combined (78 joints, shape: N x 78 x 3)

Each NPZ file contains:
```python
{
    frame_id: {
        ped_id: np.array([num_joints, 3])  # 3D keypoints
    }
}
```

## Usage

### Single Scene Processing
```bash
python scripts/demo_video.py \
  --input_video /path/to/scene/directory/ \
  --output_folder /path/to/output/ \
  --visualize_first_frame_kp \
  --static_camera
```

### Batch Processing All Scenes
```bash
# Process all scenes with 4 GPUs
python process_all_scenes.py --num_gpus 4

# Test run (first 2 scenes only)
python process_all_scenes.py --test_run --num_gpus 1

# Filter specific scenes
python process_all_scenes.py --scene_filter "cafe" --num_gpus 2

# With custom camera parameters
python process_all_scenes.py \
  --focal_length 800 \
  --static_camera \
  --visualize_first_frame_kp
```

### Testing the Pipeline
```bash
# Run comprehensive tests
python test_keypoint_pipeline.py
```

## Command Line Arguments

### `process_all_scenes.py`
- `--data_dir`: Base directory containing train/test splits (default: HST data dir)
- `--output_base`: Base output directory (default: jrdb_phmr_raw_stitched)
- `--num_gpus`: Number of GPUs to use (default: 4)
- `--max_workers`: Max parallel processes (default: num_gpus)
- `--static_camera`: Use static camera assumption
- `--visualize_first_frame_kp`: Save keypoint visualizations
- `--test_run`: Process only first 2 scenes for testing
- `--scene_filter`: Only process scenes matching substring

Camera parameters:
- `--focal_length`: Custom focal length
- `--principal_point`: Custom principal point [cx, cy]
- `--camera_intrinsics`: Custom intrinsics [fx, fy, cx, cy]
- `--bbox_file`: Custom bounding box file

### `demo_video.py`
All original parameters plus:
- `--visualize_first_frame_kp`: Generate keypoint visualizations

## Output Structure

```
/root/code/human-scene-transformer/human_scene_transformer/hst_jrdb_data/jrdb_phmr_raw_stitched/
├── scene1_body.npz
├── scene1_hand.npz
├── scene1_face.npz
├── scene1_feet.npz
├── scene1_all.npz
├── scene2_body.npz
└── ...

results/viz/
├── scene1/
│   ├── person_1_frame_0.html
│   ├── person_1_frame_0.png
│   └── ...
└── scene2/
    └── ...
```

## Keypoint Types and Counts

### Body Keypoints (25 joints)
Standard SMPLX body joints including head, torso, arms, and legs based on the SMPLX to OpenPose mapping in `vertex_ids.py`.

### Hand Keypoints (42 joints)
- 21 keypoints per hand
- Includes finger joints, palm, and wrist connections
- Format follows InterHand2.6M convention

### Face Keypoints (5 joints)
Key facial landmarks: nose, eyes, ears based on SMPLX vertex selection.

### Feet Keypoints (6 joints)
Toe and heel points for both feet.

## Error Handling

The pipeline includes comprehensive error handling:
- **Scene-level failures** don't stop batch processing
- **Timeout protection** prevents hanging on problematic scenes
- **GPU memory management** with proper cleanup
- **Detailed logging** of successes and failures

## Performance

- **Parallel processing** scales with available GPUs
- **Memory efficient** keypoint storage using compressed NPZ
- **Optional visualization** to save processing time when not needed

## Dependencies

Additional dependencies for visualization:
- `plotly`
- `kaleido` (for PNG export)
- `ffmpeg` (for video generation, optional)

## Troubleshooting

### Common Issues

1. **GPU Memory**: Reduce `viser_total` or process fewer scenes in parallel
2. **Missing keypoints**: Check if SMPLX model files are properly loaded
3. **Visualization errors**: Install `kaleido` for PNG export
4. **Permission errors**: Ensure write access to output directories

### Debug Mode
Add debug prints by uncommenting debug lines in the keypoint extraction functions.

## Integration with Human Scene Transformer

The generated keypoint files are compatible with the Human Scene Transformer pipeline and can be used for downstream pose estimation and scene understanding tasks.