# PromptHMR Usage Examples

This document shows how to use the modified PromptHMR with sequential images and custom camera parameters/bounding boxes.

## 1. Processing Sequential Images from Directory

Instead of using a video file, you can now process images sequentially from a directory:

```bash
python scripts/demo_video.py --input_video /path/to/image/directory/
```

The directory should contain numbered image files (e.g., `0000.jpg`, `0001.jpg`, etc.)

## 2. Using Custom Camera Parameters

### Option A: Full Camera Intrinsics Matrix
Provide camera intrinsics as [fx, fy, cx, cy]:

```bash
python scripts/demo_video.py \
  --input_video /path/to/video.mp4 \
  --camera_intrinsics [800, 800, 320, 240]
```

### Option B: Focal Length Only
```bash
python scripts/demo_video.py \
  --input_video /path/to/video.mp4 \
  --focal_length 800
```

### Option C: Focal Length + Principal Point
```bash
python scripts/demo_video.py \
  --input_video /path/to/video.mp4 \
  --focal_length 800 \
  --principal_point [320, 240]
```

## 3. Using Custom 2D Bounding Box Prompts

### JSON Format
Create a JSON file with track data:

```json
{
  "track_1": {
    "frames": [0, 1, 2, 3, 4],
    "bboxes": [
      [100, 50, 200, 300],
      [102, 52, 202, 302],
      [104, 54, 204, 304],
      [106, 56, 206, 306],
      [108, 58, 208, 308]
    ]
  },
  "track_2": {
    "frames": [0, 1, 2],
    "bboxes": [
      [300, 100, 400, 350],
      [302, 102, 402, 352],
      [304, 104, 404, 354]
    ]
  }
}
```

```bash
python scripts/demo_video.py \
  --input_video /path/to/video.mp4 \
  --bbox_file bboxes.json
```

### Text Format
Create a text file with format: `frame_idx track_id x1 y1 x2 y2`

```
0 1 100 50 200 300
1 1 102 52 202 302
2 1 104 54 204 304
0 2 300 100 400 350
1 2 302 102 402 352
```

```bash
python scripts/demo_video.py \
  --input_video /path/to/video.mp4 \
  --bbox_file bboxes.txt
```

## 4. Combined Usage

You can combine all features:

```bash
python scripts/demo_video.py \
  --input_video /path/to/image/directory/ \
  --focal_length 800 \
  --principal_point [320, 240] \
  --bbox_file custom_bboxes.json \
  --output_folder ./my_results/
```

## Key Modification Points in Code

1. **`scripts/demo_video.py:18-28`**: Added new parameters to main function
2. **`pipeline/pipeline.py:280-283`**: Modified Pipeline.__call__ to accept custom parameters
3. **`pipeline/pipeline.py:67-110`**: Modified run_detect_track to use custom bboxes when provided
4. **`pipeline/pipeline.py:140-157`**: Modified camera_motion_estimation to use custom camera params
5. **`pipeline/tools.py:500-571`**: Added load_custom_bboxes function
6. **`pipeline/config.yaml:1-6`**: Added configuration options for custom parameters

## Expected Input Formats

- **Images**: Sequential images in a directory, numbered (0000.jpg, 0001.jpg, etc.)
- **Camera Intrinsics**: [fx, fy, cx, cy] as list or array
- **Focal Length**: Single number
- **Principal Point**: [cx, cy] as list or array
- **Bounding Boxes**: JSON with track data or text file with per-line format