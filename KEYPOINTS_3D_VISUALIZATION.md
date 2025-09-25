# 3D Keypoints Visualization in PromptHMR

This document describes the modifications made to add 3D keypoints visualization to the viser interface.

## Summary of Changes

### 1. 3D Keypoints Extraction (`scripts/demo_video.py`)

**Lines modified**: 66-83

The script now extracts all types of 3D keypoints from SMPLX:

```python
smplx_output = smplx(global_orient=rotmat[:,:1].cuda(),
                     body_pose=rotmat[:,1:22].cuda(),
                     betas=world3d['shape'].cuda(),
                     transl=world3d['trans'].cuda())

# Extract different types of 3D keypoints
verts = smplx_output.vertices.cpu().numpy()
body_joints = smplx_output.body_joints.cpu().numpy()    # (N, 25, 3)
face_joints = smplx_output.face_joints.cpu().numpy()    # (N, 5, 3)
hand_joints = smplx_output.hand_joints.cpu().numpy()    # (N, 42, 3)
feet_joints = smplx_output.feet_joints.cpu().numpy()    # (N, 6, 3)
```

### 2. Viser Visualization Enhancement (`prompt_hmr/vis/viser.py`)

**Lines modified**: 166-375

#### New GUI Controls:
- **Show Body Keypoints** (Red) - Main body joints (25 points)
- **Show Hand Keypoints** (Green) - Hand joints (42 points, 21 per hand)
- **Show Face Keypoints** (Blue) - Face joints (5 points)
- **Show Feet Keypoints** (Yellow) - Feet joints (6 points)

#### Keypoint Visualization:
Each keypoint type is rendered as point clouds with different colors and sizes:
- Body: Red, size 0.025
- Hands: Green, size 0.015
- Face: Blue, size 0.02
- Feet: Yellow, size 0.02

## 3D Keypoints Shape Information

When running the demo, you'll see printed output showing the shapes:

```
Frame 0: Body joints shape: (1, 25, 3), Face: (1, 5, 3), Hands: (1, 42, 3), Feet: (1, 6, 3)
```

## SMPLX 3D Keypoints Breakdown

### Body Joints (25 points)
Standard body keypoints including:
- Head, shoulders, elbows, wrists
- Hips, knees, ankles
- Spine joints
- Additional body landmarks

### Hand Joints (42 points)
- 21 keypoints per hand
- Thumb, index, middle, ring, pinky finger joints
- Palm and wrist connections

### Face Joints (5 points)
- Key facial landmarks
- Eyes, nose, mouth region

### Feet Joints (6 points)
- Toe and heel points
- Foot articulation points

## Usage

The keypoints are automatically extracted and visualized when running:

```bash
python scripts/demo_video.py --input_video path/to/video.mp4
```

In the viser interface, use the checkboxes in the GUI to toggle different keypoint types on/off.

## Code Locations

1. **3D Keypoints Extraction**: `scripts/demo_video.py:66-83`
2. **Viser GUI Controls**: `prompt_hmr/vis/viser.py:166-169`
3. **Keypoint Visualization**: `prompt_hmr/vis/viser.py:268-314`
4. **Visibility Controls**: `prompt_hmr/vis/viser.py:198-217`

The `--viser-subsample` parameter only affects visualization performance - all keypoints are computed for every frame regardless of subsampling.