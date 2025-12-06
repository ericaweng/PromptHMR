"""
scripts/demo_video.py --input_video ../human-scene-transformer/human_scene_transformer/hst_jrdb_data/train/images/image_stitched/bytes-cafe-2019-02-07_0/ --output-folder ../human-scene-transformer/human_scene_transformer/hst_jrdb_data/jrdb_phmr_raw_stitched/  --viser-subsample 5
"""


import os
import sys
import cv2
import numpy as np
import torch
import time
import tyro

sys.path.insert(0, os.path.dirname(__file__) + '/..')
from data_config import SMPLX_PATH
from prompt_hmr.smpl_family import SMPLX as SMPLX_Layer
from prompt_hmr.utils.rotation_conversions import axis_angle_to_matrix
from prompt_hmr.vis.viser import viser_vis_human, viser_vis_world4d
from prompt_hmr.vis.traj import get_floor_mesh
from pipeline import Pipeline

# Import temp.py functions for keypoint visualization
# from temp import visualize_results_joblib
import joblib


def save_keypoints_to_npz(results, output_folder, input_video):
    """
    Save keypoints to npz files in the format specified:
    ../human-scene-transformer/human_scene_transformer/hst_jrdb_data/jrdb_phmr_raw_stitched/[scene_name]_[body, hand, face, feet, all].npz
    """
    if os.path.isdir(input_video):
        scene_name = os.path.basename(os.path.normpath(input_video))
    else:
        scene_name = os.path.basename(input_video).split('.')[0]

    # Create output directory
    save_dir = '/root/code/human-scene-transformer/human_scene_transformer/hst_jrdb_data/jrdb_phmr_raw_stitched'
    os.makedirs(save_dir, exist_ok=True)

    # Extract keypoints from results
    num_frames = len(results.get('camera', {}).get('pred_cam_R', []))

    # Initialize keypoint dictionaries for each type
    keypoint_types = {
        'body': {},
        'hand': {},
        'face': {},
        'feet': {},
        'all': {}
    }

    # Process each person's keypoints
    for person_id, person_data in results['people'].items():
        frames = person_data.get('frames', [])
        smplx_world = person_data.get('smplx_world', {})

        if 'pose' not in smplx_world:
            continue

        # Get SMPLX parameters
        poses = smplx_world['pose']  # Shape: (T, 165) - 55 joints * 3
        shapes = smplx_world['shape']  # Shape: (T, 10)
        trans = smplx_world['trans']  # Shape: (T, 3)

        # Convert to rotation matrices and get keypoints via SMPLX
        smplx = SMPLX_Layer(SMPLX_PATH).cuda()

        for frame_idx, global_frame in enumerate(frames):
            if frame_idx >= len(poses):
                continue

            # Convert axis-angle to rotation matrices
            pose_aa = torch.from_numpy(poses[frame_idx].reshape(55, 3)).float().cuda()
            rotmat = axis_angle_to_matrix(pose_aa)

            # Get SMPLX output
            with torch.no_grad():
                smplx_output = smplx(
                    global_orient=rotmat[:1].unsqueeze(0),
                    body_pose=rotmat[1:22].unsqueeze(0),
                    betas=torch.from_numpy(shapes[frame_idx]).unsqueeze(0).float().cuda(),
                    transl=torch.from_numpy(trans[frame_idx]).unsqueeze(0).float().cuda()
                )

            # Extract different keypoint types
            body_kp = smplx_output.body_joints[0].cpu().numpy()  # (25, 3)
            hand_kp = smplx_output.hand_joints[0].cpu().numpy()  # (42, 3)
            face_kp = smplx_output.face_joints[0].cpu().numpy()  # (5, 3)
            feet_kp = smplx_output.feet_joints[0].cpu().numpy()  # (6, 3)

            # Combine all keypoints
            all_kp = np.concatenate([body_kp, hand_kp, face_kp, feet_kp], axis=0)  # (78, 3)

            # Store in dictionaries (frame_id -> ped_id -> keypoints)
            for kp_type, kp_data in [
                ('body', body_kp),
                ('hand', hand_kp),
                ('face', face_kp),
                ('feet', feet_kp),
                ('all', all_kp)
            ]:
                if global_frame not in keypoint_types[kp_type]:
                    keypoint_types[kp_type][global_frame] = {}
                keypoint_types[kp_type][global_frame][int(person_id)] = kp_data

    # Save each keypoint type to separate npz files
    for kp_type, kp_dict in keypoint_types.items():
        if kp_dict:  # Only save if we have data
            output_file = os.path.join(save_dir, f"{scene_name}_{kp_type}.npz")
            np.savez_compressed(output_file, **kp_dict)
            print(f"Saved {kp_type} keypoints to: {output_file}")


def visualize_first_frame_keypoints(output_folder, input_video):
    """
    Use temp.py visualization function to save keypoint plots for the first frame
    """
    if os.path.isdir(input_video):
        scene_name = os.path.basename(os.path.normpath(input_video))
    else:
        scene_name = os.path.basename(input_video).split('.')[0]

    # Path to results.pkl
    results_pkl = os.path.join(output_folder, 'results.pkl')

    if not os.path.exists(results_pkl):
        print(f"Warning: results.pkl not found at {results_pkl}")
        return

    # Create visualization output directory
    viz_dir = os.path.join('results', 'viz', scene_name)
    os.makedirs(viz_dir, exist_ok=True)

    try:
        # Load results and extract keypoints for visualization
        results = joblib.load(results_pkl)
        person_ids = list(results.get('people', {}).keys())

        # Load and setup SMPLX for keypoint extraction
        smplx = SMPLX_Layer(SMPLX_PATH).cuda()

        # Visualize first frame for each person
        for person_id in person_ids:
            try:
                person_data = results['people'][person_id]
                smplx_world = person_data.get('smplx_world', {})

                if 'pose' not in smplx_world or len(person_data.get('frames', [])) == 0:
                    continue

                # Get first frame data
                first_frame_idx = 0
                poses = smplx_world['pose'][first_frame_idx].reshape(55, 3)
                shapes = smplx_world['shape'][first_frame_idx]
                trans = smplx_world['trans'][first_frame_idx]

                # Convert to rotation matrices
                pose_aa = torch.from_numpy(poses).float().cuda()
                rotmat = axis_angle_to_matrix(pose_aa)

                # Get SMPLX output for keypoints
                with torch.no_grad():
                    smplx_output = smplx(
                        global_orient=rotmat[:1].unsqueeze(0),
                        body_pose=rotmat[1:22].unsqueeze(0),
                        betas=torch.from_numpy(shapes).unsqueeze(0).float().cuda(),
                        transl=torch.from_numpy(trans).unsqueeze(0).float().cuda()
                    )

                # Extract keypoints
                body_kp = smplx_output.body_joints[0].cpu().numpy()

                # Use temp.py's save function directly
                from temp import save_keypoints_plotly, SMPLX_CONNECTIVITIES
                output_paths = save_keypoints_plotly(
                    keypoints=body_kp,
                    edges=SMPLX_CONNECTIVITIES,
                    out_name=f"person_{person_id}_frame_0",
                    out_dir=viz_dir,
                    title=f"Person {person_id} - Frame 0 - Body Keypoints",
                    save_html=True,
                    save_png=True
                )
                print(f"Saved keypoint visualization for person {person_id}: {output_paths}")

            except Exception as e:
                print(f"Warning: Failed to visualize person {person_id}: {e}")

    except Exception as e:
        print(f"Warning: Failed to create keypoint visualizations: {e}")


def main(input_video='data/examples/boxing_short.mp4',
         static_camera=False,
         run_viser=True,
         viser_total=1500,
         viser_subsample=1,
         output_folder="",
         camera_intrinsics=None,
         focal_length=None,
         principal_point=None,
         bbox_file=None,
         visualize_first_frame_kp=False
         ):
    smplx = SMPLX_Layer(SMPLX_PATH).cuda()

    if output_folder == "":
        if os.path.isdir(input_video):
            # For directory input (sequential images)
            output_folder = 'results/' + os.path.basename(os.path.normpath(input_video))
        else:
            # For video file input
            output_folder = 'results/' + os.path.basename(input_video).split('.')[0]
    else:
        if os.path.isdir(input_video):
            output_folder = os.path.join(output_folder, os.path.basename(os.path.normpath(input_video)))
        else:
            output_folder = os.path.join(output_folder, os.path.basename(input_video).split('.')[0])
        print(f"saving to {output_folder=}")
        os.makedirs(output_folder, exist_ok=True)
    pipeline = Pipeline(static_cam=static_camera)
    results = pipeline.__call__(input_video,
                                output_folder,
                                save_only_essential=True,
                                camera_intrinsics=camera_intrinsics,
                                focal_length=focal_length,
                                principal_point=principal_point,
                                bbox_file=bbox_file)

    # Save keypoints to npz files
    save_keypoints_to_npz(results, output_folder, input_video)

    # Visualize first frame keypoints if requested
    if visualize_first_frame_kp:
        visualize_first_frame_keypoints(output_folder, input_video)
   
    # Downsample for viser visualization
    images = pipeline.images[:viser_total][::viser_subsample]
    world4d = pipeline.create_world4d(step=viser_subsample, total=viser_total)
    world4d = {i:world4d[k] for i,k in enumerate(world4d)}

    # Get vertices and 3D keypoints
    all_verts = []
    for k in world4d:
        world3d = world4d[k]
        if len(world3d['track_id']) == 0: # no people
            continue
        rotmat = axis_angle_to_matrix(world3d['pose'].reshape(-1, 55, 3))
        smplx_output = smplx(global_orient = rotmat[:,:1].cuda(),
                             body_pose = rotmat[:,1:22].cuda(),
                             betas = world3d['shape'].cuda(),
                             transl = world3d['trans'].cuda())
        verts = smplx_output.vertices.cpu().numpy()
        face_joints = smplx_output.face_joints.cpu().numpy()  # Face 3D keypoints
        body_joints = smplx_output.body_joints.cpu().numpy()  # Main body 3D keypoints
        hand_joints = smplx_output.hand_joints.cpu().numpy()  # Hand 3D keypoints
        feet_joints = smplx_output.feet_joints.cpu().numpy()  # Feet 3D keypoints

        print(f"Frame {k}: Body joints shape: {body_joints.shape}, Face: {face_joints.shape}, Hands: {hand_joints.shape}, Feet: {feet_joints.shape}")

        world3d['vertices'] = verts
        world3d['body_joints'] = body_joints
        world3d['face_joints'] = face_joints
        world3d['hand_joints'] = hand_joints
        world3d['feet_joints'] = feet_joints
        all_verts.append(torch.tensor(verts, dtype=torch.bfloat16))

    all_verts = torch.cat(all_verts)
    [gv, gf, gc] = get_floor_mesh(all_verts, scale=2)

    # Viser
    if run_viser:
        server, gui = viser_vis_world4d(images, 
                                        world4d, 
                                        smplx.faces, 
                                        floor=[gv, gf],
                                        init_fps=30/viser_subsample)
        
        url = f'https://localhost:{server.get_port()}'
        print(f'Please use this url to view the results: {url}')
        print('For longer video, it will take a few seconds for the webpage to load.')

        gui_playing, gui_timestep, gui_framerate, num_frames = gui
        while True:
            # Update the timestep if we're playing.
            if gui_playing.value:
                gui_timestep.value = (gui_timestep.value + 1) % num_frames

            time.sleep(1.0 / gui_framerate.value)
        


if __name__ == '__main__':
    tyro.cli(main)