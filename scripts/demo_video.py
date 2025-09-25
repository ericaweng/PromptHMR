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


def main(input_video='data/examples/boxing_short.mp4',
         static_camera=False,
         run_viser=True,
         viser_total=1500,
         viser_subsample=1,
         output_folder="",
         camera_intrinsics=None,
         focal_length=None,
         principal_point=None,
         bbox_file=None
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

        print(f"{dir(smplx_output)=}")
        import ipdb; ipdb.set_trace()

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