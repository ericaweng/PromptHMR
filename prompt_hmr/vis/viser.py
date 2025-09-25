import os.path as osp
import cv2
import copy
import time
import torch
from tqdm import tqdm
import numpy as np
import viser
import viser.extras
import viser.transforms as vtf
from scipy.spatial.transform import Rotation as R


def get_color(idx):
    colors_path = osp.join(osp.dirname(__file__), 'colors_hsfm.txt')
    colors = np.loadtxt(colors_path).astype(int)
    return colors[idx % len(colors)]


def add_camera_frustm(image, server, quat, trans):
    gui_line_width = server.gui.add_slider(
        "Frustum Line Width", initial_value=2.0, step=0.01, min=0.0, max=20.0
    )

    gui_frustum_scale = server.gui.add_slider(
        "Frustum Scale", initial_value=0.3, step=0.001, min=0.01, max=20.0
    )

    @gui_line_width.on_update
    def _(_) -> None:
        for cam in camera_frustums:
            cam.line_width = gui_line_width.value

    @gui_frustum_scale.on_update
    def _(_) -> None:
        for cam in camera_frustums:
            cam.scale = gui_frustum_scale.value


    # dummy instrinsics
    fov = 0.96
    aspect = 1.7 if image is None else image.shape[1]/image.shape[0]
    
    camera_frustums = []
    camera_frustm = server.scene.add_camera_frustum(
        f"/image",
        fov=fov,
        aspect=aspect,
        scale=gui_frustum_scale.value,
        line_width=gui_line_width.value,
        color=(255, 127, 14),
        wxyz=quat,
        position=trans,
        image=image,
    )
    camera_frustums.append(camera_frustm)


def viser_vis_human(vertices: torch.Tensor, faces: torch.Tensor, 
                    image=None, cameras=None, floor=None, block=True, track_id=None):
    
    if type(vertices) is torch.Tensor:
        vertices = vertices.cpu().numpy()
    if type(faces) is torch.Tensor:
        faces = faces.cpu().numpy()
   
    human_vertices = {i:v for i,v in enumerate(vertices)}
    human_vertices = copy.deepcopy(human_vertices)
    if track_id is not None:
        human_idx = track_id
    else:
        human_idx = [i for i in human_vertices]

    try:
        server.scene.reset()
    except NameError:
        server = viser.ViserServer()

    server.scene.world_axes.visible = True
    server.scene.set_up_direction("+y")

    # Add GUI elements.
    timing_handle = server.gui.add_number("Time (ms)", 0.01, disabled=True)

    for i, human_name in enumerate(sorted(human_vertices.keys())):
        idx = human_idx[i]
        vertices = human_vertices[human_name]    
        server.scene.add_mesh_simple(
            f"/{human_name}_human/mesh",
            vertices=vertices,
            faces=faces,
            flat_shading=False,
            wireframe=False,
            color=get_color(idx),
        )

    # Add camera in origin
    cam_handles = []
    for cam_name, camera in enumerate(cameras):
        # rotation matrix to quaternion
        quat = R.from_matrix(camera[:3, :3]).as_quat()
        quat = np.concatenate([quat[3:], quat[:3]])
        trans = camera[:3, 3]

        # add camera
        cam_handle = server.scene.add_frame(
            f"/cam_{cam_name}",
            wxyz=quat,
            position=trans,
            show_axes=True,
            axes_length=0.5,
            axes_radius=0.04,
        )
        cam_handles.append(cam_handle)
        add_camera_frustm(image, server, quat, trans)

    # Add floor
    if floor is not None:
        fv, ff = floor
        server.scene.add_mesh_simple(
            f"/floor",
            vertices=fv,
            faces=ff,
            flat_shading=False,
            wireframe=True,
            color=(50, 50, 50),
        )

    if block:
        start_time = time.time()
        while True:
            time.sleep(0.01)
            timing_handle.value = (time.time() - start_time) 
    
    return server


def viser_vis_world4d(images, world4d, faces, init_fps=25, block=False, floor=None,
                      img_maxsize=320):
    try:
        server.scene.reset()
    except NameError:
        server = viser.ViserServer()

    server.scene.world_axes.visible = True
    server.scene.set_up_direction("+y")

    num_frames = len(world4d)
    gui_timestep = server.gui.add_slider(
        "Timestep",
        min=0,
        max=num_frames - 1,
        step=1,
        initial_value=0,
        disabled=True,
    )
    gui_next_frame = server.gui.add_button("Next Frame", disabled=True)
    gui_prev_frame = server.gui.add_button("Prev Frame", disabled=True)
    gui_playing = server.gui.add_checkbox("Playing", True)
    gui_framerate = server.gui.add_slider(
        "FPS", min=1, max=60, step=0.1, initial_value=init_fps
    )
    gui_framerate_options = server.gui.add_button_group(
        "FPS options", ("10", "20", "30", "60")
    )
    gui_show_body_keypoints = server.gui.add_checkbox("Show Body Keypoints", True)
    gui_show_hand_keypoints = server.gui.add_checkbox("Show Hand Keypoints", False)
    gui_show_face_keypoints = server.gui.add_checkbox("Show Face Keypoints", False)
    gui_show_feet_keypoints = server.gui.add_checkbox("Show Feet Keypoints", False)

    # Frame step buttons.
    @gui_next_frame.on_click
    def _(_) -> None:
        gui_timestep.value = (gui_timestep.value + 1) % num_frames

    @gui_prev_frame.on_click
    def _(_) -> None:
        gui_timestep.value = (gui_timestep.value - 1) % num_frames

    # Disable frame controls when we're playing.
    @gui_playing.on_update
    def _(_) -> None:
        gui_timestep.disabled = gui_playing.value
        gui_next_frame.disabled = gui_playing.value
        gui_prev_frame.disabled = gui_playing.value

    # Set the framerate when we click one of the options.
    @gui_framerate_options.on_click
    def _(_) -> None:
        gui_framerate.value = int(gui_framerate_options.value)

    # Store keypoint nodes for visibility toggle
    body_keypoint_nodes = []
    hand_keypoint_nodes = []
    face_keypoint_nodes = []
    feet_keypoint_nodes = []

    # Toggle keypoint visibility
    @gui_show_body_keypoints.on_update
    def _(_) -> None:
        for kp_node in body_keypoint_nodes:
            kp_node.visible = gui_show_body_keypoints.value

    @gui_show_hand_keypoints.on_update
    def _(_) -> None:
        for kp_node in hand_keypoint_nodes:
            kp_node.visible = gui_show_hand_keypoints.value

    @gui_show_face_keypoints.on_update
    def _(_) -> None:
        for kp_node in face_keypoint_nodes:
            kp_node.visible = gui_show_face_keypoints.value

    @gui_show_feet_keypoints.on_update
    def _(_) -> None:
        for kp_node in feet_keypoint_nodes:
            kp_node.visible = gui_show_feet_keypoints.value

    prev_timestep = gui_timestep.value

    # Toggle frame visibility when the timestep slider changes.
    @gui_timestep.on_update
    def _(_) -> None:
        nonlocal prev_timestep
        current_timestep = gui_timestep.value
        with server.atomic():
            # Toggle visibility.
            frame_nodes[current_timestep].visible = True
            frame_nodes[prev_timestep].visible = False
        prev_timestep = current_timestep
        server.flush()  # Optional!

    # Load in frames.
    server.scene.add_frame(
        "/frames",
        # wxyz=vtf.SO3.exp(np.array([np.pi / 2.0, 0.0, 0.0])).wxyz,
        wxyz=vtf.SO3.exp(np.array([0.0, 0.0, 0.0])).wxyz,
        position=(0, 0, 0),
        show_axes=False,
    )
    frame_nodes: list[viser.FrameHandle] = []
    mesh_nodes: list[viser.MeshHandle] = []

    for i in tqdm(range(num_frames)):
        # Add base frame.
        frame_nodes.append(server.scene.add_frame(f"/frames/t{i}", show_axes=False))

        # Place meshes and keypoints in the frame
        track_id = world4d[i]['track_id']
        if len(track_id) > 0:
            vertices = world4d[i]['vertices']
            vertices = copy.deepcopy(vertices)
            body_joints = world4d[i].get('body_joints', None)  # Get 3D keypoints if available

            for j, (tid, verts) in enumerate(zip(track_id, vertices)):
                # Add mesh
                mesh_nodes.append(
                    server.scene.add_mesh_simple(
                        name=f"/frames/t{i}/human_{tid}",
                        vertices=verts,
                        faces=faces,
                        flat_shading=False,
                        wireframe=False,
                        color=get_color(tid),
                    )
                )

                # Add different types of 3D keypoints with different colors
                # Body keypoints (red)
                if body_joints is not None and j < len(body_joints):
                    joints_3d = body_joints[j]
                    kp_node = server.scene.add_point_cloud(
                        name=f"/frames/t{i}/human_{tid}/body_keypoints",
                        points=joints_3d,
                        colors=np.tile([1.0, 0.0, 0.0], (len(joints_3d), 1)),  # Red
                        point_size=0.025,
                    )
                    body_keypoint_nodes.append(kp_node)

                # Hand keypoints (green)
                hand_joints = world4d[i].get('hand_joints', None)
                if hand_joints is not None and j < len(hand_joints):
                    hand_joints_3d = hand_joints[j]
                    kp_node = server.scene.add_point_cloud(
                        name=f"/frames/t{i}/human_{tid}/hand_keypoints",
                        points=hand_joints_3d,
                        colors=np.tile([0.0, 1.0, 0.0], (len(hand_joints_3d), 1)),  # Green
                        point_size=0.015,
                    )
                    hand_keypoint_nodes.append(kp_node)

                # Face keypoints (blue)
                face_joints = world4d[i].get('face_joints', None)
                if face_joints is not None and j < len(face_joints):
                    face_joints_3d = face_joints[j]
                    kp_node = server.scene.add_point_cloud(
                        name=f"/frames/t{i}/human_{tid}/face_keypoints",
                        points=face_joints_3d,
                        colors=np.tile([0.0, 0.0, 1.0], (len(face_joints_3d), 1)),  # Blue
                        point_size=0.02,
                    )
                    face_keypoint_nodes.append(kp_node)

                # Feet keypoints (yellow)
                feet_joints = world4d[i].get('feet_joints', None)
                if feet_joints is not None and j < len(feet_joints):
                    feet_joints_3d = feet_joints[j]
                    kp_node = server.scene.add_point_cloud(
                        name=f"/frames/t{i}/human_{tid}/feet_keypoints",
                        points=feet_joints_3d,
                        colors=np.tile([1.0, 1.0, 0.0], (len(feet_joints_3d), 1)),  # Yellow
                        point_size=0.02,
                    )
                    feet_keypoint_nodes.append(kp_node)

        # Place the frustum.
        image = images[i]
        camera = world4d[i]['camera']
        quat = R.from_matrix(camera[:3, :3]).as_quat()
        quat = np.concatenate([quat[3:], quat[:3]])
        trans = camera[:3, 3]

        if max(image.shape) > img_maxsize:
            scale = img_maxsize / max(image.shape)
            image = cv2.resize(image, None, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        fov = 0.96
        aspect = 1.7 if image is None else image.shape[1]/image.shape[0]
        server.scene.add_camera_frustum(
            f"/frames/t{i}/frustum",
            fov=fov,
            aspect=aspect,
            line_width=1.5,
            color=(255, 127, 14),
            scale=0.4,
            wxyz=quat,
            position=trans,
            image=image,
        )

        # Add some axes.
        # add_camera_frustm(image, server, quat, trans, f"/frames/t{i}/frustum")
        server.scene.add_frame(
            f"/frames/t{i}/frustum/axes",
            axes_length=0.3,
            axes_radius=0.02,
        )


    # Add floor
    if floor is not None:
        fv, ff = floor
        server.scene.add_mesh_simple(
            f"/floor",
            vertices=fv,
            faces=ff,
            flat_shading=False,
            wireframe=True,
            color=(50, 50, 50),
        )


    # Hide all but the current frame.
    for i, frame_node in enumerate(frame_nodes):
        frame_node.visible = i == gui_timestep.value

    # Set initial visibility for keypoints
    for kp_node in body_keypoint_nodes:
        kp_node.visible = gui_show_body_keypoints.value
    for kp_node in hand_keypoint_nodes:
        kp_node.visible = gui_show_hand_keypoints.value
    for kp_node in face_keypoint_nodes:
        kp_node.visible = gui_show_face_keypoints.value
    for kp_node in feet_keypoint_nodes:
        kp_node.visible = gui_show_feet_keypoints.value

    # Playback update loop.
    prev_timestep = gui_timestep.value
    if block:
        while True:
            # Update the timestep if we're playing.
            if gui_playing.value:
                gui_timestep.value = (gui_timestep.value + 1) % num_frames

            time.sleep(1.0 / gui_framerate.value)
    
    gui = [gui_playing, gui_timestep, gui_framerate, num_frames]

    return server, gui



