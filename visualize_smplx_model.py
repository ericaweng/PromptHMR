#!/usr/bin/env python3
"""
SMPL-X connectivity graph + visualization.

- get_smplx_connectivity_graph(...) returns an edge list derived from model.parents
- plot_skeleton_* functions draw the skeleton using that edge list

Requires: smplx, torch, numpy, matplotlib
"""

import argparse
import json
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import smplx
import matplotlib.pyplot as plt


def get_smplx_connectivity_graph(model_path: str,
                                 model_type: str = "smplx",
                                 gender: str = "NEUTRAL",
                                 num_betas: int = 10,
                                 use_pca: bool = False) -> Dict[str, object]:
    """Return the SMPL-X connectivity graph and metadata from the model file."""
    model = smplx.create(model_path, model_type=model_type, gender=gender,
                         num_betas=num_betas, use_pca=use_pca)

    parents = model.parents.detach().cpu().numpy().astype(int)  # shape: (K,)
    joint_names = getattr(model, "joint_names",
                          [f"joint_{i}" for i in range(len(parents))])

    # Build edge list: (parent, child) for all i with parent >= 0
    edges: List[Tuple[int, int]] = [(int(p), int(i)) for i, p in enumerate(parents) if p >= 0]

    graph = {
        "edges": edges,                 # List[Tuple[parent_idx, child_idx]]
        "parents": parents.tolist(),    # List[int]
        "joint_names": list(joint_names)
    }
    return graph


def smplx_tpose_joints(model_path: str,
                       model_type: str = "smplx",
                       gender: str = "NEUTRAL",
                       num_betas: int = 10,
                       use_pca: bool = False) -> np.ndarray:
    """Return Kx3 joints for a zero-pose SMPL-X body (no vertices to keep it fast)."""
    device = torch.device("cpu")
    model = smplx.create(model_path, model_type=model_type, gender=gender,
                         num_betas=num_betas, use_pca=use_pca).to(device)
    B = 1
    zeros_rot6d = torch.zeros(B, 3, device=device)           # global_orient in axis-angle or rot-mat (smplx handles)
    zeros_body = torch.zeros(B, model.NUM_BODY_JOINTS * 3, device=device)
    zeros_lh = torch.zeros(B, model.NUM_HAND_JOINTS * 3, device=device)
    zeros_rh = torch.zeros(B, model.NUM_HAND_JOINTS * 3, device=device)
    zeros_jaw = torch.zeros(B, 3, device=device)
    zeros_expr = torch.zeros(B, model.num_expression_coeffs, device=device)
    zeros_betas = torch.zeros(B, model.num_betas, device=device)
    zeros_transl = torch.zeros(B, 3, device=device)

    with torch.no_grad():
        out = model(
            betas=zeros_betas,
            global_orient=zeros_rot6d,
            body_pose=zeros_body,
            left_hand_pose=zeros_lh,
            right_hand_pose=zeros_rh,
            jaw_pose=zeros_jaw,
            expression=zeros_expr,
            transl=zeros_transl,
            return_verts=False,
        )
    # out.joints: [B, K, 3]
    joints = out.joints[0].detach().cpu().numpy()  # (K, 3)
    return joints


def plot_skeleton_2d(joints: np.ndarray,
                     edges: List[Tuple[int, int]],
                     names: Optional[List[str]] = None,
                     show_indices: bool = False,
                     s: float = 10.0,
                     lw: float = 2.0,
                     title: Optional[str] = None,
                     ax: Optional[plt.Axes] = None) -> plt.Axes:
    """Plot a 2D projection (x,y) of the skeleton using the given edges."""
    if joints.ndim != 2 or joints.shape[1] != 3:
        raise ValueError("joints must be Kx3")

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    xy = joints[:, :2]

    # draw bones
    for a, b in edges:
        xa, ya = xy[a]
        xb, yb = xy[b]
        ax.plot([xa, xb], [ya, yb], linewidth=lw)

    # draw joints
    ax.scatter(xy[:, 0], xy[:, 1], s=s)
    if show_indices:
        for i, (x, y) in enumerate(xy):
            label = f"{i}" if names is None else f"{i}:{names[i]}"
            ax.text(x, y, label, fontsize=7)

    ax.set_aspect("equal")
    ax.invert_yaxis()  # often useful for image-like coords
    if title:
        ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    return ax


def plot_skeleton_3d(joints: np.ndarray,
                     edges: List[Tuple[int, int]],
                     names: Optional[List[str]] = None,
                     show_indices: bool = False,
                     s: float = 10.0,
                     lw: float = 2.0,
                     title: Optional[str] = None,
                     ax: Optional[plt.Axes] = None) -> plt.Axes:
    """Simple 3D skeleton plot using matplotlib."""
    if joints.ndim != 2 or joints.shape[1] != 3:
        raise ValueError("joints must be Kx3")

    if ax is None:
        fig = plt.figure(figsize=(7, 7))
        ax = fig.add_subplot(111, projection="3d")

    # draw bones
    for a, b in edges:
        xs = [joints[a, 0], joints[b, 0]]
        ys = [joints[a, 1], joints[b, 1]]
        zs = [joints[a, 2], joints[b, 2]]
        ax.plot(xs, ys, zs, linewidth=lw)

    # draw joints
    ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2], s=s)
    if show_indices:
        for i, (x, y, z) in enumerate(joints):
            label = f"{i}" if names is None else f"{i}:{names[i]}"
            ax.text(x, y, z, label, fontsize=7)

    # make axes equal-ish
    _auto_equal_3d(ax, joints)

    if title:
        ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    return ax


def _auto_equal_3d(ax: plt.Axes, pts: np.ndarray) -> None:
    """Make 3D axis limits roughly equal around the data."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    mx = np.array([x.min(), x.max()])
    my = np.array([y.min(), y.max()])
    mz = np.array([z.min(), z.max()])
    c = np.array([x.mean(), y.mean(), z.mean()])
    r = max(np.ptp(mx), np.ptp(my), np.ptp(mz)) * 0.6 + 1e-6
    ax.set_xlim(c[0] - r, c[0] + r)
    ax.set_ylim(c[1] - r, c[1] + r)
    ax.set_zlim(c[2] - r, c[2] + r)


def main():
    parser = argparse.ArgumentParser(description="Build and visualize SMPL-X connectivity graph.")
    parser.add_argument("--model_path", required=True, help="Path to SMPL-X model npz directory or file.")
    parser.add_argument("--model_type", default="smplx", choices=["smplx", "smpl", "smpla", "smplh", "smplx_manotype"], help="Model type for smplx.create.")
    parser.add_argument("--gender", default="NEUTRAL", choices=["NEUTRAL", "MALE", "FEMALE"])
    parser.add_argument("--num_betas", type=int, default=10)
    parser.add_argument("--use_pca", action="store_true", help="Use PCA for hands if supported by the model.")
    parser.add_argument("--joints_npy", default=None, help="Optional Kx3 .npy file of joints to plot instead of T-pose.")
    parser.add_argument("--out_graph_json", default=None, help="Optional path to save connectivity graph as JSON.")
    parser.add_argument("--view", default="3d", choices=["2d", "3d"], help="Plot in 2D (x,y) or 3D.")
    parser.add_argument("--show_indices", action="store_true", help="Annotate joint indices (and names if available).")
    parser.add_argument("--title", default=None, help="Plot title.")
    parser.add_argument("--save_png", default=None, help="If set, save the figure to this path.")
    args = parser.parse_args()

    graph = get_smplx_connectivity_graph(
        model_path=args.model_path,
        model_type=args.model_type,
        gender=args.gender,
        num_betas=args.num_betas,
        use_pca=args.use_pca,
    )

    if args.out_graph_json:
        with open(args.out_graph_json, "w") as f:
            json.dump(graph, f, indent=2)
        print(f"Saved connectivity graph to {args.out_graph_json}")

    # joints: either load provided Kx3 .npy or compute from the model (T-pose)
    if args.joints_npy is not None:
        joints = np.load(args.joints_npy)
        if joints.ndim != 2 or joints.shape[1] != 3:
            raise ValueError("--joints_npy must be Kx3")
    else:
        joints = smplx_tpose_joints(
            model_path=args.model_path,
            model_type=args.model_type,
            gender=args.gender,
            num_betas=args.num_betas,
            use_pca=args.use_pca,
        )

    # plot
    names = graph["joint_names"]
    edges = graph["edges"]

    if args.view == "2d":
        ax = plot_skeleton_2d(joints, edges, names=names, show_indices=args.show_indices, title=args.title)
    else:
        ax = plot_skeleton_3d(joints, edges, names=names, show_indices=args.show_indices, title=args.title)

    if args.save_png:
        plt.savefig(args.save_png, bbox_inches="tight", dpi=200)
        print(f"Saved figure to {args.save_png}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
