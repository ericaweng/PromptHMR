#!/usr/bin/env python3
"""Visualize SMPL-X keypoints from a joblib results.pkl; optional joint graph overlays; optional video export."""

from __future__ import annotations
import os
import json
import argparse
import shutil
import subprocess
from typing import Iterable, Tuple, Optional, Sequence, Union, Dict, Any, List

import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.io as pio

ArrayLike = Union[np.ndarray, Sequence[Sequence[float]]]

SMPLX_CONNECTIVITIES = [
    (0, 1), (0, 2), (0, 3),
    (1, 4), (2, 5), (3, 6),
    (4, 7), (5, 8), (6, 9),
    (7, 10), (8, 11), (9, 12),
    (9, 13), (9, 14),
    (12, 15), (13, 16), (14, 17),
    (16, 18), (17, 19),
    (18, 20), (19, 21),
    (15, 22), (15, 23), (15, 24),
    (20, 25), (25, 26), (26, 27),
    (20, 28), (28, 29), (29, 30),
    (20, 31), (31, 32), (32, 33),
    (20, 34), (34, 35), (35, 36),
    (20, 37), (37, 38), (38, 39),
    (21, 40), (40, 41), (41, 42),
    (21, 43), (43, 44), (44, 45),
    (21, 46), (46, 47), (47, 48),
    (21, 49), (49, 50), (50, 51),
    (21, 52), (52, 53), (53, 54)
]

# --------------------------- I/O helpers ---------------------------

def _ensure_dir(path: str) -> None:
    """Create directory if missing."""
    os.makedirs(path, exist_ok=True)


def _load_results(path: str) -> Dict[str, Any]:
    """Load results structure saved with joblib.dump."""
    return joblib.load(path)


def _load_edges_json(json_path: Optional[str]) -> List[Tuple[int, int]]:
    """Load edges from JSON [[i,j],...] or return empty list."""
    if not json_path:
        return []
    with open(json_path, "r") as f:
        pairs = json.load(f)
    return [tuple(map(int, p)) for p in pairs]


def _load_labels(json_path: Optional[str]) -> Optional[Sequence[str]]:
    """Load labels from JSON [name,...] or return None."""
    if not json_path:
        return None
    with open(json_path, "r") as f:
        return json.load(f)


# --------------------------- extraction ---------------------------

def _extract_keypoints(dct: Dict[str, Any], person_id: int) -> np.ndarray:
    """Get results['people'][pid]['smplx_world']['pose'] as (J,2|3) or (T,J,2|3)."""
    try:
        # arr = dct["people"][person_id]["smplx_world"]["pose"].reshape(-1, 55, 3)
        arr = dct["people"][person_id]["smplx_pose"]
        print(f"{arr.shape=}")
        import ipdb; ipdb.set_trace()
    except KeyError as e:
        raise KeyError(
            f"Missing key {e!s}; have: top={list(dct.keys())}, "
            f"people keys={list(getattr(dct, 'get', lambda *_: {})('people', {}).keys())}"
        )
    kp = np.asarray(arr)
    if kp.ndim == 2 and kp.shape[1] in (2, 3):
        return kp
    if kp.ndim == 3 and kp.shape[-1] in (2, 3):
        return kp
    raise ValueError(f"Unsupported shape {kp.shape}; expected (J,2|3) or (T,J,2|3).")


def _select_frame(kp: np.ndarray, frame: Optional[int]) -> np.ndarray:
    """Pick one frame if kp is (T,J,D); otherwise return kp."""
    if kp.ndim == 2:
        return kp
    T = kp.shape[0]
    idx = (T + frame) if (frame is not None and frame < 0) else (0 if frame is None else frame)
    if not (0 <= idx < T):
        raise IndexError(f"Frame {frame} out of range [0,{T-1}]")
    return kp[idx]


def _list_person_ids(dct: Dict[str, Any]) -> List[int]:
    """Return sorted list of int person IDs."""
    people = dct.get("people", {})
    ids = []
    for k in people.keys():
        try:
            ids.append(int(k))
        except Exception:
            continue
    return sorted(ids)


# --------------------------- plotting ---------------------------

def _build_figure_2d(
    kp: np.ndarray,
    edges: Iterable[Tuple[int, int]],
    labels: Optional[Sequence[str]],
    point_size: int,
    line_width: int,
    show_axes: bool,
    width: int,
    height: int,
    title: Optional[str],
) -> go.Figure:
    """Build 2D Plotly figure."""
    N = kp.shape[0]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=kp[:, 0], y=kp[:, 1],
        mode="markers+text" if labels is not None else "markers",
        text=labels if labels is not None else None,
        textposition="top center",
        marker=dict(size=point_size),
        name="keypoints",
    ))
    for i, j in edges:
        if 0 <= i < N and 0 <= j < N:
            fig.add_trace(go.Scatter(
                x=[kp[i, 0], kp[j, 0]],
                y=[kp[i, 1], kp[j, 1]],
                mode="lines",
                line=dict(width=line_width),
                hoverinfo="skip",
                showlegend=False,
            ))
    fig.update_yaxes(autorange="reversed")  # image-like coords
    fig.update_layout(
        title=title or "Keypoints (2D)",
        width=width, height=height,
        xaxis=dict(visible=show_axes),
        yaxis=dict(visible=show_axes),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig


def _build_figure_3d(
    kp: np.ndarray,
    edges: Iterable[Tuple[int, int]],
    labels: Optional[Sequence[str]],
    point_size: int,
    line_width: int,
    show_axes: bool,
    width: int,
    height: int,
    title: Optional[str],
) -> go.Figure:
    """Build 3D Plotly figure."""
    N = kp.shape[0]
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=kp[:, 0], y=kp[:, 1], z=kp[:, 2],
        mode="markers+text" if labels is not None else "markers",
        text=labels if labels is not None else None,
        marker=dict(size=point_size),
        name="keypoints",
    ))
    for i, j in edges:
        if 0 <= i < N and 0 <= j < N:
            fig.add_trace(go.Scatter3d(
                x=[kp[i, 0], kp[j, 0]],
                y=[kp[i, 1], kp[j, 1]],
                z=[kp[i, 2], kp[j, 2]],
                mode="lines",
                line=dict(width=line_width),
                hoverinfo="skip",
                showlegend=False,
            ))
    ax = dict(visible=show_axes, showgrid=show_axes, zeroline=show_axes)
    fig.update_layout(
        title=title or "Keypoints (3D)",
        width=width, height=height,
        scene=dict(xaxis=ax, yaxis=ax, zaxis=ax, aspectmode="data"),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


def save_keypoints_plotly(
    keypoints: ArrayLike,
    edges: Iterable[Tuple[int, int]] = (),
    out_name: str = "smplx_world_pose",
    out_dir: str = "results/viz",
    title: Optional[str] = None,
    labels: Optional[Sequence[str]] = None,
    point_size: int = 6,
    line_width: int = 3,
    show_axes: bool = True,
    width: int = 900,
    height: int = 900,
    save_html: bool = True,
    save_png: bool = True,
) -> Dict[str, str]:
    """Save Plotly figure (HTML/PNG if kaleido); return {'html':path or '', 'png':path or ''}."""
    kp = np.asarray(keypoints)
    if kp.ndim != 2 or kp.shape[1] not in (2, 3):
        raise ValueError(f"keypoints must be (N,2) or (N,3); got {kp.shape}")
    _ensure_dir(out_dir)
    base = os.path.splitext(out_name)[0]
    html_path = os.path.join(out_dir, f"{base}.html")
    png_path = os.path.join(out_dir, f"{base}.png")

    if kp.shape[1] == 2:
        fig = _build_figure_2d(kp, edges, labels, point_size, line_width, show_axes, width, height, title)
    else:
        fig = _build_figure_3d(kp, edges, labels, point_size, line_width, show_axes, width, height, title)

    paths = {"html": "", "png": ""}

    if save_html:
        pio.write_html(fig, html_path, include_plotlyjs="cdn", full_html=True)
        paths["html"] = html_path

    if save_png:
        try:
            pio.write_image(fig, png_path, width=width, height=height, scale=2)
            paths["png"] = png_path
        except Exception:
            pass

    return paths


# --------------------------- video stitching ---------------------------

def _ffmpeg_available() -> bool:
    """Return True if ffmpeg exists on PATH."""
    return shutil.which("ffmpeg") is not None


def frames_to_video(
    frames_glob: str,
    video_path: str,
    fps: int = 15,
    codec: str = "libx264",
    crf: int = 20,
    pix_fmt: str = "yuv420p",
    overwrite: bool = True,
) -> None:
    """Use ffmpeg to stitch frame PNGs into a video."""
    _ensure_dir(os.path.dirname(video_path) or ".")
    cmd = [
        "ffmpeg",
        "-y" if overwrite else "-n",
        "-framerate", str(fps),
        "-i", frames_glob,
        "-c:v", codec,
        "-crf", str(crf),
        "-pix_fmt", pix_fmt,
        video_path,
    ]
    subprocess.run(cmd, check=True)


# --------------------------- single & batch visualize ---------------------------

def _merge_edges(edges_json_path: Optional[str], cli_edges: Optional[List[List[int]]]) -> List[Tuple[int, int]]:
    """Merge edges from JSON and CLI --edge flags."""
    edges: List[Tuple[int, int]] = []
    edges.extend(_load_edges_json(edges_json_path))
    if cli_edges:
        edges.extend([tuple(map(int, pair)) for pair in cli_edges])
    # de-duplicate
    edges = list(dict.fromkeys(tuple(sorted(e)) for e in edges))
    return edges


def visualize_results_joblib(
    results_pkl: str,
    person_id: int = 1,
    frame: Optional[int] = None,
    edges_json: Optional[str] = None,
    edges_pairs: Optional[List[List[int]]] = None,
    out_name: str = "smplx_world_pose",
    out_dir: str = "results/viz",
    labels: Optional[Sequence[str]] = None,
    point_size: int = 6,
    line_width: int = 3,
    show_axes: bool = False,
    width: int = 900,
    height: int = 900,
    save_html: bool = True,
    save_png: bool = True,
) -> Dict[str, str]:
    """Load results via joblib, extract keypoints, plot, and save to results/viz/."""
    dct = _load_results(results_pkl)
    kp_all = _extract_keypoints(dct, person_id)
    kp = _select_frame(kp_all, frame)
    edges = SMPLX_CONNECTIVITIES  #_merge_edges(edges_json, edges_pairs)
    title = f"people[{person_id}].smplx_world.pose" + (f" | frame {frame}" if kp_all.ndim == 3 else "")
    return save_keypoints_plotly(
        kp,
        edges=edges,
        out_name=out_name,
        out_dir=out_dir,
        title=title,
        labels=labels,
        point_size=point_size,
        line_width=line_width,
        show_axes=show_axes,
        width=width,
        height=height,
        save_html=save_html,
        save_png=save_png,
    )


def visualize_all_frames_all_people(
    results_pkl: str,
    edges_json: Optional[str],
    edges_pairs: Optional[List[List[int]]],
    out_dir: str,
    labels: Optional[Sequence[str]],
    point_size: int,
    line_width: int,
    show_axes: bool,
    width: int,
    height: int,
    fps: int,
    codec: str,
    crf: int,
    pix_fmt: str,
    base_name: str = "smplx_world_pose",
    save_html: bool = False,
) -> Dict[int, Dict[str, str]]:
    """Render ALL frames for ALL people to PNGs and stitch per-person videos."""
    dct = _load_results(results_pkl)
    person_ids = _list_person_ids(dct)
    edges = _merge_edges(edges_json, edges_pairs)

    results: Dict[int, Dict[str, str]] = {}
    kaleido_ok = True

    for pid in person_ids:
        kp_all = _extract_keypoints(dct, pid)
        if kp_all.ndim == 2:
            kp_all = kp_all[None, ...]  # (1,J,D)
        T, J, D = kp_all.shape
        person_dir = os.path.join(out_dir, f"{base_name}_person_{pid}", "frames")
        _ensure_dir(person_dir)

        for t in range(T):
            kp = kp_all[t]
            title = f"people[{pid}].smplx_world.pose | frame {t}"
            out_name = f"frame_{t:06d}"
            out_paths = save_keypoints_plotly(
                kp,
                edges=edges,
                out_name=out_name,
                out_dir=person_dir,
                title=title,
                labels=labels,
                point_size=point_size,
                line_width=line_width,
                show_axes=show_axes,
                width=width,
                height=height,
                save_html=save_html,
                save_png=True,  # need PNGs for video
            )
            if not out_paths.get("png"):
                kaleido_ok = False

        # Stitch video (if ffmpeg available and PNGs exist)
        video_dir = os.path.dirname(person_dir)
        video_path = os.path.join(video_dir, f"{base_name}_person_{pid}.mp4")
        video_info = {"video": "", "frames_dir": person_dir}
        if _ffmpeg_available():
            try:
                frames_to_video(
                    frames_glob=os.path.join(person_dir, "frame_%06d.png"),
                    video_path=video_path,
                    fps=fps, codec=codec, crf=crf, pix_fmt=pix_fmt, overwrite=True,
                )
                video_info["video"] = video_path
            except subprocess.CalledProcessError:
                pass
        results[pid] = video_info

    if not kaleido_ok:
        print("[warn] PNG export failed for some frames. Install 'pip install -U kaleido'.")

    if not _ffmpeg_available():
        print("[warn] ffmpeg not found on PATH. Videos were not created. Frames are saved per person.")

    return results


# --------------------------- CLI ---------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(
        description="Plot keypoints from results.pkl (joblib) at people[PID].smplx_world.pose and save to results/viz/."
    )
    p.add_argument("-i", "--input", required=True, help="Path to results.pkl saved with joblib.dump.")
    p.add_argument("-p", "--person-id", type=int, default=1, help="Person ID in results['people'] (default: 1).")
    p.add_argument("-f", "--frame", type=int, default=None, help="Frame index if pose is (T,J,D); supports negatives.")
    p.add_argument("-e", "--edges-json", default=None, help="JSON file with edges like [[i,j],...].")
    # NEW: pass edges directly from CLI: --edge i j  (can repeat)
    p.add_argument("--edge", dest="edges_pairs", action="append", nargs=2, type=int,
                   help="Add a joint connection as two indices i j (can be repeated).")
    p.add_argument("-l", "--labels-json", default=None, help="JSON file with labels like [name,...].")
    p.add_argument("-o", "--out-name", default="smplx_world_pose", help="Output base filename (no extension).")
    p.add_argument("-d", "--out-dir", default="results/viz", help="Output directory (default: results/viz).")
    p.add_argument("--point-size", type=int, default=6, help="Marker size (default: 6).")
    p.add_argument("--line-width", type=int, default=3, help="Edge line width (default: 3).")
    p.add_argument("--show-axes", action="store_true", help="Show axes/grid in the figure.")
    p.add_argument("--width", type=int, default=900, help="Figure width in pixels (default: 900).")
    p.add_argument("--height", type=int, default=900, help="Figure height in pixels (default: 900).")

    # Batch rendering & video
    p.add_argument("-A", "--all-frames-all-people", action="store_true",
                   help="Render ALL frames for ALL people to PNGs and stitch per-person videos.")
    p.add_argument("--fps", type=int, default=15, help="Frames per second for videos (default: 15).")
    p.add_argument("--codec", type=str, default="libx264", help="FFmpeg video codec (default: libx264).")
    p.add_argument("--crf", type=int, default=20, help="FFmpeg CRF quality (lower=better; default: 20).")
    p.add_argument("--pix-fmt", type=str, default="yuv420p", help="FFmpeg pixel format (default: yuv420p).")
    p.add_argument("--no-html", action="store_true", help="Do not save HTML (PNG only).")
    return p.parse_args()


def main() -> None:
    """Entry point for CLI."""
    args = parse_args()
    labels = _load_labels(args.labels_json)

    if args.all_frames_all_people:
        results = visualize_all_frames_all_people(
            results_pkl=args.input,
            edges_json=args.edges_json,
            edges_pairs=args.edges_pairs,
            out_dir=args.out_dir,
            labels=labels,
            point_size=args.point_size,
            line_width=args.line_width,
            show_axes=args.show_axes,
            width=args.width,
            height=args.height,
            fps=args.fps,
            codec=args.codec,
            crf=args.crf,
            pix_fmt=args.pix_fmt,
            base_name=args.out_name,
            save_html=not args.no_html,
        )
        for pid, info in results.items():
            vid = info.get("video", "")
            if vid:
                print(f"[ok] person {pid}: video => {vid}")
            else:
                print(f"[ok] person {pid}: frames => {info.get('frames_dir','')}")
    else:
        out_paths = visualize_results_joblib(
            results_pkl=args.input,
            person_id=args.person_id,
            frame=args.frame,
            edges_json=args.edges_json,
            edges_pairs=args.edges_pairs,
            out_name=args.out_name,
            out_dir=args.out_dir,
            labels=labels,
            point_size=args.point_size,
            line_width=args.line_width,
            show_axes=args.show_axes,
            width=args.width,
            height=args.height,
            save_html=not args.no_html,
            save_png=True,
        )
        for fmt, path in out_paths.items():
            if path:
                print(f"[ok] {fmt} => {path}")


if __name__ == "__main__":
    main()
