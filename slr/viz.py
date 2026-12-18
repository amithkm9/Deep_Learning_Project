"""Drawing MediaPipe landmarks on photos and plotting our 51-point clips."""

import cv2
import matplotlib.pyplot as plt
import numpy as np

from slr import features as F

HAND_NAMES = [
    "WRIST",
    "THUMB_CMC", "THUMB_MCP", "THUMB_IP", "THUMB_TIP",
    "INDEX_MCP", "INDEX_PIP", "INDEX_DIP", "INDEX_TIP",
    "MIDDLE_MCP", "MIDDLE_PIP", "MIDDLE_DIP", "MIDDLE_TIP",
    "RING_MCP", "RING_PIP", "RING_DIP", "RING_TIP",
    "PINKY_MCP", "PINKY_PIP", "PINKY_DIP", "PINKY_TIP",
]  # fmt: skip

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # pinky + palm
]  # fmt: skip

# Connections between our 9 pose points, as (MediaPipe pose index, MediaPipe pose index).
POSE_CONNECTIONS = [(9, 10), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]

# BGR colours for OpenCV
COLOURS = {"left": (255, 128, 0), "right": (0, 0, 255), "pose": (0, 200, 0)}


def _pixel(points: np.ndarray, w: int, h: int) -> np.ndarray:
    """Normalized (x, y) in [0, 1] -> integer pixel coordinates."""
    return np.stack([points[:, 0] * w, points[:, 1] * h], 1).round().astype(int)


def draw_landmarks(
    image_bgr: np.ndarray, points: np.ndarray, numbers: bool = True
) -> np.ndarray:
    """Draw a (51, 3) array of raw MediaPipe points (from features.from_holistic_result) on a copy of the image."""
    out = image_bgr.copy()
    h, w = out.shape[:2]
    thick = max(1, w // 400)
    pose = points[F.POSE]
    pose_px = _pixel(pose, w, h)
    pos = {p: i for i, p in enumerate(F.POSE_IDX)}
    for a, b in POSE_CONNECTIONS:
        if np.isfinite(pose[[pos[a], pos[b]], :2]).all():
            cv2.line(
                out,
                tuple(pose_px[pos[a]]),
                tuple(pose_px[pos[b]]),
                COLOURS["pose"],
                2 * thick,
            )
    for i in range(len(pose)):
        if np.isfinite(pose[i, :2]).all():
            cv2.circle(out, tuple(pose_px[i]), 4 * thick, COLOURS["pose"], -1)

    for name, sl in (("left", F.LEFT_HAND), ("right", F.RIGHT_HAND)):
        hand = points[sl]
        if not np.isfinite(hand[:, :2]).all():
            continue
        px = _pixel(hand, w, h)
        for a, b in HAND_CONNECTIONS:
            cv2.line(out, tuple(px[a]), tuple(px[b]), COLOURS[name], thick)
        for i, p in enumerate(px):
            cv2.circle(out, tuple(p), 3 * thick, (255, 255, 255), -1)
            cv2.circle(out, tuple(p), 3 * thick, COLOURS[name], thick)
            if numbers:
                cv2.putText(
                    out,
                    str(i),
                    tuple(p + 4 * thick),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35 * thick,
                    COLOURS[name],
                    thick,
                )
    return out


def show_bgr(image_bgr: np.ndarray, title: str = "", ax=None):
    """Show an OpenCV (BGR) image with matplotlib (which expects RGB)."""
    ax = ax or plt.subplots(figsize=(8, 6))[1]
    ax.imshow(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    ax.set_title(title)
    ax.axis("off")
    return ax


def plot_frame(points: np.ndarray, title: str = "", ax=None):
    """Scatter one frame (51, 3) in its own coordinate system (y axis pointing down, like the image)."""
    ax = ax or plt.subplots(figsize=(5, 5))[1]
    for name, sl, c in (
        ("left hand", F.LEFT_HAND, "tab:blue"),
        ("right hand", F.RIGHT_HAND, "tab:red"),
    ):
        hand = points[sl]
        if np.isfinite(hand).all():
            for a, b in HAND_CONNECTIONS:
                ax.plot(hand[[a, b], 0], hand[[a, b], 1], c=c, lw=1)
            ax.scatter(hand[:, 0], hand[:, 1], s=8, c=c, label=name)
    pose = points[F.POSE]
    if np.isfinite(pose).any():
        ax.scatter(pose[:, 0], pose[:, 1], s=30, c="tab:green", marker="s", label="pose")
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return ax


def plot_trajectory(clip: np.ndarray, point: int = 21, title: str = "", ax=None):
    """Path of one point over time (default: right wrist), coloured from start (dark) to end (light)."""
    ax = ax or plt.subplots(figsize=(5, 5))[1]
    xy = clip[:, point, :2]
    ok = np.isfinite(xy).all(1)
    ax.scatter(xy[ok, 0], xy[ok, 1], c=np.flatnonzero(ok), cmap="viridis", s=15)
    ax.plot(xy[ok, 0], xy[ok, 1], c="grey", lw=0.5)
    pose = np.nanmean(clip[:, F.POSE], axis=0)
    ax.scatter(
        pose[:, 0], pose[:, 1], c="tab:green", marker="s", s=30, label="pose (mean)"
    )
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.legend(fontsize=8)
    return ax
