"""Landmark selection, normalization, resampling and augmentation.

One clip is an array of shape (T, 51, 3): T frames, 51 points, (x, y, z): 21 left-hand, 21 right-hand and
9 pose points. Missing points (hand not detected) are NaN until the very last step.
The same code runs on the Kaggle clips, on our recordings and on live webcam frames.

Part 1 (Kaggle, 250 signs): both hands + pose, body normalization -> 153 numbers per frame (the defaults).
Part 2 (our 6 signs): one hand (collect.dominant_hand), wrist normalization, use_pose=False,
swap_hands=False -> 126 numbers per frame.
"""

import warnings

import numpy as np

N_FRAMES = 30

# MediaPipe pose indices we keep: nose, mouth left/right, shoulders, elbows, wrists.
POSE_IDX = [0, 9, 10, 11, 12, 13, 14, 15, 16]

LEFT_HAND = slice(0, 21)
RIGHT_HAND = slice(21, 42)
POSE = slice(42, 42 + len(POSE_IDX))
N_POINTS = 42 + len(POSE_IDX)  # 51
N_FEATURES = N_POINTS * 3  # 153
N_FEATURES_NO_POSE = 42 * 3  # 126

# Positions inside our 51-point array.
L_SHOULDER, R_SHOULDER = 42 + POSE_IDX.index(11), 42 + POSE_IDX.index(12)
HAND_WRIST, HAND_MIDDLE_MCP = 0, 9

# Point order after a left/right mirror: hands swap, left/right pose points swap.
_pose_mirror = {0: 0, 9: 10, 10: 9, 11: 12, 12: 11, 13: 14, 14: 13, 15: 16, 16: 15}
MIRROR_ORDER = np.array(
    list(range(21, 42))
    + list(range(21))
    + [42 + POSE_IDX.index(_pose_mirror[p]) for p in POSE_IDX]
)


def from_holistic_result(result) -> np.ndarray:
    """One MediaPipe HolisticLandmarkerResult -> (51, 3) array, NaN where nothing was detected."""
    pts = np.full((N_POINTS, 3), np.nan, dtype=np.float32)
    for lms, sl in (
        (result.left_hand_landmarks, LEFT_HAND),
        (result.right_hand_landmarks, RIGHT_HAND),
    ):
        if lms:
            pts[sl] = [(p.x, p.y, p.z) for p in lms]
    if result.pose_landmarks:
        pose = result.pose_landmarks
        pts[POSE] = [(pose[i].x, pose[i].y, pose[i].z) for i in POSE_IDX]
    return pts


def normalize(seq: np.ndarray, mode: str = "body") -> np.ndarray:
    """Make a clip independent of where the signer stands and how far away they are.

    body : centre on the clip's mean shoulder midpoint, divide by mean shoulder width.
           Hand movement and location relative to the body are kept. (Part 1)
    wrist: each hand relative to its own wrist in every frame, divided by hand size;
           pose points use the body normalization. Hand shape is kept, hand movement is removed. (Part 2)
    none : raw MediaPipe coordinates.
    """
    seq = seq.astype(np.float32, copy=True)
    if mode == "none":
        return seq

    shoulders = seq[:, [L_SHOULDER, R_SHOULDER], :2]
    with (
        warnings.catch_warnings()
    ):  # clips without shoulders (one-hand clips) take the fallback below
        warnings.simplefilter("ignore", RuntimeWarning)
        centre = np.nanmean(shoulders.mean(axis=1), axis=0)
        width = np.nanmean(np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=-1))
        if (
            not np.isfinite(width) or width < 1e-3
        ):  # no shoulders visible: fall back to all points
            centre = np.nanmean(seq[..., :2].reshape(-1, 2), axis=0)
            width = 0.3
    if not np.all(np.isfinite(centre)):  # nothing detected at all
        centre = np.zeros(2, dtype=np.float32)

    seq[..., :2] -= centre
    seq /= width

    if mode == "wrist":
        for sl in (LEFT_HAND, RIGHT_HAND):
            hand = seq[:, sl]
            wrist = hand[:, HAND_WRIST : HAND_WRIST + 1]
            size = np.linalg.norm(
                hand[:, HAND_MIDDLE_MCP, :2] - hand[:, HAND_WRIST, :2], axis=-1
            )
            seq[:, sl] = (hand - wrist) / np.maximum(size, 1e-3)[:, None, None]
    elif mode != "body":
        raise ValueError(f"unknown normalization mode: {mode}")
    return seq


def resample_indices(T: int, n: int = N_FRAMES) -> np.ndarray:
    """n evenly spaced frame indices into a clip of length T (repeats frames if T < n)."""
    return np.linspace(0, T - 1, n).round().astype(int)


def time_warp_indices(
    T: int, rng: np.random.Generator, n: int = N_FRAMES, strength: float = 0.5
) -> np.ndarray:
    """Non-uniform resampling: the signing speed changes *within* the clip, plus a small random crop.

    A uniform speed-up would be undone by resampling to n frames, so we warp non-uniformly.
    """
    steps = rng.uniform(1 - strength, 1 + strength, n - 1)
    t = np.concatenate([[0.0], np.cumsum(steps)])
    t /= t[-1]
    start, end = rng.uniform(0.0, 0.1), rng.uniform(0.9, 1.0)
    t = start + t * (end - start)
    return (t * (T - 1)).round().astype(int)


def mirror(
    seq: np.ndarray, centre_x: float = 0.0, swap_hands: bool = True
) -> np.ndarray:
    """Left/right flip: negate x around centre_x AND swap left/right points.

    swap_hands=False keeps each hand in its own slot: for one-hand input (collect.dominant_hand), where the
    slot means "the signing hand", not "the right hand", so a mirrored hand must stay where the model looks.
    """
    out = (seq[:, MIRROR_ORDER] if swap_hands else seq).copy()
    out[..., 0] = 2 * centre_x - out[..., 0]
    return out


def rotate_scale(
    seq: np.ndarray,
    rng: np.random.Generator,
    max_deg: float = 15,
    scale: float = 0.1,
    centre: float = 0.0,
) -> np.ndarray:
    """Small random rotation (in the image plane) and zoom around (centre, centre)."""
    a = np.deg2rad(rng.uniform(-max_deg, max_deg))
    s = rng.uniform(1 - scale, 1 + scale)
    rot = s * np.array(
        [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32
    )
    out = seq.copy()
    out[..., :2] = (seq[..., :2] - centre) @ rot.T + centre
    out[..., 2] *= s
    return out


def frame_dropout(
    seq: np.ndarray, rng: np.random.Generator, p: float = 0.1
) -> np.ndarray:
    """Randomly blank whole frames, like MediaPipe missing a detection."""
    out = seq.copy()
    out[rng.random(len(seq)) < p] = np.nan
    return out


def to_features(seq30: np.ndarray, use_pose: bool = True) -> np.ndarray:
    """(30, 51, 3) with NaN -> (30, 153) model input (126 without pose), missing values = 0."""
    if not use_pose:
        seq30 = seq30[:, :42]
    return np.nan_to_num(seq30, nan=0.0).reshape(len(seq30), -1).astype(np.float32)


def clip_to_input(
    norm_seq: np.ndarray,
    augment: bool = False,
    rng: np.random.Generator | None = None,
    use_pose: bool = True,
    n: int = N_FRAMES,
    centre: float = 0.0,
    swap_hands: bool = True,
) -> np.ndarray:
    """Normalized clip (T, 51, 3) -> model input (n, F). Augmentation only when augment=True.

    centre is the x/y origin used by mirror and rotation: 0 after body/wrist normalization,
    0.5 for raw MediaPipe coordinates (mode "none").
    """
    T = len(norm_seq)
    if not augment:
        return to_features(norm_seq[resample_indices(T, n)], use_pose)
    seq = norm_seq[time_warp_indices(T, rng, n)]
    if rng.random() < 0.5:
        seq = mirror(seq, centre, swap_hands)
    seq = rotate_scale(seq, rng, centre=centre)
    seq = frame_dropout(seq, rng)
    return to_features(seq, use_pose)
