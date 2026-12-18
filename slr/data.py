"""Reading the Kaggle asl-signs parquet files (Part 1), the processed .npz (both parts), the signer split,
and the PyTorch Dataset."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from slr import features as F

# Kaggle landmark type -> offset in our 51-point array; pose points use a lookup table.
_POSE_LOOKUP = np.full(33, -1)
_POSE_LOOKUP[F.POSE_IDX] = np.arange(42, F.N_POINTS)


def load_clip(path: str | Path) -> np.ndarray:
    """One Kaggle parquet file -> (T, 51, 3) float32, NaN where a point is missing."""
    df = pd.read_parquet(
        path, columns=["frame", "type", "landmark_index", "x", "y", "z"]
    )
    df = df[df["type"] != "face"]
    frames = np.sort(df["frame"].unique())
    t = np.searchsorted(frames, df["frame"].to_numpy())
    idx = df["landmark_index"].to_numpy()
    kind = df["type"].to_numpy()
    point = np.where(
        kind == "left_hand",
        idx,
        np.where(kind == "right_hand", 21 + idx, _POSE_LOOKUP[np.minimum(idx, 32)]),
    )
    keep = point >= 0
    out = np.full((len(frames), F.N_POINTS, 3), np.nan, dtype=np.float32)
    out[t[keep], point[keep]] = df[["x", "y", "z"]].to_numpy(np.float32)[keep]
    return out


def extract_all(paths: list[Path], workers: int = 8, chunksize: int = 64):
    """Read every clip in parallel. Yields (T, 51, 3) arrays in the order of `paths`."""
    with ProcessPoolExecutor(workers) as pool:
        yield from pool.map(load_clip, paths, chunksize=chunksize)


def save_processed(path, clips, labels, participants, sequence_ids, signs):
    """Store variable-length clips as one big frame array plus offsets (compact, fast to load)."""
    lengths = np.array([len(c) for c in clips])
    np.savez(
        path,
        frames=np.concatenate(clips).astype(np.float16),
        offsets=np.concatenate([[0], np.cumsum(lengths)]),
        labels=np.asarray(labels),
        participants=np.asarray(participants),
        sequence_ids=np.asarray(sequence_ids),
        signs=np.asarray(signs, dtype=str),
    )


def load_processed(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def clips_from(data: dict) -> list[np.ndarray]:
    """Split the frame array back into a list of (T, 51, 3) float32 clips."""
    frames, off = data["frames"], data["offsets"]
    return [frames[off[i] : off[i + 1]].astype(np.float32) for i in range(len(off) - 1)]


def signer_split(
    participants: np.ndarray, n_val: int = 3, n_test: int = 3, seed: int = 0
) -> dict:
    """Split *people*, not clips: val/test signers never appear in training."""
    people = np.unique(participants)
    np.random.default_rng(seed).shuffle(people)
    groups = {
        "test": people[:n_test],
        "val": people[n_test : n_test + n_val],
        "train": people[n_test + n_val :],
    }
    return {k: sorted(int(p) for p in v) for k, v in groups.items()}


def split_indices(participants: np.ndarray, split: dict) -> dict:
    return {k: np.flatnonzero(np.isin(participants, v)) for k, v in split.items()}


def save_split(path, split: dict):
    Path(path).write_text(json.dumps(split, indent=2))


def load_split(path) -> dict:
    return json.loads(Path(path).read_text())


class SignDataset(Dataset):
    """Normalizes every clip once, then resamples (and augments) on each access."""

    def __init__(
        self,
        clips,
        labels,
        norm="body",
        augment=False,
        use_pose=True,
        seed=0,
        swap_hands=True,
    ):
        self.clips = [F.normalize(c, norm) for c in clips]
        self.labels = np.asarray(labels)
        self.augment, self.use_pose, self.swap_hands = augment, use_pose, swap_hands
        self.centre = 0.5 if norm == "none" else 0.0
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        x = F.clip_to_input(
            self.clips[i],
            self.augment,
            self.rng,
            self.use_pose,
            centre=self.centre,
            swap_hands=self.swap_hands,
        )
        return torch.from_numpy(x), int(self.labels[i])


def make_synthetic(n_clips=3000, n_classes=10, n_participants=21, seed=0) -> dict:
    """Fake data with the same format as the processed Kaggle data, for smoke tests.

    Each class has its own hand shape and movement path; signers differ in position,
    size and speed; some frames have a missing hand.
    """
    rng = np.random.default_rng(seed)
    shapes = rng.normal(0, 0.03, (n_classes, 21, 3))
    paths = rng.normal(0, 1, (n_classes, 2))
    clips, labels, people = [], [], []
    for _ in range(n_clips):
        c, p = rng.integers(n_classes), rng.integers(n_participants)
        T = rng.integers(10, 60)
        t = np.linspace(0, 1, T)[:, None]
        body_x, body_y, size = (
            0.5 + rng.normal(0, 0.05),
            0.6 + rng.normal(0, 0.05),
            rng.uniform(0.8, 1.2),
        )
        clip = np.full((T, F.N_POINTS, 3), np.nan, dtype=np.float32)
        pose = np.array(
            [
                [0, -0.25],
                [-0.03, -0.2],
                [0.03, -0.2],
                [-0.15, 0],
                [0.15, 0],
                [-0.2, 0.2],
                [0.2, 0.2],
                [-0.15, 0.35],
                [0.15, 0.35],
            ]
        )
        clip[:, F.POSE, :2] = (pose * size + [body_x, body_y])[None]
        clip[:, F.POSE, 2] = 0
        wrist = (
            np.concatenate(
                [np.sin(np.pi * t * (1 + abs(paths[c, 0]))), t * paths[c, 1]], axis=1
            )
            * 0.1
            * size
        )
        hand = (
            shapes[c][None] * size
            + np.concatenate(
                [wrist + [body_x + 0.1, body_y - 0.1], np.zeros((T, 1))], 1
            )[:, None]
        )
        clip[:, F.RIGHT_HAND] = hand + rng.normal(0, 0.003, hand.shape)
        clip[rng.random(T) < 0.1, F.RIGHT_HAND] = np.nan
        clips.append(clip)
        labels.append(c)
        people.append(p)
    lengths = np.array([len(c) for c in clips])
    return {
        "frames": np.concatenate(clips).astype(np.float16),
        "offsets": np.concatenate([[0], np.cumsum(lengths)]),
        "labels": np.array(labels),
        "participants": np.array(people),
        "sequence_ids": np.arange(n_clips),
        "signs": np.array([f"sign_{i}" for i in range(n_classes)]),
    }
