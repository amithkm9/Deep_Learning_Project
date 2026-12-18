"""Our own dataset of the 6 LearnSign signs: webcam recording and saving the clips in the processed .npz format
(data.save_processed).

Recording follows the old LearnSign collect_data.py: press a key when ready, 3-second countdown, record until
30 frames have a hand (give up after 120 frames), keep the clip if at least 70% of them were found. Differences:
the LearnSign reference video is shown first, we store MediaPipe Holistic points (both hands + pose, 51 points)
instead of one hand, and every clip is replayed so it can be kept or redone before it is saved.
"""

import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from slr import data as D
from slr import features as F
from slr import viz, webcam

SIGNS = [
    "one",
    "two",
    "three",
    "a",
    "b",
    "c",
]  # the 6 signs of the LearnSign app, in this class order
N_HAND_FRAMES = 30
MAX_FRAMES = 120

_VIDEO_URL = "https://raw.githubusercontent.com/amithkm9/LearnSign_pro/main/public/assets/videos/signs/{}.webm"
_VIDEO_NAME = {"one": "1", "two": "2", "three": "3", "a": "A", "b": "B", "c": "C"}

WINDOW = "sign recording"
GREEN, RED, YELLOW = (0, 200, 0), (0, 0, 255), (0, 220, 255)  # BGR


def download(url: str, path) -> Path:
    """Download once; later calls reuse the file."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def reference_videos(folder) -> dict[str, Path]:
    """The LearnSign demonstration video of each sign."""
    return {
        sign: download(_VIDEO_URL.format(name), Path(folder) / f"{sign}.webm")
        for sign, name in _VIDEO_NAME.items()
    }


# ---------------------------------------------------------------- recording


def has_hand(points: np.ndarray) -> bool:
    return bool(
        np.isfinite(points[F.LEFT_HAND, 0]).all()
        or np.isfinite(points[F.RIGHT_HAND, 0]).all()
    )


def _put_lines(image, lines, colour=GREEN):
    for i, line in enumerate(lines):
        cv2.putText(
            image, line, (15, 40 + 38 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, colour, 2
        )
    return image


def _mirror_view(frame, points):
    """Camera frame with landmarks, flipped like a mirror. Text is added after the flip so it stays readable."""
    return cv2.flip(viz.draw_landmarks(frame, points, numbers=False), 1)


def _key(delay_ms: int = 1) -> str:
    k = cv2.waitKey(delay_ms) & 0xFF
    return "" if k == 255 else chr(k).lower()


def show_reference(video_frames: list[np.ndarray], sign: str) -> bool:
    """Loop the demonstration until SPACE (returns True) or Q (returns False)."""
    i = 0
    while True:
        image = video_frames[i % len(video_frames)].copy()
        cv2.imshow(
            WINDOW,
            _put_lines(
                image, [f"Watch: {sign.upper()}", "SPACE = ready   Q = quit"], YELLOW
            ),
        )
        k = _key(40)
        if k in (" ", "q"):
            return k == " "
        i += 1


def _wait_ready(cap, holistic, lines) -> str:
    """Live mirror view until SPACE (record), R (watch the reference again) or Q (quit)."""
    while True:
        ok, frame = cap.read()
        if ok:
            cv2.imshow(
                WINDOW, _put_lines(_mirror_view(frame, holistic.points(frame)), lines)
            )
        k = _key(1)
        if k in (" ", "r", "q"):
            return k


def _countdown(cap, holistic, seconds: int = 3):
    end = time.perf_counter() + seconds
    while (left := end - time.perf_counter()) > 0:
        ok, frame = cap.read()
        if ok:
            view = _mirror_view(frame, holistic.points(frame))
            centre = (view.shape[1] // 2 - 30, view.shape[0] // 2)
            cv2.putText(
                view, str(int(left) + 1), centre, cv2.FONT_HERSHEY_SIMPLEX, 4, RED, 6
            )
            cv2.imshow(WINDOW, view)
        cv2.waitKey(1)


def _record(cap, holistic) -> tuple[np.ndarray, list[np.ndarray]]:
    """As in the old script: keep frames with a hand until there are N_HAND_FRAMES, give up after MAX_FRAMES.

    Returns the points (T, 51, 3) of the frames with a hand and those camera frames (for the replay).
    """
    points, frames = [], []
    for _ in range(MAX_FRAMES):
        ok, frame = cap.read()
        if not ok:
            continue
        p = holistic.points(frame)
        if has_hand(p):
            points.append(p)
            frames.append(frame)
        view = _mirror_view(frame, p)
        cv2.imshow(
            WINDOW, _put_lines(view, [f"RECORDING {len(points)}/{N_HAND_FRAMES}"], RED)
        )
        cv2.waitKey(40)  # same pace as the old script
        if len(points) == N_HAND_FRAMES:
            break
    return np.array(points, dtype=np.float32).reshape(-1, F.N_POINTS, 3), frames


def _review(points, frames, sign: str) -> str:
    """Replay the clip until K (keep), D (redo) or Q (quit without saving it)."""
    i = 0
    while True:
        j = i % len(frames)
        view = _put_lines(
            _mirror_view(frames[j], points[j]),
            [f"Was this {sign.upper()}?", "K = keep   D = redo   Q = quit"],
            YELLOW,
        )
        cv2.imshow(WINDOW, view)
        k = _key(60)
        if k in ("k", "d", "q"):
            return k
        i += 1


def clip_folder(raw_dir, signer: int, sign: str) -> Path:
    return Path(raw_dir) / f"p{signer:02d}" / sign


def count_clips(folder) -> int:
    return len(list(Path(folder).glob("seq_*.npy")))


def save_clip(folder, points: np.ndarray) -> Path:
    """Save as the next free seq_NN.npy, so a stopped session can continue."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    k = 0
    while (folder / f"seq_{k:02d}.npy").exists():
        k += 1
    path = folder / f"seq_{k:02d}.npy"
    np.save(path, points.astype(np.float32))
    return path


def collect(
    raw_dir,
    signer: int,
    holistic,
    videos: dict,
    n_per_sign: int = 20,
    signs=SIGNS,
    camera: int = 0,
):
    """Record one signer until every sign has n_per_sign kept clips. Q stops; running it again continues."""
    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise RuntimeError(
            "Cannot open the webcam. On macOS allow camera access for the app running Jupyter "
            "(System Settings -> Privacy & Security -> Camera), then restart it."
        )
    try:
        for sign in signs:
            folder = clip_folder(raw_dir, signer, sign)
            if count_clips(folder) >= n_per_sign:
                continue
            demo = webcam.read_video(videos[sign])
            if not show_reference(demo, sign):
                return
            while (n := count_clips(folder)) < n_per_sign:
                lines = [
                    f"Sign: {sign.upper()}   clip {n + 1}/{n_per_sign}",
                    "SPACE = record   R = watch   Q = quit",
                ]
                k = _wait_ready(cap, holistic, lines)
                if k == "q" or (k == "r" and not show_reference(demo, sign)):
                    return
                if k == "r":
                    continue
                _countdown(cap, holistic)
                points, frames = _record(cap, holistic)
                if len(points) < 0.7 * N_HAND_FRAMES:  # the old script's rule
                    print(
                        f"{sign}: hand found in only {len(points)} frames, recording again"
                    )
                    continue
                answer = _review(points, frames, sign)
                if answer == "q":
                    return
                if answer == "k":
                    save_clip(folder, points)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        for _ in range(5):  # macOS closes the window only after a few event-loop turns
            cv2.waitKey(1)


# ---------------------------------------------------------------- loading and saving


def load_recorded(raw_dir) -> list[tuple[int, str, np.ndarray]]:
    """(signer, sign, clip) for every clip saved by collect()."""
    out = []
    for person in sorted(Path(raw_dir).glob("p[0-9]*")):
        for sign in SIGNS:
            for f in sorted((person / sign).glob("seq_*.npy")):
                out.append((int(person.name[1:]), sign, np.load(f, allow_pickle=False)))
    return out


def build_dataset(path, recorded):
    """Recorded clips -> the processed .npz format (D.load_processed reads it)."""
    items = list(recorded)
    D.save_processed(
        path,
        clips=[clip for _, _, clip in items],
        labels=[SIGNS.index(sign) for _, sign, _ in items],
        participants=[p for p, _, _ in items],
        sequence_ids=np.arange(len(items)),
        signs=SIGNS,
    )


def dominant_hand(clip: np.ndarray) -> np.ndarray:
    """Keep only the hand seen in more frames, moved to the right-hand slot, and only the frames where it was seen.

    The model then sees one hand only, whichever hand the person signs with (mirror augmentation covers both).
    """
    left, right = (
        np.isfinite(clip[:, sl, 0]).all(axis=1) for sl in (F.LEFT_HAND, F.RIGHT_HAND)
    )
    sl, seen = (
        (F.LEFT_HAND, left) if left.sum() > right.sum() else (F.RIGHT_HAND, right)
    )
    out = np.full((seen.sum(), F.N_POINTS, 3), np.nan, dtype=np.float32)
    out[:, F.RIGHT_HAND] = clip[seen, sl]
    return out
