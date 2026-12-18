import itertools

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from slr import collect as C
from slr import data as D
from slr import features as F
from slr import model as M
from slr import quiz as Q
from slr import viz


@pytest.fixture
def clip():
    rng = np.random.default_rng(0)
    c = rng.uniform(0.2, 0.8, (40, F.N_POINTS, 3)).astype(np.float32)
    c[5:10, F.LEFT_HAND] = np.nan  # left hand missing for some frames
    return c


def test_feature_shapes(clip):
    x = F.clip_to_input(F.normalize(clip))
    assert x.shape == (30, F.N_FEATURES) == (30, 153)
    assert np.isfinite(x).all()
    assert F.clip_to_input(F.normalize(clip), use_pose=False).shape == (30, 126)


def test_short_clip_is_upsampled(clip):
    assert F.clip_to_input(F.normalize(clip[:7])).shape == (30, 153)


def test_augmented_shapes(clip):
    rng = np.random.default_rng(1)
    for mode in ("body", "wrist", "none"):
        x = F.clip_to_input(F.normalize(clip, mode), augment=True, rng=rng)
        assert x.shape == (30, 153) and np.isfinite(x).all()


def test_body_normalization_centres_shoulders(clip):
    n = F.normalize(clip, "body")
    mid = n[:, [F.L_SHOULDER, F.R_SHOULDER], :2].mean(1).mean(0)
    width = np.linalg.norm(
        n[:, F.L_SHOULDER, :2] - n[:, F.R_SHOULDER, :2], axis=-1
    ).mean()
    np.testing.assert_allclose(mid, 0, atol=1e-5)
    np.testing.assert_allclose(width, 1, atol=1e-5)


def test_wrist_normalization_puts_wrist_at_origin(clip):
    n = F.normalize(clip, "wrist")
    np.testing.assert_allclose(n[:, 21 + F.HAND_WRIST], 0, atol=1e-6)


def test_normalization_ignores_position_and_distance(clip):
    moved = clip.copy()
    moved[..., :2] = moved[..., :2] * 0.5 + 0.2  # signer further away and shifted
    moved[..., 2] *= 0.5
    for mode in ("body", "wrist"):
        np.testing.assert_allclose(F.normalize(clip, mode), F.normalize(moved, mode), atol=1e-4)


def test_one_hand_clip_normalizes_without_warnings(clip):
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        F.normalize(C.dominant_hand(clip), "wrist")


def test_mirror_swaps_hands_and_twice_is_identity(clip):
    m = F.mirror(clip)
    np.testing.assert_allclose(m[:, F.RIGHT_HAND, 0], -clip[:, F.LEFT_HAND, 0])
    np.testing.assert_allclose(m[:, F.L_SHOULDER, 0], -clip[:, F.R_SHOULDER, 0])
    np.testing.assert_allclose(F.mirror(m), clip)


def test_one_hand_augmentation_mirrors_inside_the_right_slot(clip):
    """The app always puts the signing hand in the right slot, so augmentation must mirror it there."""
    hand = C.dominant_hand(clip)
    m = F.mirror(hand, swap_hands=False)
    np.testing.assert_allclose(m[:, F.RIGHT_HAND, 0], -hand[:, F.RIGHT_HAND, 0])
    assert np.isnan(m[:, F.LEFT_HAND]).all()
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = F.clip_to_input(F.normalize(hand, "wrist"), True, rng, use_pose=False, swap_hands=False)
        assert not x[:, :63].any() and x[:, 63:].any()  # left slot stays empty, right slot holds the hand


def test_load_clip_from_kaggle_format(tmp_path):
    rows = []
    for frame in (20, 21):
        for kind, n in (("face", 468), ("left_hand", 21), ("pose", 33), ("right_hand", 21)):
            for i in range(n):
                if kind == "left_hand" and frame == 21:  # a missing hand: x, y and z are all NaN
                    rows.append((frame, kind, i, np.nan, np.nan, np.nan))
                else:
                    rows.append((frame, kind, i, frame + i / 100, 0.5, 0.0))
    df = pd.DataFrame(rows, columns=["frame", "type", "landmark_index", "x", "y", "z"])
    df.to_parquet(tmp_path / "clip.parquet")
    clip = D.load_clip(tmp_path / "clip.parquet")
    assert clip.shape == (2, F.N_POINTS, 3)
    assert clip[0, 21 + 4, 0] == np.float32(20.04)  # right hand point 4 of the first frame
    assert np.isnan(clip[1, F.LEFT_HAND]).all()  # left hand missing in the second frame
    np.testing.assert_allclose(clip[0, F.POSE, 0], [20 + i / 100 for i in F.POSE_IDX], rtol=1e-6)


def test_processed_roundtrip_and_signer_split(tmp_path):
    d = D.make_synthetic(n_clips=200, n_classes=5)
    D.save_processed(tmp_path / "p.npz", D.clips_from(d), d["labels"], d["participants"], d["sequence_ids"], d["signs"])
    back = D.load_processed(tmp_path / "p.npz")
    assert [len(c) for c in D.clips_from(back)] == [len(c) for c in D.clips_from(d)]
    split = D.signer_split(back["participants"], n_val=3, n_test=3)
    assert not set(split["test"]) & set(split["train"]) and not set(split["val"]) & set(split["train"])
    idx = D.split_indices(back["participants"], split)
    assert sum(len(v) for v in idx.values()) == len(back["labels"])
    D.save_split(tmp_path / "split.json", split)
    assert D.load_split(tmp_path / "split.json") == split


def test_time_warp_indices_monotone_and_in_range():
    rng = np.random.default_rng(0)
    for T in (3, 30, 200):
        idx = F.time_warp_indices(T, rng)
        assert len(idx) == 30 and idx.min() >= 0 and idx.max() <= T - 1
        assert (np.diff(idx) >= 0).all()


def _copy_lstm(ours: M.LSTMLayer, ref: nn.LSTM, suffix=""):
    with torch.no_grad():
        ours.W.weight.copy_(getattr(ref, "weight_ih_l0" + suffix))
        ours.W.bias.copy_(
            getattr(ref, "bias_ih_l0" + suffix) + getattr(ref, "bias_hh_l0" + suffix)
        )
        ours.U.weight.copy_(getattr(ref, "weight_hh_l0" + suffix))


def test_lstm_matches_pytorch():
    torch.manual_seed(0)
    ref = nn.LSTM(16, 8, batch_first=True)
    ours = M.LSTMLayer(16, 8)
    _copy_lstm(ours, ref)
    x = torch.randn(4, 30, 16)
    torch.testing.assert_close(ours(x), ref(x)[0], atol=1e-5, rtol=1e-5)


def test_bilstm_matches_pytorch():
    torch.manual_seed(0)
    ref = nn.LSTM(16, 8, batch_first=True, bidirectional=True)
    ours = M.Recurrent("lstm", 16, 8, bidirectional=True)
    _copy_lstm(ours.fw, ref)
    _copy_lstm(ours.bw, ref, "_reverse")
    x = torch.randn(4, 30, 16)
    torch.testing.assert_close(ours(x), ref(x)[0], atol=1e-5, rtol=1e-5)


def test_gru_matches_pytorch():
    torch.manual_seed(0)
    ref = nn.GRU(16, 8, batch_first=True)
    ours = M.GRULayer(16, 8)
    with torch.no_grad():
        ours.W.weight.copy_(ref.weight_ih_l0)
        ours.W.bias.copy_(ref.bias_ih_l0)
        ours.U.weight.copy_(ref.weight_hh_l0)
        ours.U.bias.copy_(ref.bias_hh_l0)
    x = torch.randn(4, 30, 16)
    torch.testing.assert_close(ours(x), ref(x)[0], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "cfg",
    [
        {},
        {"attention": False},
        {"bidirectional": False},
        {"cell": "gru"},
        {"arch": "cnn"},
        {"in_dim": 153},
    ],
)
def test_models_output_shape(cfg):
    model = M.build_model({"in_dim": 126, "n_classes": 6, **cfg})
    logits, att = model(torch.randn(3, 30, cfg.get("in_dim", 126)))
    assert logits.shape == (3, 6)
    if cfg.get("arch") != "cnn" and cfg.get("attention", True):
        assert att.shape == (3, 30)
        torch.testing.assert_close(att.sum(1), torch.ones(3))


def test_draw_landmarks_runs():
    image = np.zeros((480, 640, 3), np.uint8)
    pts = np.random.default_rng(0).uniform(0.2, 0.8, (F.N_POINTS, 3)).astype(np.float32)
    pts[F.LEFT_HAND] = np.nan
    out = viz.draw_landmarks(image, pts)
    assert out.shape == image.shape and out.any()


def test_dominant_hand_keeps_hand_seen_more(clip):
    c = clip.copy()
    c[:, F.RIGHT_HAND] = np.nan
    c[3:6, F.RIGHT_HAND] = 0.5  # right hand only in 3 frames, left hand in 35
    out = C.dominant_hand(c)
    assert out.shape == (35, F.N_POINTS, 3)
    np.testing.assert_array_equal(
        out[:, F.RIGHT_HAND], clip[np.isfinite(clip[:, 0, 0]), F.LEFT_HAND]
    )
    assert np.isnan(out[:, F.LEFT_HAND]).all() and np.isnan(out[:, F.POSE]).all()
    assert F.clip_to_input(F.normalize(out, "wrist"), use_pose=False).shape == (30, 126)


def test_save_clip_uses_next_free_index(tmp_path):
    folder = C.clip_folder(tmp_path, 3, "a")
    pts = np.zeros((30, F.N_POINTS, 3), np.float32)
    assert [C.save_clip(folder, pts).name for _ in range(2)] == [
        "seq_00.npy",
        "seq_01.npy",
    ]
    (folder / "seq_00.npy").unlink()
    assert C.save_clip(folder, pts).name == "seq_00.npy"
    assert C.count_clips(folder) == 2


def test_build_dataset_from_recordings(tmp_path):
    for person, sign, n in ((1, "one", 30), (2, "c", 25)):
        C.save_clip(
            C.clip_folder(tmp_path / "raw", person, sign),
            np.full((n, F.N_POINTS, 3), 0.4, np.float32),
        )
    C.build_dataset(tmp_path / "custom.npz", C.load_recorded(tmp_path / "raw"))
    d = D.load_processed(tmp_path / "custom.npz")
    assert list(d["signs"]) == C.SIGNS
    assert list(d["labels"]) == [0, 5] and list(d["participants"]) == [1, 2]
    assert [len(c) for c in D.clips_from(d)] == [30, 25]


def _probs(sign, conf=0.9):
    p = np.full(len(C.SIGNS), (1 - conf) / (len(C.SIGNS) - 1))
    p[C.SIGNS.index(sign)] = conf
    return p


def test_new_quiz_each_sign_per_round_never_twice_in_a_row():
    for seed in range(20):
        order = Q.new_quiz(12, seed)["order"]
        assert sorted(order) == sorted(C.SIGNS * 2)
        assert all(a != b for a, b in itertools.pairwise(order))


def test_judge_statuses():
    assert Q.judge("a", None, 0.5)[0] == "no_hand"
    assert Q.judge("a", _probs("a"), 0.5)[0] == "correct"
    assert Q.judge("a", _probs("a", 0.4), 0.5)[0] == "unsure"
    assert Q.judge("a", _probs("b"), 0.5)[0] == "wrong"


def test_quiz_scores_first_clear_attempt_only():
    s = Q.new_quiz(3, seed=0)
    first = Q.current(s)
    other = next(x for x in C.SIGNS if x != first)
    s, _, status = Q.quiz_answer(s, None, 0.5)  # no hand: not scored, try again
    assert status == "no_hand" and not s["scored"]
    s, _, status = Q.quiz_answer(s, _probs(other), 0.5)
    assert status == "wrong" and s["missed"] == [first]
    s, msg, _ = Q.quiz_answer(
        s, _probs(first), 0.5
    )  # right on the 2nd try: practice only
    assert s["score"] == 0 and "practice" in msg
    s = Q.quiz_next(s)
    s, _, _ = Q.quiz_answer(s, _probs(Q.current(s)), 0.5)
    assert s["score"] == 1
    s = Q.quiz_next(Q.quiz_next(s))  # third sign skipped -> missed
    assert Q.finished(s) and s["score"] == 1 and len(s["missed"]) == 2
    assert "1 / 3" in Q.progress_text(s) and "1 / 3" in Q.prompt_html(s)
    assert Q.quiz_next(s) == s  # nothing after the end


def test_reveal_gives_up_the_point():
    s = Q.quiz_reveal(Q.new_quiz(2, seed=1))
    s, _, _ = Q.quiz_answer(s, _probs(Q.current(s)), 0.5)
    assert s["score"] == 0 and s["missed"] == [Q.current(s)]


def test_predict_probs(clip):
    model = M.build_model({"in_dim": 126, "n_classes": 6, "hidden": 16}).eval()
    probs = Q.predict_probs(model, clip)
    assert probs.shape == (6,) and np.isclose(probs.sum(), 1)
    no_hands = clip.copy()
    no_hands[:, :42] = np.nan
    assert Q.predict_probs(model, no_hands) is None


def test_result_html_colours_by_status():
    html = Q.result_html(*Q.judge("b", _probs("b"), 0.5))
    assert "banner-correct" in html and "<b>B</b>" in html and "**" not in html
    assert "banner-wrong" in Q.result_html(*Q.judge("c", _probs("b"), 0.5))
    assert Q.result_html("correct", "") == ""
