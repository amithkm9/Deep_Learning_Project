"""Figures and tables for the report, made only from the saved runs and data (nothing is trained here).

Run from the project folder:  uv run python report/make_figures.py
Writes report/fig/*.pdf and report/tables/*.tex, and prints the numbers quoted in the text.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

from slr import collect as C
from slr import data as D
from slr import features as F
from slr import model as M
from slr import quiz as Q
from slr import train as T

ROOT = Path(__file__).resolve().parent.parent
FIG, TAB = ROOT / "report" / "fig", ROOT / "report" / "tables"
KAGGLE, COMPARE = ROOT / "runs" / "kaggle", ROOT / "runs" / "compare" / "clips"
BLUE, ORANGE, GREY = (
    "#257de0",
    "#f47230",
    "#666666",
)  # dataviz reference palette, slots 1 and 2
COL_W = 3.25  # CVPR column width, inches

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.5,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)

FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)


def load(name: str) -> dict:
    return json.loads((KAGGLE / name / "results.json").read_text())


# ---------------------------------------------------------------- Table 1: Kaggle runs
GROUPS = [
    ("Proposed", [("bilstm_attention", "BiLSTM + attention")]),
    (
        "Comparison models",
        [
            ("cnn1d", "1D-CNN"),
            ("bigru_attention", "BiGRU + attention"),
            ("lstm_one_way", "LSTM, one direction"),
            ("bilstm_no_attention", "BiLSTM, mean pool"),
        ],
    ),
    (
        "Ablations of the proposed model",
        [
            ("wrist_normalization", "wrist norm., not body"),
            ("no_pose", "no pose points"),
            ("no_normalization", "no normalization"),
            ("no_augmentation", "no augmentation"),
        ],
    ),
]
runs = {name: load(name) for _, rows in GROUPS for name, _ in rows}
main = runs["bilstm_attention"]
assert round(main["top1"], 3) == 0.540 and round(main["top5"], 3) == 0.781, main
best = {k: max(r[k] for r in runs.values()) for k in ("top1", "top5", "macro_f1")}


def cell(r, k):
    s = f"{100 * r[k]:.1f}"
    return rf"\textbf{{{s}}}" if r[k] == best[k] else s


lines = [
    r"\begin{tabular}{@{}lccccc@{}}",
    r"\toprule",
    r"Model & Top-1 & Top-5 & F1 & $\Delta$Top-1 & ms \\",
    r"\midrule",
]
for g, (title, rows) in enumerate(GROUPS):
    if g:
        lines.append(r"\midrule")
    lines.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
    for name, label in rows:
        r = runs[name]
        delta = (
            "--"
            if name == "bilstm_attention"
            else f"${100 * (r['top1'] - main['top1']):+.1f}$"
        )
        lines.append(
            f"\\hspace{{0.6em}}{label} & {cell(r, 'top1')} & {cell(r, 'top5')} & {cell(r, 'macro_f1')} & "
            f"{delta} & {r['cpu_ms']:.1f} \\\\"
        )
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "kaggle_results.tex").write_text("\n".join(lines) + "\n")
print("params:", {k: f"{r['params']:,}" for k, r in runs.items()})

# ---------------------------------------------------------------- Figure 2: training curves + attention
hist = json.loads((KAGGLE / "bilstm_attention" / "history.json").read_text())
data = D.load_processed(ROOT / "data" / "processed" / "landmarks_kaggle.npz")
split = D.load_split(ROOT / "data" / "processed" / "split_kaggle.json")
idx = D.split_indices(data["participants"], split)
clips, labels, signs = D.clips_from(data), data["labels"], data["signs"]
lengths = np.diff(data["offsets"])
print(
    f"kaggle: {len(labels):,} clips, {len(signs)} signs, {len(np.unique(data['participants']))} signers; "
    f"frames median {np.median(lengths):.0f}, mean {lengths.mean():.1f}, min {lengths.min()}, max {lengths.max()}; "
    + ", ".join(
        f"{k} {len(v):,} clips / {len(split[k])} signers" for k, v in idx.items()
    )
)

cfg = json.loads((KAGGLE / "bilstm_attention" / "config.json").read_text())
model = M.build_model(cfg)
model.load_state_dict(
    torch.load(KAGGLE / "bilstm_attention" / "model.pt", map_location="cpu")
)
test_ds = D.SignDataset(
    [clips[i] for i in idx["test"]], labels[idx["test"]], norm="body"
)
logits, y, att = T.predict(
    model, T.make_loader(test_ds, batch_size=512), T.get_device()
)
m = T.metrics(logits, y)
assert abs(m["top1"] - main["top1"]) < 1e-9, (
    m,
    main,
)  # same test result as the saved run
print("top confusions:", T.top_confusions(logits, y, signs, k=8))
pred = logits.argmax(1)
per_class = np.array([(pred[y == c] == c).mean() for c in range(len(signs))])
order = np.argsort(per_class)
print("hardest:", [(signs[c], round(per_class[c], 2)) for c in order[:6]])
print("easiest:", [(signs[c], round(per_class[c], 2)) for c in order[::-1][:6]])
print(
    f"signs with test accuracy >= 0.8: {(per_class >= 0.8).sum()}, < 0.2: {(per_class < 0.2).sum()}"
)

fig, (a1, a2) = plt.subplots(
    1, 2, figsize=(COL_W, 1.7), gridspec_kw={"width_ratios": [1.15, 1]}
)
ep = np.arange(1, len(hist["val_acc"]) + 1)
a1.plot(ep, hist["train_acc"], color=BLUE, label="train (augmented)")
a1.plot(ep, hist["val_acc"], color=ORANGE, label="validation signers")
a1.set_xlabel("epoch")
a1.set_ylabel("accuracy")
a1.set_ylim(0, 1.0)
a1.legend(frameon=False, loc="lower right", handlelength=1.2)
a1.set_title("(a) training", loc="left")
a2.bar(np.arange(1, 31), att.mean(0), color=BLUE, width=0.75)
a2.axhline(1 / 30, color=GREY, lw=0.8, ls="--")
a2.text(
    30.5,
    1 / 30 - 0.001,
    "uniform",
    color=GREY,
    fontsize=6.5,
    ha="right",
    va="top",
    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5},
)
a2.set_xlabel("frame")
a2.set_ylabel("mean weight")
a2.set_title("(b) attention, test signers", loc="left")
fig.tight_layout(w_pad=0.8)
fig.savefig(FIG / "kaggle_training_attention.pdf")
plt.close(fig)
print(
    f"attention: frames 1-5 {att.mean(0)[:5].sum():.3f}, 26-30 {att.mean(0)[-5:].sum():.3f}, "
    f"max frame {att.mean(0).argmax() + 1}"
)

# ---------------------------------------------------------------- Figure 1: one real test clip (overview)
# A correctly classified test clip with a typical (not maximal) confidence, so the runner-up signs are visible;
# among those that show the arms and one hand in most frames, the one whose wrist moves the most.
probs = np.exp(logits - logits.max(1, keepdims=True))
probs /= probs.sum(1, keepdims=True)
test_clips = [clips[i] for i in idx["test"]]


def usable(c):
    hands = [
        np.isfinite(c[:, sl, 0]).all(1).mean() for sl in (F.LEFT_HAND, F.RIGHT_HAND)
    ]
    arms = np.isfinite(c[:, F.POSE][:, 3:9, 0]).all()  # shoulders, elbows, wrists
    return len(c) >= 20 and arms and max(hands) >= 0.9


def wrist_motion(c):
    n = F.normalize(c, "body")
    w = n[:, F.RIGHT_HAND.start if np.isfinite(n[:, F.RIGHT_HAND, 0]).all(1).mean() >= 0.5 else 0, :2]
    w = w[np.isfinite(w).all(1)]
    return np.linalg.norm(np.diff(w, axis=0), axis=1).sum()


cands = [
    i
    for i in range(len(y))
    if pred[i] == y[i] and 0.45 <= probs[i, y[i]] <= 0.75 and usable(test_clips[i])
]
ex = max(cands, key=lambda i: wrist_motion(test_clips[i]))
clip = F.normalize(test_clips[ex], "body")
right = (
    np.isfinite(clip[:, F.RIGHT_HAND, 0]).all(1).mean()
    >= np.isfinite(clip[:, F.LEFT_HAND, 0]).all(1).mean()
)
hand = F.RIGHT_HAND if right else F.LEFT_HAND
seen = np.flatnonzero(np.isfinite(clip[:, hand, 0]).all(1))
frame = clip[seen[len(seen) // 2]]
print(
    f"overview clip: test #{ex}, sign '{signs[y[ex]]}', {len(clip)} frames, p = {probs[ex, y[ex]]:.2f}, "
    f"{'right' if right else 'left'}-hand slot"
)

from slr.viz import HAND_CONNECTIONS

POSE_LINKS = [
    (3, 4),
    (3, 5),
    (5, 7),
    (4, 6),
    (6, 8),
    (1, 2),
]  # shoulders, arms, mouth (9 pose points, our order)
fig, ax = plt.subplots(figsize=(1.45, 1.45))
pose = frame[F.POSE]
for a, b in POSE_LINKS:
    ax.plot(pose[[a, b], 0], pose[[a, b], 1], color=GREY, lw=1)
ax.scatter(pose[:, 0], pose[:, 1], s=6, color=GREY, zorder=3)
wrist = clip[seen, hand.start, :2]
ax.plot(wrist[:, 0], wrist[:, 1], color=ORANGE, lw=1.2, zorder=2)
for sl in (F.LEFT_HAND, F.RIGHT_HAND):
    h = frame[sl]
    if np.isfinite(h).all():
        for a, b in HAND_CONNECTIONS:
            ax.plot(h[[a, b], 0], h[[a, b], 1], color=BLUE, lw=0.7, zorder=4)
ax.set_aspect("equal")
ax.invert_yaxis()
ax.axis("off")
fig.savefig(FIG / "overview_landmarks.pdf")
plt.close(fig)

top = np.argsort(-probs[ex])[:5][::-1]
fig, ax = plt.subplots(figsize=(1.4, 1.06))
ax.barh(
    range(5),
    probs[ex, top],
    color=[BLUE if c == y[ex] else "#bdbdbd" for c in top],
    height=0.62,
)
for k, c in enumerate(top):
    ax.text(probs[ex, c] + 0.02, k, f"{probs[ex, c]:.2f}", va="center", fontsize=6.5)
ax.set_yticks(range(5), [signs[c] for c in top])
ax.set_xlim(0, 1.15)
ax.set_xticks([0, 0.5, 1])
ax.tick_params(axis="y", length=0)
ax.set_xlabel("probability")
fig.savefig(FIG / "overview_prediction.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Table 2: LearnSign-6, 5 folds
custom = D.load_processed(ROOT / "data" / "processed" / "landmarks_custom.npz")
hand_clips = [C.dominant_hand(c) for c in D.clips_from(custom)]
c_labels, people, c_signs = (
    custom["labels"],
    custom["participants"],
    list(custom["signs"]),
)
strata = people * len(c_signs) + c_labels
cv = StratifiedKFold(5, shuffle=True, random_state=0)
folds = []
for rest, test in cv.split(np.arange(len(c_labels)), strata):
    train, val = train_test_split(
        rest, test_size=0.15, stratify=strata[rest], random_state=0
    )
    folds.append((np.concatenate([train, val]), test))


def average_hand(ix):
    return np.stack(
        [
            F.clip_to_input(F.normalize(hand_clips[i], Q.NORM), use_pose=False).mean(0)
            for i in ix
        ]
    )


rows = {}
for name in [
    "bilstm_attention",
    "bigru_attention",
    "lstm_one_way",
    "bilstm_no_attention",
    "cnn1d",
]:
    rs = [
        json.loads((COMPARE / name / f"fold{k}" / "results.json").read_text())
        for k in range(1, 6)
    ]
    cfg = json.loads((COMPARE / name / "fold1" / "config.json").read_text())
    rows[name] = {
        "acc": [r["top1"] for r in rs],
        "f1": [r["macro_f1"] for r in rs],
        "pred": np.concatenate([r["pred"] for r in rs]),
        "y": np.concatenate([r["y"] for r in rs]),
        "params": M.n_params(M.build_model(cfg)),
    }
acc, f1, preds, ys = [], [], [], []
for train, test in folds:
    clf = LogisticRegression(max_iter=5000).fit(average_hand(train), c_labels[train])
    p = clf.predict(average_hand(test))
    r = T.metrics(np.eye(len(c_signs))[p], c_labels[test])
    (
        acc.append(r["top1"]),
        f1.append(r["macro_f1"]),
        preds.append(p),
        ys.append(c_labels[test]),
    )
rows["average_hand_logreg"] = {
    "acc": acc,
    "f1": f1,
    "pred": np.concatenate(preds),
    "y": np.concatenate(ys),
    "params": clf.coef_.size + clf.intercept_.size,
}
assert round(np.mean(rows["bilstm_attention"]["acc"]), 3) == 0.917
assert round(np.mean(rows["average_hand_logreg"]["acc"]), 3) == 0.950

LABELS = {
    "bilstm_attention": "BiLSTM + attention",
    "cnn1d": "1D-CNN",
    "bigru_attention": "BiGRU + attention",
    "lstm_one_way": "LSTM, one direction",
    "bilstm_no_attention": "BiLSTM, mean pool",
    "average_hand_logreg": "Log.\\ reg., mean hand",
}
two, three = c_signs.index("two"), c_signs.index("three")
lines = [
    r"\begin{tabular}{@{}lcccc@{}}",
    r"\toprule",
    r"Model & Accuracy & \textit{two} & \textit{three} & Params \\",
    r"\midrule",
]
for name in sorted(rows, key=lambda n: -np.mean(rows[n]["acc"])):
    r = rows[name]
    rec = [(r["pred"][r["y"] == c] == c).mean() for c in (two, three)]
    params = f"{r['params'] / 1e3:.1f}k" if r["params"] >= 1000 else str(r["params"])
    lines.append(
        f"{LABELS[name]} & {100 * np.mean(r['acc']):.1f} $\\pm$ {100 * np.std(r['acc'], ddof=1):.1f} & "
        f"{100 * rec[0]:.0f} & {100 * rec[1]:.0f} & {params} \\\\"
    )
    wrong = r["pred"] != r["y"]
    other = wrong & ~np.isin(r["y"], [two, three])
    print(
        f"{name:22s} acc {np.mean(r['acc']):.3f} ± {np.std(r['acc'], ddof=1):.3f}  mistakes {wrong.sum()}, "
        f"outside two/three {other.sum()}, mistakes between two and three "
        f"{(wrong & np.isin(r['y'], [two, three]) & np.isin(r['pred'], [two, three])).sum()}"
    )
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "learnsign_results.tex").write_text("\n".join(lines) + "\n")

# ---------------------------------------------------------------- Figure 3: the 6 hand shapes (landmarks only)
fig, axes = plt.subplots(1, 6, figsize=(COL_W, 0.95))
for ax, s in zip(axes, c_signs):
    hands = [
        F.normalize(h, Q.NORM)[:, F.RIGHT_HAND, :2]
        for h, lab in zip(hand_clips, c_labels)
        if c_signs[lab] == s
    ]
    mean = np.nanmean(np.concatenate(hands), axis=0)
    for a, b in __import__("slr.viz", fromlist=["HAND_CONNECTIONS"]).HAND_CONNECTIONS:
        ax.plot(mean[[a, b], 0], mean[[a, b], 1], color=BLUE, lw=0.9)
    ax.scatter(mean[:, 0], mean[:, 1], s=2, color=BLUE, zorder=3)
    ax.set_title(s if len(s) > 1 else s.upper(), pad=2)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.axis("off")
fig.tight_layout(w_pad=0.2)
fig.savefig(FIG / "learnsign_hands.pdf")
plt.close(fig)
print(
    "wrote",
    sorted(p.name for p in FIG.iterdir()),
    sorted(p.name for p in TAB.iterdir()),
)
