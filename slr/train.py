"""Training loop, evaluation and timing, shared by the training notebooks of both parts."""

import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(dataset, batch_size=256, shuffle=False) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def run_epoch(model, loader, loss_fn, device, optimizer=None, scheduler=None):
    """One pass over `loader`. Trains if an optimizer is given. Returns (mean loss, accuracy)."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits, _ = model(x)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count


def fit(
    model,
    train_loader,
    val_loader,
    device,
    epochs=60,
    lr=1e-3,
    weight_decay=0.05,
    label_smoothing=0.1,
    patience=10,
    verbose=True,
):
    """AdamW + cosine learning-rate schedule + early stopping on validation accuracy.

    Returns (best model, history). The best model is the epoch with the highest val accuracy.
    """
    model.to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        total_steps=epochs * len(train_loader),
        pct_start=0.05,
        anneal_strategy="cos",
    )
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "seconds": [],
    }
    best_acc, best_state, waited = -1.0, None, 0
    for epoch in range(epochs):
        t0 = time.perf_counter()
        tr_loss, tr_acc = run_epoch(
            model, train_loader, loss_fn, device, optimizer, scheduler
        )
        va_loss, va_acc = run_epoch(model, val_loader, loss_fn, device)
        for k, v in zip(
            history, (tr_loss, tr_acc, va_loss, va_acc, time.perf_counter() - t0)
        ):
            history[k].append(v)
        if verbose:
            print(
                f"epoch {epoch + 1:3d}  train loss {tr_loss:.3f} acc {tr_acc:.3f}  "
                f"val loss {va_loss:.3f} acc {va_acc:.3f}  ({history['seconds'][-1]:.0f}s)"
            )
        if va_acc > best_acc:
            best_acc, best_state, waited = va_acc, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= patience:
                if verbose:
                    print(f"early stop: no val improvement for {patience} epochs")
                break
    model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict(model, loader, device):
    """Returns logits (N, C), labels (N,), attention weights (N, T) or None."""
    model.eval().to(device)
    all_logits, all_y, all_att = [], [], []
    for x, y in loader:
        logits, att = model(x.to(device))
        all_logits.append(logits.cpu())
        all_y.append(y)
        if att is not None:
            all_att.append(att.cpu())
    att = torch.cat(all_att).numpy() if all_att else None
    return torch.cat(all_logits).numpy(), torch.cat(all_y).numpy(), att


def metrics(logits: np.ndarray, labels: np.ndarray) -> dict:
    top5 = np.argsort(-logits, axis=1)[:, :5]
    pred = top5[:, 0]
    return {
        "top1": float((pred == labels).mean()),
        "top5": float((top5 == labels[:, None]).any(axis=1).mean()),
        "macro_f1": float(f1_score(labels, pred, average="macro")),
    }


def top_confusions(logits, labels, names, k=20) -> list[tuple[str, str, int]]:
    """Most frequent (true sign, predicted sign, count) mistakes."""
    pred = logits.argmax(1)
    wrong = pred != labels
    pairs, counts = np.unique(
        np.stack([labels[wrong], pred[wrong]], 1), axis=0, return_counts=True
    )
    order = np.argsort(-counts)[:k]
    return [
        (str(names[pairs[i, 0]]), str(names[pairs[i, 1]]), int(counts[i]))
        for i in order
    ]


@torch.no_grad()
def inference_ms(model, in_dim: int, n_frames: int = 30, repeats: int = 50) -> float:
    """Median CPU latency (ms) for one clip, batch size 1: what the webcam app experiences."""
    model = copy.deepcopy(model).cpu().eval()
    x = torch.randn(1, n_frames, in_dim)
    for _ in range(5):
        model(x)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def size_mb(model) -> float:
    return sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6


def save_run(run_dir, model, cfg: dict, history: dict, results: dict | None = None):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), run_dir / "model.pt")
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    (run_dir / "history.json").write_text(json.dumps(history, indent=2))
    if results is not None:
        (run_dir / "results.json").write_text(json.dumps(results, indent=2))
