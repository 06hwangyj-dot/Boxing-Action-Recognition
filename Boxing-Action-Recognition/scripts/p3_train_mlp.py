"""
Step 3. Train, pick the best epoch on VALIDATION, then evaluate once on TEST.

    # Experiment 0 (baseline): provided MLP + raw keypoints, 3 seeds
    python scripts/p3_train_mlp.py --exp exp0_baseline --method none --model mlp

Each run is repeated for several seeds; the report uses mean +- std.

Outputs
    checkpoints/<exp>/seed<k>.pth (+ config.json)
    results/<exp>/seed<k>/  curves.png, confusion_matrix.png,
                            classification_report.txt, test_predictions.csv
    results/<exp>/summary.json, confusion_matrix_sum.png
    results/experiments.csv   one row per experiment (for the report table)
"""

import sys
import json
import time
import random
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                             classification_report, f1_score)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (DATASET_DIR, CHECKPOINT_DIR, RESULTS_DIR,
                    POSTPROCESS_METHODS, FEATURES, make_features, load_labels)
from models import MODELS, build_model, count_params


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_split(data_dir, split):
    X = np.load(data_dir / f"X_{split}.npy")
    y = np.load(data_dir / f"y_{split}.npy")
    meta = pd.read_csv(data_dir / f"meta_{split}.csv") if len(y) else pd.DataFrame()
    return X, y, meta


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
def predict(model, X, device, batch_size=256):
    model.eval()
    probs = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device)
        probs.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(probs)


def plot_curves(history, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ep = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(ep, history["train_loss"], label="train")
    axes[0].plot(ep, history["val_loss"], label="val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch")
    axes[1].plot(ep, history["train_acc"], label="train")
    axes[1].plot(ep, history["val_acc"], label="val")
    axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch")
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cm(cm, class_names, path, title):
    fig, ax = plt.subplots(figsize=(1.2 * len(class_names) + 3, 1.2 * len(class_names) + 2))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, cmap="Blues", colorbar=False, xticks_rotation=30)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_subtype_cm(sub, path, title):
    """rows = true sub-action, columns = predicted class, values = row-normalised %"""
    pct = sub.div(sub.sum(axis=1).replace(0, 1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(1.6 * sub.shape[1] + 3, 0.6 * sub.shape[0] + 2))
    im = ax.imshow(pct.to_numpy(), cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(sub.shape[1]), sub.columns)
    ax.set_yticks(range(sub.shape[0]), sub.index)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True sub-action")
    for i in range(sub.shape[0]):
        for j in range(sub.shape[1]):
            v = pct.iat[i, j]
            ax.text(j, i, f"{v:.0f}%\n({int(sub.iat[i, j])})", ha="center", va="center",
                    fontsize=8, color="white" if v > 60 else "black")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train_one_seed(args, seed, data, class_names, device, exp_ckpt, exp_res):
    set_seed(seed)
    (X_tr, y_tr, _), (X_va, y_va, meta_va), (X_te, y_te, meta_te) = data
    num_classes = len(class_names)

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
                              batch_size=args.batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va)),
                            batch_size=args.batch_size)

    model = build_model(args.model, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = {k: [] for k in ["train_loss", "train_acc", "val_loss", "val_acc"]}
    best = (-1.0, float("inf"))   # (val_acc, val_loss): higher acc, then lower loss
    best_epoch = 0
    ckpt_path = exp_ckpt / f"seed{seed}.pth"

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        for k, v in zip(history, [tr_loss, tr_acc, va_loss, va_acc]):
            history[k].append(v)
        if va_acc > best[0] or (va_acc == best[0] and va_loss < best[1]):
            best, best_epoch = (va_acc, va_loss), epoch
            torch.save(model.state_dict(), ckpt_path)
        if not args.quiet:
            print(f"  ep {epoch:02d} | train {tr_loss:.4f} / {tr_acc:.3f} "
                  f"| val {va_loss:.4f} / {va_acc:.3f}")

    seed_dir = exp_res / f"seed{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    plot_curves(history, seed_dir / "curves.png")

    # ---- test with the best-val checkpoint (test is used only here) ----
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    result = {"seed": seed, "best_epoch": best_epoch,
              "val_acc": best[0], "val_loss": best[1],
              "final_train_acc": history["train_acc"][-1]}

    # ---- validation breakdown: diagnose the NEXT experiment from val, not from test ----
    if len(y_va):
        vp = predict(model, X_va, device)
        dv = meta_va.copy()
        dv["true"] = [class_names[i] for i in y_va]
        dv["pred"] = [class_names[i] for i in vp.argmax(1)]
        dv["confidence"] = vp.max(1)
        dv["correct"] = dv["true"] == dv["pred"]
        dv.to_csv(seed_dir / "val_predictions.csv", index=False, encoding="utf-8")
        result["val_confusion_matrix"] = confusion_matrix(
            y_va, vp.argmax(1), labels=list(range(num_classes))).tolist()
        result["val_subtype_confusion"] = (
            pd.crosstab(dv["subtype"], dv["pred"]).reindex(columns=class_names, fill_value=0)
            .to_dict(orient="index"))

    if len(y_te):
        probs = predict(model, X_te, device)
        pred = probs.argmax(1)
        labels_idx = list(range(num_classes))
        cm = confusion_matrix(y_te, pred, labels=labels_idx)
        plot_cm(cm, class_names, seed_dir / "confusion_matrix.png",
                f"{args.exp} seed{seed} (test windows)")
        report = classification_report(y_te, pred, labels=labels_idx,
                                       target_names=class_names, digits=3, zero_division=0)
        (seed_dir / "classification_report.txt").write_text(report, encoding="utf-8")

        df = meta_te.copy()
        df["true"] = [class_names[i] for i in y_te]
        df["pred"] = [class_names[i] for i in pred]
        df["confidence"] = probs.max(1)
        for i, c in enumerate(class_names):
            df[f"p_{c}"] = probs[:, i]
        df["correct"] = df["true"] == df["pred"]
        df.to_csv(seed_dir / "test_predictions.csv", index=False, encoding="utf-8")

        # video-level: average window probabilities of each test video
        vid = df.groupby("video").agg(true=("true", "first"),
                                      **{f"p_{c}": (f"p_{c}", "mean") for c in class_names})
        vid["pred"] = vid[[f"p_{c}" for c in class_names]].to_numpy().argmax(1)
        vid["pred"] = [class_names[i] for i in vid["pred"]]

        # sub-action (jab, parry, ...) x predicted class: which sub-action fails?
        sub_cm = pd.crosstab(df["subtype"], df["pred"]).reindex(columns=class_names, fill_value=0)

        result.update({
            "per_subtype_acc": df.groupby("subtype")["correct"].mean().round(4).to_dict(),
            "subtype_confusion": sub_cm.to_dict(orient="index"),
            "test_acc": float((pred == y_te).mean()),
            "test_macro_f1": float(f1_score(y_te, pred, average="macro", zero_division=0)),
            "test_video_acc": float((vid["true"] == vid["pred"]).mean()),
            "per_class_recall": {c: float(cm[i, i] / cm[i].sum()) if cm[i].sum() else None
                                 for i, c in enumerate(class_names)},
            "confusion_matrix": cm.tolist(),
        })
    return result


LEFT_RIGHT_PAIRS = [(1,4),(2,5),(3,6),(7,8),(9,10),(11,12),(13,14),
                    (15,16),(17,18),(19,20),(21,22),(23,24),(25,26),
                    (27,28),(29,30),(31,32)]


def mirror_augmentation(X):
    flipped = X.reshape(*X.shape[:2], 33, 3).copy()
    flipped[..., 0] *= -1
    for left, right in LEFT_RIGHT_PAIRS:
        flipped[:, :, [left, right], :] = flipped[:, :, [right, left], :]
    return flipped.reshape(X.shape)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True, help="experiment name, e.g. exp0_baseline")
    parser.add_argument("--method", default="none", choices=POSTPROCESS_METHODS)
    parser.add_argument("--model", default="mlp", choices=list(MODELS))
    parser.add_argument("--feature", default="pos", choices=FEATURES,
                        help="pos = joint positions (baseline), vel = joint velocities")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--note", default="", help="one-line change description for the table")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--flip", action="store_true", help="Mirror training windows only")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = DATASET_DIR / args.method
    labels, class_names = load_labels(data_dir)
    data = tuple(load_split(data_dir, s) for s in ["train", "val", "test"])
    if args.flip:
        X, y, meta = data[0]
        data = ((np.concatenate([X, mirror_augmentation(X)]),
                 np.concatenate([y, y]), pd.concat([meta, meta], ignore_index=True)), *data[1:])
        print(f"Train augmentation: {len(y)} -> {2 * len(y)} windows; val/test unchanged")
    data = tuple((make_features(X, args.feature), y, m) for X, y, m in data)

    exp_ckpt = CHECKPOINT_DIR / args.exp
    exp_res = RESULTS_DIR / args.exp
    exp_ckpt.mkdir(parents=True, exist_ok=True)
    exp_res.mkdir(parents=True, exist_ok=True)

    config = {"exp": args.exp, "method": args.method, "model": args.model,
              "feature": args.feature, "flip": args.flip,
              "num_classes": len(class_names), "class_names": class_names,
              "input_shape": list(data[0][0].shape[1:]),
              "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
              "seeds": args.seeds, "note": args.note}
    with open(exp_ckpt / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    n_params = count_params(build_model(args.model, len(class_names)))
    print(f"Device: {device} | {args.exp} | model={args.model} ({n_params:,} params) "
          f"| method={args.method} | feature={args.feature}")
    print(f"Classes: {class_names}")
    print(f"Windows train/val/test: {len(data[0][1])}/{len(data[1][1])}/{len(data[2][1])}")

    results = []
    t0 = time.time()
    for seed in args.seeds:
        print(f"\n--- seed {seed} ---")
        r = train_one_seed(args, seed, data, class_names, device, exp_ckpt, exp_res)
        results.append(r)
        msg = f"best epoch {r['best_epoch']} | val acc {r['val_acc']:.3f}"
        if "test_acc" in r:
            msg += (f" | test acc {r['test_acc']:.3f} | macro F1 {r['test_macro_f1']:.3f}"
                    f" | video acc {r['test_video_acc']:.3f}")
        print(msg)

    # ---- aggregate over seeds ----
    def ms(key):
        v = np.array([r[key] for r in results], dtype=float)
        return float(v.mean()), float(v.std())

    summary = {"config": config, "params": n_params, "runs": results,
               "time_sec": round(time.time() - t0, 1)}
    row = {"exp": args.exp, "model": args.model, "method": args.method,
           "feature": args.feature, "flip": args.flip,
           "params": n_params, "note": args.note}
    keys = ["val_acc", "final_train_acc"]
    if "val_confusion_matrix" in results[0]:
        vcm = np.sum([r["val_confusion_matrix"] for r in results], axis=0)
        plot_cm(vcm, class_names, exp_res / "val_confusion_matrix_sum.png",
                f"{args.exp} (VAL windows, {len(results)} seeds summed)")
        vsub = sum(pd.DataFrame(r["val_subtype_confusion"]).T for r in results)
        vsub = vsub.reindex(columns=class_names, fill_value=0)
        vsub.to_csv(exp_res / "val_subtype_confusion_sum.csv", encoding="utf-8")
        plot_subtype_cm(vsub, exp_res / "val_subtype_confusion_sum.png",
                        f"{args.exp} VAL: sub-action -> predicted class")
    if "test_acc" in results[0]:
        keys += ["test_acc", "test_macro_f1", "test_video_acc"]
        cm_sum = np.sum([r["confusion_matrix"] for r in results], axis=0)
        plot_cm(cm_sum, class_names, exp_res / "confusion_matrix_sum.png",
                f"{args.exp} (test windows, {len(results)} seeds summed)")
        summary["confusion_matrix_sum"] = cm_sum.tolist()
        for i, c in enumerate(class_names):
            m = [r["per_class_recall"][c] for r in results if r["per_class_recall"][c] is not None]
            row[f"recall_{c}"] = f"{np.mean(m):.3f}" if m else ""

        # sub-action level (summed over seeds)
        sub = sum(pd.DataFrame(r["subtype_confusion"]).T for r in results)
        sub = sub.reindex(columns=class_names, fill_value=0)
        sub.to_csv(exp_res / "subtype_confusion_sum.csv", encoding="utf-8")
        plot_subtype_cm(sub, exp_res / "subtype_confusion_sum.png",
                        f"{args.exp}: sub-action -> predicted class ({len(results)} seeds)")
        summary["subtype_confusion_sum"] = sub.to_dict(orient="index")
        for s in sub.index:
            accs = [r["per_subtype_acc"][s] for r in results if s in r["per_subtype_acc"]]
            row[f"acc_{s}"] = f"{np.mean(accs):.3f}"
    for k in keys:
        m, s = ms(k)
        summary[k] = {"mean": m, "std": s}
        row[k] = f"{m:.3f} ± {s:.3f}"

    with open(exp_res / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    table_path = RESULTS_DIR / "experiments.csv"
    table = pd.read_csv(table_path) if table_path.is_file() else pd.DataFrame()
    if len(table):
        table = table[table["exp"] != args.exp]
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    table.to_csv(table_path, index=False, encoding="utf-8")

    print(f"\n===== {args.exp} ({len(results)} seeds) =====")
    for k in keys:
        print(f"{k:16s} {row[k]}")
    print(f"\nResults -> {exp_res}\nTable   -> {table_path}")


if __name__ == "__main__":
    main()
