"""Figures for the report / blackbook:  python -m docuguard.figures --models models --results results"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1d2433", "#52514e", "#e4e4e0"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b9b8b3")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="models")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    # training curves (stage 1 + fine-tune), one shared 0..1 axis
    logs, bounds, end = [], [], 0
    for name, label in (("training_log_stage1.csv", None), ("training_log_finetune.csv", "+ extra pages"),
                        ("training_log_hard.csv", "+ hard examples")):
        p = os.path.join(a.models, name)
        if os.path.exists(p):
            l = pd.read_csv(p)
            l["epoch"] += end
            if label:
                bounds.append((end + 0.5, label))
            end = int(l.epoch.max())
            logs.append(l)
    if logs:
        L = pd.concat(logs)
        fig, ax = plt.subplots(figsize=(7.6, 3.6))
        _style(ax)
        ax.plot(L.epoch, L.val_auc, color=BLUE, lw=2, marker="o", ms=3.5, label="Validation AUC (document)")
        ax.plot(L.epoch, L.val_pixel_f1, color=ORANGE, lw=2, marker="o", ms=3.5, label="Validation pixel F1 (where)")
        for x, label in bounds:
            ax.axvline(x, color="#b9b8b3", lw=1, ls="--")
            ax.text(x + 0.4, 0.97, label, color=MUTED, fontsize=8.5, va="top")
        ax.set_ylim(0, 1)
        ax.set_xlabel("epoch", color=MUTED)
        ax.set_title("ForensicUNet training", color=INK, loc="left", fontsize=12, fontweight="bold")
        ax.legend(frameon=False, fontsize=9, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(a.results, "training_curves.png"), dpi=150)
    # detection rate per technique (test set)
    rp = os.path.join(a.results, "test_results.json")
    if os.path.exists(rp):
        r = json.load(open(rp))
        names = {"retype": "Cover-and-retype", "erase": "Erasure", "splice": "Splice", "insert": "Text insertion",
                 "copy_move": "Copy-move"}
        items = sorted(r["recall_by_technique"].items(), key=lambda t: -t[1])
        fig, ax = plt.subplots(figsize=(7.2, 3.4))
        _style(ax)
        ax.grid(axis="y", visible=False); ax.grid(axis="x", color=GRID, linewidth=0.8)
        ys = range(len(items))
        ax.barh(list(ys), [v * 100 for _, v in items], color=BLUE, height=0.55)
        for y, (k, v) in zip(ys, items):
            ax.text(v * 100 + 1.5, y, f"{v * 100:.0f}%", va="center", color=INK, fontsize=9)
        ax.set_yticks(list(ys), [names.get(k, k) for k, _ in items], color=INK)
        ax.invert_yaxis()
        ax.set_xlim(0, 105)
        ax.set_xlabel("forged test documents detected (%)", color=MUTED)
        ax.set_title("Detection rate by forgery technique (held-out test set)", color=INK, loc="left",
                     fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(os.path.join(a.results, "detection_by_technique.png"), dpi=150)
    print("figures written to", a.results)


if __name__ == "__main__":
    main()
