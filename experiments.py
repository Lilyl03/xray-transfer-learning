"""Learning-rate choice, main grid, extra experiment, table and figure."""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from engine.trainer import run


def compare(cfg, root):
    if os.path.exists("results.csv"):
        os.remove("results.csv")
    go = lambda *a, **k: run(cfg, root, *a, out="results.csv", **k)
    
    # 1. choose learning rates on VALIDATION only (seed 0, middle budget)
    n = cfg["budgets"][len(cfg["budgets"]) // 2]
    pick = lambda rows: max(rows, key=lambda r: (r["val_acc"], r["val_auc"]))
    lr_s = pick([go("scratch", n, 0, lr, 0, test=False, tag="tune") for lr in cfg["lr_scratch_grid"]])["lr"]
    lr_b = pick([go("finetune", n, 0, cfg["lr_head"], lr, test=False, tag="tune")
                 for lr in cfg["lr_backbone_grid"]])["lr_backbone"]
    
    # 2. main experiment, then 3. the extra one: backbone learning rate too large
    for budget in cfg["budgets"]:
        for seed in cfg["seeds"]:
            for m in cfg["methods"]:
                go(m, budget, seed, lr_s if m == "scratch" else cfg["lr_head"],
                   lr_b if m == "finetune" else 0)
            go("finetune", budget, seed, cfg["lr_head"], cfg["lr_backbone_too_large"], tag="large_lr")
    
    df = pd.read_csv("results.csv")
    df = df[df.tag != "tune"].copy()
    df.loc[df.tag == "large_lr", "method"] = "finetune, large backbone lr"
    s = df.groupby(["method", "budget"])[["test_acc", "test_auc"]].agg(["mean", "std"])
    s.round(3).to_csv("summary.csv"); print(s.round(3))
    for method, g in df.groupby("method"):
        a = g.groupby("budget").test_acc.agg(["mean", "std"])
        plt.errorbar(a.index, a["mean"], a["std"], marker="o", capsize=3, label=method)
    plt.xscale("log"); plt.xticks(cfg["budgets"], cfg["budgets"])
    plt.xlabel("Labelled examples per class"); plt.ylabel("Test accuracy (balanced test set)")
    plt.legend(); plt.tight_layout(); plt.savefig("accuracy_vs_labels.png", dpi=200)
