"""One training run: same number of updates for every method, best step chosen on validation."""
import copy, csv, os
import torch, torch.nn as nn
from data.splits import splits
from data.pipeline import load_images, transforms
from models.backbone import build_model, freeze_backbone, set_bn_eval
from optim.optimizers import build_optimizer
from engine.metrics import auc
from utils.seed import set_seed, get_device

DEV = get_device()


@torch.no_grad()
def evaluate(model, x, y, tf):
    model.eval()
    s = torch.cat([model(tf(x[i:i + 64]).to(DEV)).softmax(1)[:, 1].cpu()
                   for i in range(0, len(x), 64)])
    return float(((s > 0.5).long() == y).float().mean()), auc(s, y)


def run(cfg, root, method, budget, seed, lr, lr_backbone, out, test=True, tag="main"):
    set_seed(seed)
    tr, va, te = splits(root, cfg, budget, seed)
    (xtr, ytr), (xva, yva) = load_images(root, tr), load_images(root, va)
    tf_train, tf_eval = transforms(cfg["img_size"])
    model = build_model(method).to(DEV)
    if method == "frozen":
        freeze_backbone(model)
    opt = build_optimizer(model, method, lr, lr_backbone, cfg["weight_decay"])
    loss_fn = nn.CrossEntropyLoss()
    best, best_state, best_step, order = (-1, -1), None, 0, []
    for step in range(1, cfg["steps"] + 1):
        while len(order) < cfg["batch_size"]:
            order += torch.randperm(len(xtr)).tolist()
        idx, order = order[:cfg["batch_size"]], order[cfg["batch_size"]:]
        xb = torch.stack([tf_train(xtr[i]) for i in idx]).to(DEV)
        model.train()
        if method == "frozen":
            set_bn_eval(model)
        opt.zero_grad()
        loss_fn(model(xb), ytr[idx].to(DEV)).backward()
        opt.step()
        if step % cfg["eval_every"] == 0:
            acc, a = evaluate(model, xva, yva, tf_eval)
            print(f"  step {step:3d}  val acc {acc:.3f}  auc {a:.3f}", flush=True)
            if (acc, a) > best:
                best, best_state, best_step = (acc, a), copy.deepcopy(model.state_dict()), step
    row = dict(tag=tag, method=method, budget=budget, seed=seed, lr=lr,
               lr_backbone=lr_backbone, best_step=best_step, val_acc=best[0], val_auc=best[1],
               test_acc="", test_auc="")
    if test:
        model.load_state_dict(best_state)
        row["test_acc"], row["test_auc"] = evaluate(model, *load_images(root, te), tf_eval)
    new = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, row.keys())
        if new:
            w.writeheader()
        w.writerow(row)
    print(row, flush=True)
    return row
