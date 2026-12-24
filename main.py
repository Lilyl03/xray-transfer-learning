"""python main.py --mode finetune --budget 50 --seed 0     one run
python main.py --compare                               every experiment in the report"""
import argparse, json
from engine.trainer import run

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/nih")
p.add_argument("--mode", choices=["scratch", "frozen", "finetune"], default="finetune")
p.add_argument("--budget", type=int, default=10)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--lr-features", type=float, default=1e-4)
p.add_argument("--compare", action="store_true")
a = p.parse_args()
cfg = json.load(open("config/config.json"))

if a.compare:
    from experiments import compare
    compare(cfg, a.data)
else:
    run(cfg, a.data, a.mode, a.budget, a.seed, a.lr, a.lr_features, "single_run.csv")
