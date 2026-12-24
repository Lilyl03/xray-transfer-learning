"""python check.py : tells you which TODOs still fail."""
import torch.nn as nn, torchvision
from models.backbone import freeze_backbone, set_bn_eval
from optim.optimizers import build_optimizer


def net():
    m = torchvision.models.resnet18()
    m.fc = nn.Linear(512, 2)
    return m


def c_freeze():
    m = net(); freeze_backbone(m)
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) == 1026


def c_bn():
    m = net(); m.train(); set_bn_eval(m)
    assert m.training and m.fc.training and not m.bn1.training and not m.layer4[1].bn2.training


def c_opt():
    for method, want in [("scratch", [(11177538, 1e-3)]), ("frozen", [(1026, 1e-3)]),
                         ("finetune", [(1026, 1e-3), (11176512, 1e-4)])]:
        m = net()
        if method == "frozen":
            freeze_backbone(m)
        o = build_optimizer(m, method, 1e-3, 1e-4, 1e-4)
        got = sorted((sum(p.numel() for p in g["params"]), g["lr"]) for g in o.param_groups)
        assert got == want, (method, got)


passed = 0
for name, f in [("freeze_backbone", c_freeze), ("set_bn_eval", c_bn), ("build_optimizer", c_opt)]:
    try:
        f(); print("PASS", name); passed += 1
    except Exception as e:
        print("FAIL", name, "-", repr(e))
print(f"{passed} / 3")
