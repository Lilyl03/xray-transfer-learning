def auc(score, y):
    r = score.argsort().argsort().float() + 1
    pos = int(y.sum()); neg = len(y) - pos
    return float((r[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))
