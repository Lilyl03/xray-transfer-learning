"""Effusion vs No Finding. Test = official test_list.txt; train and val from train_val_list.txt."""
import os, glob
import pandas as pd

def load_tables(root):
    find = lambda name: glob.glob(os.path.join(root, "**", name), recursive=True)[0]
    df = pd.read_csv(find("Data_Entry_2017*.csv"))
    eff = df["Finding Labels"].str.split("|").apply(lambda x: "Effusion" in x)
    none = df["Finding Labels"] == "No Finding"
    df = df[eff | none].copy()
    df["y"] = eff[eff | none].astype(int)
    # keep only the images that are actually on disk (we have some of the archives)
    on_disk = {os.path.basename(p) for p in glob.glob(os.path.join(root, "**", "*.png"), recursive=True)}
    assert on_disk, f"no PNG files under {root}: extract the archives there first"
    df = df[df["Image Index"].isin(on_disk)]
    tv = df[df["Image Index"].isin(open(find("train_val_list.txt")).read().split())]
    te = df[df["Image Index"].isin(open(find("test_list.txt")).read().split())]
    assert not set(tv["Patient ID"]) & set(te["Patient ID"]), "patient leakage"
    return tv, te


def one_per_patient(df, per_class, seed, exclude=()):
    """per_class images of each class, every one from a different patient."""
    df = df[~df["Patient ID"].isin(set(exclude))].sample(frac=1, random_state=seed)
    used, parts = set(), []
    for y in (1, 0):
        d = df[(df.y == y) & ~df["Patient ID"].isin(used)].drop_duplicates("Patient ID")
        assert len(d) >= per_class, f"not enough patients for class {y}"
        d = d.head(per_class)
        used |= set(d["Patient ID"])
        parts.append(d)
    return pd.concat(parts)


def capped(df, per_class, seed, name):
    """Balanced set, smaller than requested if there are not enough patients."""
    pos = set(df[df.y == 1]["Patient ID"])
    neg = set(df[df.y == 0]["Patient ID"])
    n = min(per_class, len(pos), len(neg - pos), len(neg) // 2)
    if n < per_class and name not in _told:
        _told.add(name)
        print(f"{name}: {n} images per class (asked for {per_class})")
    return one_per_patient(df, n, seed)


_told = set()


def splits(root, cfg, budget, seed):
    tv, te = load_tables(root)
    val = capped(tv, cfg["val_per_class"], cfg["split_seed"], "validation")
    test = capped(te, cfg["test_per_class"], cfg["split_seed"], "test")
    # draw the largest budget once, so the smaller budgets are nested in it
    big = one_per_patient(tv, max(cfg["budgets"]), seed, exclude=val["Patient ID"])
    train = big.groupby("y").head(budget)
    return train, val, test


