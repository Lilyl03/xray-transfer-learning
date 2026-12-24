"""Effusion vs No Finding. Test = official test_list.txt; train and val from train_val_list.txt."""
import os, glob
import pandas as pd

def load_tables(root):
    find = lambda name: glob.glob(os.path.join(root, "**", name), recursive=True)[0]
    df = pd.read_csv(find("Data_Entry_2017.csv"))
    eff = df["Finding Labels"].str.split("|").apply(lambda x: "Effusion" in x)
    none = df["Finding Labels"] == "No Finding"
    df = df[eff | none].copy()
    df["y"] = eff[eff | none].astype(int)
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


def splits(root, cfg, budget, seed):
    tv, te = load_tables(root)
    val = one_per_patient(tv, cfg["val_per_class"], cfg["split_seed"])
    test = one_per_patient(te, cfg["test_per_class"], cfg["split_seed"])
    # draw the largest budget once, so the smaller budgets are nested in it
    big = one_per_patient(tv, max(cfg["budgets"]), seed, exclude=val["Patient ID"])
    train = big.groupby("y").head(budget)
    return train, val, test


