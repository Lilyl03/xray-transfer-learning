"""Downloads only the images the experiment uses:   python -m data.download
Needs a Kaggle API token. Safe to run again: existing files are skipped."""
import json, os, time, zipfile
from data.splits import splits

DATASET, ROOT = "nih-chest-xrays/data", "data/nih"
META = ["Data_Entry_2017.csv", "train_val_list.txt", "test_list.txt"]


def fetch(api, remote):
    local = os.path.join(ROOT, os.path.basename(remote))
    if os.path.exists(local):
        return
    for attempt in range(5):
        try:
            api.dataset_download_file(DATASET, remote, path=ROOT, quiet=True)
            break
        except Exception as e:
            if "429" not in str(e) or attempt == 4:     # 429 = too many requests
                raise
            time.sleep(30 * (attempt + 1))
    if os.path.exists(local + ".zip"):
        with zipfile.ZipFile(local + ".zip") as z:
            z.extractall(ROOT)
        os.remove(local + ".zip")


def fetch_image(api, name, guess):
    """The images sit in images_001 ... images_012; try the likely folder first."""
    for k in sorted(range(1, 13), key=lambda k: abs(k - guess)):
        try:
            return fetch(api, f"images_{k:03d}/images/{name}")
        except Exception as e:
            if "404" not in str(e):
                raise
    raise FileNotFoundError(name)


def main():
    from kaggle.api.kaggle_api_extended import KaggleApi
    import pandas as pd
    api = KaggleApi()
    api.authenticate()
    os.makedirs(ROOT, exist_ok=True)
    for name in META:
        fetch(api, name)
    cfg = json.load(open("config/config.json"))
    names = set()
    for seed in cfg["seeds"]:
        for part in splits(ROOT, cfg, max(cfg["budgets"]), seed):
            names |= set(part["Image Index"])
    order = sorted(pd.read_csv(os.path.join(ROOT, META[0]))["Image Index"])
    # images_001 holds 4999 files, the later folders 10000 each
    folder = {n: 1 if i < 4999 else 2 + (i - 4999) // 10000 for i, n in enumerate(order)}
    for i, name in enumerate(sorted(names), 1):
        fetch_image(api, name, folder[name])
        if i % 100 == 0 or i == len(names):
            print(f"{i}/{len(names)} images", flush=True)


if __name__ == "__main__":
    main()
