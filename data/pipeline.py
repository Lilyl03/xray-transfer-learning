"""From PNG files on disk to tensors."""
import os, glob
import numpy as np, torch
from PIL import Image
from torchvision import transforms as T

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]     # ImageNet, the source task

_cache = {}


def load_images(root, df):
    """uint8 tensor (N,3,256,256) and labels; each file is read once."""
    if "paths" not in _cache:
        _cache["paths"] = {os.path.basename(p): p for p in
                           glob.glob(os.path.join(root, "**", "*.png"), recursive=True)}
    out = []
    for name in df["Image Index"]:
        if name not in _cache:
            im = Image.open(_cache["paths"][name]).convert("RGB").resize((256, 256), Image.BILINEAR)
            _cache[name] = torch.from_numpy(np.array(im)).permute(2, 0, 1)
        out.append(_cache[name])
    return torch.stack(out), torch.tensor(df["y"].values)


def transforms(img_size):
    norm = [T.ConvertImageDtype(torch.float), T.Normalize(MEAN, STD)]
    # no horizontal flip: it would move the heart to the wrong side
    train = T.Compose([T.RandomAffine(7, translate=(0.05, 0.05), scale=(0.95, 1.05)),
                       T.RandomCrop(img_size), *norm])
    return train, T.Compose([T.CenterCrop(img_size), *norm])
