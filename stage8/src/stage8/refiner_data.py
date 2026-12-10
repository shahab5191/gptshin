"""Data for the refiner: real high-res images -> sharp targets.

Each image is cropped square and resized to `target_size` to form the sharp
target. The refiner's coarse/intermediate levels are generated from this target
on the fly (see `make_levels` in refiner_train.py).
"""

import os
import urllib.request
from glob import glob

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def list_images(root: str) -> list[str]:
    out = []
    for ext in EXTS:
        out += glob(os.path.join(root, "**", f"*{ext}"), recursive=True)
    return sorted(out)


def download_small(root: str = "data/small", n: int = 40, size: int = 512) -> list[str]:
    """Fetch a small set of real photos (fast, ~seconds) for quick pipeline
    validation. Uses Lorem Picsum's CDN with deterministic seeds. Idempotent."""
    os.makedirs(root, exist_ok=True)
    for i in range(n):
        p = os.path.join(root, f"img_{i:03d}.jpg")
        if os.path.exists(p) and os.path.getsize(p) > 2000:
            continue
        url = f"https://picsum.photos/seed/small{i}/{size}/{size}"
        tmp = p + ".part"
        try:
            urllib.request.urlretrieve(url, tmp)
            if os.path.getsize(tmp) > 2000:
                os.replace(tmp, p)
            else:
                os.remove(tmp)
        except Exception as e:  # pragma: no cover
            print(f"  skip {i}: {e}")
    return sorted(glob(os.path.join(root, "*.jpg")))


def download_pets(root: str = "data/pets") -> list[str]:
    """Download a real high-res image dataset (Oxford-IIIT Pets, ~800 MB) via
    torchvision and return the image paths. Any folder of images works instead."""
    from torchvision import datasets

    datasets.OxfordIIITPet(root=root, split="trainval", download=True, target_types=())
    return sorted(glob(os.path.join(root, "oxford-iiit-pet", "images", "*.jpg")))


def _download(url: str, dest: str, chunk: int = 1 << 20) -> str:
    """Download with a progress line; skips if `dest` already exists."""
    if os.path.exists(dest):
        return dest
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    print(f"downloading {url}")
    req = urllib.request.urlopen(url)
    total = int(req.headers.get("Content-Length", 0))
    done = 0
    with open(dest + ".part", "wb") as f:
        while True:
            b = req.read(chunk)
            if not b:
                break
            f.write(b)
            done += len(b)
            if total:
                print(f"\r  {done / 1e6:7.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    os.replace(dest + ".part", dest)
    return dest


def download_div2k(root: str = "data/div2k") -> list[str]:
    """Download DIV2K train HR (800 images at 2K, ~3.5 GB) -- the canonical
    super-resolution dataset -- and return the image paths."""
    import zipfile

    url = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip"
    zip_path = os.path.join(root, "DIV2K_train_HR.zip")
    _download(url, zip_path)
    extract_dir = os.path.join(root, "DIV2K_train_HR")
    if not os.path.isdir(extract_dir):
        print("extracting ...")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(root)
    return sorted(glob(os.path.join(extract_dir, "*.png")))


def download_coco(root: str = "data/coco") -> list[str]:
    """Download COCO 2017 train images (118k images, ~19 GB) -- large, diverse
    real photos -- and return the image paths."""
    import zipfile

    url = "http://images.cocodataset.org/zips/train2017.zip"
    zip_path = os.path.join(root, "train2017.zip")
    _download(url, zip_path)
    extract_dir = os.path.join(root, "train2017")
    if not os.path.isdir(extract_dir):
        print("extracting ...")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(root)
    return sorted(glob(os.path.join(extract_dir, "*.jpg")))


def crop_square(img: Image.Image, augment: bool = False) -> Image.Image:
    """Square crop; center by default, random offset if `augment` (source-level
    diversity for non-square images like DIV2K's 2048x1080)."""
    w, h = img.size
    s = min(w, h)
    left = np.random.randint(0, w - s + 1) if (augment and w > s) else (w - s) // 2
    top = np.random.randint(0, h - s + 1) if (augment and h > s) else (h - s) // 2
    return img.crop((left, top, left + s, top + s))


def to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL -> (3, H, W) float tensor in [-1, 1]."""
    a = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    a = a * 2.0 - 1.0
    return torch.from_numpy(a).permute(2, 0, 1)


class RefinerDataset(Dataset):
    """Yields sharp targets; coarse/intermediate levels are derived on the fly."""

    def __init__(self, image_paths, target_size: int = 256, augment: bool = False):
        self.paths = list(image_paths)
        self.target_size = target_size
        self.augment = augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = Image.open(self.paths[idx])
        img = crop_square(img, self.augment).resize((self.target_size, self.target_size), Image.BICUBIC)
        return to_tensor(img)  # (3, target_size, target_size) in [-1, 1]
