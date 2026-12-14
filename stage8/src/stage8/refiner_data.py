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
    """Recursively list image files in a directory.

    args:
    - root: directory to search

    return:
    - sorted list of image paths
    """
    out = []
    for ext in EXTS:
        out += glob(os.path.join(root, "**", f"*{ext}"), recursive=True)
    return sorted(out)


def download_small(root: str = "data/small", n: int = 40, size: int = 512) -> list[str]:
    """Fetch a small set of real photos for quick validation.

    args:
    - root: directory to save into
    - n: number of images
    - size: square image size

    return:
    - sorted list of image paths
    """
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
    """Download Oxford-IIIT Pets via torchvision.

    args:
    - root: directory to save into

    return:
    - sorted list of image paths
    """
    from torchvision import datasets

    datasets.OxfordIIITPet(root=root, split="trainval", download=True, target_types=())
    return sorted(glob(os.path.join(root, "oxford-iiit-pet", "images", "*.jpg")))


def download_celeba(root: str = "data/celeba") -> list[str]:
    """Download CelebA (face) dataset via torchvision.

    CelebA is a 200k-image aligned-and-cropped face dataset, purpose-built for
    face generation. Training the refiner on faces (instead of DIV2K's
    landscapes/nature) gives the model a face prior, which is the only way to
    stop it from hallucinating distorted faces -- a face reduced to a ~10px
    smudge in the coarse input cannot be *recovered*, only *re-invented*, and
    that requires the model to know what faces look like.

    args:
    - root: directory to save into

    return:
    - sorted list of image paths
    """
    from torchvision import datasets

    try:
        datasets.CelebA(root=root, split="train", download=True, target_type=[])
    except RuntimeError as e:
        msg = str(e)
        if "gdown" in msg:
            raise RuntimeError(
                "CelebA is hosted on Google Drive and needs the `gdown` package to "
                "download. Install it with `uv add gdown` (or `pip install gdown`)."
            ) from e
        raise
    return sorted(glob(os.path.join(root, "celeba", "img_align_celeba", "*.jpg")))


def download_ffhq(root: str = "data/ffhq") -> list[str]:
    """Use an FFHQ subset (1024 resized to 512) if already present on disk.

    FFHQ (70k high-res face images from Flickr) is the standard face-super-
    resolution benchmark, but the full archive is ~90 GB so it is not
    auto-downloaded. Place `ffhq/*.png` (or .jpg) in `data/ffhq` and this will
    just list them. Prefer `celeba` for a fully-automated download.

    args:
    - root: directory to read

    return:
    - sorted list of image paths (empty if none present)
    """
    return list_images(root)


def _download(url: str, dest: str, chunk: int = 1 << 20) -> str:
    """Download a URL with a progress line, skipping if dest exists.

    args:
    - url: source URL
    - dest: destination path
    - chunk: read size in bytes

    return:
    - destination path
    """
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
    """Download and extract DIV2K train HR.

    args:
    - root: directory to save into

    return:
    - sorted list of image paths
    """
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
    """Download and extract COCO 2017 train images.

    args:
    - root: directory to save into

    return:
    - sorted list of image paths
    """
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
    """Square-crop an image (center, or random offset if augment).

    args:
    - img: input PIL image
    - augment: use a random offset instead of center

    return:
    - square-cropped image
    """
    w, h = img.size
    s = min(w, h)
    left = np.random.randint(0, w - s + 1) if (augment and w > s) else (w - s) // 2
    top = np.random.randint(0, h - s + 1) if (augment and h > s) else (h - s) // 2
    return img.crop((left, top, left + s, top + s))


def to_tensor(img: Image.Image) -> torch.Tensor:
    """Convert a PIL image to a (3, H, W) float tensor in [-1, 1].

    args:
    - img: input PIL image

    return:
    - float tensor (3, H, W)
    """
    a = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    a = a * 2.0 - 1.0
    return torch.from_numpy(a).permute(2, 0, 1)


class RefinerDataset(Dataset):
    """Yields sharp targets; coarse/intermediate levels are derived on the fly."""

    def __init__(self, image_paths, target_size: int = 256, augment: bool = False):
        """Store the dataset configuration.

        args:
        - image_paths: list of image file paths
        - target_size: square resize target
        - augment: random-crop instead of center-crop
        """
        self.paths = list(image_paths)
        self.target_size = target_size
        self.augment = augment

    def __len__(self):
        """Return the number of images.

        return:
        - dataset size
        """
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        """Load, crop, resize, and normalize one image.

        args:
        - idx: image index

        return:
        - sharp target tensor (3, target_size, target_size) in [-1, 1]
        """
        img = Image.open(self.paths[idx])
        img = crop_square(img, self.augment).resize((self.target_size, self.target_size), Image.BICUBIC)
        return to_tensor(img)  # (3, target_size, target_size) in [-1, 1]
