"""Moving MNIST loading for next-frame prediction.

Downloads the canonical ``mnist_test_seq.npy`` (Nitish Srivastava et al.,
"Unsupervised Learning of Video Representations using LSTMs") and exposes it as
a memory-mapped uint8 array of shape (num_sequences, num_frames, 64, 64).
Frames are grayscale (0/255) and are normalised to [0, 1] on the fly, then
replicated to 3 channels so the model works with ``in_channels == 3``.
"""

import os
import urllib.request

import numpy as np
import torch

URL = "http://www.cs.toronto.edu/~nitish/unsupervised_video/mnist_test_seq.npy"


def download_mnist(path: str) -> str:
    """Fetch the dataset if it is not already present. Returns `path`."""
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    print(f"downloading Moving MNIST -> {path} ...")
    tmp = path + ".part"
    urllib.request.urlretrieve(URL, tmp)
    os.replace(tmp, path)
    print(f"downloaded {os.path.getsize(path) / 1e6:.1f} MB")
    return path


class MovingMNIST:
    """Memory-mapped Moving MNIST with a train/val/test split by sequence."""

    def __init__(
        self,
        path: str,
        n_train: int = 8000,
        n_val: int = 1000,
        n_test: int = 1000,
        in_channels: int = 3,
    ):
        raw = np.load(path, mmap_mode="r")
        if raw.ndim == 4 and raw.shape[0] == 20 and raw.shape[1] != 20:
            raw = raw.transpose(1, 0, 2, 3)  # frames-first -> (N, T, H, W)
        self.n_seq, self.n_frames, self.H, self.W = raw.shape
        self.raw = raw
        self.in_channels = in_channels

        assert n_train + n_val + n_test <= self.n_seq
        self.train = (0, n_train)
        self.val = (n_train, n_train + n_val)
        self.test = (n_train + n_val, n_train + n_val + n_test)

    def window(self, seqs, starts, n_frames: int, device: str):
        """Build a stack of `n_frames` consecutive frames (B, n_frames, C, H, W)."""
        seqs = np.asarray(seqs, dtype=np.int64)
        starts = np.asarray(starts, dtype=np.int64)
        t = starts[:, None] + np.arange(n_frames, dtype=np.int64)[None, :]  # (B, n)
        win = np.ascontiguousarray(self.raw[seqs[:, None], t]).astype(np.float32)
        win /= 255.0
        # (B, n, H, W) -> (B, n, C, H, W)
        x = torch.from_numpy(win).unsqueeze(2).expand(-1, -1, self.in_channels, -1, -1).contiguous()
        if device == "cuda":
            x = x.pin_memory().to(device, non_blocking=True)
        else:
            x = x.to(device)
        return x

    def batch(self, seqs, starts, n_context: int, device: str):
        """Build (context stack, next frame) tensors from explicit (seq, start) indices."""
        win = self.window(seqs, starts, n_context + 1, device)
        return win[:, :-1], win[:, -1]  # (B, K, C, H, W), (B, C, H, W)

    def random_window(self, batch_size: int, n_frames: int, device: str):
        """Sample a window of `n_frames` consecutive frames from the train split."""
        lo, hi = self.train
        seqs = np.random.randint(lo, hi, size=batch_size)
        starts = np.random.randint(0, self.n_frames - n_frames, size=batch_size)
        return self.window(seqs, starts, n_frames, device)

    def val_pairs(self, n_context: int, step: int = 2, cap: int = 512):
        """Fixed (seq, start) pairs over the val split -- same every eval."""
        lo, hi = self.val
        pairs = []
        for seq in range(lo, hi):
            for start in range(0, self.n_frames - n_context, step):
                pairs.append((seq, start))
                if len(pairs) >= cap:
                    return pairs
        return pairs
