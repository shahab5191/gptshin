"""Prepare FineWeb-Edu (sample-10BT) for EIGRN training.

Encodes FineWeb-Edu parquet shards with the EIGRN byte-level BPE (the same
``bpe_fwe.json`` tokenizer stage7 used) into a flat uint16 token stream:

    data/fwe_bpe_train.bin    concatenated documents, each ended with <|endoftext|>
    data/fwe_bpe_val.bin      first 5M tokens of the held-out shard

The output is directly consumable by ``stage9-train`` (the id space matches the
EIGRN tokenizer exactly, so ``--data data/fwe_bpe_train.bin`` works).

Usage
-----
Download the FineWeb-Edu (sample-10BT) parquet into ``data/fineweb_edu/sample/10BT``
(``{000..013}_00000.parquet``), then:

    uv run python -m stage9.prepare_fineweb encode 13

The tokenizer is reused as-is (``data/bpe_fwe.json``), so there is no ``tokenizer``
step — it was already trained on this text (see ``stage6/prepare_fineweb.py``).
"""

from __future__ import annotations

import os
import sys
from array import array
from multiprocessing import Pool

import numpy as np

from stage9.tokenizer import BPE, load_tokenizer

SRC_DIR = "data/fineweb_edu/sample/10BT"
N_FILES = 14                       # 000 .. 013
VAL_FILE_IDX = 13                  # held-out shard
TOKENIZER_FILE = "data/bpe_fwe.json"
PIECE_DIR = "data/fwe_bpe"
TRAIN_OUT = "data/fwe_bpe_train.bin"
VAL_OUT = "data/fwe_bpe_val.bin"
VAL_TOKENS = 5_000_000
MAX_WORKERS = 14


def src_path(idx: int) -> str:
    return os.path.join(SRC_DIR, f"{idx:03d}_00000.parquet")


def _load_bpe() -> BPE:
    # Prefer the package copy; fall back to an explicit local path.
    if os.path.exists(TOKENIZER_FILE):
        return BPE.load(TOKENIZER_FILE)
    return load_tokenizer()


_bpe: BPE | None = None


def _init_worker() -> None:
    global _bpe
    _bpe = _load_bpe()


def _encode_docs(bpe: BPE, docs: list[str]) -> array:
    eot = bpe.eot_id
    assert eot is not None, "tokenizer has no <|endoftext|> token"
    ids = array("H")
    for doc in docs:
        ids.extend(bpe.encode(doc))
        ids.append(eot)
    return ids


def piece_path(file_idx: int, rg: int) -> str:
    return os.path.join(PIECE_DIR, f"{file_idx:03d}_rg{rg:04d}.bin")


def write_val(bpe: BPE) -> None:
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(src_path(VAL_FILE_IDX))
    ids = array("H")
    for batch in pf.iter_batches(batch_size=1000, columns=["text"]):
        ids.extend(_encode_docs(bpe, batch.column("text").to_pylist()))
        if len(ids) >= VAL_TOKENS:
            break
    val = np.frombuffer(ids, dtype=np.uint16)[:VAL_TOKENS]
    val.tofile(VAL_OUT)
    print(f"val:   {len(val):,} tokens -> {VAL_OUT}")


def encode_piece(task: tuple[int, int]) -> tuple[int, int, int]:
    import pyarrow.parquet as pq
    file_idx, rg = task
    out = piece_path(file_idx, rg)
    if os.path.exists(out):
        return file_idx, rg, os.path.getsize(out) // 2
    assert _bpe is not None
    table = pq.ParquetFile(src_path(file_idx)).read_row_group(rg, columns=["text"])
    ids = _encode_docs(_bpe, table.column("text").to_pylist())
    tmp = out + ".tmp"
    with open(tmp, "wb") as f:
        ids.tofile(f)
    os.replace(tmp, out)
    return file_idx, rg, len(ids)


def encode(n_train_files: int) -> None:
    import pyarrow.parquet as pq
    assert 1 <= n_train_files <= VAL_FILE_IDX, f"n_train_files must be 1..{VAL_FILE_IDX}"
    os.makedirs(PIECE_DIR, exist_ok=True)
    bpe = _load_bpe()
    write_val(bpe)

    tasks = [
        (f, rg)
        for f in range(n_train_files)
        for rg in range(pq.ParquetFile(src_path(f)).metadata.num_row_groups)
    ]
    print(f"encoding {len(tasks)} row groups from {n_train_files} files", flush=True)
    done_tokens = 0
    with Pool(min(MAX_WORKERS, os.cpu_count() or 1), initializer=_init_worker) as pool:
        for file_idx, rg, n in pool.imap_unordered(encode_piece, tasks):
            done_tokens += n
            print(f"[{done_tokens:>12,}] file {file_idx:03d} rg {rg:>4}: {n:>10,} tokens", flush=True)

    tmp = TRAIN_OUT + ".tmp"
    with open(tmp, "wb") as out:
        for task in tasks:
            with open(piece_path(*task), "rb") as src:
                while chunk := src.read(64 << 20):
                    out.write(chunk)
    os.replace(tmp, TRAIN_OUT)
    print(f"train: {done_tokens:,} tokens -> {TRAIN_OUT}")
    for task in tasks:
        os.remove(piece_path(*task))


def download() -> None:
    """Download the 14 FineWeb-Edu sample-10BT parquet shards directly.

    The source dataset is already split into 14 files (``000``..``013``,
    ~2.15 GB each).  This downloads those files straight into ``SRC_DIR`` via
    ``huggingface_hub`` (resumable, with a progress bar), preserving the exact
    ``{idx:03d}_00000.parquet`` layout that ``encode`` expects.  Never buffers
    documents in memory.
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:  # pragma: no cover
        raise SystemExit(
            "`huggingface_hub` is not installed. Run:\n"
            "  uv add --optional download huggingface_hub\n"
            "then re-run `uv run stage9-prepare-fineweb download`."
        ) from e

    os.makedirs(SRC_DIR, exist_ok=True)
    # Download only the 14 sample-10BT parquet shards, straight into SRC_DIR.
    snapshot_download(
        repo_id="HuggingFaceFW/fineweb-edu",
        repo_type="dataset",
        allow_patterns="sample/10BT/*_00000.parquet",
        local_dir="data/fineweb_edu",
    )
    print(f"[download] done: shards written under {SRC_DIR}")


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "download":
        download()
    elif cmd == "encode":
        encode(int(sys.argv[2]) if len(sys.argv) > 2 else VAL_FILE_IDX)
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
