"""FineWeb-Edu (sample-10BT) -> tokenizer + flat uint16 token files.

Unlike prepare_owt, the text is kept as it is: case, digits, punctuation and
newlines all survive. That needs its own tokenizer, trained on this text.

Steps:
  1. tokenizer  train a byte-level BPE on ~100M chars of file 000 -> bpe_fwe.json
                (16,384 ids = 256 bytes + merges + <|endoftext|>)
  2. encode     encode every parquet row group in parallel; each document is
                followed by <|endoftext|>, so the model sees where documents end.
                Pieces are concatenated in order into data/fwe_bpe_train.bin.
                The first VAL_TOKENS of the last file become data/fwe_bpe_val.bin.

encode is restartable: finished pieces are kept and skipped on the next run.

Usage:
  uv run python -m stage6.prepare_fineweb tokenizer
  uv run python -m stage6.prepare_fineweb encode [n_train_files]
"""

import os
import sys
from array import array
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

from stage6.bpe import BPE, EOT

SRC_DIR = "data/fineweb_edu/sample/10BT"
N_FILES = 14  # 000 .. 013
VAL_FILE_IDX = 13  # last (smallest) file is held out; only its start is used
TOKENIZER_FILE = "bpe_fwe.json"
VOCAB_SIZE = 16_384  # incl. 256 bytes and <|endoftext|>; below uint16's 65,536
TOKENIZER_CHARS = 100_000_000
PIECE_DIR = "data/fwe_bpe"
TRAIN_OUT = "data/fwe_bpe_train.bin"
VAL_OUT = "data/fwe_bpe_val.bin"
VAL_TOKENS = 5_000_000
MAX_WORKERS = 14  # leaves 2 of 16 cores free; each worker needs ~0.5-1 GB


def src_path(idx: int) -> str:
    return os.path.join(SRC_DIR, f"{idx:03d}_00000.parquet")


# ------------------------------------------------------------------ tokenizer


def train_tokenizer() -> None:
    pf = pq.ParquetFile(src_path(0))
    parts: list[str] = []
    n = 0
    for batch in pf.iter_batches(batch_size=1000, columns=["text"]):
        for doc in batch.column("text").to_pylist():
            parts.append(doc)
            n += len(doc) + 2
        if n >= TOKENIZER_CHARS:
            break
    text = "\n\n".join(parts)[:TOKENIZER_CHARS]
    print(f"training BPE on {len(text):,} chars, vocab_size={VOCAB_SIZE}")
    bpe = BPE.train(text, VOCAB_SIZE, special=[EOT])
    bpe.save(TOKENIZER_FILE)
    print(f"saved {len(bpe.merges):,} merges + {bpe.special} -> {TOKENIZER_FILE}")


# --------------------------------------------------------------------- encode

_bpe: BPE | None = None


def _init_worker() -> None:
    global _bpe
    _bpe = BPE.load(TOKENIZER_FILE)


def _encode_docs(bpe: BPE, docs: list[str]) -> array:
    eot = bpe.eot_id
    assert eot is not None, f"{TOKENIZER_FILE} has no {EOT} token"
    ids = array("H")  # uint16
    for doc in docs:
        ids.extend(bpe.encode(doc))
        ids.append(eot)
    return ids


def piece_path(file_idx: int, rg: int) -> str:
    return os.path.join(PIECE_DIR, f"{file_idx:03d}_rg{rg:04d}.bin")


def encode_piece(task: tuple[int, int]) -> tuple[int, int, int]:
    file_idx, rg = task
    out = piece_path(file_idx, rg)
    if os.path.exists(out):  # finished on an earlier run
        return file_idx, rg, os.path.getsize(out) // 2
    assert _bpe is not None
    table = pq.ParquetFile(src_path(file_idx)).read_row_group(rg, columns=["text"])
    ids = _encode_docs(_bpe, table.column("text").to_pylist())
    tmp = out + ".tmp"
    with open(tmp, "wb") as f:
        ids.tofile(f)
    os.replace(tmp, out)  # a piece exists only once it is complete
    return file_idx, rg, len(ids)


def write_val(bpe: BPE) -> None:
    pf = pq.ParquetFile(src_path(VAL_FILE_IDX))
    ids = array("H")
    for batch in pf.iter_batches(batch_size=1000, columns=["text"]):
        ids.extend(_encode_docs(bpe, batch.column("text").to_pylist()))
        if len(ids) >= VAL_TOKENS:
            break
    val = np.frombuffer(ids, dtype=np.uint16)[:VAL_TOKENS]
    val.tofile(VAL_OUT)
    print(f"val:   {len(val):,} tokens -> {VAL_OUT}", flush=True)


def encode(n_train_files: int) -> None:
    assert 1 <= n_train_files <= VAL_FILE_IDX, f"n_train_files must be 1..{VAL_FILE_IDX}"
    os.makedirs(PIECE_DIR, exist_ok=True)
    write_val(BPE.load(TOKENIZER_FILE))

    tasks = [
        (f, rg)
        for f in range(n_train_files)
        for rg in range(pq.ParquetFile(src_path(f)).metadata.num_row_groups)
    ]
    print(f"encoding {len(tasks)} row groups from {n_train_files} files", flush=True)
    sizes: dict[tuple[int, int], int] = {}
    done_tokens = 0
    with Pool(min(MAX_WORKERS, os.cpu_count() or 1), initializer=_init_worker) as pool:
        for file_idx, rg, n in pool.imap_unordered(encode_piece, tasks):
            sizes[(file_idx, rg)] = n
            done_tokens += n
            print(
                f"[{len(sizes):>5}/{len(tasks)}] file {file_idx:03d} rg {rg:>4}: "
                f"{n:>10,} tokens   total {done_tokens:,}",
                flush=True,
            )

    # concatenate in a fixed order, so the file is identical run to run
    tmp = TRAIN_OUT + ".tmp"
    with open(tmp, "wb") as out:
        for task in tasks:
            with open(piece_path(*task), "rb") as src:
                while chunk := src.read(64 << 20):
                    out.write(chunk)
    os.replace(tmp, TRAIN_OUT)
    print(f"train: {done_tokens:,} tokens -> {TRAIN_OUT}")
    for task in tasks:  # the pieces are now duplicated inside TRAIN_OUT
        os.remove(piece_path(*task))


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "tokenizer":
        train_tokenizer()
    elif cmd == "encode":
        encode(int(sys.argv[2]) if len(sys.argv) > 2 else VAL_FILE_IDX)
    else:
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
