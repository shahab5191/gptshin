import os

import torch

from stage7.bpe import BPE
from stage7.model import Model
from stage7.train import evaluate, load_checkpoint, load_tokens, train, val_windows

BLOCK_SIZE = 512           # context length (T) per example
GEN_LEN = 200              # tokens to sample after training

# FineWeb-Edu token stream + tokenizer (see data/fwe_bpe_*.bin, bpe_fwe.json).
TRAIN_FILE = "data/fwe_bpe_train.bin"
VAL_FILE = "data/fwe_bpe_val.bin"
TOKENIZER_FILE = "bpe_fwe.json"

MODEL_FILE = "model_gen.pt"
INIT_FROM: str | None = None

# --- main model -------------------------------------------------------------
EMBED_DIM = 1024         # C: hidden width; W and W_base are C x C
N_LAYERS = 32            # stacked fast-weight blocks
INNER_LAYERS = 6         # hidden sub-layers inside each block (share that block's W)

# --- weight generator -------------------------------------------------------
# Each block has two generators, applied per-token, whose outer-product
# contraction over positions (A^T @ B) is the block's C x C weight matrix.
GEN_HIDDEN = 1024        # hidden width, used only when GEN_DEPTH >= 2
GEN_DEPTH = 1            # 1 = a single linear layer per token

# --- training ---------------------------------------------------------------
STEPS = 20_000
LEARNING_RATE = 2e-4
WARMUP_STEPS = 500
MIN_LR_RATIO = 0.1
ADAM_BETAS = (0.9, 0.95)
WEIGHT_DECAY = 0.1
Z_LOSS_COEF = 1e-4
SAVE_EVERY = 1_000
MILESTONE_EVERY = 5_000
LOG_EVERY = 100

BATCH_SIZE = 256         # examples per optimizer step (each = 1 next-token prediction)
ACCUM_STEPS = 64         # micro-batch = 256 // 64 = 4 examples (same micro-batch, smoother grad)
EVAL_WINDOWS = 200


def main() -> None:
    bpe = BPE.load(TOKENIZER_FILE)
    vocab_size = bpe.vocab_size
    print(f"{vocab_size=}")
    char_len = torch.tensor([len(b) for b in bpe.vocab])
    for sid in bpe.special_ids.values():
        char_len[sid] = 1

    data = load_tokens(TRAIN_FILE)
    xv, yv = val_windows(load_tokens(VAL_FILE), BLOCK_SIZE)
    print(f"train {len(data):,} tokens, val {xv.shape[0]:,} windows")

    model = Model(
        BLOCK_SIZE,
        vocab_size,
        EMBED_DIM,
        N_LAYERS,
        INNER_LAYERS,
        GEN_HIDDEN,
        GEN_DEPTH,
    )

    n_total = sum(p.numel() for p in model.parameters())
    n_gen = sum(
        p.numel()
        for layer in model.layers
        for p in [*layer.gen_a.parameters(), *layer.gen_b.parameters(), layer.gate]
    )
    n_base = sum(p.numel() for layer in model.layers for p in layer.bases.parameters())
    print(
        f"params: {n_total:,} total | generator {n_gen:,} | W_base {n_base:,} | "
        f"{N_LAYERS} blocks x {INNER_LAYERS} sub-layers"
    )

    if os.path.exists(MODEL_FILE):
        state, opt_state, step = load_checkpoint(MODEL_FILE)
        try:
            model.load_state_dict(state)
        except RuntimeError:
            print("checkpoint architecture changed - starting fresh")
            opt_state, step = None, 0
        else:
            print(f"loaded full checkpoint from {MODEL_FILE} at step {step}")
    elif INIT_FROM:
        state, opt_state, step = load_checkpoint(INIT_FROM)
        model.load_state_dict(state)
        opt_state, step = None, 0
        print(f"initialised weights from {INIT_FROM}")
    else:
        print(f"{MODEL_FILE} not found - starting from random weights")
        opt_state, step = None, 0

    train(
        model,
        data,
        char_len,
        val_x=xv,
        val_y=yv,
        steps=STEPS,
        lr=LEARNING_RATE,
        save_path=MODEL_FILE,
        save_every=SAVE_EVERY,
        log_every=LOG_EVERY,
        eval_batches=EVAL_WINDOWS,
        batch_size=BATCH_SIZE,
        accum_steps=ACCUM_STEPS,
        warmup_steps=WARMUP_STEPS,
        min_lr_ratio=MIN_LR_RATIO,
        betas=ADAM_BETAS,
        weight_decay=WEIGHT_DECAY,
        z_loss_coef=Z_LOSS_COEF,
        milestone_every=MILESTONE_EVERY,
        optimizer_state=opt_state,
        start_step=step,
    )

    loss, ppl, bpc = evaluate(
        model, xv, yv, char_len, batch_size=BATCH_SIZE // ACCUM_STEPS
    )
    print(f"final val loss {loss:.4f} (ppl {ppl:.1f})  bpc {bpc:.3f}")

    val = load_tokens(VAL_FILE)
    start = torch.randint(0, len(val) - BLOCK_SIZE, (1,)).item()
    context = torch.from_numpy(val[start : start + BLOCK_SIZE].astype("int64")).to(
        model.device
    ).unsqueeze(0)
    generated = context[0].tolist()
    print(f"prompt: ...{bpe.decode(generated[-60:])}")
    for _ in range(GEN_LEN):
        logits = model(context)
        probs = logits[0].softmax(dim=-1)
        nxt = torch.multinomial(probs, 1).item()
        generated.append(nxt)
        context = torch.tensor([generated[-BLOCK_SIZE:]], device=model.device)
    print(f"generated: {bpe.decode(generated[-GEN_LEN:])}")
