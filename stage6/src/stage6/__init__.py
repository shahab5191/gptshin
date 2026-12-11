import os

import torch

from stage6.bpe import BPE
from stage6.model import Model
from stage6.train import evaluate, load_checkpoint, load_tokens, train, val_windows

BLOCK_SIZE = 2048
GEN_LEN = 300
# FineWeb-Edu, real text (case + punctuation), see prepare_fineweb.py.
# The old OWT run used data/owt_bpe_*.bin with bpe_merges.json (text8-normalized).
TRAIN_FILE = "data/fwe_bpe_train.bin"
VAL_FILE = "data/fwe_bpe_val.bin"
TOKENIZER_FILE = "bpe_fwe.json"
# Loop transformer: first + last layer untied, N_LAYERS-2 middle layers looped.
# Distinct file from the 20-layer baseline (model_fwe_270m_qk*.pt) so it isn't
# overwritten. Resumes from here once it exists.
MODEL_FILE = "model_loop_5x4.pt"
# used only when MODEL_FILE does not exist yet: start from these weights instead of
# random ones (pos_embed is cut down to BLOCK_SIZE rows if it was longer).
# None = random init. The OWT checkpoints use a different vocab, so they cannot be used.
INIT_FROM: str | None = None
EMBED_DIM = 1024  # 20L x 1024 = ~271M params, ~Chinchilla-optimal for 5.2B tokens
STEPS = 40_000  # 40k x 131k tokens = ~5.2B tokens, about half of the ~10B available
LEARNING_RATE = 3e-4  # lower peak LR for the bigger model (GPT-3: ~3e-4 at 350M)
WARMUP_STEPS = 1_000
MIN_LR_RATIO = 0.1
ADAM_BETAS = (0.9, 0.95)  # beta2 0.95: shorter memory for v, fewer loss spikes
WEIGHT_DECAY = 0.1  # standard for GPT training (was 0.01); applies to matrices only
Z_LOSS_COEF = 1e-4  # penalty on logsumexp(logits)^2, keeps output logits from drifting
SAVE_EVERY = 1_000  # latest checkpoint (overwritten) + best-val copy check
MILESTONE_EVERY = 5_000  # extra copy that is never overwritten (~3.3 GB each)
LOG_EVERY = 250
HIDDEN_W = 4096  # 4x EMBED_DIM, the transformer ratio
N_LAYERS = 5  # repeated [Attention -> MLP] layers
LOOP_SIZE = 4  # loop over shared layers for loop transformer arch
NUM_HEADS = 16  # attention heads; must divide EMBED_DIM (head dim 64)
BLOCKS_PER_LAYER = 0  # residual blocks inside each layer's MLP
BATCH_SIZE = 64  # effective batch per optimizer step (64 x 2048 = 131k tokens)
ACCUM_STEPS = 32  # micro-batch = 64 // 32 = 2 windows = 4096 tokens (270M + QK-norm: 4 windows OOM)
EVAL_WINDOWS = 800  # val windows per eval: 800 x 2048 = 1.6M tokens


def load_compatible(model: Model, path: str) -> tuple[dict | None, int]:
    """Load weights if they fit; return (optimizer state or None, step to resume at).

    A checkpoint trained with a longer context still fits: its first `block_size`
    position rows are kept. The optimizer state is dropped in that case - its
    tensors have the old pos_embed shape.
    """
    if not os.path.exists(path):
        return None, 0
    state, opt_state, step = load_checkpoint(path)
    current = model.state_dict()
    pos_key = "pos_embed.weight"
    if (
        pos_key in state
        and pos_key in current
        and state[pos_key].shape[0] > current[pos_key].shape[0]
        and state[pos_key].shape[1:] == current[pos_key].shape[1:]
    ):
        old_rows = state[pos_key].shape[0]
        state[pos_key] = state[pos_key][: current[pos_key].shape[0]].clone()
        opt_state, step = None, 0
        print(f"pos_embed cut from {old_rows} to {current[pos_key].shape[0]} positions")
    if set(current) != set(state) or any(
        current[k].shape != state[k].shape for k in current
    ):
        print("checkpoint architecture changed - starting fresh")
        return None, 0
    model.load_state_dict(state)
    if opt_state is None:
        print(f"loaded weights-only model from {path} - schedule restarts at step 0")
    else:
        print(f"loaded full checkpoint from {path} at step {step}")
    return opt_state, step


def main() -> None:
    bpe = BPE.load(TOKENIZER_FILE)
    vocab_size = bpe.vocab_size
    print(f"{vocab_size=}")
    # bytes each token decodes to - turns loss into bits per byte (= per char for
    # ASCII). Special tokens count as 1: "<|endoftext|>" is not 13 chars of text.
    char_len = torch.tensor([len(b) for b in bpe.vocab])
    for sid in bpe.special_ids.values():
        char_len[sid] = 1

    data = load_tokens(TRAIN_FILE)
    xv, yv = val_windows(load_tokens(VAL_FILE), BLOCK_SIZE)
    print(f"train {len(data):,} tokens, val {xv.numel():,}")

    model = Model(
        BLOCK_SIZE,
        vocab_size,
        EMBED_DIM,
        HIDDEN_W,
        BLOCKS_PER_LAYER,
        N_LAYERS,
        NUM_HEADS,
        loop_size=LOOP_SIZE,
    )

    if os.path.exists(MODEL_FILE):
        opt_state, start_step = load_compatible(model, MODEL_FILE)
    elif INIT_FROM:
        print(f"{MODEL_FILE} not found - initialising from {INIT_FROM}")
        opt_state, start_step = load_compatible(model, INIT_FROM)
    else:
        print(f"{MODEL_FILE} not found - starting from random weights")
        opt_state, start_step = None, 0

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
        start_step=start_step,
    )
    device = model.device

    loss, ppl, bpc = evaluate(
        model, xv, yv, char_len, batch_size=BATCH_SIZE // ACCUM_STEPS
    )
    print(f"final val loss {loss:.4f} (ppl {ppl:.1f})  bpc {bpc:.3f}")

    val = load_tokens(VAL_FILE)
    start = torch.randint(0, len(val) - BLOCK_SIZE, (1,)).item()
    context = torch.from_numpy(val[start : start + BLOCK_SIZE].astype("int64")).to(
        device
    )
    generated = context.tolist()
    print(f"prompt: ...{bpe.decode(generated[-60:])}")
    for _ in range(GEN_LEN):
        logits = model(context.unsqueeze(0))
        probs = logits[0, -1].softmax(dim=-1)
        nxt = torch.multinomial(probs, 1).item()
        generated.append(nxt)
        context = torch.tensor(generated[-BLOCK_SIZE:], device=device)
    print(f"generated: {bpe.decode(generated[-GEN_LEN:])}")
