"""Continue your text: the model predicts the tokens that come next.

The model is a base transformer, not chat-tuned: it continues text the way a web
document would go on. Type the start of a sentence or paragraph, not a question.

Each prompt is completed in isolation - nothing carries over between prompts.

Run:  uv run python -m stage6.complete
"""

import torch

from stage6.bpe import BPE
from stage6.model import Model
from stage6 import (
    BLOCK_SIZE,
    BLOCKS_PER_LAYER,
    EMBED_DIM,
    HIDDEN_W,
    LOOP_SIZE,
    MODEL_FILE,
    N_LAYERS,
    NUM_HEADS,
    TOKENIZER_FILE,
)
from stage6.train import load_checkpoint

# Taken from __init__.py so completion always matches what training builds and saves.
# (Best practice is to store the config inside the checkpoint itself.)
CONFIG = {
    "block_size": BLOCK_SIZE,
    "embed_dim": EMBED_DIM,
    "hidden_w": HIDDEN_W,
    "blocks_per_layer": BLOCKS_PER_LAYER,
    "n_layers": N_LAYERS,
    "loop_size": LOOP_SIZE,
    "num_heads": NUM_HEADS,
}


def load_model(path: str = MODEL_FILE, device: str | None = None) -> tuple[Model, BPE]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    bpe = BPE.load(TOKENIZER_FILE)
    model = Model(
        CONFIG["block_size"],
        bpe.vocab_size,
        CONFIG["embed_dim"],
        CONFIG["hidden_w"],
        CONFIG["blocks_per_layer"],
        CONFIG["n_layers"],
        CONFIG["num_heads"],
        loop_size=CONFIG["loop_size"],
    )
    state, _, step = load_checkpoint(path)
    model.load_state_dict(state)
    print(f"weights from {path} (step {step or 'unknown'})")
    model.to(device)
    model.eval()
    return model, bpe


@torch.no_grad()
def generate(
    model: Model,
    bpe: BPE,
    prompt: str,
    max_new_tokens: int = 200,
    temperature: float = 0.8,
    top_k: int | None = 40,
    repetition_penalty: float = 1.2,
    repetition_window: int = 64,
) -> str:
    """Predict the tokens that follow `prompt`, returning only the new text.

    Stops early at <|endoftext|> (the model ending the document).
    """
    context = torch.tensor([bpe.encode(prompt)], dtype=torch.long, device=model.device)
    new_ids: list[int] = []

    for _ in range(max_new_tokens):
        logits = model(context)[0, -1] / temperature
        if repetition_penalty and repetition_window > 0:
            recent = new_ids[-repetition_window:]
            for tok in set(recent):
                logits[tok] -= repetition_penalty * recent.count(tok)
        if top_k is not None and top_k < logits.numel():
            top_values, top_indices = torch.topk(logits, top_k)
            logits = torch.full_like(logits, float("-inf"))
            logits.scatter_(0, top_indices, top_values)
        probs = logits.softmax(dim=-1)
        nxt = torch.multinomial(probs, 1)
        if bpe.eot_id is not None and nxt.item() == bpe.eot_id:
            break
        new_ids.append(nxt.item())
        context = torch.cat([context, nxt.unsqueeze(0)], dim=1)[:, -model.block_size :]

    return bpe.decode(new_ids)


def complete() -> None:
    """Predict the next tokens for each typed prompt; empty line quits."""
    model, bpe = load_model()
    print("Loaded model. Type the start of a text; empty line quits.")
    while True:
        prompt = input("\n> ").strip()
        if not prompt:
            break
        print(generate(model, bpe, prompt))


if __name__ == "__main__":
    complete()
