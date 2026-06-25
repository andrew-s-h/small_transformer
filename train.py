# Tiny Transformer - copy-task training
#   by Andrew.
#
# Shape legend (used throughout):
#   B = batch size          L = sequence length        V = vocab size
#   Sequences are [content, SEP, content], so L = 2 * n_content.

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model import TinyTransformer

alphabet = "abcdefghijklmnopqrstuvwxyz"
# character -> index map
character_to_index = {ch: i for i, ch in enumerate(alphabet)}
# index -> character map
index_to_char = {i: ch for ch, i in character_to_index.items()}

sep_id = len(alphabet)
# vocab size is 26 letters + SEP
vocab_size = sep_id + 1

def get_batch(batch_size, n_content, sep_id, ignore_index, device):
    """
    Generates one minibatch of character copy-task sequences
    
    Each sequence is [content, SEP, content]
    
    Args:
        batch_size (int): B
        n_content (int): number of content tokens per seq.
            content ids drawn from [0, sep_id)
        sep_id (int): token id of separator.
        ignore_index (int): sentinel target value (e.g. -100) written into
            the prompt-half positions of y so the loss skips them. The model
            is only graded on reproducing content after the SEP, not on the
            prompt it was given. Must match the ignore_index passed to the
            loss fn (e.g. F.cross_entropy), or the masking has no effect.

    Returns:
        tuple:
            x (Tensor): shape (B, L), long. Input ids, L = 2 * n_content.
            y (Tensor): shape (B, L), long. Target ids, prompt half masked.
    """

    # draw w/ low = 0, high = sep_id - 1
    # content shape (batch_size, n_content)
    content = torch.randint(0, sep_id, (batch_size, n_content)) 

    # create a separator column for the batch, filled w/ sep_id
    sep = torch.full((batch_size, 1), sep_id) # (B, 1)

    # (B, n_content + 1 + n_content)
    seq = torch.cat([content, sep, content], dim =1)

    x = seq[:, :-1]
    # same as x, shifted one over
    y = seq[:, 1:].clone()

    y[:, :n_content] = ignore_index

    return x.to(device), y.to(device)

def get_device():
    # MPS on Apple Silicon; fall back to CPU if unavailable.
    # CUDA branch kept for portability but won't fire on the M5.
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

@torch.no_grad()
def evaluate(model, batch_size, n_content, ignore_index, device):
    """Run one held-out batch and report loss and exact-match copy accuracy.

    Loss is mean cross-entropy over unmasked (second-half) positions only.
    Accuracy is computed on the same unmasked positions: token-level over all
    such positions, sequence-level requiring every unmasked position correct.

    Args:
        model (nn.Module): Model in eval mode; called via model(x) to produce
            logits of shape (B, L, vocab_size).
        batch_size (int): Number of sequences in the held-out batch (B).
        n_content (int): Length of the content half. The raw sequence
            [content, SEP, content] is 2 * n_content + 1 tokens; x and y are
            L = 2 * n_content after the input/target shift in get_batch.
        ignore_index (int): Target value marking masked positions (prompt half
            and SEP), excluded from both loss and accuracy.
        device (torch.device | str): Device to allocate the batch on.

    Returns:
        tuple[float, float, float]: (loss, seq_accuracy, tok_accuracy) where
            loss is mean cross-entropy, seq_accuracy is the fraction of
            sequences fully correct, and tok_accuracy is the fraction of
            unmasked tokens correct.
    """
    was_training = model.training

    model.eval() # sets training=False on every submodule. dropout -> identity
    
    x, y = get_batch(batch_size, n_content, sep_id, ignore_index, device) #(B, L)

    # (B, L, V)
    logits = model(x)

    loss = F.cross_entropy(
        # (B, L) -> N = (B * L)
        # (N, V)
        logits.reshape(-1, vocab_size), # input -> (B*L, V)
        y.reshape(-1), # target (B, L) -> (B*L, ) = (N, )
        ignore_index=ignore_index
    )

    # (B, L, V) -> (B, L)
    # view as a prediction per step in sequence
    # across batch 
    preds = logits.argmax(dim=-1)

    # (B, L) bool
    # mask gives us valid second-half positions
    mask = y != ignore_index

    # (B, L) bool
    correct = (preds == y) & mask 

    tok_accuracy = correct.sum().item() / mask.sum().item()

    seq_correct = (correct.sum(dim=1) == mask.sum(dim=1))# (B,) bool

    # .float().mean() -> fraction of rows fully correct. .item() -> python float.
    seq_acc = seq_correct.float().mean().item()

    if was_training:
        model.train() # restore dropout/norm to training behavior

    return loss.item(), seq_acc, tok_accuracy

# ---- CONFIG ----
n_content       = 20
batch_size      = 64
n_steps         = 2000
learnable       = 3e-4
eval_freq       = 100
ignore_index    = -100
max_grad_norm   = 1.0
seed            = 0


d_model         = 128
n_heads         = 4
n_layers        = 2
d_ff            = 512
max_seq_len     = 2 * n_content
dropout         = 0.1

def decode(ids):
    return "".join("|" if i == sep_id else index_to_char[i] for i in ids)

def main():
    torch.manual_seed(seed)
    device = get_device()
    print(f"device: {device}")
    
    model = TinyTransformer(
        vocab_size=vocab_size, 
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        max_seq_len=max_seq_len, 
        dropout=dropout
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"params: {n_params:,} total | {n_trainable:,} trainable")

    # we inherit .to from nn.module
    # walks every registered parameter and buffer
    # recursively across all submodules and move each tensor
    # to device.

    optimizer = torch.optim.AdamW(model.parameters(), lr=learnable)

    print(f"loss oracle ln(V) = {math.log(vocab_size):.4f}")

    # activates dropout
    model.train()

    for step in range(n_steps):
        x, y = get_batch(batch_size, n_content, sep_id, ignore_index, device)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, vocab_size),
            y.reshape(-1),
            ignore_index=ignore_index
        )
        # reset gradients
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()
    
        if step == 0:
            print(f"step {step:5d} | train loss {loss.item():.4f} (oracle ~3.296)")

        if (step + 1) % eval_freq == 0:
            eval_loss, seq_acc, tok_acc = evaluate(
                model, batch_size, n_content, ignore_index, device
            )
            print(
                f"step {step + 1:5d} | train {loss.item():.4f} "
                f"| eval {eval_loss:.4f} | seq_acc {seq_acc:.3f} "
                f"| tok_acc {tok_acc:.3f}"
            )

    model.eval()
    content = torch.randint(0, sep_id, (1, n_content), device=device)
    sep = torch.full((1, 1), sep_id, device=device)
    prompt = torch.cat([content, sep], dim=1)
    out = model.sample(prompt, max_new_tokens=n_content, temperature=0.1)
    print("prompt  :", decode(prompt[0].tolist()))
    print("sampled :", decode(out[0].tolist()))

    plot_attention(model, n_content, sep_id, device, layer=-1, head=0)
    print("saved attention.png")

@torch.no_grad()
def plot_attention(model, n_content, sep_id, device, layer=-1, head=0):
    """
    Save one attention head's (L, L) weight matrix as a heatmap

    Rows are query positions and columns correspond to key positions. 
    """
    was_training = model.training
    model.eval()

    try:
        content = torch.randint(0, sep_id, (1, n_content), device=device)
        sep = torch.full((1, 1), sep_id, device=device)
        seq = torch.cat([content, sep, content], dim=1)
        print("seq shape:", tuple(seq.shape))
        x   = seq[:, :-1]
        model(x)
        # [0, head] grabs the first batch and the specified attention head
        # cpu returns a copy of this object in CPU memory
        attn = model.layers[layer].attn._last_attn[0, head].cpu()
        print("attn shape:", tuple(attn.shape))   

        labels = list(decode(x[0].tolist()))
        plt.figure(figsize=(7, 6))
        plt.imshow(attn, cmap="viridis")
        plt.colorbar(label="attention weight ")
        plt.xticks(range(len(labels)), labels, fontsize=6)
        plt.yticks(range(len(labels)), labels, fontsize=6)
        plt.xlabel("key (attended to)")
        plt.ylabel("query (attending)")
        plt.title(f"layer {layer}, head {head}")
        plt.tight_layout()
        plt.savefig("attention.png", dpi=150)
        plt.close()
    finally: 
        if was_training:
            model.train()




if __name__ == "__main__":
    main()
    