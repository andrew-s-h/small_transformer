# Tiny Transformer

A transformer language model built from scratch in PyTorch, small enough to train
in under a minute on a laptop, and taught one job: **copying**.

```bash
pip install -r requirements.txt
python train.py
```

---

## What is this?

**Transformers** are the neural network design behind modern AI language models.
Those models have billions of parameters and are trained on huge amounts of text,
which makes it hard to see what is going on inside them. This project builds the
same kind of model at a tiny scale (about 400,000 parameters), writing every part
by hand, and then gives it a task simple enough that you can check whether it
works and watch how it does it.

### The task: copy what you just read

The model sees a string of random letters, a separator `|`, and then has to write
the same letters out again:

```
input:   q x m b t f ... a |
output:                      q x m b t f ... a
         └── 20 random ──┘   └── same 20, copied ──┘
```

Like a chat model, it writes one character at a time, always predicting
*what comes next* from what it has seen so far.

### Why copying is a good test

The letters are **random**. The model has never seen this exact string before and
never will again, so there is nothing to memorize and no pattern to guess. The only
way to get it right is to **look back** at the first half and find the right letter:
to write the 5th letter of the copy, it has to find the 5th letter of the original.

That "looking back" is what **attention** does. Attention is the core mechanism of a
transformer: it lets each position in the text pull information from any earlier
position. If any part of attention is built wrong, the model cannot copy. If it is
built right, the model learns to copy perfectly. So the task is a clean
pass-or-fail check on the most important part of the design.

### Does it work?

Yes. Before training, the model guesses: it gets about 1 letter in 26 right. After a
few hundred training steps it copies every letter of every sequence correctly.

From a run of `python train.py` (Apple Silicon, about 18 seconds total):

| Training step | Letters correct | Whole sequences correct (all 20 letters) |
|---:|---:|---:|
| 100 | 4.5% | 0% |
| 200 | 75% | 0% |
| 300 | 100% | 100% |
| 2000 | 100% | 100% |

```
prompt  : ovnuovjupsjjpxpamime|
sampled : ovnuovjupsjjpxpamime|ovnuovjupsjjpxpamime
```

### Seeing the model think

The training script also saves a picture of where the model "looks" while it writes.

![Attention heatmap, last layer, head 0](assets/attention.png)

- Each **row** is a character the model is currently at. Each **column** is a
  character it could look back at. A bright square means "looking here."
- The **top half** (before `|`) is faint and scattered. The model is only reading
  random letters, so it has nothing useful to look for yet.
- The **bottom half** (after `|`) has a sharp bright diagonal. Each row points at
  exactly one letter from the first half: the letter it is about to write. At `|`
  it looks at `m` and writes `m`. At that `m` it looks at `v` and writes `v`, and so
  on down the line.

That diagonal is the copy, done through attention. Nobody programmed this rule;
the model found it during training.

---

## Architecture

The rest of this README is the technical side: what was implemented and how.

### Data flow

<p align="center">
  <img src="assets/architecture.png" alt="Forward pass: token embedding plus fixed positional encoding, two pre-norm transformer layers that add attention and MLP outputs back into the residual stream, then a final LayerNorm and output head producing 27 logits per position" width="620">
</p>

The `(B, L, d_model)` tensor that runs through the stack is the **residual stream**.
Each sublayer reads a normalized copy of it and adds its output back, so the shape
stays the same from the embedding to the output head.

### Inside multi-head attention

<p align="center">
  <img src="assets/attention_block.png" alt="Multi-head attention: x is projected to Q, K and V and split into 4 heads; each head scores queries against keys, applies the causal mask and softmax, and blends V; the heads are concatenated and projected by W_o" width="720">
</p>

The weight matrix in the middle is what the heatmap above shows, for one head of the last layer.

### Components (`model.py`)

| Component | What it does |
|---|---|
| `TokenEmbedding` | Token id → vector, scaled by √d_model |
| `get_angles`, `SinusoidalPositionings` | Fixed sin/cos positional encoding, stored as a buffer (not learned) |
| `scaled_dot_product_attention` | `softmax(QKᵀ/√d_head)·V` with optional mask and attention dropout |
| `MultiHeadAttention` | Q/K/V projections, split into heads, attention, concat, output projection. Keeps the last attention weights in `_last_attn` for inspection |
| `build_causal_mask` | Lower-triangular mask so position *i* only sees positions `0..i` |
| `PositionwiseMLP` | `Linear → GELU → Linear → Dropout`, applied to each position independently |
| `TransformerLayer` | One pre-norm block: attention and MLP sublayers, each with a residual connection |
| `TinyTransformer` | Full model: embeddings → N layers → final LayerNorm → `lm_head` logits. Includes `sample()` for generation |

### Design choices

- **Decoder-only, causal.** Every position predicts the next token and can only
  attend to itself and earlier positions. An optional `padding_mask` (1 = real,
  0 = pad) is multiplied into the causal mask. The copy task uses fixed-length
  sequences, so it never passes one.
- **Pre-norm** (LayerNorm before each sublayer, plus one final LayerNorm). This
  trains more stably than the original post-norm layout.
- **Sinusoidal positions** instead of learned ones. Every position gets a unique,
  deterministic vector. The copy task depends on this, because the model must know
  *where* each letter was.
- **GELU** activation in the MLP.
- **Dropout** in three places: after embeddings, on attention weights, and on each
  sublayer output before the residual add.
- **Initialization:** Linear and Embedding weights ~ 𝒩(0, 0.02), biases zero,
  LayerNorm left at defaults.
- **No bias** in the Q/K/V/O projections or `lm_head`. No weight tying between the
  embedding and `lm_head`.

### Training (`train.py`)

| Piece | What it does |
|---|---|
| `get_batch` | Builds `[content, SEP, content]` sequences, shifts them into input `x` and target `y`, masks the first half of `y` |
| `evaluate` | One fresh batch in eval mode → loss, sequence accuracy, token accuracy |
| `main` | Seeds, builds the model, trains with AdamW + gradient clipping, logs every 100 steps, samples one copy, saves the heatmap |
| `plot_attention` | Runs one sequence and saves a heatmap of one head's attention weights to `attention.png` |
| `decode` | Ids → string, with SEP shown as `\|` |

**Only the copied half is graded.** The first half is random, so no model can
predict it. Training on it would add loss that can never go below ln(26) and teach
nothing. `get_batch` sets those targets to `ignore_index = -100`, so loss and
accuracy only count the 20 positions after the separator.

**Metrics.** Starting loss should be about ln(27) ≈ 3.30 (uniform guessing over the
27-token vocabulary). Token accuracy counts individual correct letters. Sequence
accuracy is the strict one: a sequence counts only if all 20 letters are right.

### Sampling

`TinyTransformer.sample(prompt, max_new_tokens, temperature, top_k)` generates one
token at a time from the logits at the last position, with optional temperature
and top-k filtering. It recomputes the full prefix on every step (no KV-cache),
and when the sequence grows past `max_seq_len` it keeps only the most recent
tokens. It switches to eval mode and restores the previous mode when done.

---

## Configuration

All settings are module-level constants near the top of `train.py`:

| Setting | Value | Notes |
|---|---|---|
| `n_content` | 20 | Letters to copy. Input length `L = 2 × n_content = 40` |
| `batch_size` | 64 | |
| `n_steps` | 2000 | |
| `learnable` | 3e-4 | AdamW learning rate |
| `eval_freq` | 100 | Steps between evaluations |
| `max_grad_norm` | 1.0 | Gradient clipping |
| `seed` | 0 | |
| `d_model` / `n_heads` / `n_layers` / `d_ff` | 128 / 4 / 2 / 512 | 402,688 parameters |
| `dropout` | 0.1 | |

Vocabulary: 26 lowercase letters + 1 separator = **27 tokens**.

Device selection is automatic: Apple Silicon **MPS** first, then **CUDA**, then
**CPU**.

## Running it

```bash
python train.py
```

The script prints:

1. The device, parameter count, and the starting-loss reference `ln(V)`.
2. A progress line every 100 steps:
   ```
   step   300 | train 0.1263 | eval 0.0363 | seq_acc 1.000 | tok_acc 1.000
   ```
3. One example at the end: a random prompt ending in `|` and the model's
   continuation, sampled at temperature 0.1.
4. `attention.png` in the current directory: the heatmap for **layer −1 (last),
   head 0**. The copy in `assets/` comes from an earlier run and isn't
   overwritten. To look at other heads or layers, change the `layer=` and `head=`
   arguments in the `plot_attention` call in `main()`.

## Repository layout

```
transformer/
├── model.py           # The transformer: all model components and sampling
├── train.py           # Copy-task data, training loop, evaluation, attention plot
├── requirements.txt   # torch>=2.2, matplotlib
└── assets/
    ├── attention.png        # heatmap from a trained run
    ├── architecture.png     # data-flow diagram
    └── attention_block.png  # multi-head attention diagram
```

## Things to try

- **Make it harder:** raise `n_content` (`max_seq_len` follows automatically) and
  see when 2 layers stop being enough.
- **Break it on purpose:** remove the causal mask or the positional encoding, then
  check whether the model can still copy and what the heatmap looks like.
- **Shrink it:** find the smallest `d_model` / `n_layers` / `n_heads` that still
  solves the task.
- **Change the task:** reverse the content instead of copying it, and see how the
  attention pattern changes.

## Known limitations

- No checkpoint saving. Each run trains from scratch.
- Hyperparameters are constants in `train.py`, not CLI flags.
- `sample()` has no KV-cache, so generation costs O(L²) per token. This is fine at
  this scale.

## License

MIT. See [LICENSE](LICENSE).
