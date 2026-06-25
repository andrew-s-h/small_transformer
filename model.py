# Tiny Transformer
#   by Andrew.

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
 
class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.scale = math.sqrt(d_model)
 
    def forward(self, token_ids):
        return self.embedding(token_ids) * self.scale
 
def get_angles(positions, indices, d_model):
    """
    Compute the raw angles for the sinusoidal positional encoding.
 
    Inputs:
        positions: (max_seq_len, 1) column vector [[0], [1], ..., [N-1]]
        indices:   (1, d_model)     row vector    [[0, 1, 2, ..., d-1]]
        d_model:   int, encoding dimension
 
    Returns:
        angles:    (max_seq_len, d_model) matrix where
                       angles[t, i] = t / 10000^(2 * (i // 2) / d_model)
 
    """
    angle_rates = 1.0 / torch.pow(10000.0, (2 * (indices // 2)) / d_model)
    return positions * angle_rates    # broadcasts (N, 1) * (1, d) -> (N, d)
 
class SinusoidalPositionings(nn.Module):
    """
    Fixed (non-learned) sinusoidal positional encoding. 
 
    p_t(i) = sin(omega_k * t)   if i = 2k
           = cos(omega_k * t)   if i = 2k + 1
 
    omega_k = 1 / 10000^(2k/d)
 
    Every position vector is unique.
    """
 
    def __init__(self, max_seq_len, d_model):
        super().__init__()
 
        positions = torch.arange(max_seq_len, dtype=torch.float).unsqueeze(1) # gives (N, 1)
        indices   = torch.arange(d_model, dtype=torch.float).unsqueeze(0) # (1, d_model)
        
        angles = get_angles(positions, indices, d_model)                        # (N, d)
        # Apply sin to even-indexed columns, cos to odd-indexed columns.
        angles[:, 0::2] = torch.sin(angles[:, 0::2])
        angles[:, 1::2] = torch.cos(angles[:, 1::2])
 
        # register_buffer: stored with the model state_dict, but NOT a
        # learnable parameter (no gradients flow into it). Shape (1, N, d)
        self.register_buffer("pe", angles.unsqueeze(0))
 
    def forward(self, x):
        """
        Add positional encoding to the input embeddings.

        Args:
            x (Tensor): token embeddings, shape (B, L, d_model)

        Returns:
            Tensor: shape (B, L, d_model)
        """
        # we trim the pe to match dimensions for addition
        return x + self.pe[:, :x.size(1), :]
 
    def get_table(self):
        return self.pe.squeeze(0)
 
def scaled_dot_product_attention(Q, K, V, mask=None, dropout=None):
 
    """
        Inputs (after head splitting):
        Q:       (B, H, L_q, d_head)
        K:       (B, H, L_k, d_head)
        V:       (B, H, L_k, d_head)
        mask:    broadcastable to (B, H, L_q, L_k). Convention here:
                    1 / True  = ATTEND
                    0 / False = MASK OUT
        dropout: an nn.Dropout module, or None.
 
    Returns:
        out:     (B, H, L_q, d_head)
        weights: (B, H, L_q, L_k)
    """
    d_head = Q.size(-1)
 
    #compute attention scores
    # we swap only the last two dimensions, leaving (B, H, .., ...) intact for K. 
    # (B, H, L_q, d_head)@(B, H, d_head, L_k) -> (B, H, L_q, L_k)
    scores = (Q@K.transpose(-2, -1))/ math.sqrt(d_head)
    # scores becomes (B, H, L_q, L_k)
 
    if mask is not None: 
        # where value == 0, fill to -inf so softmax(-inf) -> 0
        scores = scores.masked_fill(mask==0, float("-inf"))
    
    #softmax along the keys 
    weights = F.softmax(scores, dim=-1)
     #dropout zeros out some attention edges during training
     # we do this before weights @ V so we don't just dropout output features
    if dropout is not None:
        weights = dropout(weights)
 
    out = weights @ V
 
    return out, weights 
 
class MultiHeadAttention(nn.Module):
    """Multi-head self-attention.
 
    Projects input into query, key, value subspaces, splits each into H heads
    of size d_head = d_model // H, runs scaled dot-product attention
    per head in parallel, concatenates, and projects back to d_model.
 
    Args:
        d_model (int): embedding/model dimension. Must be divisible by n_heads.
        n_heads (int): number of parallel attention heads.
        dropout (float): probability for attn_dropout and resid_dropout.
            Default 0.1.
    
 
    """
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        #creates nn.Linear instances for W_q, W_k, W_v)
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
 
        self.W_o = nn.Linear(d_model, d_model, bias = False)
 
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
    
    def forward(self, x, mask=None):
        """
        Forward pass. 
        Args: 
            x (Tensor): shape of (B, L, d_model), type float
            mask (Tensor, optional): broadcastable to (B, H, L, L).
                 1 = attend, 0 = mask out.
 
        Returns: 
            Tensor: shape (B, L, d_model)
 
        Shapes through call:
            x:        (B, L, d_model)
            Q, K, V:  (B, L, d_model)              after W_q / W_k / W_v
            Q, K, V:  (B, H, L, d_head)            after view + transpose
            out:      (B, H, L, d_head)            from attention
            weights:  (B, H, L, L)                 stashed on self._last_attn
            out:      (B, L, d_model)              transpose + view (concat heads)
            out:      (B, L, d_model)              W_o + resid_dropout
 
        """
 
        B, L, _ = x.shape
        # we generate Q, K, V all from x
        # same as nn.Linear.forward(x)
        Q = self.W_q(x) 
        K = self.W_k(x)
        V = self.W_v(x) # Q, K, V are of shape (B, L, d_model)
    
        #(B, L, d_model) - > (B, L, H, d_head) -> (B, H, L, d_head)
        Q = Q.view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        K = K.view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        V = V.view(B, L, self.n_heads, self.d_head).transpose(1, 2)
 
 
        # scaled_dot_product_attention will take in  Q, K, V : (B, H, L, d_head)
        # out shape (B, H, L_q, L_k) @ (B, H, L_k, d_head) -> (B, H, L_q, d_head).
        out, weights = scaled_dot_product_attention(
            Q, K, V, mask = mask, dropout=self.attn_dropout
        )
        
        # stash weights after forward pass. 
        # per-batch debug state, non-persistent 
        # .detach() drops the grad_fn so this reference does not pin the
        # autograd graph in memory between steps
        self._last_attn = weights.detach()
 
        #(B, H, L_q, d_head) -> (B, L_q, H, d_head) 
        out = out.transpose(1, 2).contiguous().view(B, L, self.d_model)

        # output projection. 
        # this is a mix of the contributions from all heads
        out = self.W_o(out)

        # dropout final output activations before we add back to the residual stream
        out = self.resid_dropout(out)

        return out 

def build_causal_mask(seq_len, device):
    """
    Build lower-triangular causal attention mask.

    Restricts position i to attend only to positions 0..i.

    Args:
           seq_len (int): sequence length L.
        device (torch.device): device for the output tensor.

    Returns:
        Tensor: shape (1, 1, L, L), float.
            mask[..., i, j] = 1 if j <= i else 0.
            Leading singleton dims broadcast over batch and head dims.
            Float dtype (not bool) so it can be element-wise multiplied
            with a padding mask.
    """
    # tril of an all-ones (L, L) matrix:
    #   row i, col j = 1 if j <= i else 0
    
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))

    # this will add two leading singleton dimensions to the mask 
    # resulting shape of mask is (1, 1, L, L)
    return mask.unsqueeze(0).unsqueeze(0)

class PositionwiseMLP(nn.Module):
    """
    Position-wise feed-forward block. 
        - Applied independently to each sequence position (no mixing across L).
        - Hidden activation is GELU.

    Args:
        d_model (int): input/output dimension.
        d_ff (int): hidden dimension. Standard: 4 * d_model.
        dropout (float): dropout probability on the output. Default 0.1.

    Attributes:
        fc_in (nn.Linear): d_model -> d_ff.
        fc_out (nn.Linear): d_ff -> d_model.
        dropout (nn.Dropout): applied after fc_out.

    Shape (forward):
        Input:  (B, L, d_model).
        Output: (B, L, d_model).
    """
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.fc_in = nn.Linear(d_model, d_ff)
        self.fc_out = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.fc_out(F.gelu(self.fc_in(x))))

class TransformerLayer(nn.Module):
    """
    One pre-norm transform layer. 

    Forward:
        x = x + Attention(LayerNorm(x))
        x = x + MLP(LayerNorm(x))

    Args:
        d_model (int): residual stream / model dimension
        n_heads (int): number of attention heads
        d_ff (int): hidden dimension of the position-wise MLP
        dropout (float): dropout prob passed to attention and MLP:
            Default 0.1

    Attributes:
        norm_before_attn (nn.LayerNorm): applied to x before attention.
        attn (MultiHeadAttention): self-attention sublayer.
        norm_before_mlp (nn.LayerNorm): applied to x before the MLP.
        mlp (PositionwiseMLP): position-wise feed-forward sublayer.

    Shape (forward):
        x:    (B, L, d_model).
        mask: broadcastable to (B, H, L, L), optional.
        out:  (B, L, d_model).
    """

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()

        self.norm_before_attn = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.norm_before_mlp = nn.LayerNorm(d_model)
        self.mlp = PositionwiseMLP(d_model, d_ff, dropout=dropout)

    def forward(self, x, mask = None):
        # residual: x bypasses attn, added to attn output
        x = x + self.attn(self.norm_before_attn(x), mask = mask)
        # residual: x bypasses mlp, added to mlp output
        x = x + self.mlp(self.norm_before_mlp(x))
        return x 

class TinyTransformer(nn.Module):
    """ 
        Decoder-only style transformer model
        
        Forward flow:
            tokens (B, L) long
                -> TokenEmbedding           (B, L, d_model)
                -> + positional embedding   (B, L, d_model)
                -> embed_dropout
                -> layer_1                  (B, L, d_model)     residual stream pass 1
                -> layer_2                  (B, L, d_model)     residual stream pass 2
                -> ...                                          n_layers passes total
                -> layer_N                  (B, L, d_model)
                -> final_norm               (B, L, d_model)     LayerNorm before head
                -> lm_head                  (B, L, vocab_size)  logits per position
        
        The residual stream is the (B, L, d_model) tensor that flows through the
        whole stack. Every TransformerLayer reads from it and adds its
        contribution back via x = x + sublayer(x). Shape stays constant from
        embedding to lm_head.
    
        Terms:
            n_layers    N in the forward flow above. Number of stacked
                        TransformerLayer blocks; set by the constructor.
            lm_head     Final nn.Linear(d_model, vocab_size, bias=False). Maps
                        each position's residual stream vector to one score per
                        vocabulary token.
            logits      Output of lm_head. Raw, pre-softmax scores of shape
                        (B, L, vocab_size). logits[b, t, v] is the score for
                        token v being the next token after position t in batch
                        element b.
    
        Training:
            Loss is cross-entropy between logits[:, t, :] and tokens[:, t + 1]
            for every position t. F.cross_entropy expects raw logits and applies
            log-softmax internally
    
        Sampling:
            Last position only: logits[:, -1, :] / temperature, softmax to a
            probability distribution, draw one token. Append to the input and
            repeat.
    
        Args:
            vocab_size (int): size of the token vocabulary.
            d_model (int): residual stream dimension. Default 128.
            n_heads (int): attention heads per layer. Default 4.
            n_layers (int): number of TransformerLayer blocks. Default 4.
            d_ff (int): MLP hidden dimension. Default 512.
            max_seq_len (int): max supported sequence length. Default 256.
            dropout (float): dropout probability used throughout. Default 0.1.
    
        Attributes:
            tok_embed (TokenEmbedding): token id -> embedding.
            pos_embed (SinusoidalPositionings): fixed sin/cos positional encoding.
            embed_dropout (nn.Dropout): applied after token + positional embedding.
            layers (nn.ModuleList[TransformerLayer]): n_layers transformer blocks.
            final_norm (nn.LayerNorm): applied before lm_head.
            lm_head (nn.Linear): d_model -> vocab_size, no bias.
    
        Shape (forward):
            tokens:       (B, L) long, L <= max_seq_len.
            padding_mask: (B, L), optional. 1 = real token, 0 = padding.
            logits:       (B, L, vocab_size).           

    """
    def __init__(
        self, 
        vocab_size, 
        d_model=128, 
        n_heads=4,
        n_layers=4, 
        d_ff=512,
        max_seq_len=256,
        dropout=0.1
        ):

        # init nn.Module registries so submodule assignment works
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.max_seq_len = max_seq_len

        self.tok_embed = TokenEmbedding(vocab_size, d_model)

        self.pos_embed = SinusoidalPositionings(max_seq_len, d_model)

        self.embed_dropout = nn.Dropout(dropout)

        # Stack of n_layers identical TransformerLayer blocks. Wrapped in
        # nn.ModuleList so each block's parameters register with the parent
        # module (.parameters(), .to(), state_dict) 
        # Iterated sequentially in forward(), each layer's output feeding the
        # next. Blocks share hyperparameters but with independent weights
        self.layers = nn.ModuleList([
            TransformerLayer(d_model, n_heads, d_ff, dropout=dropout)
            for _ in range(n_layers)
            ])

        self.final_norm = nn.LayerNorm(d_model)

        # Project final hidden state to vocab logits
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        self.apply(self._init_module)

    def _init_module(self, module):
        """
        Initialize Linear and Embedding weights using Normal(0, 0.02); biases to 0.
            
        Called once on every submodule via self.apply().
        """
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm): 
            pass # keep default (weight=1, bias=0)

    def forward(self, tokens, padding_mask=None):
        """
        Forward pass.

        Args:
            tokens (Tensor): shape (B, L) long, token ids. L <= max_seq_len
            padding_mask (Tensor, optional): shape (B, L).
                1 = real token, 0 = padding.
        Returns:
            Tensor: logits, shape (B, L, vocab_size)
        """
        batch_size, seq_len = tokens.shape
        assert seq_len <= self.max_seq_len , (
            f"input length {seq_len} > max_seq_len {self.max_seq_len}"
        )

        x = self.tok_embed(tokens)
        x = self.pos_embed(x)
        x = self.embed_dropout(x)

        # we construct the causal mask for this decoder-only lm
        # we can also feed the padding mask and perform AND operation 
        # with causal mask so queries ignore pad keys. 
        causal = build_causal_mask(seq_len, tokens.device)

        if padding_mask is not None:
            pad = padding_mask[:, None, None, :].to(causal.dtype)
            mask = causal * pad
        else:
            mask = causal
        
        for layer in self.layers:
            x = layer(x, mask = mask)
        
        x = self.final_norm(x)
        logits = self.lm_head(x)
        return logits

    @torch.no_grad()
    def sample(self, prompt, max_new_tokens=50, temperature=1.0, top_k=None):
        """Autoregressive sampling.
 
        Recomputes attention over the full prefix at every step
        (O(L^2) per token; no KV-cache). Truncates the left side when
        generation exceeds max_seq_len, keeping the most recent
        max_seq_len tokens.
 
        Args:
            prompt (Tensor): shape (B, L_prompt) long. Starting tokens.
            max_new_tokens (int): number of tokens to generate.
            temperature (float): softmax temperature. >1 more uniform,
                <1 more peaked. Must be > 0;
            top_k (int, optional): if set, restrict sampling to the k
                most-likely tokens at each step (logits outside top-k
                set to -inf before softmax).
 
        Returns:
            Tensor: shape (B, L_prompt + max_new_tokens), long.
        """
        
        #
        was_training = self.training
        
        self.eval()

        try:

            # (B, L_prompt)
            generated = prompt.clone()

            for _ in range(max_new_tokens):
                current_len = generated.size(1)
                # clip prompt only if needed
                if current_len > self.max_seq_len: 
                    window = generated [:, current_len - self.max_seq_len:]
                else:
                    window = generated

                # self(window) dispatches through nn.Module.__call__
                # maps directly to TinyTransformer.forward(tokens=window,
                # padding_mask=None)
                logits = self(window)
                
                #take from last token
                last_logits = logits[:, -1, :]  / temperature # becomes (B, vocab_size)

                if top_k is not None:
                    

                    topk_values, topk_indices = last_logits.topk(top_k, dim=-1)

                    # create a tensor with size of last_logits, & value of -inf
                    # pass last_logits directly 
                    # (B, vocab_size)
                    filtered = torch.full_like(last_logits, float("-inf"))
                    # scatter across batch
                    # scatter writes values from src tensor into self at indicies 
                    # specified in Tensor index. 
                    filtered.scatter_(dim=-1, index = topk_indices, src=topk_values)

                    last_logits = filtered
                    # we've created a Tensor of shape(B, vocab_size) with top k values
                    # and -inf for all other values

                # compute softmax along rows of length vocab_size
                probs = F.softmax(last_logits, dim=-1)
                # randomly picks a position from each row in the batch
                # according to probability weights, prob.
                # next_tok shape becomes (B, 1) 
                next_tok = torch.multinomial(probs, num_samples=1)
            
                generated = torch.cat([generated, next_tok], dim=1)

            return generated

        #
        finally:
            if was_training:
                self.train()


            
            
                



    
     








