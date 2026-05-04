import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, pad_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.d_model = d_model

    def forward(self, x):
        # Scale embeddings by sqrt(d_model) as in "Attention Is All You Need"
        return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=20, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


def scaled_dot_product_attention(q, k, v, mask=None):
    """
    q, k, v: (batch, heads, seq_len, d_k)
    mask:    (batch, 1, 1, seq_len) — 1 for real tokens, 0 for padding
    """
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    attn_weights = F.softmax(scores, dim=-1)
    # Replace NaN that arise when an entire row is -inf (fully-padded positions)
    attn_weights = torch.nan_to_num(attn_weights, nan=0.0)

    return torch.matmul(attn_weights, v), attn_weights


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_model = d_model

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x):
        B, T, D = x.size()
        x = x.view(B, T, self.num_heads, self.d_k)
        return x.transpose(1, 2)  # (B, H, T, d_k)

    def forward(self, x, mask=None):
        B, T, D = x.size()

        q = self._split_heads(self.W_q(x))
        k = self._split_heads(self.W_k(x))
        v = self._split_heads(self.W_v(x))

        if mask is not None:
            # mask: (B, T) -> (B, 1, 1, T) for broadcasting over heads and queries
            mask = mask.unsqueeze(1).unsqueeze(2)

        attn_out, _ = scaled_dot_product_attention(q, k, v, mask)

        # Merge heads
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        return self.dropout(self.W_o(attn_out))


class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(F.relu(self.linear1(x))))


class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.ff = PositionWiseFeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Self-attention sub-layer with residual connection
        attn_out = self.attention(x, mask)
        x = self.norm1(x + self.dropout(attn_out))

        # Feed-forward sub-layer with residual connection
        ff_out = self.ff(x)
        x = self.norm2(x + self.dropout(ff_out))

        return x


class MiniTransformer(nn.Module):
    """
    Mini Transformer encoder for binary sequence classification.

    Pipeline:
      tokens -> token embedding -> positional encoding (optional)
             -> N encoder blocks -> mean pooling -> classifier
    """

    def __init__(
        self,
        vocab_size=5,
        d_model=64,
        num_heads=4,
        d_ff=128,
        num_layers=1,
        num_classes=2,
        max_len=20,
        dropout=0.1,
        use_pos_encoding=True,
        pad_idx=0,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.use_pos_encoding = use_pos_encoding

        self.token_embedding = TokenEmbedding(vocab_size, d_model, pad_idx)

        if use_pos_encoding:
            self.pos_encoding = PositionalEncoding(d_model, max_len, dropout)
        else:
            self.pos_encoding = nn.Dropout(dropout)

        self.encoder_blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(d_model, num_heads, d_ff, dropout)
                for _ in range(num_layers)
            ]
        )

        self.classifier = nn.Linear(d_model, num_classes)

    def _make_padding_mask(self, x):
        # 1 for real tokens, 0 for padding
        return (x != self.pad_idx).long()

    def forward(self, x):
        mask = self._make_padding_mask(x)  # (B, T)

        out = self.token_embedding(x)       # (B, T, d_model)
        out = self.pos_encoding(out)        # (B, T, d_model)

        for block in self.encoder_blocks:
            out = block(out, mask)

        # Mean pooling over non-padding positions
        mask_f = mask.unsqueeze(-1).float()           # (B, T, 1)
        pooled = (out * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1)

        return self.classifier(pooled)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
