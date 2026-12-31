import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass


@dataclass
class MercuryConfig:
    vocab_size: int = 8000
    context_length: int = 256
    embedding_dim: int = 128
    num_heads: int = 4
    num_layers: int = 4
    dropout: float = 0.1


class CausalAttention(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=config.embedding_dim,
            num_heads=config.num_heads,
            dropout=config.dropout,
            batch_first=True
        )

    def forward(self, x, padding_mask=None):
        seq_len = x.size(1)

        causal_mask = torch.triu(
            torch.ones(
                seq_len,
                seq_len,
                device=x.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        output, _ = self.attention(
            x, x, x,
            attn_mask=causal_mask,
            key_padding_mask=padding_mask,
            need_weights=False
        )

        return output


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.norm1 = nn.LayerNorm(config.embedding_dim)
        self.norm2 = nn.LayerNorm(config.embedding_dim)

        self.attention = CausalAttention(config)

        self.feed_forward = nn.Sequential(
            nn.Linear(config.embedding_dim, config.embedding_dim * 4),
            nn.GELU(),
            nn.Linear(config.embedding_dim * 4, config.embedding_dim),
            nn.Dropout(config.dropout)
        )

    def forward(self, x, padding_mask=None):
        x = x + self.attention(self.norm1(x), padding_mask)
        x = x + self.feed_forward(self.norm2(x))
        return x


class MercuryBrain(nn.Module):
    def __init__(self, config=None):
        super().__init__()

        self.config = config or MercuryConfig()
        c = self.config

        if c.embedding_dim % c.num_heads != 0:
            raise ValueError("Embedding dimension must divide evenly by heads.")

        self.token_embedding = nn.Embedding(
            c.vocab_size, c.embedding_dim
        )

        self.position_embedding = nn.Embedding(
            c.context_length, c.embedding_dim
        )

        self.blocks = nn.Sequential(
            *[TransformerBlock(c) for _ in range(c.num_layers)]
        )

        self.final_norm = nn.LayerNorm(c.embedding_dim)

        self.lm_head = nn.Linear(
            c.embedding_dim, c.vocab_size, bias=False
        )

        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            if module.weight is not self.token_embedding.weight:
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, targets=None, padding_mask=None):
        if input_ids.ndim != 2:
            raise ValueError("Input must have shape [batch, sequence].")

        batch_size, seq_len = input_ids.shape

        if seq_len == 0:
            raise ValueError("Input sequence cannot be empty.")

        if seq_len > self.config.context_length:
            raise ValueError("Sequence exceeds context length.")

        if padding_mask is not None:
            if padding_mask.shape != input_ids.shape:
                raise ValueError("Padding mask must match input shape.")

            padding_mask = padding_mask.to(
                device=input_ids.device,
                dtype=torch.bool
            )

            if padding_mask.all(dim=1).any():
                raise ValueError("A sequence cannot contain only padding.")

        positions = torch.arange(
            seq_len, device=input_ids.device
        )

        x = (
            self.token_embedding(input_ids)
            + self.position_embedding(positions)
        )

        for block in self.blocks:
            x = block(x, padding_mask)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError("Targets must match input shape.")

            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        max_new_tokens=50,
        temperature=1.0,
        top_k=None
    ):
        if temperature <= 0:
            raise ValueError("Temperature must be positive.")

        self.eval()

        for _ in range(max_new_tokens):
            context = input_ids[:, -self.config.context_length:]

            logits, _ = self(context)
            logits = logits[:, -1, :] / temperature

            if top_k is not None:
                k = min(top_k, logits.size(-1))
                values, _ = torch.topk(logits, k)
                logits[logits < values[:, [-1]]] = float("-inf")

            probabilities = F.softmax(logits, dim=-1)

            next_token = torch.multinomial(
                probabilities, num_samples=1
            )

            input_ids = torch.cat(
                (input_ids, next_token), dim=1
            )

        return input_ids
