"""Shared code for the MiniGPT notebooks and train.py.

Contents:
  - data:      load_stories_from_file, tokenize_stories, PackedTokenDataset, make_dataloader
  - model:     TokenAndPositionEmbedding, TransformerBlock, MiniGPT, count_params
  - inference: generate_story
"""

import os

# JAX's Apple-Metal backend is experimental, so default to CPU.
# To try another backend, set JAX_PLATFORMS before importing this file
# (e.g. `export JAX_PLATFORMS=gpu` on a CUDA machine).
os.environ.setdefault("JAX_PLATFORMS", "cpu")

from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import flax.nnx as nnx
import grain.python as pygrain

EOT = "<|endoftext|>"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def load_stories_from_file(file_path, max_stories=None):
    """Load stories from a TinyStories text file, split on <|endoftext|>.

    Each returned story ends with <|endoftext|> so the model learns where a
    story stops.
    """
    file_path = Path(file_path)
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    stories = [s.strip() + EOT for s in text.split(EOT) if s.strip()]
    if max_stories is not None:
        stories = stories[:max_stories]

    print(f"Loaded {len(stories):,} stories from {file_path}")
    return stories


def tokenize_stories(stories, tokenizer, cache_path=None):
    """Turn a list of stories into one long stream of token ids.

    Stories are joined end to end (each already ends with <|endoftext|>),
    which is how GPT-style models are trained: no padding is needed.
    If cache_path is given, the result is saved as .npy and reused next time.
    """
    if cache_path is not None and Path(cache_path).exists():
        tokens = np.load(cache_path)
        print(f"Loaded {len(tokens):,} cached tokens from {cache_path}")
        return tokens

    ids = tokenizer.encode_batch(stories, allowed_special={EOT})
    tokens = np.fromiter((t for story in ids for t in story), dtype=np.int32)

    if cache_path is not None:
        np.save(cache_path, tokens)
    print(f"Tokenized {len(stories):,} stories into {len(tokens):,} tokens")
    return tokens


class PackedTokenDataset(pygrain.RandomAccessDataSource):
    """Cuts a token stream into fixed-length training examples.

    Example i is block_size + 1 consecutive tokens. The first block_size are
    the model input; the same tokens shifted one place left are the targets
    ("predict the next token").
    """

    def __init__(self, tokens, block_size):
        self.tokens = np.asarray(tokens, dtype=np.int32)
        self.block_size = block_size
        self.num_examples = (len(self.tokens) - 1) // block_size

    def __len__(self):
        return self.num_examples

    def __getitem__(self, idx):
        start = idx * self.block_size
        return self.tokens[start : start + self.block_size + 1]


def make_dataloader(tokens, block_size, batch_size, shuffle=True, seed=42,
                    num_epochs=None, worker_count=0):
    """Grain DataLoader yielding int32 arrays of shape (batch_size, block_size + 1).

    num_epochs=None repeats forever, which suits a step-based training loop.
    """
    dataset = PackedTokenDataset(tokens, block_size)
    sampler = pygrain.IndexSampler(
        num_records=len(dataset),
        shuffle=shuffle,
        seed=seed,
        shard_options=pygrain.NoSharding(),
        num_epochs=num_epochs,
    )
    loader = pygrain.DataLoader(
        data_source=dataset,
        sampler=sampler,
        operations=[pygrain.Batch(batch_size=batch_size, drop_remainder=True)],
        worker_count=worker_count,
    )
    batches_per_epoch = len(dataset) // batch_size
    print(f"DataLoader ready: {len(dataset):,} examples, "
          f"{batches_per_epoch:,} batches per epoch")
    return loader, batches_per_epoch


def split_batch(batch):
    """(B, block_size + 1) -> inputs (B, block_size), targets (B, block_size)."""
    batch = jnp.asarray(batch)
    return batch[:, :-1], batch[:, 1:]


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------

class TokenAndPositionEmbedding(nnx.Module):
    """Adds a learned "which word" vector and a learned "which position" vector."""

    def __init__(self, maxlen, vocab_size, embed_dim, *, rngs):
        self.token_emb = nnx.Embed(vocab_size, embed_dim, rngs=rngs)
        self.pos_emb = nnx.Embed(maxlen, embed_dim, rngs=rngs)

    def __call__(self, x):
        seq_len = x.shape[1]
        positions = jnp.arange(seq_len)[None, :]
        return self.token_emb(x) + self.pos_emb(positions)


class TransformerBlock(nnx.Module):
    """One GPT-2 style (pre-LayerNorm) transformer block.

        x = x + Attention(LayerNorm(x))     # look at earlier tokens
        x = x + FeedForward(LayerNorm(x))   # process each token on its own
    """

    def __init__(self, embed_dim, num_heads, ff_dim, *, rngs):
        self.ln1 = nnx.LayerNorm(embed_dim, rngs=rngs)
        self.attention = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=embed_dim,
            qkv_features=embed_dim,
            out_features=embed_dim,
            decode=False,
            rngs=rngs,
        )
        self.ln2 = nnx.LayerNorm(embed_dim, rngs=rngs)
        self.ff_in = nnx.Linear(embed_dim, ff_dim, rngs=rngs)
        self.ff_out = nnx.Linear(ff_dim, embed_dim, rngs=rngs)

    def __call__(self, x, mask=None):
        x = x + self.attention(self.ln1(x), mask=mask)
        x = x + self.ff_out(nnx.gelu(self.ff_in(self.ln2(x))))
        return x


class MiniGPT(nnx.Module, pytree=False):
    """A small decoder-only (GPT-style) language model."""

    def __init__(self, maxlen, vocab_size, embed_dim, num_heads,
                 feed_forward_dim, num_transformer_blocks, *, rngs):
        self.maxlen = maxlen
        self.embedding = TokenAndPositionEmbedding(maxlen, vocab_size,
                                                   embed_dim, rngs=rngs)
        self.transformer_blocks = [
            TransformerBlock(embed_dim, num_heads, feed_forward_dim, rngs=rngs)
            for _ in range(num_transformer_blocks)
        ]
        self.final_ln = nnx.LayerNorm(embed_dim, rngs=rngs)
        self.output_layer = nnx.Linear(embed_dim, vocab_size,
                                       use_bias=False, rngs=rngs)

    def causal_attention_mask(self, seq_len):
        # True where a query position may attend to a key position
        # (itself and everything before it).
        return jnp.tril(jnp.ones((seq_len, seq_len), dtype=bool))

    def __call__(self, token_ids):
        seq_len = token_ids.shape[1]
        mask = self.causal_attention_mask(seq_len)
        x = self.embedding(token_ids)
        for block in self.transformer_blocks:
            x = block(x, mask=mask)
        x = self.final_ln(x)
        return self.output_layer(x)


def count_params(model):
    """Total number of trainable parameters."""
    params = nnx.state(model, nnx.Param)
    return sum(int(np.prod(p.shape)) for p in jax.tree_util.tree_leaves(params))


# ----------------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------------

@nnx.jit
def _logits_at(model, window, pos):
    """Logits for the token after position `pos` of a fixed-size window."""
    return model(window)[0, pos]


def generate_story(model, tokenizer, prompt, max_new_tokens=100,
                   temperature=0.8, seed=0, stop_at_eot=True):
    """Sample a continuation of `prompt`, one token at a time.

    The model only knows maxlen positions, so it always sees a window of the
    most recent maxlen tokens. The window has a fixed shape, so the forward
    pass is compiled once and reused for every token.
    """
    maxlen = model.maxlen
    eot_id = tokenizer.encode(EOT, allowed_special={EOT})[0]
    tokens = tokenizer.encode(prompt, allowed_special={EOT})
    key = jax.random.PRNGKey(seed)

    for _ in range(max_new_tokens):
        recent = tokens[-maxlen:]
        window = np.full((1, maxlen), eot_id, dtype=np.int32)
        window[0, : len(recent)] = recent
        logits = _logits_at(model, jnp.asarray(window), len(recent) - 1)

        key, subkey = jax.random.split(key)
        next_token = int(jax.random.categorical(subkey, logits / max(temperature, 1e-5)))
        if stop_at_eot and next_token == eot_id:
            break
        tokens.append(next_token)

    return tokenizer.decode(tokens)
