import os
os.environ["JAX_PLATFORM_NAME"] = "cpu"   # This is the key line

import jax
import jax.numpy as jnp
import flax.nnx as nnx
import grain.python as pygrain
import tiktoken

from pathlib import Path
from dataclasses import dataclass

def load_stories_from_file(file_path: str | Path, max_stories: int = None):
    """
    Loads stories from a text file (e.g., TinyStories-train.txt),
    splitting on <|endoftext|> delimiter.
    Optional: limit to max_stories for quick testing.
    """
    file_path = Path(file_path)
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    stories = text.split('<|endoftext|>')
    # Clean and re-append delimiter (skip empty)
    stories = [story.strip() + '<|endoftext|>' for story in stories if story.strip()]
    
    if max_stories is not None:
        stories = stories[:max_stories]
    
    print(f"Loaded {len(stories)} stories from {file_path}")
    return stories

class TokenAndPositionEmbedding(nnx.Module):
    def __init__(self, maxlen, vocab_size, embed_dim, *, rngs):
        self.token_emb = nnx.Embed(vocab_size, embed_dim, rngs=rngs)
        self.pos_emb = nnx.Embed(maxlen, embed_dim, rngs=rngs)

    def __call__(self, x):
        seq_len = x.shape[1]
        positions = jnp.arange(seq_len)[None, :]
        return self.token_emb(x) + self.pos_emb(positions)
    
class TransformerBlock(nnx.Module):

    def __init__(self, embed_dim, num_heads, ff_dim, *, rngs):
        self.attention = nnx.MultiHeadAttention(
            num_heads=num_heads,
            in_features=embed_dim,
            qkv_features=embed_dim,
            out_features=embed_dim,
            decode=False,
            rngs=rngs
        )
        
    def __call__(self, x, mask=None):
        attn_out = self.attention(x, mask=mask)
        x = x + attn_out
        return x
    

class MiniGPT(nnx.Module, pytree=False):

    def __init__(self, maxlen, vocab_size, embed_dim, num_heads,
                 feed_forward_dim, num_transformer_blocks, *, rngs):
        self.maxlen = maxlen
        self.embedding = TokenAndPositionEmbedding(maxlen, vocab_size, 
                                                   embed_dim, rngs=rngs)
        self.transformer_blocks = [
            TransformerBlock(embed_dim, num_heads, feed_forward_dim, 
                             rngs=rngs)
            for _ in range(num_transformer_blocks)
        ]
        self.output_layer = nnx.Linear(embed_dim, vocab_size, 
                                       use_bias=False, rngs=rngs)
        
    def causal_attention_mask(self, seq_len):
        return jnp.tril(jnp.ones((seq_len, seq_len)))

    def __call__(self, token_ids):
        seq_len = token_ids.shape[1]
        mask = self.causal_attention_mask(seq_len)
        x = self.embedding(token_ids)
        for block in self.transformer_blocks:
            x = block(x, mask=mask)

        logits = self.output_layer(x)
        return logits

@dataclass
class TextDataset(pygrain.MapDataset):
    """Grain dataset for tokenized text."""
    texts: list[str]
    maxlen: int
    tokenizer: tiktoken.Encoding

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        
        # encoding = self.tokenizer.encode(text)

        # New – allow the special token
        encoding = self.tokenizer.encode(
            text, 
            allowed_special={'<|endoftext|>'}   # ← This is the key fix
)
        # Pad or truncate to maxlen
        if len(encoding) > self.maxlen:
            encoding = encoding[:self.maxlen]
        else:
            encoding += [0] * (self.maxlen - len(encoding))  # pad with 0 (or tokenizer.pad_token_id if set)
        return jnp.array(encoding, dtype=jnp.int32)

def load_and_preprocess_data(
    file_path: str = 'TinyStories-1000.txt',
    batch_size: int = 32,
    maxlen: int = 128,
    max_stories: int = None,
    shuffle: bool = True,
    seed: int = 42
):
    stories = load_stories_from_file(file_path, max_stories=max_stories)
    tokenizer = tiktoken.get_encoding("gpt2")  # adjust if using different

    dataset = TextDataset(texts=stories, maxlen=maxlen, tokenizer=tokenizer)

    sampler = pygrain.IndexSampler(
        num_records=len(dataset),
        shuffle=shuffle,
        seed=seed,
        shard_options=pygrain.NoSharding(),  # single device for now
    )

    operations = [
        pygrain.Batch(batch_size=batch_size, drop_remainder=True),
        # pygrain.Prefetch(...) optional for perf
    ]

    data_loader = pygrain.DataLoader(
        data_source=dataset,
        sampler=sampler,
        operations=operations,
    )

    # Approximate batches per epoch
    batches_per_epoch = len(dataset) // batch_size

    print(f"DataLoader ready: {batches_per_epoch} batches/epoch")
    return data_loader, batches_per_epoch


# Generation helper (basic sampling)

def generate_story(model, tokenizer, prompt, max_new_tokens=100, temperature=0.8, rng_key=None):
    """Generate text with safe shape handling."""
    if rng_key is None:
        rng_key = jax.random.PRNGKey(42)

    # Encode prompt and add batch dimension → shape (1, seq_len)
    token_ids = tokenizer.encode(prompt, allowed_special={'<|endoftext|>'})
    tokens = jnp.array(token_ids, dtype=jnp.int32)[None, :]

    for _ in range(max_new_tokens):
        # Get logits for the last token → shape (1, vocab_size)
        logits = model(tokens)[:, -1, :] / temperature

        # Sample next token - force it to be 1D
        next_token = jax.random.categorical(rng_key, logits)
        next_token = jnp.asarray(next_token).reshape(1)          # Ensure shape (1,)

        # Make it (1, 1) for concatenation
        next_token = next_token[None, :]                         # Now safely (1, 1)

        # Append to the sequence
        tokens = jnp.concatenate([tokens, next_token], axis=1)

        # Update RNG key
        rng_key, _ = jax.random.split(rng_key)

    # Decode to text
    generated_text = tokenizer.decode(tokens[0].tolist())
    return generated_text