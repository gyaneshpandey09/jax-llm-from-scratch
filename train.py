"""Train MiniGPT on TinyStories from the command line.

Quick test (a couple of minutes):
    python train.py --max-stories 2000 --steps 300

Real run on the 10% file (several hours on a laptop CPU):
    python train.py --data TinyStories-10percent.txt --steps 20000

Press Ctrl+C at any time: the model so far is saved and the results written.

Outputs (in --out-dir, default results/):
    checkpoint/      model weights (load them in notebook 04)
    loss_curve.png   training and validation loss
    loss_log.csv     the same numbers as a table
    samples.md       a few stories written by the trained model
    run_info.md      model size, data size, speed and final loss
"""

import argparse
import csv
import math
import time
from pathlib import Path

from helper import (EOT, MiniGPT, count_params, generate_story,
                    load_stories_from_file, make_dataloader, split_batch,
                    tokenize_stories)

import jax
import jax.numpy as jnp
import flax.nnx as nnx
import numpy as np
import optax
import orbax.checkpoint as ocp
import tiktoken

PROMPTS = [
    "Once upon a time, there was a little girl named",
    "Tom and his dog went to the park. They",
    "One day, a big bear found a",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="TinyStories-10percent.txt")
    p.add_argument("--max-stories", type=int, default=None,
                   help="use only the first N stories (for quick tests)")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--embed-dim", type=int, default=192)
    p.add_argument("--num-heads", type=int, default=6)
    p.add_argument("--ff-dim", type=int, default=768)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def loss_fn(model, inputs, targets):
    logits = model(inputs)
    return optax.softmax_cross_entropy_with_integer_labels(logits, targets).mean()


@nnx.jit
def train_step(model, optimizer, inputs, targets):
    loss, grads = nnx.value_and_grad(loss_fn)(model, inputs, targets)
    optimizer.update(model, grads)
    return loss


@nnx.jit
def eval_step(model, inputs, targets):
    return loss_fn(model, inputs, targets)


def evaluate(model, val_tokens, block_size, batch_size, num_batches):
    n = min((len(val_tokens) - 1) // block_size, num_batches * batch_size)
    if n == 0:
        return float("nan")
    rows = np.stack([val_tokens[i * block_size : i * block_size + block_size + 1]
                     for i in range(n)])
    # Weight each batch by its size (the last one may be smaller).
    total = sum(float(eval_step(model, *split_batch(rows[i : i + batch_size])))
                * len(rows[i : i + batch_size]) for i in range(0, n, batch_size))
    return total / n


def save_checkpoint(model, path):
    _, state = nnx.split(model)
    checkpointer = ocp.StandardCheckpointer()
    checkpointer.save(path.resolve(), state, force=True)
    checkpointer.wait_until_finished()


def plot_losses(log, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [r["step"] for r in log]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(steps, [r["train_loss"] for r in log], label="train")
    ax.plot(steps, [r["val_loss"] for r in log], label="validation")
    ax.set_xlabel("training step")
    ax.set_ylabel("loss (lower is better)")
    ax.set_title("MiniGPT on TinyStories")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data ------------------------------------------------------------
    tokenizer = tiktoken.get_encoding("gpt2")
    stories = load_stories_from_file(args.data, max_stories=args.max_stories)
    suffix = f"_{args.max_stories}" if args.max_stories else ""
    cache = Path(args.data).with_name(Path(args.data).stem + f"{suffix}_tokens.npy")
    tokens = tokenize_stories(stories, tokenizer, cache_path=cache)

    split = int(len(tokens) * 0.99)           # hold back 1% to check generalization
    train_tokens, val_tokens = tokens[:split], tokens[split:]
    loader, batches_per_epoch = make_dataloader(
        train_tokens, args.block_size, args.batch_size, seed=args.seed)
    batches = iter(loader)

    # ---- model + optimizer -------------------------------------------------
    model = MiniGPT(maxlen=args.block_size, vocab_size=tokenizer.n_vocab,
                    embed_dim=args.embed_dim, num_heads=args.num_heads,
                    feed_forward_dim=args.ff_dim,
                    num_transformer_blocks=args.layers,
                    rngs=nnx.Rngs(args.seed))
    n_params = count_params(model)
    print(f"Model has {n_params / 1e6:.1f}M parameters")

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0, peak_value=args.lr, warmup_steps=args.warmup,
        decay_steps=args.steps, end_value=args.lr / 20)
    optimizer = nnx.Optimizer(
        model,
        optax.chain(optax.clip_by_global_norm(1.0),
                    optax.adamw(schedule, b2=0.99, weight_decay=0.1)),
        wrt=nnx.Param)

    # ---- training loop ---------------------------------------------------
    log, recent = [], []
    tokens_per_step = args.batch_size * args.block_size
    start = time.time()
    step = 0
    print(f"Training for {args.steps:,} steps "
          f"(~{args.steps / max(batches_per_epoch, 1):.1f} passes over the data)")
    try:
        for step in range(1, args.steps + 1):
            inputs, targets = split_batch(next(batches))
            recent.append(train_step(model, optimizer, inputs, targets))

            if step % args.eval_every == 0 or step == args.steps:
                train_loss = float(jnp.mean(jnp.stack(recent)))
                recent = []
                val_loss = evaluate(model, val_tokens, args.block_size,
                                    args.batch_size, args.eval_batches)
                elapsed = time.time() - start
                tok_s = step * tokens_per_step / elapsed
                eta = (args.steps - step) * elapsed / step
                log.append(dict(step=step, train_loss=train_loss, val_loss=val_loss,
                                lr=float(schedule(step)), elapsed_s=round(elapsed)))
                print(f"step {step:>6,} | train {train_loss:.3f} | val {val_loss:.3f} | "
                      f"{tok_s:,.0f} tokens/s | {elapsed / 60:.1f} min elapsed, "
                      f"~{eta / 60:.0f} min left", flush=True)
                save_checkpoint(model, out_dir / "checkpoint")
    except KeyboardInterrupt:
        print(f"\nStopped at step {step:,}. Saving what we have...")

    elapsed = time.time() - start
    if not log:
        print("Stopped before the first evaluation; nothing to save.")
        return

    # ---- results ---------------------------------------------------------
    save_checkpoint(model, out_dir / "checkpoint")
    with open(out_dir / "loss_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=log[0].keys())
        writer.writeheader()
        writer.writerows(log)
    plot_losses(log, out_dir / "loss_curve.png")

    samples = ["# Sample stories\n",
               f"Written by MiniGPT after {log[-1]['step']:,} training steps "
               f"(temperature 0.7). The prompt is in bold.\n"]
    for i, prompt in enumerate(PROMPTS):
        story = generate_story(model, tokenizer, prompt, max_new_tokens=120,
                               temperature=0.7, seed=i)
        samples.append(f"**{prompt}**{story[len(prompt):]}\n")
    (out_dir / "samples.md").write_text("\n".join(samples))

    final = log[-1]
    info = f"""# Run summary

| | |
|---|---|
| Parameters | {n_params / 1e6:.1f}M ({args.layers} layers, {args.num_heads} heads, embed {args.embed_dim}, feed-forward {args.ff_dim}) |
| Context length | {args.block_size} tokens |
| Training data | {len(stories):,} stories, {len(train_tokens):,} tokens |
| Steps | {final['step']:,} x {args.batch_size} x {args.block_size} = {final['step'] * tokens_per_step:,} tokens seen |
| Final train loss | {final['train_loss']:.3f} |
| Final validation loss | {final['val_loss']:.3f} (perplexity {math.exp(final['val_loss']):.1f}) |
| Speed | {final['step'] * tokens_per_step / elapsed:,.0f} tokens/s on {jax.devices()[0].platform.upper()} |
| Wall time | {elapsed / 60:.1f} min |
"""
    (out_dir / "run_info.md").write_text(info)
    print(info)
    print(f"Results written to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
