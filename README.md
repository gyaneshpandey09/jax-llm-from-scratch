# MiniGPT: Building a Small Language Model from Scratch with JAX + Flax NNX

A small GPT-style language model, built and trained from scratch with **JAX** and **Flax NNX** on the [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) dataset of short, simple children's stories.

The project goes through the whole process: defining the architecture, building the data pipeline, training, and generating text with the trained model.

---

## What's inside

| File | What it does |
|---|---|
| `01_Building_the_LLM_Architecture.ipynb` | Builds the model piece by piece: embeddings, causal mask, transformer block, full model |
| `02_Data_Loading_with_Grain.ipynb` | Tokenizing stories and feeding them to the model with Google's Grain data loader |
| `03_Training_the_Model.ipynb` | A short training run you can watch: loss curve, sample output, saving the model |
| `04_Loading_and_Running_a_Pre-trained_LLM.ipynb` | Loads the trained model, generates stories, and runs a Gradio demo |
| `train.py` | One command for the full training run; writes the loss curve, sample stories and run stats |
| `helper.py` | The shared model, data and generation code used by everything above |
| `create_small_dataset.py` | Makes `TinyStories-10percent.txt` (about 212k stories) from the full file |

## The model

A decoder-only transformer in the GPT-2 style:

- GPT-2 tokenizer (50,257-token vocabulary) via `tiktoken`
- Learned token and position embeddings, 128-token context
- 6 transformer blocks, each with pre-LayerNorm, 6-head causal self-attention, a GELU feed-forward layer (192 → 768 → 192) and residual connections
- Final LayerNorm and a linear layer that scores every word in the vocabulary
- About 22M parameters, most of them in the embedding and output layers

Training uses AdamW with warmup plus cosine learning-rate decay and gradient clipping. Stories are packed into one continuous token stream, so no compute is wasted on padding. 1% of the data is held out to measure validation loss.

---

## How to run

**Requirements:** Python 3.11+. Runs on CPU (including Apple Silicon); a CUDA GPU makes training much faster.

```bash
git clone https://github.com/gyaneshpandey09/jax-llm-from-scratch.git
cd jax-llm-from-scratch
pip install -r requirements.txt          # for an NVIDIA GPU: pip install -U "jax[cuda12]"
```

Download TinyStories and make the 10% subset:

```bash
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt
python create_small_dataset.py
```

Do a quick test run (a few minutes) to check that everything works:

```bash
python train.py --max-stories 2000 --steps 300 --eval-every 50
```

Then do the full run. You can stop it at any time with Ctrl+C, and the model so far is saved:

```bash
python train.py --data TinyStories-10percent.txt --steps 20000
```

Results go to `results/`: the model checkpoint, `loss_curve.png`, `loss_log.csv`, `samples.md` (stories written by the model) and `run_info.md` (model size, speed, final loss). Open notebook 04 to play with the trained model.

JAX runs on CPU by default here, because its Apple Metal backend is still experimental. To use a GPU, run `export JAX_PLATFORMS=gpu` first.

---

## Tech stack

- **JAX** and **Flax NNX** for the model
- **Optax** for the optimizer
- **Grain** for data loading
- **Orbax** for checkpoints
- **tiktoken** for the GPT-2 tokenizer
- **Gradio** for the demo
