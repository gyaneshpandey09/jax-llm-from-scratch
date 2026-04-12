# MiniGPT: Building a Small Language Model from Scratch with JAX + Flax NNX

A complete educational project that walks through building, training, and running a **MiniGPT** (small GPT-style language model) from scratch using **JAX** and **Flax NNX** on the TinyStories dataset.

---

## Overview

This repository contains a step-by-step implementation of a small decoder-only Transformer (MiniGPT) trained on the TinyStories dataset. 

The project is split into clear, progressive notebooks so you can follow the entire journey:
- From defining the model architecture
- To data loading and preprocessing
- Training the model
- Loading and running a pre-trained version

Perfect for anyone who wants to understand how modern LLMs work under the hood using JAX and Flax NNX.

---

## Features

- Clean implementation of a GPT-style decoder-only Transformer using Flax NNX
- Causal self-attention with proper masking
- Training pipeline with mixed precision support
- Data loading using Grain (and alternative simple JAX loader)
- Pre-trained model loading and text generation
- Designed for learning and experimentation

---

## Tech Stack

- **JAX** + **Flax NNX** (modern neural network library)
- **Optax** (optimization)
- **Grain** (data loading pipeline)
- **Tiktoken** (GPT-2 tokenizer)
- **TinyStories** dataset

---

## How to Run
Prerequisites

Python 3.11+
A GPU is highly recommended (A100 / RTX 4090 / M-series with Metal)

## Setup

Clone the repository:
Bash git clone https://github.com/gyaneshpandey09/jax-llm-from-scratch.git

cd jax-llm-from-scratch

Install dependencies:
Bash pip install -U jax[cuda12_pip] flax optax tiktoken grain
(Use jax without cuda on Mac)

Download the dataset (or use create_small_dataset.py for a smaller version):
Bash wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt

Open the notebooks in Jupyter Lab / VS Code and run them in order (01 → 04).
 

Open the notebooks in order:
1. 01_Building_the_LLM_Architecture.ipynb
2. 02_Data_Loading_with_Grain.ipynb
3. 03_Training_the_Model.ipynb
4. 04_Loading_and_Running_a_Pre-trained_LLM.ipynb

---

## Repository Structure

```bash
├── 01_Building_the_LLM_Architecture.ipynb     # Model definition & architecture
├── 02_Data_Loading_with_Grain.ipynb           # Data pipeline with Grain
├── 03_Training_the_Model.ipynb                # Full training loop
├── 04_Loading_and_Running_a_Pre-trained_LLM.ipynb  # Inference & generation
├── create_small_dataset.py                    # Utility to create smaller datasets
├── helper.py                                  # All helper functions & MiniGPT class
└── README.md

