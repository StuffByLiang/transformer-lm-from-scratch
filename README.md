# Transformer LM from scratch

A 124 M-param decoder-only Transformer language model and byte-level BPE tokenizer, written from scratch in PyTorch. Trained on OpenWebText to **val loss 3.25 (perplexity 25.8)** in 45 minutes on a single NVIDIA B200.

- **Model:** RoPE, RMSNorm, SwiGLU, pre-norm, SDPA (FlashAttention on Ampere+/Hopper/Blackwell), tied input/output `d_model=768`, L=12, H=12, `d_ff=2048`, `ctx=1024`, vocab=32 000.
- **Tokenizer:** byte-level BPE with parallel pre-tokenization (multiprocessing over regex-chunked document boundaries) and an inverted-index-based merge loop for fast incremental pair-frequency updates.
- **Training:** AdamW (β = 0.9 / 0.95, wd = 0.1), cosine LR schedule, grad clipping, bf16 + `torch.compile`, wall-clock-bounded training loop with periodic checkpointing and W&B logging.

See [`results/owt_final_report.md`](results/owt_final_report.md) for the full run writeup, loss curves, and post-mortem.

![val vs wall-clock](results/plots/val_vs_wallclock.png)

## Install

```sh
# Install uv if you don't have it: https://docs.astral.sh/uv/getting-started/installation/
uv sync
```

## Data

Grab the TinyStories and OpenWebText sample datasets:

```sh
mkdir -p data && cd data

# TinyStories — ~2 GB text, good for smoke testing
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt

cd ..
```

For the OWT run below, any plain-text corpus works — the `tokenizers/owt/` BPE is trained on a
~11 GB OpenWebText sample. Expected input is a `<|endoftext|>`-delimited `.txt` file. The
Skylion007 OpenWebText dataset on HuggingFace is a good source:
https://huggingface.co/datasets/Skylion007/openwebtext

## Tokenize

Pre-trained BPE artifacts are bundled in `tokenizers/` — skip this section if you just want to train the LM.

```sh
# Train a BPE tokenizer (vocab 32 000 for OWT, 10 000 for TinyStories)
uv run python scripts/train_bpe_owt.py
uv run python scripts/train_bpe_tinystories.py
```

Encode raw text files to `.npy` for training:

```sh
uv run python -c "
from transformer_lm.tokenizer import Tokenizer
import numpy as np
tok = Tokenizer.from_files('tokenizers/owt/vocab.pkl', 'tokenizers/owt/merges.pkl', ['<|endoftext|>'])
np.save('data/owt_train.npy', tok.encode_file('data/owt_train.txt', show_progress=True))
np.save('data/owt_val.npy',   tok.encode_file('data/owt_valid.txt', show_progress=True))
"
```

## Train

### TinyStories quickstart (~35 min on an M4 Max MPS)

```sh
./scripts/run_train.sh               # no W&B
./scripts/run_train.sh --wandb       # log to W&B
```

### OpenWebText 45-min B200 recipe (val loss 3.25)

```sh
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
uv run python -m transformer_lm.train_script \
  --train-tokens data/owt_train.npy \
  --val-tokens   data/owt_val.npy \
  --vocab-size   32000 \
  --d-model 768 --num-layers 12 --num-heads 12 --d-ff 2048 \
  --max-seq-len 1024 --context-length 1024 --rope-theta 10000 \
  --batch-size 320 \
  --total-iters 10000 --max-wall-sec 2700 \
  --lr-max 2.5e-3 --lr-min 2.5e-4 \
  --warmup-iters 1000 --cosine-cycle-iters 6000 \
  --weight-decay 0.1 --beta1 0.9 --beta2 0.95 --grad-clip 1.0 \
  --log-interval 20 --val-interval 200 --val-batches 20 \
  --checkpoint-interval 1000 --checkpoint-dir checkpoints/owt_final \
  --device cuda --dtype bfloat16 --compile \
  --wandb-project transformer-lm --wandb-run-name owt-final
```

Key flags:
- `--max-wall-sec` — stop training once wall-clock elapsed hits the cap (the 45-min budget).
- `--compile` — wraps the model in `torch.compile()`.
- `--dtype bfloat16` — activations in bf16; trivially stable for a 124 M model on B200.
- `expandable_segments:True` — avoids CUDA fragmentation so B=320 fits in 183 GiB.

See all flags: `uv run python -m transformer_lm.train_script --help`.

### Multi-GPU LR sweep

`scripts/vast_sync.sh` launches 8-GPU sweeps on a Vast.ai pod:

```sh
export POD_HOST=ssh9.vast.ai POD_PORT=12345
./scripts/vast_sync.sh push-code
./scripts/vast_sync.sh push-data-ts
./scripts/vast_sync.sh setup
./scripts/vast_sync.sh sweep           # 8-GPU LR sweep on TinyStories
```

## Sample

Command-line:

```sh
uv run python -m transformer_lm.generate \
  --checkpoint checkpoints/owt_final/iter_0006169_final.pt \
  --vocab tokenizers/owt/vocab.pkl \
  --merges tokenizers/owt/merges.pkl \
  --vocab-size 32000 --d-model 768 --num-layers 12 --num-heads 12 --d-ff 2048 --max-seq-len 1024 \
  --prompt "The city of San Francisco" \
  --temperature 0.8 --top-p 0.9 --max-new-tokens 200
```

Gradio UI:

```sh
uv run python scripts/sample_ui_owt.py     # http://localhost:7861
uv run python scripts/sample_ui.py         # TinyStories, http://localhost:7860
```

## Layout

```
transformer_lm/        core library
  modules.py           Linear, Embedding, RMSNorm, RoPE, SwiGLU, attention, TransformerBlock, TransformerLm, AdamW, CE, LR schedule, grad clip, checkpoints
  tokenizer.py         byte-level BPE (parallel pre-tokenization + inverted-index merge loop)
  train_script.py      training loop with cosine LR, wall-clock cap, W&B, periodic checkpoints + samples
  generate.py          temperature / top-k / top-p sampling, CLI + notebook-friendly helpers
  _chunking.py         document-boundary chunking for parallel text processing

scripts/               CLI entry points + infra
  train_bpe_{owt,tinystories}.py    train BPE on raw text
  run_train.sh                      TinyStories quickstart (local MPS)
  vast_sync.sh                      Vast.ai sweep launcher (rsync + 8-GPU fan-out)
  sample_ui{,_owt}.py               Gradio playgrounds
  make_report_owt_final.py          parse training log → plots + markdown report

tokenizers/            pre-trained BPE artifacts (vocab.pkl, merges.pkl)
results/               writeup + loss plots for the 45-min OWT run
```

