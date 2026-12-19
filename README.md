# LoRA Fine-Tuning from Scratch (NumPy)

Low-Rank Adaptation implemented from scratch in numpy: a frozen base
linear layer, trainable low-rank adapters `A`/`B` with hand-derived
gradients, Adam training, and a merge-weights equivalence check.

> Honesty note: this simulates the LoRA mechanism on a synthetic
> task. No real language model is fine-tuned and no LLM quality is
> claimed. `src/hf_peft_example.py` sketches the HuggingFace/PEFT
> equivalent; it is guarded, labelled, and **not run**.

## Problem

Adapt a pretrained weight matrix `W0` to a new task while training
far fewer parameters than full fine-tuning, by learning a low-rank
update `delta = (alpha / r) * B @ A` with `W0` frozen.

## Approach

- **Synthetic task** (`src/data.py`): `W0` is a frozen 8×48 matrix;
  labels come from `W0 + delta` where `delta` is exactly rank 2 —
  the LoRA hypothesis in miniature. 6,000 train / 1,000 test examples.
- **LoRA layer** (`src/lora.py`): `A` (r×48) random-init, `B` (8×r)
  zero-init so the adapter starts as an exact no-op. Gradients for
  `A` and `B` under softmax cross-entropy are derived by hand and
  verified against finite differences in the tests. Only `A`/`B` are
  updated (Adam); `W0` is asserted unchanged.
- **Merge check**: after training, `W0 + (alpha/r) B A` must produce
  identical outputs to the adapter forward pass.
- **Baselines**: frozen base before training, and full fine-tuning
  of every entry of `W` for comparison.

## How to run

```bash
pip install -r requirements.txt
python3 train.py                  # trains ranks 1/2/4/8, writes results.json
python3 -m unittest discover -s tests
```

## Actual results (from `train.py`, test set)

| Model | Trainable params | Test loss | Test accuracy |
|---|---|---|---|
| Frozen base (before) | 0 | 1.676 | 0.410 |
| LoRA rank 1 | 56 | 0.704 | 0.771 |
| LoRA rank 2 | 112 | 0.550 | 0.808 |
| LoRA rank 4 | 224 | 0.497 | 0.795 |
| LoRA rank 8 | 448 | 0.397 | 0.839 |
| Full fine-tuning | 384 | 0.327 | 0.860 |

Rank 2 — matching the true rank of the synthetic update — recovers
most of the gap (0.410 → 0.808 accuracy) with 112 trainable
parameters, 29% of full fine-tuning's 384. Merge equivalence error
is ~1e-14 (floating-point noise) at every rank. Full training
history is in `results.json`.

## Limitations

- A single linear layer on synthetic data demonstrates the
  mechanism, not LLM fine-tuning; real LoRA applies adapters to
  attention/MLP projections of a transformer trained on text.
- The true update is exactly low-rank by construction, which
  flatters LoRA; real task updates are only approximately low-rank.
- No quantisation (QLoRA), dropout on the adapter, or multi-layer
  effects are modelled.
