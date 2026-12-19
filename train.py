"""Train a LoRA adapter from scratch (numpy) on a synthetic task.

Compares frozen base vs LoRA adapter vs full fine-tuning: loss and
accuracy before/after, trainable parameter counts, and the
merge-weights equivalence check.  Writes results.json.

Honesty note: this simulates the LoRA mechanism on a synthetic linear
task.  No real LLM is fine-tuned and no LLM quality is claimed.  The
optional HuggingFace/PEFT sketch in src/hf_peft_example.py is not run.
"""
import json
from pathlib import Path

import numpy as np

from src.data import make_task
from src.lora import LoRALinear, accuracy, cross_entropy, train_full_finetune


def evaluate_logits(logits, y) -> dict:
    return {"loss": round(cross_entropy(logits, y), 4),
            "accuracy": round(accuracy(logits, y), 4)}


def main() -> None:
    task = make_task()
    x_train, y_train = task["x_train"], task["y_train"]
    x_test, y_test = task["x_test"], task["y_test"]
    w0 = task["w0"]

    base_before = evaluate_logits(x_test @ w0.T, y_test)

    ranks = {}
    for rank in (1, 2, 4, 8):
        model = LoRALinear(w0, rank=rank, alpha=2 * rank, seed=0)
        history = model.fit(x_train, y_train, x_test, y_test,
                            epochs=40, lr=0.05)
        ranks[str(rank)] = {
            "trainable_parameters": model.trainable_parameters(),
            "test_after": evaluate_logits(model.forward(x_test), y_test),
            "merge_equivalence_max_error": model.merge_equivalence_error(x_test),
            "final_epoch": history[-1],
        }

    full_w = train_full_finetune(w0, x_train, y_train, epochs=40, lr=0.05)
    full_after = evaluate_logits(x_test @ full_w.T, y_test)

    headline = ranks["2"]  # matches the true rank of the synthetic delta
    results = {
        "data": "synthetic: labels from W0 + rank-2 delta; base W0 frozen for LoRA",
        "d_in": task["d_in"], "d_out": task["d_out"],
        "true_delta_rank": task["true_rank"],
        "base_parameters": int(w0.size),
        "full_finetune_trainable_parameters": int(w0.size),
        "base_before_test": base_before,
        "lora_by_rank": ranks,
        "full_finetune_test_after": full_after,
        "headline_rank2_trainable_fraction_of_full": round(
            headline["trainable_parameters"] / w0.size, 4),
    }
    Path("results.json").write_text(json.dumps(results, indent=2))
    print(f"Base (frozen)   test: {base_before}")
    for rank, row in ranks.items():
        print(f"LoRA rank {rank}: {row['trainable_parameters']} trainable params, "
              f"test {row['test_after']}, "
              f"merge err {row['merge_equivalence_max_error']:.2e}")
    print(f"Full fine-tune  test: {full_after} ({w0.size} trainable params)")
    print("Wrote results.json")


if __name__ == "__main__":
    main()
