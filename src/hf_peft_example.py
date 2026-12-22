"""OPTIONAL HuggingFace / PEFT example — NOT RUN in this project.

This sketch shows how the same LoRA idea is applied to a real
transformer with the `peft` library.  It is deliberately guarded:
importing this module does nothing, and running it exits with an
explanation instead of downloading a model.  No results in this
repository come from this file; all reported numbers are from the
numpy implementation in ``src/lora.py`` on synthetic data.
"""


def build_peft_model(base_model_name: str = "gpt2", *, revision: str, rank: int = 8):
    """Sketch only — requires transformers + peft, not installed here.

    ``revision`` is required and must pin an immutable commit SHA, and
    ``trust_remote_code`` stays off so loading never executes repo code.
    """
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("revision must be a non-empty pinned commit SHA")
    from peft import LoraConfig, get_peft_model  # noqa: F401
    from transformers import AutoModelForCausalLM  # noqa: F401

    config = LoraConfig(r=rank, lora_alpha=16, lora_dropout=0.05,
                        target_modules=["c_attn"], task_type="CAUSAL_LM")
    base = AutoModelForCausalLM.from_pretrained(
        base_model_name, revision=revision, trust_remote_code=False)
    return get_peft_model(base, config)


if __name__ == "__main__":
    raise SystemExit(
        "Not run: this optional HuggingFace/PEFT sketch is illustrative "
        "only. See train.py for the executed numpy experiment.")
