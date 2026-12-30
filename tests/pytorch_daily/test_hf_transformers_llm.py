"""Unmodified HuggingFace `transformers` causal LLM test on device='cuda'.

Defaults to offline mode with synthetic tiny GPT2/Qwen2 configs (zero network).
Optional flags:
  --model-id <hf_id>   Load a specific model (cache stored in %CUDA_A770_TESTBED%\\hf_cache)
  --download           Allow network download when --model-id is specified
  --arch gpt2|qwen2    Synthetic architecture when running offline (default: gpt2)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

HF_CACHE_DIR = Path(os.environ.get("CUDA_A770_TESTBED", str(Path(__file__).resolve().parents[2] / ".testbed"))) / "hf_cache"


def _maybe_enable_shim() -> None:
    if os.environ.get("CUDA_A770_AUTO_SHIM") == "1" or "--auto-shim" in sys.argv:
        try:
            import cuda_a770  # type: ignore

            cuda_a770.enable()
        except Exception as exc:
            print(f"[warn] Could not auto-enable cuda_a770: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=("gpt2", "qwen2"), default="gpt2")
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--auto-shim", action="store_true")
    args = parser.parse_args()

    _maybe_enable_shim()
    print("=== cuda-a770 HuggingFace Transformers Causal LLM Test ===")
    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"

    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))

    try:
        import transformers  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except Exception as exc:
        print(f"[SKIP] transformers not installed: {exc}")
        return 0

    print(f"transformers version = {transformers.__version__}")
    print(f"HF_HOME              = {os.environ['HF_HOME']}")

    if args.model_id:
        local_only = not args.download
        print(f"Loading model_id={args.model_id} (local_files_only={local_only})")
        tok = AutoTokenizer.from_pretrained(args.model_id, cache_dir=str(HF_CACHE_DIR), local_files_only=local_only)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            cache_dir=str(HF_CACHE_DIR),
            local_files_only=local_only,
            torch_dtype=torch.float16,
        ).to("cuda")
        model.eval()
        inputs = tok("Intel Arc A770 running CUDA workloads via", return_tensors="pt").to("cuda")
    else:
        print(f"Building offline synthetic {args.arch.upper()} causal LM on device='cuda'")
        if args.arch == "qwen2":
            from transformers import Qwen2Config, Qwen2ForCausalLM  # type: ignore

            cfg = Qwen2Config(
                vocab_size=2048,
                hidden_size=256,
                intermediate_size=512,
                num_hidden_layers=4,
                num_attention_heads=8,
                num_key_value_heads=2,
                max_position_embeddings=512,
            )
            model = Qwen2ForCausalLM(cfg).to(device="cuda", dtype=torch.float16)
        else:
            from transformers import GPT2Config, GPT2LMHeadModel  # type: ignore

            cfg = GPT2Config(
                vocab_size=2048,
                n_embd=256,
                n_layer=4,
                n_head=8,
                n_positions=512,
            )
            model = GPT2LMHeadModel(cfg).to(device="cuda", dtype=torch.float16)
        model.eval()
        inputs = {
            "input_ids": torch.randint(1, 2000, (1, 32), device="cuda"),
            "attention_mask": torch.ones(1, 32, device="cuda", dtype=torch.long),
        }

    # 1. Forward pass verification
    with torch.no_grad():
        out = model(**inputs)
    logits = out.logits
    assert torch.isfinite(logits).all().item(), "Non-finite logits!"
    print(f"  [PASS] forward logits shape={tuple(logits.shape)} dtype={logits.dtype}")

    # 2. Loss + backward check
    model.train()
    labels = inputs["input_ids"].clone()
    out_tr = model(**inputs, labels=labels)
    out_tr.loss.backward()
    print(f"  [PASS] loss={out_tr.loss.item():.4f} + backward()")

    # 3. Greedy generation throughput benchmark
    model.eval()
    with torch.no_grad():
        # Warmup
        _ = model.generate(**inputs, max_new_tokens=4, do_sample=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

    new_toks = gen.shape[1] - inputs["input_ids"].shape[1]
    tok_s = new_toks / max(dt, 1e-6)
    print(f"  [PASS] generate {new_toks} tokens in {dt:.3f}s ({tok_s:.2f} tok/s)")
    if args.model_id:
        print(f"  Sample output: {tok.decode(gen[0], skip_special_tokens=True)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
