"""Production 4-bit NF4 QLoRA Fine-Tuning, Reload & Merge Suite for cuda-a770.

Runs a 100% unmodified NVIDIA `'cuda'` PyTorch + HuggingFace `transformers` +
`peft` + `bitsandbytes` QLoRA training and inference workflow on Intel Arc A770:
  1. Streams real pretrained Qwen3-0.6B-Base transformer weights strictly
     read-only from `%CUDA_A770_COMFY_MODELS_DIR%\\text_encoders\\qwen_3_06b_base.safetensors`
     into a local `Qwen3ForCausalLM` checkpoint (~256M real parameters).
  2. Benchmarks FP16 VRAM footprint vs 4-bit NF4 double-quantized (`BitsAndBytesConfig`)
     VRAM footprint on `'cuda'` (verifies `4bit_vram < 0.45 * fp16_vram`).
  3. Prepares the 4-bit model with `prepare_model_for_kbit_training` (gradient
     checkpointing enabled) and attaches `peft` LoRA adapters
     (`r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]`).
  4. Fine-tunes for 25 steps using `torch.amp.autocast('cuda', dtype=torch.bfloat16)`,
     cosine annealing LR schedule, and `clip_grad_norm_` on a technical QA batch,
     verifying clean convergence (`loss_final < 0.4 * loss_initial`).
  5. Saves the trained LoRA adapter via `save_pretrained`, reloads onto a fresh
     4-bit NF4 base model via `PeftModel.from_pretrained`, verifies greedy
     `.generate()` on `'cuda'` reproduces the trained target answers accurately,
     and verifies `merge_and_unload()` into 4-bit NF4 base weights + `.generate()`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

DEFAULT_QWEN3_SAFETENSORS = Path(
    os.path.join(os.environ.get("CUDA_A770_COMFY_MODELS_DIR", ""), "text_encoders", "qwen_3_06b_base.safetensors")
)
DEFAULT_RESULTS_DIR = Path(os.environ.get("CUDA_A770_TESTBED", str(Path(__file__).resolve().parents[2] / ".testbed"))) / "results" / "qlora_prod"
DEFAULT_JSON_OUT = DEFAULT_RESULTS_DIR / "scen_llm_qlora.json"


def _maybe_enable_shim() -> None:
    if os.environ.get("CUDA_A770_AUTO_SHIM") == "1" or "--auto-shim" in sys.argv:
        import cuda_a770  # type: ignore

        cuda_a770.enable()


class DeterministicWordTokenizer:
    """Reversible word & punctuation tokenizer mapping into real Qwen3 vocab slice [0, vocab_size)."""

    PAD_ID = 0
    BOS_ID = 1
    EOS_ID = 2
    UNK_ID = 3
    FIRST_TOK_ID = 64
    _TOKEN_RE = re.compile(r"\s*[A-Za-z0-9_]+|\s*[^\w\s]|\s+")

    def __init__(self, texts: List[str], vocab_size: int = 4096):
        self.vocab_size = vocab_size
        self.str_to_id: Dict[str, int] = {}
        self.id_to_str: Dict[int, str] = {}
        next_id = self.FIRST_TOK_ID
        for txt in texts:
            for tok_str in self._TOKEN_RE.findall(txt):
                if tok_str not in self.str_to_id:
                    if next_id >= vocab_size:
                        raise ValueError("Vocabulary slice exceeded")
                    self.str_to_id[tok_str] = next_id
                    self.id_to_str[next_id] = tok_str
                    next_id += 1

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> List[int]:
        ids: List[int] = [self.BOS_ID] if add_bos else []
        for tok_str in self._TOKEN_RE.findall(text):
            ids.append(self.str_to_id.get(tok_str, self.UNK_ID))
        if add_eos:
            ids.append(self.EOS_ID)
        return ids

    def decode(self, ids: List[int]) -> str:
        parts: List[str] = []
        for tid in ids:
            t = int(tid)
            if t == self.EOS_ID:
                break
            if t in self.id_to_str:
                parts.append(self.id_to_str[t])
        return "".join(parts)


TECHNICAL_QA_PAIRS: List[Tuple[str, str]] = [
    (
        "Q: Which hardware matrix engine accelerates BF16 GEMM on Intel Arc A770?\nA:",
        " Xe Matrix Extensions (XMX) systolic cores.",
    ),
    (
        "Q: What quantization format does QLoRA use for frozen base LLM weights?\nA:",
        " 4-bit NormalFloat4 (NF4) with double quantization.",
    ),
    (
        "Q: Which attention algorithm avoids quadratic memory growth?\nA:",
        " Flash scaled dot-product attention (SDPA).",
    ),
    (
        "Q: Which projection modules carry trainable LoRA rank-16 adapters?\nA:",
        " q_proj, k_proj, v_proj, and o_proj.",
    ),
]


def _build_real_qwen3_slice_checkpoint(
    src_safetensors: Path,
    out_ckpt_dir: Path,
    num_layers: int = 8,
    vocab_size: int = 4096,
) -> Dict[str, Any]:
    """Stream real pretrained Qwen3-0.6B slices strictly read-only into an HF checkpoint dir with ~4MB host RAM."""
    import struct
    from transformers import Qwen3Config, Qwen3ForCausalLM

    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    used_real_weights = False

    if src_safetensors.is_file():
        # Read ONLY the 20KB JSON header of qwen_3_06b_base.safetensors (zero mmap, ~4MB streaming copy)
        with open(src_safetensors, "rb") as src_fp:
            hdr_len = struct.unpack("<Q", src_fp.read(8))[0]
            src_hdr: Dict[str, Any] = json.loads(src_fp.read(hdr_len).decode("utf-8"))
            src_data_base = 8 + hdr_len

            emb_info = src_hdr["model.embed_tokens.weight"]
            hidden_size = int(emb_info["shape"][1])
            emb_dtype = str(emb_info["dtype"])
            elem_bytes = 2 if emb_dtype in ("BF16", "F16") else 4

            wanted_keys: List[str] = ["model.embed_tokens.weight", "model.norm.weight"]
            layer_suffixes = (
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            )
            for layer_idx in range(num_layers):
                for sfx in layer_suffixes:
                    wanted_keys.append(f"model.layers.{layer_idx}.{sfx}")

            out_hdr: Dict[str, Any] = {"__metadata__": {"format": "pt"}}
            copy_plan: List[Tuple[int, int]] = []
            cur_offset = 0
            param_count = 0

            for k in wanted_keys:
                info = src_hdr[k]
                dt_str = str(info["dtype"])
                orig_shape = [int(x) for x in info["shape"]]
                s_off, e_off = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                if k == "model.embed_tokens.weight":
                    new_shape = [int(vocab_size), hidden_size]
                    nbytes = int(vocab_size) * hidden_size * elem_bytes
                else:
                    new_shape = orig_shape
                    nbytes = e_off - s_off
                n_el = 1
                for dim_v in new_shape:
                    n_el *= dim_v
                param_count += n_el
                out_hdr[k] = {
                    "dtype": dt_str,
                    "shape": new_shape,
                    "data_offsets": [cur_offset, cur_offset + nbytes],
                }
                copy_plan.append((src_data_base + s_off, nbytes))
                cur_offset += nbytes

            q_out = int(src_hdr["model.layers.0.self_attn.q_proj.weight"]["shape"][0])
            k_out = int(src_hdr["model.layers.0.self_attn.k_proj.weight"]["shape"][0])
            head_dim = int(src_hdr["model.layers.0.self_attn.q_norm.weight"]["shape"][0])
            inter_size = int(src_hdr["model.layers.0.mlp.gate_proj.weight"]["shape"][0])
            num_heads = int(q_out // head_dim)
            num_kv_heads = int(k_out // head_dim)

            hdr_bytes = json.dumps(out_hdr, separators=(",", ":")).encode("utf-8")
            pad = (8 - (len(hdr_bytes) % 8)) % 8
            if pad:
                hdr_bytes += b" " * pad

            chunk_sz = 4 * 1024 * 1024
            out_st_path = out_ckpt_dir / "model.safetensors"
            with open(out_st_path, "wb") as dst_fp:
                dst_fp.write(struct.pack("<Q", len(hdr_bytes)))
                dst_fp.write(hdr_bytes)
                for abs_off, nbytes in copy_plan:
                    src_fp.seek(abs_off)
                    rem = nbytes
                    while rem > 0:
                        blk = src_fp.read(min(chunk_sz, rem))
                        if not blk:
                            raise IOError("Unexpected EOF while streaming Qwen3 safetensors slice")
                        dst_fp.write(blk)
                        rem -= len(blk)

        cfg = Qwen3Config(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=inter_size,
            num_hidden_layers=num_layers,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            hidden_act="silu",
            max_position_embeddings=2048,
            rms_norm_eps=1e-6,
            use_cache=True,
            tie_word_embeddings=True,
            attention_bias=False,
            pad_token_id=DeterministicWordTokenizer.PAD_ID,
            bos_token_id=DeterministicWordTokenizer.BOS_ID,
            eos_token_id=DeterministicWordTokenizer.EOS_ID,
        )
        cfg.save_pretrained(str(out_ckpt_dir))
        used_real_weights = True
    else:
        # Offline fallback if ComfyUI checkpoint is absent on a clean CI runner
        cfg = Qwen3Config(
            vocab_size=vocab_size,
            hidden_size=768,
            intermediate_size=2048,
            num_hidden_layers=12,
            num_attention_heads=12,
            num_key_value_heads=4,
            head_dim=64,
            max_position_embeddings=2048,
            tie_word_embeddings=True,
            pad_token_id=DeterministicWordTokenizer.PAD_ID,
            bos_token_id=DeterministicWordTokenizer.BOS_ID,
            eos_token_id=DeterministicWordTokenizer.EOS_ID,
        )
        tmp_model = Qwen3ForCausalLM(cfg).to(torch.bfloat16)
        param_count = sum(p.numel() for p in tmp_model.parameters())
        tmp_model.save_pretrained(str(out_ckpt_dir))
        del tmp_model

    return {
        "used_real_qwen3_weights": used_real_weights,
        "source_safetensors": str(src_safetensors) if used_real_weights else "synthetic_fallback",
        "num_layers": int(cfg.num_hidden_layers),
        "hidden_size": int(cfg.hidden_size),
        "intermediate_size": int(cfg.intermediate_size),
        "num_attention_heads": int(cfg.num_attention_heads),
        "num_key_value_heads": int(cfg.num_key_value_heads),
        "head_dim": int(cfg.head_dim),
        "vocab_size": int(cfg.vocab_size),
        "total_params": int(param_count),
    }


def _build_qa_training_batch(
    tok: DeterministicWordTokenizer,
    pairs: List[Tuple[str, str]],
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct left-aligned causal QA training batch with prompt tokens masked (-100) in labels."""
    full_seqs: List[List[int]] = []
    prompt_lens: List[int] = []
    for prompt_txt, ans_txt in pairs:
        p_ids = tok.encode(prompt_txt, add_bos=True, add_eos=False)
        a_ids = tok.encode(ans_txt, add_bos=False, add_eos=True)
        full_seqs.append(p_ids + a_ids)
        prompt_lens.append(len(p_ids))

    max_len = max(len(s) for s in full_seqs)
    bsz = len(full_seqs)
    input_ids = torch.full((bsz, max_len), tok.PAD_ID, dtype=torch.long, device=device)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)

    for i, (seq, plen) in enumerate(zip(full_seqs, prompt_lens)):
        slen = len(seq)
        t_seq = torch.tensor(seq, dtype=torch.long, device=device)
        input_ids[i, :slen] = t_seq
        attention_mask[i, :slen] = 1
        labels[i, plen:slen] = t_seq[plen:slen]

    return input_ids, attention_mask, labels


def _token_overlap_accuracy(expected_ids: List[int], actual_ids: List[int]) -> float:
    if not expected_ids:
        return 1.0
    matches = sum(1 for i, eid in enumerate(expected_ids) if i < len(actual_ids) and actual_ids[i] == eid)
    return matches / float(len(expected_ids))


def _ensure_clean_rotary_buffers(model: torch.nn.Module) -> None:
    """Recompute non-persistent RoPE inv_freq buffers left uninitialized by transformers 5.13.1 meta->device move."""
    for mod in model.modules():
        if (
            "RotaryEmbedding" in mod.__class__.__name__
            and hasattr(mod, "compute_default_rope_parameters")
            and hasattr(mod, "inv_freq")
        ):
            inv_freq, _ = mod.compute_default_rope_parameters(mod.config, device=mod.inv_freq.device)
            mod.inv_freq.data.copy_(inv_freq)
            if hasattr(mod, "original_inv_freq"):
                mod.original_inv_freq.data.copy_(inv_freq)


def run_qlora_suite(
    qwen3_safetensors: Path,
    results_dir: Path,
    num_layers: int = 8,
    vocab_size: int = 4096,
    steps: int = 25,
    lr: float = 3e-3,
) -> Dict[str, Any]:
    assert torch.cuda.is_available(), "torch.cuda.is_available() returned False"

    import bitsandbytes as bnb  # type: ignore
    import peft  # type: ignore
    import transformers  # type: ignore
    from peft import (  # type: ignore
        LoraConfig,
        PeftModel,
        get_peft_model,
        prepare_model_for_kbit_training,
    )
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig  # type: ignore

    results_dir.mkdir(parents=True, exist_ok=True)
    base_ckpt_dir = results_dir / "_qwen3_base_slice_tmp"
    adapter_dir = results_dir / "qwen3_qlora_adapter"
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)

    t_suite_start = time.perf_counter()
    corpus_texts = [p + a for p, a in TECHNICAL_QA_PAIRS]
    tok = DeterministicWordTokenizer(corpus_texts, vocab_size=vocab_size)

    try:
        print("=== Stage 0: Streaming Real Pretrained Qwen3-0.6B Weights (Read-Only) ===")
        model_meta = _build_real_qwen3_slice_checkpoint(
            src_safetensors=qwen3_safetensors,
            out_ckpt_dir=base_ckpt_dir,
            num_layers=num_layers,
            vocab_size=vocab_size,
        )
        print(
            f"  Model: Qwen3ForCausalLM ({model_meta['num_layers']}L, "
            f"hidden={model_meta['hidden_size']}, params={model_meta['total_params'] / 1e6:.2f}M, "
            f"real_weights={model_meta['used_real_qwen3_weights']})"
        )

        # ------------------------------------------------------------------
        # Stage 1: FP16 Baseline Footprint on 'cuda'
        # ------------------------------------------------------------------
        print("\n=== Stage 1: FP16 Baseline VRAM Measurement on 'cuda' ===")
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        free_before_fp16, total_vram = torch.cuda.mem_get_info(0)
        base_alloc_0 = torch.cuda.memory_allocated(0)

        fp16_model = AutoModelForCausalLM.from_pretrained(
            str(base_ckpt_dir),
            dtype=torch.float16,
            device_map={"": "cuda:0"},
        )
        torch.cuda.synchronize()
        fp16_vram_bytes = max(1, torch.cuda.memory_allocated(0) - base_alloc_0)
        fp16_param_bytes = sum(p.numel() * p.element_size() for p in fp16_model.parameters())
        print(
            f"  FP16 allocated VRAM : {fp16_vram_bytes / (1024**2):.2f} MiB "
            f"(param_bytes={fp16_param_bytes / (1024**2):.2f} MiB, "
            f"mem_get_info_total={total_vram / (1024**3):.2f} GiB)"
        )
        del fp16_model
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        # ------------------------------------------------------------------
        # Stage 2: 4-bit NF4 Double-Quantized Load via BitsAndBytesConfig
        # ------------------------------------------------------------------
        print("\n=== Stage 2: 4-bit NF4 Double-Quantized Model Load on 'cuda' ===")
        torch.cuda.reset_peak_memory_stats()
        base_alloc_4b = torch.cuda.memory_allocated(0)

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        qmodel = AutoModelForCausalLM.from_pretrained(
            str(base_ckpt_dir),
            quantization_config=bnb_config,
            device_map={"": "cuda:0"},
        )
        _ensure_clean_rotary_buffers(qmodel)
        torch.cuda.synchronize()
        nf4_vram_bytes = max(1, torch.cuda.memory_allocated(0) - base_alloc_4b)
        vram_ratio = nf4_vram_bytes / float(fp16_vram_bytes)
        linear4bit_count = sum(1 for m in qmodel.modules() if isinstance(m, bnb.nn.Linear4bit))
        print(
            f"  4-bit NF4 VRAM      : {nf4_vram_bytes / (1024**2):.2f} MiB "
            f"(Linear4bit modules={linear4bit_count})"
        )
        print(f"  4-bit / FP16 ratio  : {vram_ratio:.4f}x (requirement: < 0.45x)")
        assert linear4bit_count > 0, "Expected Linear4bit modules in quantized model"
        assert vram_ratio < 0.45, f"4-bit VRAM ratio {vram_ratio:.4f}x exceeded 0.45x threshold!"

        # ------------------------------------------------------------------
        # Stage 3: PEFT QLoRA Setup + 25-Step BF16 Autocast Fine-Tuning
        # ------------------------------------------------------------------
        print("\n=== Stage 3: PEFT QLoRA Fine-Tuning (25 steps, BF16 Autocast + Grad Checkpointing) ===")
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

        qmodel.config.use_cache = False
        qmodel = prepare_model_for_kbit_training(
            qmodel,
            use_gradient_checkpointing=True,
            activation_checkpointing_kwargs={"use_reentrant": False},
        )
        if hasattr(qmodel, "enable_input_require_grads"):
            qmodel.enable_input_require_grads()

        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        peft_model = get_peft_model(qmodel, lora_config)
        trainable_params = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
        all_packed_params = sum(p.numel() for p in peft_model.parameters())
        print(
            f"  LoRA trainable params: {trainable_params:,} "
            f"(r=16, alpha=32, targets=['q_proj','k_proj','v_proj','o_proj'])"
        )

        input_ids, attention_mask, labels = _build_qa_training_batch(tok, TECHNICAL_QA_PAIRS, device="cuda")
        trainable_list = [p for p in peft_model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_list, lr=lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.1)

        peft_model.train()
        loss_history: List[float] = []
        grad_norms: List[float] = []
        torch.cuda.synchronize()
        t_train_start = time.perf_counter()

        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = peft_model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = out.loss
            assert torch.isfinite(loss).item(), f"Non-finite loss at step {step}: {loss.item()}"
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_list, max_norm=1.0).item())
            optimizer.step()
            scheduler.step()
            loss_val = float(loss.item())
            loss_history.append(loss_val)
            grad_norms.append(gnorm)
            if step in (0, 4, 9, 14, 19, steps - 1):
                print(
                    f"    step {step + 1:02d}/{steps:02d} | loss={loss_val:.4f} | "
                    f"grad_norm={gnorm:.4f} | lr={scheduler.get_last_lr()[0]:.6f}"
                )

        torch.cuda.synchronize()
        train_wall_s = time.perf_counter() - t_train_start
        peak_train_vram_bytes = torch.cuda.max_memory_allocated(0)
        tokens_per_step = int(attention_mask.sum().item())
        train_tok_per_s = (tokens_per_step * steps) / max(train_wall_s, 1e-6)

        loss_initial = loss_history[0]
        loss_final = loss_history[-1]
        loss_ratio = loss_final / max(loss_initial, 1e-8)
        print(
            f"  Training summary    : loss {loss_initial:.4f} -> {loss_final:.4f} "
            f"(ratio={loss_ratio:.4f}, requirement < 0.40) | "
            f"{train_wall_s:.2f}s ({train_tok_per_s:.1f} tok/s) | "
            f"peak_vram={peak_train_vram_bytes / (1024**2):.1f} MiB"
        )
        assert loss_final < 0.4 * loss_initial, (
            f"Expected loss_final < 0.4 * loss_initial ({0.4 * loss_initial:.4f}), got {loss_final:.4f}"
        )

        # ------------------------------------------------------------------
        # Stage 4: Save Adapter -> Reload Fresh 4-bit Base + PeftModel -> Generate
        # ------------------------------------------------------------------
        print("\n=== Stage 4: save_pretrained -> PeftModel.from_pretrained -> .generate() on 'cuda' ===")
        peft_model.save_pretrained(str(adapter_dir))
        adapter_files = sorted(p.name for p in adapter_dir.iterdir())
        print(f"  Saved adapter files : {adapter_files}")
        assert any(name.endswith(".safetensors") or name.endswith(".bin") for name in adapter_files)

        del peft_model, qmodel, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

        fresh_base = AutoModelForCausalLM.from_pretrained(
            str(base_ckpt_dir),
            quantization_config=bnb_config,
            device_map={"": "cuda:0"},
        )
        _ensure_clean_rotary_buffers(fresh_base)
        fresh_base = prepare_model_for_kbit_training(fresh_base, use_gradient_checkpointing=False)
        fresh_base.config.use_cache = True
        reloaded_peft = PeftModel.from_pretrained(fresh_base, str(adapter_dir))
        reloaded_peft.eval()

        qa_eval_results: List[Dict[str, Any]] = []
        total_tok_acc = 0.0
        exact_matches = 0
        t_gen_start = time.perf_counter()
        gen_tokens_total = 0

        with torch.no_grad():
            for idx, (prompt_txt, expected_ans) in enumerate(TECHNICAL_QA_PAIRS):
                p_ids = tok.encode(prompt_txt, add_bos=True, add_eos=False)
                exp_ans_ids = tok.encode(expected_ans, add_bos=False, add_eos=True)
                p_tensor = torch.tensor([p_ids], dtype=torch.long, device="cuda")
                p_mask = torch.ones_like(p_tensor)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    gen_out = reloaded_peft.generate(
                        input_ids=p_tensor,
                        attention_mask=p_mask,
                        max_new_tokens=len(exp_ans_ids) + 4,
                        do_sample=False,
                        eos_token_id=tok.EOS_ID,
                        pad_token_id=tok.PAD_ID,
                    )
                new_ids = gen_out[0, len(p_ids) :].tolist()
                # Truncate inclusive of first EOS_ID for exact token accuracy check
                if tok.EOS_ID in new_ids:
                    new_ids = new_ids[: new_ids.index(tok.EOS_ID) + 1]
                gen_tokens_total += len(new_ids)
                decoded_ans = tok.decode(new_ids)
                tok_acc = _token_overlap_accuracy(exp_ans_ids, new_ids)
                is_exact = decoded_ans.strip() == expected_ans.strip()
                if is_exact:
                    exact_matches += 1
                total_tok_acc += tok_acc
                print(f"  [QA #{idx + 1}] tok_acc={tok_acc * 100:.1f}% exact={is_exact} -> {decoded_ans!r}")
                qa_eval_results.append(
                    {
                        "prompt": prompt_txt,
                        "expected": expected_ans,
                        "generated": decoded_ans,
                        "token_accuracy": round(tok_acc, 4),
                        "exact_match": is_exact,
                    }
                )

        torch.cuda.synchronize()
        gen_wall_s = time.perf_counter() - t_gen_start
        mean_tok_acc = total_tok_acc / float(len(TECHNICAL_QA_PAIRS))
        gen_tok_per_s = gen_tokens_total / max(gen_wall_s, 1e-6)
        assert mean_tok_acc >= 0.85, f"Reloaded PeftModel token accuracy too low: {mean_tok_acc:.4f}"

        # ------------------------------------------------------------------
        # Stage 5: merge_and_unload() into 4-bit NF4 Base Weights & Verify
        # ------------------------------------------------------------------
        print("\n=== Stage 5: merge_and_unload() into 4-bit NF4 Weights & Generation Check ===")
        merged_model = reloaded_peft.merge_and_unload()
        merged_model.eval()
        p0_ids = tok.encode(TECHNICAL_QA_PAIRS[0][0], add_bos=True, add_eos=False)
        exp0_ids = tok.encode(TECHNICAL_QA_PAIRS[0][1], add_bos=False, add_eos=True)
        p0_tensor = torch.tensor([p0_ids], dtype=torch.long, device="cuda")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            merged_gen = merged_model.generate(
                input_ids=p0_tensor,
                attention_mask=torch.ones_like(p0_tensor),
                max_new_tokens=len(exp0_ids) + 4,
                do_sample=False,
                eos_token_id=tok.EOS_ID,
                pad_token_id=tok.PAD_ID,
            )
        merged_new_ids = merged_gen[0, len(p0_ids) :].tolist()
        if tok.EOS_ID in merged_new_ids:
            merged_new_ids = merged_new_ids[: merged_new_ids.index(tok.EOS_ID) + 1]
        merged_decoded = tok.decode(merged_new_ids)
        merged_tok_acc = _token_overlap_accuracy(exp0_ids, merged_new_ids)
        merged_4bit_count = sum(1 for m in merged_model.modules() if isinstance(m, bnb.nn.Linear4bit))
        print(
            f"  Merged 4-bit NF4 gen: tok_acc={merged_tok_acc * 100:.1f}% "
            f"(Linear4bit={merged_4bit_count}) -> {merged_decoded!r}"
        )
        assert merged_4bit_count == linear4bit_count, "Merged model lost Linear4bit modules!"
        assert merged_tok_acc >= 0.80, f"Merged 4-bit generation accuracy too low: {merged_tok_acc:.4f}"

        del merged_model, reloaded_peft, fresh_base
        gc.collect()
        torch.cuda.empty_cache()

        total_elapsed_s = time.perf_counter() - t_suite_start
        free_end, total_end = torch.cuda.mem_get_info(0)

        report: Dict[str, Any] = {
            "scenario": "scen_llm_qlora",
            "status": "PASS",
            "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
            "device_name": torch.cuda.get_device_name(0),
            "versions": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "peft": peft.__version__,
                "bitsandbytes": bnb.__version__,
            },
            "model": model_meta,
            "vram": {
                "fp16_bytes": int(fp16_vram_bytes),
                "fp16_mib": round(fp16_vram_bytes / (1024**2), 2),
                "nf4_4bit_bytes": int(nf4_vram_bytes),
                "nf4_4bit_mib": round(nf4_vram_bytes / (1024**2), 2),
                "nf4_to_fp16_ratio": round(vram_ratio, 4),
                "ratio_threshold": 0.45,
                "peak_training_mib": round(peak_train_vram_bytes / (1024**2), 2),
                "mem_get_info_free_end_mib": round(free_end / (1024**2), 2),
                "mem_get_info_total_mib": round(total_end / (1024**2), 2),
                "linear4bit_modules": int(linear4bit_count),
            },
            "training": {
                "steps": int(steps),
                "lora_r": 16,
                "lora_alpha": 32,
                "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
                "trainable_params": int(trainable_params),
                "packed_tensor_elements": int(all_packed_params),
                "loss_initial": round(loss_initial, 6),
                "loss_final": round(loss_final, 6),
                "loss_ratio": round(loss_ratio, 6),
                "loss_history": [round(x, 6) for x in loss_history],
                "final_grad_norm": round(grad_norms[-1], 6),
                "wall_time_s": round(train_wall_s, 3),
                "throughput_tok_per_s": round(train_tok_per_s, 2),
            },
            "reload_and_generate": {
                "adapter_dir": str(adapter_dir),
                "adapter_files": adapter_files,
                "exact_matches": int(exact_matches),
                "num_prompts": len(TECHNICAL_QA_PAIRS),
                "mean_token_accuracy": round(mean_tok_acc, 4),
                "gen_wall_s": round(gen_wall_s, 3),
                "gen_tok_per_s": round(gen_tok_per_s, 2),
                "samples": qa_eval_results,
            },
            "merge_and_unload": {
                "linear4bit_modules_after_merge": int(merged_4bit_count),
                "sample0_token_accuracy": round(merged_tok_acc, 4),
                "sample0_generated": merged_decoded,
            },
            "elapsed_total_s": round(total_elapsed_s, 3),
        }
        return report
    finally:
        if base_ckpt_dir.exists():
            shutil.rmtree(base_ckpt_dir, ignore_errors=True)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Production 4-bit NF4 QLoRA Fine-Tuning & Adapter Reload/Merge Suite on 'cuda'"
    )
    parser.add_argument("--json", dest="json_out", default=str(DEFAULT_JSON_OUT), help="Output JSON report path")
    parser.add_argument(
        "--safetensors",
        default=str(DEFAULT_QWEN3_SAFETENSORS),
        help="Read-only Qwen3-0.6B safetensors path",
    )
    parser.add_argument("--layers", type=int, default=8, help="Number of Qwen3 transformer blocks to stream")
    parser.add_argument("--vocab-size", type=int, default=4096, help="Vocabulary slice size")
    parser.add_argument("--steps", type=int, default=25, help="Fine-tuning steps (default: 25)")
    parser.add_argument("--lr", type=float, default=3e-3, help="Peak learning rate")
    parser.add_argument("--auto-shim", action="store_true", help="Explicitly call cuda_a770.enable()")
    args = parser.parse_args(argv)

    _maybe_enable_shim()
    json_path = Path(args.json_out)
    results_dir = json_path.parent
    report = run_qlora_suite(
        qwen3_safetensors=Path(args.safetensors),
        results_dir=results_dir,
        num_layers=args.layers,
        vocab_size=args.vocab_size,
        steps=args.steps,
        lr=args.lr,
    )
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== QLoRA PRODUCTION SUITE PASSED ({report['elapsed_total_s']:.2f}s) ===")
    print(f"JSON report written to: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
