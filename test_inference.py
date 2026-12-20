import faulthandler
import inspect
import math
import os
import time

faulthandler.enable()
os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from multihead_qnn import ClassicalMLPBlock, MultiHeadQNNBlock


# Konfigurasi Inferensi & Benchmark
load_dotenv()
_raw_token = (os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_API_KEY") or "").strip()
HF_TOKEN = _raw_token if _raw_token else None

MODEL_ID = "Qwen/Qwen3-0.6B"
TARGET_LAYER = 12
MLP_CKPT_PATH = f"mlp_layer{TARGET_LAYER}_stage2.pt"
QNN_CKPT_PATH = f"qnn_layer{TARGET_LAYER}_stage2.pt"
DEVICE = "cuda"

# Greedy decoding (DO_SAMPLE=False) agar perbandingan 3 model deterministik
MAX_NEW_TOKENS = 60
DO_SAMPLE = False  # Ubah ke True jika ingin output lebih bervariasi

TEST_PROMPTS = [
    "Quantum computing is",
    "In computer science, a transformer neural network works by",
    "The history of artificial intelligence began in",
]


@torch.no_grad()
def generate_text(model, tokenizer, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS):
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    prompt_len = inputs["input_ids"].shape[1]

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": DO_SAMPLE,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if DO_SAMPLE:
        gen_kwargs["temperature"] = 0.7
        gen_kwargs["top_p"] = 0.9

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start_time = time.perf_counter()

    outputs = model.generate(**inputs, **gen_kwargs)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    new_tokens = outputs.shape[1] - prompt_len
    tok_per_sec = new_tokens / elapsed if elapsed > 0 else 0.0
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return text, new_tokens, elapsed, tok_per_sec, peak_mb


def load_qnn_block(hidden_dim: int, ckpt_path: str, attention_type: str = "full_attention") -> MultiHeadQNNBlock:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint QNN '{ckpt_path}' tidak ditemukan. "
            f"Pastikan train_qnn_llm.py sudah selesai dijalankan."
        )

    qnn_block = MultiHeadQNNBlock(hidden_dim=hidden_dim, attention_type=attention_type).to(DEVICE)
    state_dict = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)
    qnn_block.load_state_dict(state_dict)
    qnn_block.eval()
    return qnn_block


def load_mlp_block(hidden_dim: int, ckpt_path: str, attention_type: str = "full_attention") -> ClassicalMLPBlock:
    """Memuat ClassicalMLPBlock dengan mengambil definisi kelas asli dari repo."""
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint MLP '{ckpt_path}' tidak ditemukan. "
            f"Pastikan train_qnn_llm.py sudah selesai dijalankan."
        )

    state_dict = torch.load(ckpt_path, map_location=DEVICE, weights_only=True)

    # Deteksi otomatis dimensi bottleneck (r=19) dari tensor bobot 2D di checkpoint
    inferred_r = 19
    for tensor in state_dict.values():
        if tensor.ndim == 2 and hidden_dim in tensor.shape:
            inferred_r = min(tensor.shape)
            break

    sig = inspect.signature(ClassicalMLPBlock.__init__)
    params = sig.parameters
    kwargs = {}

    if "hidden_dim" in params:
        kwargs["hidden_dim"] = hidden_dim
    elif "d_model" in params:
        kwargs["d_model"] = hidden_dim

    if "attention_type" in params:
        kwargs["attention_type"] = attention_type

    for r_key in ("bottleneck_dim", "r", "rank", "mid_dim", "inner_dim"):
        if r_key in params:
            kwargs[r_key] = inferred_r
            break

    mlp_block = ClassicalMLPBlock(**kwargs).to(DEVICE)
    mlp_block.load_state_dict(state_dict)
    mlp_block.eval()
    return mlp_block


def count_logical_params(module: torch.nn.Module) -> int:
    """Menghitung jumlah parameter logis asli (membuka bobot 4-bit yang di-pack 2-per-uint8 oleh bitsandbytes)."""
    total = 0
    for p in module.parameters():
        qs = getattr(p, "quant_state", None)
        if qs is not None and hasattr(qs, "shape"):
            total += math.prod(qs.shape)
        elif p.dtype == torch.uint8:
            total += p.numel() * 2
        else:
            total += p.numel()
    return total


def get_alpha_str(module) -> str:
    if hasattr(module, "alpha") and isinstance(module.alpha, torch.Tensor):
        return f"{module.alpha.item():.4f}"
    return "-"


def warmup_models(model, tokenizer, variants: list[tuple[str, torch.nn.Module]]):
    """Pemanasan kernel CUDA singkat agar pengukuran tok/s pertama tidak bias."""
    print("Menjalankan CUDA warmup singkat untuk ketiga varian...")
    for _, layer_module in variants:
        model.model.layers[TARGET_LAYER] = layer_module
        generate_text(model, tokenizer, "Hello", max_new_tokens=5)


def run_comparison(model, tokenizer, variants: list[tuple[str, torch.nn.Module]], prompts: list[str]):
    stats = {
        name: {"tokens": 0, "time": 0.0, "peak_mb": 0.0}
        for name, _ in variants
    }

    print("\n" + "=" * 78)
    print("PERBANDINGAN OUTPUT: BASELINE vs CLASSICAL MLP vs MULTI-HEAD QNN (LAYER 12)")
    print("=" * 78)

    for i, prompt in enumerate(prompts, start=1):
        print(f"\n[{i}/{len(prompts)}] Prompt: \"{prompt}\"")
        print("-" * 78)

        for name, layer_module in variants:
            model.model.layers[TARGET_LAYER] = layer_module
            text, n_tok, elapsed, tps, peak_mb = generate_text(model, tokenizer, prompt)

            stats[name]["tokens"] += n_tok
            stats[name]["time"] += elapsed
            stats[name]["peak_mb"] = max(stats[name]["peak_mb"], peak_mb)

            print(f"  [{name:<14} | {n_tok:2d} tok | {tps:5.1f} tok/s | {elapsed:.2f}s]")
            print(f"    {text}\n")

    # Ringkasan Metrik Komputasi (Kecepatan & VRAM)
    print("=" * 78)
    print("RINGKASAN BENCHMARK INFERENSI (RATA-RATA TEST PROMPTS)")
    print("=" * 78)
    header = f"{'Model Variant':<18} | {'L12 Params':>10} | {'Alpha':>7} | {'Avg tok/s':>10} | {'Peak VRAM':>10}"
    print(header)
    print("-" * len(header))

    for name, layer_module in variants:
        s = stats[name]
        avg_tps = s["tokens"] / s["time"] if s["time"] > 0 else 0.0
        n_params = count_logical_params(layer_module)
        alpha_str = get_alpha_str(layer_module)
        print(f"{name:<18} | {n_params:>10,} | {alpha_str:>7} | {avg_tps:>10.2f} | {s['peak_mb']:>7.1f} MB")
    print("=" * 78)


def interactive_mode(model, tokenizer, variants: list[tuple[str, torch.nn.Module]]):
    print("\n=== Mode Interaktif 3-Model (ketik 'exit' atau Enter kosong untuk keluar) ===")
    while True:
        try:
            prompt = input("\nMasukkan prompt: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nKeluar.")
            break

        if not prompt or prompt.lower() == "exit":
            print("Selesai.")
            break

        print("-" * 78)
        for name, layer_module in variants:
            model.model.layers[TARGET_LAYER] = layer_module
            text, n_tok, elapsed, tps, _ = generate_text(model, tokenizer, prompt)
            print(f"  [{name:<14} | {n_tok:2d} tok | {tps:5.1f} tok/s | {elapsed:.2f}s]")
            print(f"    {text}\n")


def main():
    print(f"Memuat {MODEL_ID} (4-bit NF4) ke {DEVICE}...", flush=True)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map=DEVICE,
        token=HF_TOKEN,
    )
    model.config.use_cache = True
    model.eval()

    orig_layer = model.model.layers[TARGET_LAYER]
    orig_attn_type = getattr(orig_layer, "attention_type", "full_attention")
    hidden_dim = model.config.hidden_size

    print(f"Memuat checkpoint Classical MLP dari '{MLP_CKPT_PATH}'...")
    mlp_block = load_mlp_block(hidden_dim, MLP_CKPT_PATH, attention_type=orig_attn_type)

    print(f"Memuat checkpoint Multi-head QNN dari '{QNN_CKPT_PATH}'...")
    qnn_block = load_qnn_block(hidden_dim, QNN_CKPT_PATH, attention_type=orig_attn_type)

    variants = [
        ("Baseline", orig_layer),
        ("Classical MLP", mlp_block),
        ("Multi-head QNN", qnn_block),
    ]

    warmup_models(model, tokenizer, variants)
    run_comparison(model, tokenizer, variants, TEST_PROMPTS)
    interactive_mode(model, tokenizer, variants)


if __name__ == "__main__":
    main()