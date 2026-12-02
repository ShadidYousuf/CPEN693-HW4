"""The three multimodal LLMs, how much memory they need, and how to load them with vLLM.

Run `python models.py` to print the memory calculation used to pick each model's precision.
"""
import os

from dotenv import load_dotenv

load_dotenv()  # reads HF_TOKEN from .env (optional: all three models are public)

VRAM_GB = 16  # RTX 5080

MODELS = {
    "llava": {"name": "LLaVA-OneVision-2.5-4B", "hf_id": "lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct", "params_b": 5.25},
    "qwen": {"name": "Qwen3-VL-8B", "hf_id": "Qwen/Qwen3-VL-8B-Instruct", "params_b": 8.77},
    "gemma": {"name": "Gemma-4-E4B", "hf_id": "google/gemma-4-E4B-it", "params_b": 8.00},
}


def weight_gb(params_b, bits):
    """Memory of the weights alone: (number of parameters) x (bits per parameter) / 8 bytes."""
    return params_b * bits / 8


def inference_gb(params_b, bits):
    """Rule of thumb: inference needs about twice the weight memory (KV cache, activations, CUDA context)."""
    return 2 * weight_gb(params_b, bits)


def choose_bits(params_b):
    """Highest precision (16 -> 8 -> 4 bits) whose estimated inference memory fits in the GPU."""
    for bits in (16, 8, 4):
        if inference_gb(params_b, bits) < VRAM_GB:
            return bits
    raise ValueError("model does not fit even in 4 bits")


def llava_sub_configs(hf_id):
    """The ov_streaming plugin leaves LLaVA-OV-2.5's text/vision configs as dicts under transformers 5.
    Build them from the checkpoint's config.json; vLLM sets them on the model config (hf_overrides)."""
    import json

    from huggingface_hub import hf_hub_download
    from transformers import PretrainedConfig
    from vllm.transformers_utils.configs.qwen3_5 import Qwen3_5TextConfig

    config = json.loads(open(hf_hub_download(hf_id, "config.json")).read())
    return {"text_config": Qwen3_5TextConfig(**config["text_config"]),
            "vision_config": PretrainedConfig(**config["vision_config"])}


def load_model(key, max_images, max_model_len=24576):
    """Load one model with vLLM, quantized to the precision chosen by choose_bits.

    max_model_len fits the longest prompt: Qwen3-VL with 48 examples + the test image, 22,436 tokens.
    """
    from vllm import LLM

    cfg = MODELS[key]
    bits = choose_bits(cfg["params_b"])
    quantization = {16: None, 8: "fp8", 4: "bitsandbytes"}[bits]
    os.environ["VLLM_PLUGINS"] = ""  # do not auto-load the ov_streaming plugin (it also patches vLLM's scheduler)
    # FlashInfer's sampler needs nvcc to compile; decoding is greedy, so vLLM's PyTorch sampler is enough.
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    # vLLM's newer model runner needs pinned host memory (UVA), which WSL does not provide.
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    if key == "llava":
        # Register only the LLaVA-OV-2.5 model classes from ov_streaming, and run the engine in this
        # process so that the registration is visible to it.
        from ov_streaming.vllm_plugin.ov25_model import register_ov25_models

        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        register_ov25_models()
    return LLM(
        model=cfg["hf_id"],
        quantization=quantization,
        trust_remote_code=(key == "llava"),
        hf_overrides=llava_sub_configs(cfg["hf_id"]) if key == "llava" else None,
        max_model_len=max_model_len,
        # images only, at most 768x768 (data.load_image resizes them); this also sizes vLLM's memory profiling
        limit_mm_per_prompt={"image": {"count": max_images, "width": 768, "height": 768}, "video": 0, "audio": 0},
        enable_prefix_caching=True,  # the few-shot examples are encoded once and reused for every test image
        # 0.80 leaves room for the Windows desktop and CUDA overhead; with 0.88, WSL's GPU memory spilled
        # into shared system memory during long runs and throughput dropped about 3x.
        gpu_memory_utilization=0.80,
        disable_log_stats=False,  # log throughput, queue length and prefix-cache hit rate
        seed=0,
    )


if __name__ == "__main__":
    print(f"{'model':<24}{'params':>8}{'bf16 w/inf':>14}{'8-bit w/inf':>14}{'4-bit w/inf':>14}{'chosen':>8}")
    for cfg in MODELS.values():
        p = cfg["params_b"]
        cols = "".join(f"{weight_gb(p, b):>7.2f}/{inference_gb(p, b):<6.2f}" for b in (16, 8, 4))
        print(f"{cfg['name']:<24}{p:>7.2f}B {cols}{choose_bits(p):>5}-bit")
