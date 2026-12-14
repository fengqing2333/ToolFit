"""Verify local SSD cache isolation, CUDA/BF16 support, and Qwen2.5-1.5B-Instruct load."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import torch
import transformers
import peft
import yaml
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from toolfit.prompts import build_messages
from toolfit.schema import ExpectedAnswer, Sample, ToolSpec, ToolTable

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_CFG_PATH = REPO_ROOT / "configs" / "model_v1.yaml"
OUTPUT_PATH = REPO_ROOT / "runs" / "m0_env_check.json"


def _verify_ssd_cache_env() -> dict[str, str]:
    expected_root = (REPO_ROOT / ".cache").resolve()
    required_vars = (
        "UV_CACHE_DIR",
        "UV_PYTHON_INSTALL_DIR",
        "HF_HOME",
        "HUGGINGFACE_HUB_CACHE",
        "TORCH_HOME",
    )
    resolved: dict[str, str] = {}
    for var in required_vars:
        val = os.environ.get(var)
        if not val:
            raise RuntimeError(f"Environment variable {var} is not set; source scripts/use_local_env.ps1 first")
        path = Path(val).resolve()
        if not path.is_relative_to(expected_root):
            raise RuntimeError(f"{var}={path} is outside {expected_root}")
        resolved[var] = str(path)
    return resolved


def _make_smoke_sample() -> Sample:
    table = ToolTable(
        table_id="smoke_tbl_a",
        domain="build_task",
        tools=(
            ToolSpec(
                name="get_task_status",
                description="查询指定构建任务的当前执行状态（成功、失败或运行中）。",
                required_param="task_id",
                param_description="构建任务编号本体（不含“任务”前缀）。",
                target_attribute="status",
            ),
            ToolSpec(
                name="get_task_owner",
                description="查询指定构建任务的负责人姓名。",
                required_param="task_id",
                param_description="构建任务编号本体（不含“任务”前缀）。",
                target_attribute="owner",
            ),
        ),
    )
    return Sample(
        sample_id="smoke_001",
        split="smoke",
        domain="build_task",
        swap_block_id="smoke_block",
        group_id="smoke_group",
        expression_family_id="smoke_expr",
        condition="callable",
        user_request="请帮我看看任务青岚完成了吗？",
        tool_table=table,
        expected=ExpectedAnswer(
            action="call",
            tool="get_task_status",
            arguments={"task_id": "青岚"},
        ),
    )


def main() -> None:
    cache_env = _verify_ssd_cache_env()

    with MODEL_CFG_PATH.open("r", encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)

    model_id: str = model_cfg["model_id"]
    pinned_rev: str = (model_cfg.get("revision") or "").strip()
    offline = os.environ.get("HF_HUB_OFFLINE", "0") == "1"

    cuda_available = torch.cuda.is_available()
    if not cuda_available:
        raise RuntimeError("torch.cuda.is_available() returned False")

    device_name = torch.cuda.get_device_name(0)
    bf16_supported = bool(torch.cuda.is_bf16_supported())
    if not bf16_supported:
        raise RuntimeError("torch.cuda.is_bf16_supported() returned False")

    a = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    c = a @ b
    torch.cuda.synchronize()
    bf16_matmul_ok = bool(torch.isfinite(c).all().item())
    if not bf16_matmul_ok:
        raise RuntimeError("BF16 CUDA matmul produced non-finite values")

    snapshot_path = Path(
        snapshot_download(
            repo_id=model_id,
            revision=pinned_rev or None,
            local_files_only=offline,
        )
    ).resolve()
    resolved_revision = snapshot_path.name
    if not re.fullmatch(r"[0-9a-f]{40}", resolved_revision):
        raise RuntimeError(
            f"Expected 40-char commit SHA from snapshot dir, got {resolved_revision!r} ({snapshot_path})"
        )
    if pinned_rev and pinned_rev != resolved_revision:
        raise RuntimeError(
            f"Pinned revision {pinned_rev} does not match resolved {resolved_revision}"
        )

    expected_hf_root = Path(cache_env["HF_HOME"]).resolve()
    if not snapshot_path.is_relative_to(expected_hf_root):
        raise RuntimeError(f"Model snapshot {snapshot_path} is outside {expected_hf_root}")

    torch.cuda.reset_peak_memory_stats()
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot_path), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(snapshot_path),
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        local_files_only=True,
    )
    model.eval()

    smoke_sample = _make_smoke_sample()
    messages = build_messages(smoke_sample, prompt_mode="normal", include_assistant=False)
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
    eos_id = tokenizer.convert_tokens_to_ids(model_cfg["eos_token"])
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
            eos_token_id=eos_id,
            pad_token_id=tokenizer.pad_token_id or eos_id,
        )
    gen_ids = outputs[0][inputs["input_ids"].shape[1] :]
    smoke_output = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    result = {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "transformers_version": transformers.__version__,
        "peft_version": peft.__version__,
        "device_name": device_name,
        "cuda_available": cuda_available,
        "bf16_supported": bf16_supported,
        "bf16_matmul_ok": bf16_matmul_ok,
        "model_id": model_id,
        "revision": resolved_revision,
        "snapshot_path": str(snapshot_path),
        "offline_mode": offline,
        "model_load_ok": True,
        "peak_vram_mib": peak_vram_mib,
        "smoke_output": smoke_output,
        "cache_env": cache_env,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
