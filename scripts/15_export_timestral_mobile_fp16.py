"""Export Timestral-5M weights to a compact 9.94 MB IEEE-754 float16 binary for on device NOOP iOS
and Android inference, and verify quantile parity against PyTorch fp32 on real WHOOP 4.0 HRV data.
"""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file

from autonomic.adapters import parse_whoop_cycles_csv

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN = ROOT / "models" / "timestral_5m_fp16.bin"
DEFAULT_GOLDEN = ROOT / "models" / "timestral_5m_golden.json"


def _resolve_snapshot_dir() -> Path:
    candidates = [
        ROOT / ".cache" / "hf" / "models--mistralai--Timestral-5M" / "snapshots",
        Path.home() / ".cache" / "huggingface" / "hub" / "models--mistralai--Timestral-5M" / "snapshots",
    ]
    for base in candidates:
        if base.exists():
            snaps = sorted(p for p in base.iterdir() if p.is_dir())
            if snaps:
                return snaps[-1]
    raise FileNotFoundError("Could not locate cached mistralai/Timestral-5M snapshot.")


def export_fp16_binary(snap_dir: Path, out_bin: Path) -> int:
    cfg: dict[str, Any] = json.loads((snap_dir / "config.json").read_text(encoding="utf-8"))
    sd = load_file(str(snap_dir / "model.safetensors"))

    ordered_keys: list[str] = [
        "representation.forecast_query",
        "representation.patch_proj.hidden_layer.weight",
        "representation.patch_proj.hidden_layer.bias",
        "representation.patch_proj.output_layer.weight",
        "representation.patch_proj.output_layer.bias",
        "representation.patch_proj.residual_layer.weight",
        "representation.patch_proj.residual_layer.bias",
    ]
    for li, kind in enumerate(cfg["block_schedule"]):
        ordered_keys.extend(
            [
                f"transformer.layers.{li}.attn_norms.0.scale",
                f"transformer.layers.{li}.attns.0.wQKV.weight",
                f"transformer.layers.{li}.attns.0._gate.weight",
                f"transformer.layers.{li}.attns.0.wO.weight",
            ]
        )
        if kind == "time_variate":
            ordered_keys.extend(
                [
                    f"transformer.layers.{li}.attn_norms.1.scale",
                    f"transformer.layers.{li}.attns.1.wQKV.weight",
                    f"transformer.layers.{li}.attns.1._gate.weight",
                    f"transformer.layers.{li}.attns.1.wO.weight",
                ]
            )
        ordered_keys.extend(
            [
                f"transformer.layers.{li}.mlp_norm.scale",
                f"transformer.layers.{li}.mlp.w12.weight",
                f"transformer.layers.{li}.mlp.w3.weight",
            ]
        )
    ordered_keys.extend(
        [
            "transformer.out_norm.scale",
            "head.projection.hidden_layer.weight",
            "head.projection.output_layer.weight",
            "head.projection.residual_layer.weight",
        ]
    )

    if set(ordered_keys) != set(sd.keys()) or len(ordered_keys) != 75:
        raise ValueError("Unexpected Timestral-5M state dict structure.")

    header = bytearray()
    header.extend(b"TMST5M01")
    header.extend(
        struct.pack(
            "<6I",
            int(cfg["patch_size"]),
            int(cfg["d_model"]),
            int(cfg["num_heads"]),
            int(cfg["mlp_hidden_dim"]),
            len(cfg["block_schedule"]),
            len(cfg["quantile_knots"]),
        )
    )
    for kind in cfg["block_schedule"]:
        header.append(1 if kind == "time_variate" else 0)
    for q in cfg["quantile_knots"]:
        header.extend(struct.pack("<f", float(q)))
    header.extend(struct.pack("<f", float(cfg["quantile_width_factor"])))
    while len(header) % 16 != 0:
        header.append(0)
    if len(header) != 128:
        raise AssertionError(f"Expected 128 byte aligned header, got {len(header)}")

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    total_params = 0
    with out_bin.open("wb") as f:
        f.write(header)
        for key in ordered_keys:
            arr = sd[key].detach().cpu().to(torch.float16).numpy().astype("<f2", copy=False)
            total_params += int(arr.size)
            f.write(arr.tobytes(order="C"))

    return total_params


def main() -> None:
    from timestral.forecaster import TimestralForecaster

    cache_dir = ROOT / ".cache" / "hf"
    if cache_dir.exists():
        os.environ.setdefault("HF_HOME", str(cache_dir))

    snap = _resolve_snapshot_dir()
    n_params = export_fp16_binary(snap, DEFAULT_BIN)
    size_bytes = DEFAULT_BIN.stat().st_size
    print(f"Exported {n_params:,} params -> {DEFAULT_BIN} ({size_bytes:,} bytes)")

    csv_path = ROOT / "data" / "raw" / "whoop" / "user-69-7e79" / "physiological_cycles.csv"
    df = parse_whoop_cycles_csv(csv_path.read_text(encoding="utf-8")).sort_values("date")
    hrv_series = df["night_rmssd"].to_numpy(dtype=np.float32)[-96:]

    fc = TimestralForecaster.from_pretrained(str(snap), device="cpu")
    res_fp32 = fc.forecast(hrv_series, prediction_length=5)

    with torch.no_grad():
        for p in fc.model.parameters():
            p.copy_(p.to(torch.float16).to(torch.float32))

    res_fp16 = fc.forecast(hrv_series, prediction_length=5)
    max_diff = float((res_fp32.quantiles - res_fp16.quantiles).abs().max().item())
    print(f"Max fp32 vs fp16 quantile diff across 21 quantiles x 5 days: {max_diff:.5f} ms")

    golden = {
        "header_magic": "TMST5M01",
        "header_bytes": 128,
        "total_params": n_params,
        "file_size_bytes": size_bytes,
        "max_fp32_vs_fp16_diff_ms": round(max_diff, 6),
        "p10_5d": [round(float(v), 4) for v in res_fp16.quantile(0.1).squeeze().tolist()],
        "p50_5d": [round(float(v), 4) for v in res_fp16.median.squeeze().tolist()],
        "p90_5d": [round(float(v), 4) for v in res_fp16.quantile(0.9).squeeze().tolist()],
    }
    DEFAULT_GOLDEN.write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")
    print(f"Saved golden test vectors to {DEFAULT_GOLDEN}")


if __name__ == "__main__":
    main()
