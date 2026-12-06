#!/usr/bin/env python3
"""Reproducible EXL3 4.00 bpw (mul1) conversion pipeline for OBLITERATUS/Qwen4-35B-A3B-OBLITERATED.

Produces a TensorFold-native Flash Next EXL3 checkpoint:
  - 30,720 routed expert matrices (40 layers x 256 experts x 3) in 4.00 bpw EXL3 (mul1 codebook, 250x2048 Hessian cal)
  - 1,227 backbone/attention/GDN/HC/shared/embed/lm_head/vision tensors preserved verbatim in lossless BF16/F32
  - 128-shard FP8 E4M3 PLE n-gram table (per-tensor scale, ~19.4 GiB host RAM, 0 GiB GPU VRAM)
  - Official Qwen/Qwen4-35B-A3B tokenizer-compat/ assets (tokenizer.json, chat_template.jinja, tokenizer_config.json)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def stage_input(bf16_dir: Path, tok_compat_dir: Path, stage_dir: Path) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    for item in stage_dir.iterdir():
        item.unlink()
    for src in bf16_dir.iterdir():
        (stage_dir / src.name).symlink_to(src)
    for name in ("tokenizer.json", "chat_template.jinja", "tokenizer_config.json"):
        dst = stage_dir / name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(tok_compat_dir / name)


def quantize_ple_fp8(bf16_dir: Path, out_dir: Path) -> dict[str, str]:
    """Quantize the 128 BF16 PLE n-gram shards to per-tensor FP8 E4M3 (~19.4 GiB across 5 shards)."""
    idx = json.load(open(bf16_dir / "model.safetensors.index.json"))["weight_map"]
    ng_keys = sorted(k for k in idx if "ngram_embedding.shard_" in k)
    assert len(ng_keys) == 128, f"expected 128 ngram shards, got {len(ng_keys)}"

    # Pass 1: global amax across all 128 shards
    amax = 0.0
    by_shard: dict[str, list[str]] = {}
    for k in ng_keys:
        by_shard.setdefault(idx[k], []).append(k)
    for sh, keys in sorted(by_shard.items()):
        with safe_open(bf16_dir / sh, framework="pt") as f:
            for k in keys:
                m = float(f.get_tensor(k).abs().max().item())
                if m > amax:
                    amax = m
    scale = torch.tensor(amax / 448.0, dtype=torch.float32)
    inv_scale = 1.0 / float(scale.item())

    # Pass 2: quantize and write 5 balanced FP8 shards
    wm_ple: dict[str, str] = {}
    scale_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
    groups = [ng_keys[i : i + 26] for i in range(0, len(ng_keys), 26)]
    for gi, grp in enumerate(groups, 1):
        out_name = f"ple-fp8-{gi:02d}.safetensors"
        tensors: dict[str, torch.Tensor] = {}
        if gi == 1:
            tensors[scale_key] = scale
            wm_ple[scale_key] = out_name
        for k in grp:
            with safe_open(bf16_dir / idx[k], framework="pt") as f:
                t = (f.get_tensor(k).float() * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            tensors[k] = t
            wm_ple[k] = out_name
        save_file(tensors, out_dir / out_name)
    return wm_ple


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bf16-dir", type=Path, required=True, help="OBLITERATUS/Qwen4-35B-A3B-OBLITERATED BF16 snapshot")
    ap.add_argument("--tokenizer-compat", type=Path, required=True, help="Qwen/Qwen4-35B-A3B tokenizer-compat directory")
    ap.add_argument("--exllamav3-dir", type=Path, required=True, help="ExLlamaV3 >= 1.7.0 checkout with convert.py")
    ap.add_argument("--work-dir", type=Path, required=True, help="Scratch working directory (~30 GB free)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Final TensorFold EXL3 4bpw output directory")
    ap.add_argument("--device", default="0", help="CUDA device ordinal for exllamav3 quantization")
    args = ap.parse_args()

    recipe = Path(__file__).resolve().parent / "recipe.yaml"
    stage_dir = args.work_dir / "in_stage"
    exl_work = args.work_dir / "work"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stage_input(args.bf16_dir, args.tokenizer_compat, stage_dir)

    # 1. Run ExLlamaV3 quantization (4bpw mul1 routed experts, 16-bit dense)
    cmd = [
        sys.executable,
        str(args.exllamav3_dir / "convert.py"),
        "-i", str(stage_dir),
        "-w", str(exl_work),
        "-o", str(args.out_dir),
        "-rcp", str(recipe),
        "-cb", "mul1",
        "-hb", "16", "-mb", "16", "-vb", "16", "-eb", "16", "-ngb", "4",
        "-d", args.device,
    ]
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        # OBLITERATED has no mtp.* tensors despite num_mtp_layers=1 in config.json; compile directly from qtensors
        qt_dir = exl_work / "qtensors"
        if not (qt_dir / "lm_head.safetensors").is_file():
            sys.exit(proc.returncode)

    # 2. Compile EXL3 shards if convert.py stopped at missing MTP
    if not (args.out_dir / "model.safetensors.index.json").is_file():
        sys.path.insert(0, str(args.exllamav3_dir))
        from exllamav3 import Config, Model, Tokenizer
        from exllamav3.conversion.compile import compile_model
        from exllamav3.loader.safetensors import SafetensorsCollection

        class _SimpleTrie:
            def __init__(self, keys): self._keys = sorted(keys)
            def keys(self, prefix=""): return [k for k in self._keys if k.startswith(prefix)]

        SafetensorsCollection.get_tensor_file_map_trie = lambda self: _SimpleTrie(self.tensor_file_map.keys())
        ex_args = json.load(open(exl_work / "args.json"))
        ex_args["work_dir"] = str(exl_work)
        ex_args["final_bits"] = 4.00
        cfg = Config.from_directory(ex_args["in_dir"])
        ng_path = args.out_dir / "ngram_embedding.safetensors"
        if ng_path.is_file():
            cfg.stc.add_tensor_files(str(ng_path), warn_if_override=False)
        compile_model(ex_args, Model.from_config(cfg), cfg, Tokenizer.from_config(cfg), mtp_model=None, vision_model=None)

    # 3. Remove EXL3 ngram file, restore lossless BF16 backbone, strip duplicate F16 backbone tensors, write FP8 PLE
    exl_ng = args.out_dir / "ngram_embedding.safetensors"
    if exl_ng.is_file():
        shutil.move(str(exl_ng), str(args.work_dir / "ngram_embedding.exl3.safetensors"))

    bf_wm = json.load(open(args.bf16_dir / "model.safetensors.index.json"))["weight_map"]
    backbone_keys = [k for k in sorted(bf_wm) if ".mlp.experts." not in k and "ngram_embedding" not in k]
    by_shard: dict[str, list[str]] = {}
    for k in backbone_keys:
        by_shard.setdefault(bf_wm[k], []).append(k)
    bb_tensors = {}
    for sh, keys in sorted(by_shard.items()):
        with safe_open(args.bf16_dir / sh, framework="pt") as f:
            for k in keys:
                bb_tensors[k] = f.get_tensor(k)
    save_file(bb_tensors, args.out_dir / "backbone-bf16.safetensors")
    del bb_tensors

    new_wm: dict[str, str] = {k: "backbone-bf16.safetensors" for k in backbone_keys}
    ex_idx = json.load(open(args.out_dir / "model.safetensors.index.json"))
    for sh in sorted(set(ex_idx["weight_map"].values())):
        if not sh.startswith("model-"):
            continue
        p = args.out_dir / sh
        kept = {}
        with safe_open(p, framework="pt") as f:
            for k in f.keys():
                if ".mlp.experts." in k:
                    kept[k] = f.get_tensor(k)
        tmp = args.out_dir / (sh + ".tmp")
        save_file(kept, tmp)
        os.replace(tmp, p)
        for k in kept:
            new_wm[k] = sh

    new_wm.update(quantize_ple_fp8(args.bf16_dir, args.out_dir))

    total_size = 0
    for fn in sorted(set(new_wm.values())):
        with open(args.out_dir / fn, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
        for k, v in hdr.items():
            if k != "__metadata__":
                total_size += v["data_offsets"][1] - v["data_offsets"][0]

    ex_idx["weight_map"] = new_wm
    ex_idx.setdefault("metadata", {})["total_size"] = total_size
    with open(args.out_dir / "model.safetensors.index.json", "w") as f:
        json.dump(ex_idx, f, indent=2, sort_keys=True)
    print(f"Done: {len(new_wm)} tensors, {total_size / 1e9:.2f} GB -> {args.out_dir}")


if __name__ == "__main__":
    main()
