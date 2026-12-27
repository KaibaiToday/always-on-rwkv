"""Convert the Hugging Face RWKV-7 BF16 layout to AI00's FP16 .st layout."""

import argparse
import json
import math
from pathlib import Path
import re
import struct

import numpy as np


GLOBAL_NAMES = {
    "lm_head.weight": "head.weight",
    "model.embed_tokens.weight": "emb.weight",
    "model.embedding_norm.weight": "blocks.0.ln0.weight",
    "model.embedding_norm.bias": "blocks.0.ln0.bias",
    "model.norm.weight": "ln_out.weight",
    "model.norm.bias": "ln_out.bias",
}
LAYER_PREFIXES = {
    "input_layernorm": "ln1",
    "post_attention_layernorm": "ln2",
    "mlp": "ffn",
    "linear_attn": "att",
}
ATTENTION_NAMES = {
    "r_proj.weight": "receptance.weight",
    "k_proj.weight": "key.weight",
    "v_proj.weight": "value.weight",
    "o_proj.weight": "output.weight",
    "g_norm.weight": "ln_x.weight",
    "g_norm.bias": "ln_x.bias",
}


def target_name(name):
    if name in GLOBAL_NAMES:
        return GLOBAL_NAMES[name]
    match = re.fullmatch(r"model\.layers\.(\d+)\.([^.]+)\.(.+)", name)
    if match is None or match[2] not in LAYER_PREFIXES:
        raise ValueError(f"Unexpected tensor: {name}")
    layer, group, suffix = match.groups()
    if group == "linear_attn":
        suffix = ATTENTION_NAMES.get(suffix, suffix)
    return f"blocks.{layer}.{LAYER_PREFIXES[group]}.{suffix}"


def convert(source, target):
    temporary = target.with_suffix(target.suffix + ".partial")
    with source.open("rb") as original:
        header_size, = struct.unpack("<Q", original.read(8))
        if not 0 < header_size <= 100_000_000:
            raise ValueError("Invalid safetensors header size")
        entries = json.loads(original.read(header_size))
        entries.pop("__metadata__", None)
        data_start = original.tell()
        data_size = source.stat().st_size - data_start
        header = {"__metadata__": {"format": "pt"}}
        transforms = []
        offset = 0
        for name, info in sorted(entries.items(), key=lambda pair: pair[1]["data_offsets"][0]):
            start, end = info["data_offsets"]
            shape = info["shape"]
            if info["dtype"] != "BF16" or not 0 <= start <= end <= data_size:
                raise ValueError(f"Invalid BF16 tensor storage: {name}")
            if end - start != math.prod(shape) * 2 or start != offset:
                raise ValueError(f"Inconsistent BF16 tensor offsets: {name}")
            name = target_name(name)
            if name in header:
                raise ValueError(f"Duplicate target tensor: {name}")
            transpose = re.search(r"\.att\.[wagv][12]$", name) is not None
            header[name] = {"dtype": "F16", "shape": shape[::-1] if transpose else shape,
                            "data_offsets": [start, end]}
            transforms.append((name, shape, end - start, transpose))
            offset = end
        if offset != data_size:
            raise ValueError("The tensor data size does not match the header")

        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        with temporary.open("xb") as output:
            try:
                output.write(struct.pack("<Q", len(encoded)))
                output.write(encoded)
                for name, shape, length, transpose in transforms:
                    columns = shape[-1] if transpose else 1
                    remaining = length // 2
                    while remaining:
                        size = remaining if transpose else min(remaining, 4_194_304)
                        data = np.frombuffer(original.read(size * 2), dtype="<u2")
                        if data.size != size:
                            raise ValueError(f"Unexpected end of tensor: {name}")
                        floats = (data.astype("<u4") << 16).view("<f4")
                        converted = floats.astype("<f2")
                        if transpose:
                            converted = converted.reshape(-1, columns).T
                        output.write(converted.tobytes())
                        remaining -= size
            except BaseException:
                output.close()
                temporary.unlink()
                raise
    temporary.rename(target)
    print(f"Converted {len(transforms)} tensors to {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.target.exists():
        parser.error(f"Output already exists: {args.target}")
    convert(args.source, args.target)
