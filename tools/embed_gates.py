#!/usr/bin/env python3
"""Write a copy of an Inkling 2 Mini GGUF that uses fixed loop gates.

The copy drops the gate controller tensors and adds one fixed gate tensor per looped layer.
All other tensors and metadata are copied unchanged.

    python embed_gates.py Inkling-2-Mini-IQ4_NL.gguf gates.npy Prime-Inkling-2-Mini-IQ4_NL.gguf

gates.npy holds float32 values of shape (later passes, looped layers, 4 sites, 2, channels):
the sites are the Q, K, V and MoE inputs, and the pair is (a, b) in y = a*x + b*m.
"""
import argparse
import re
from pathlib import Path

import gguf
import numpy as np

CONTROLLER = re.compile(r"blk\.\d+\.loop_(q|k|v|ffn)_ctrl_(down|gain|forget)\.weight")
QUERY = re.compile(r"blk\.(\d+)\.loop_msg_query\.weight")


def field(reader, key):
    found = reader.get_field(key)
    if found is None:
        raise SystemExit(f"missing metadata key: {key}")
    return found.contents()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="original GGUF")
    parser.add_argument("gates", type=Path, help="fixed gate vectors (.npy)")
    parser.add_argument("output", type=Path, help="GGUF to write")
    parser.add_argument("--name", default="Prime-Inkling-2-Mini", help="general.name of the output")
    args = parser.parse_args()

    reader = gguf.GGUFReader(args.model, "r")
    arch = field(reader, gguf.Keys.General.ARCHITECTURE)
    start = field(reader, f"{arch}.loop.start")
    end = field(reader, f"{arch}.loop.end")
    passes = field(reader, f"{arch}.loop.count")
    width = field(reader, f"{arch}.embedding_length")

    gates = np.load(args.gates)
    expected = (passes - 1, end - start, 4, 2, width)
    if gates.shape != expected or gates.dtype != np.float32 or not np.isfinite(gates).all():
        raise SystemExit(f"gates must be finite float32 of shape {expected}, got {gates.dtype} {gates.shape}")

    writer = gguf.GGUFWriter(args.output, arch=arch, endianess=reader.endianess)
    alignment = reader.get_field(gguf.Keys.General.ALIGNMENT)
    if alignment is not None:
        writer.data_alignment = alignment.contents()

    for item in reader.fields.values():
        if item.name == gguf.Keys.General.ARCHITECTURE or item.name.startswith("GGUF."):
            continue
        kind = item.types[0]
        sub = item.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
        value = args.name if item.name == gguf.Keys.General.NAME else item.contents()
        writer.add_key_value(item.name, value, kind, sub_type=sub)

    # Per looped layer: (pass, site, a|b) rows of one value per channel.
    fixed = {start + i: np.ascontiguousarray(gates[:, i].reshape(-1, width)) for i in range(end - start)}
    order = []
    for tensor in reader.tensors:
        if CONTROLLER.fullmatch(tensor.name):
            continue
        writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype, tensor.data.nbytes, tensor.tensor_type)
        order.append(tensor.data)
        query = QUERY.fullmatch(tensor.name)
        if query:
            data = fixed.pop(int(query.group(1)))
            writer.add_tensor_info(f"blk.{query.group(1)}.loop_gate_fixed.weight", data.shape, data.dtype, data.nbytes, gguf.GGMLQuantizationType.F32)
            order.append(data)
    if fixed:
        raise SystemExit(f"no looped layer found for gates of layers {sorted(fixed)}")

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for data in order:
        writer.write_tensor_data(data, tensor_endianess=reader.endianess)
    writer.close()
    print(f"wrote {args.output}: {len(order)} tensors, {end - start} fixed gate tensors")


if __name__ == "__main__":
    main()
