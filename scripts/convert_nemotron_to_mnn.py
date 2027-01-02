#!/usr/bin/env python3
"""
Convert Multi-Hot Nemotron 3.5 ASR Streaming 0.6B (INT8 dynamic ONNX)
into clean dequantized FP32 ONNX -> MNN (.mnn) models for pure C++ inference
(OpenCL / Vulkan / ARMv8.2 CPU, ZERO ONNXRuntime).
"""
import argparse
import json
import os
import subprocess
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper


def get_const_or_init(name, inits, const_nodes):
    if name in inits:
        return numpy_helper.to_array(inits[name])
    if name in const_nodes:
        for attr in const_nodes[name].attribute:
            if attr.name == "value":
                return numpy_helper.to_array(attr.t)
    return None


def dequantize_onnx_model(in_path: str, out_path: str):
    print(f"[dequant] Loading {in_path} ...", flush=True)
    m = onnx.load(in_path)
    g = m.graph

    inits = {i.name: i for i in g.initializer}
    const_nodes = {n.output[0]: n for n in g.node if n.op_type == "Constant" and len(n.output) == 1}
    prod = {o: n for n in g.node for o in n.output}
    cons = {}
    for n in g.node:
        for inp in n.input:
            cons.setdefault(inp, []).append(n)

    removed_nodes = set()
    new_nodes = []
    new_inits = {}

    # 1. Replace DynamicQuantizeLinear + MatMulInteger/ConvInteger + Cast + Mul -> MatMul/Conv
    mm_count = 0
    conv_count = 0
    for idx, n in enumerate(g.node):
        if n.op_type not in ("MatMulInteger", "ConvInteger"):
            continue
        is_conv = (n.op_type == "ConvInteger")
        x_q, w_q_name = n.input[0], n.input[1]
        w_zp_name = n.input[3] if len(n.input) > 3 else ""

        dql = prod.get(x_q)
        if dql is None or dql.op_type != "DynamicQuantizeLinear":
            raise RuntimeError(f"Unexpected {n.op_type} input producer for {n.name}: {dql.op_type if dql else None}")
        x_fp32 = dql.input[0]
        x_scale = dql.output[1]

        # Trace output: (MatMulInteger|ConvInteger) -> Cast -> Mul(cast_out, scale_mul_out)
        c1 = cons.get(n.output[0], [])
        if len(c1) != 1 or c1[0].op_type != "Cast":
            raise RuntimeError(f"Unexpected {n.op_type} consumer for {n.name}: {[x.op_type for x in c1]}")
        cast_node = c1[0]
        c2 = cons.get(cast_node.output[0], [])
        if len(c2) != 1 or c2[0].op_type != "Mul":
            raise RuntimeError(f"Unexpected Cast consumer for {n.name}: {[x.op_type for x in c2]}")
        mul_out_node = c2[0]

        # Find the scale_mul node (other input of mul_out_node)
        other_inp = mul_out_node.input[1] if mul_out_node.input[0] == cast_node.output[0] else mul_out_node.input[0]
        scale_mul = prod.get(other_inp)
        if scale_mul is None or scale_mul.op_type != "Mul":
            raise RuntimeError(f"Unexpected scale producer for {n.name}: {scale_mul.op_type if scale_mul else None}")
        w_scale_name = scale_mul.input[1] if scale_mul.input[0] == x_scale else scale_mul.input[0]

        w_q = get_const_or_init(w_q_name, inits, const_nodes)
        w_scale = get_const_or_init(w_scale_name, inits, const_nodes)
        w_zp = get_const_or_init(w_zp_name, inits, const_nodes) if w_zp_name else np.array(0, dtype=np.float32)
        if w_q is None or w_scale is None:
            raise RuntimeError(f"Missing weight/scale initializer for {n.name}: {w_q_name}, {w_scale_name}")

        w_q_f = w_q.astype(np.float32)
        w_sc_f = w_scale.astype(np.float32)
        w_zp_f = w_zp.astype(np.float32)
        if is_conv:
            # Broadcast per-channel [C_out] scale/zp along axis 0 of [C_out, C_in, ...]
            if w_sc_f.ndim == 1 and w_sc_f.shape[0] == w_q_f.shape[0]:
                w_sc_f = w_sc_f.reshape([w_q_f.shape[0]] + [1] * (w_q_f.ndim - 1))
            if w_zp_f.ndim == 1 and w_zp_f.shape[0] == w_q_f.shape[0]:
                w_zp_f = w_zp_f.reshape([w_q_f.shape[0]] + [1] * (w_q_f.ndim - 1))
        w_fp32 = (w_q_f - w_zp_f) * w_sc_f

        if is_conv:
            w_new_name = f"deq_conv_w_{conv_count}"
            new_inits[w_new_name] = numpy_helper.from_array(w_fp32, name=w_new_name)
            attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
            conv_node = helper.make_node(
                "Conv",
                inputs=[x_fp32, w_new_name],
                outputs=[mul_out_node.output[0]],
                name=f"DeqConv_{conv_count}",
                **attrs,
            )
            new_nodes.append((mul_out_node, conv_node))
            conv_count += 1
        else:
            w_new_name = f"deq_w_{mm_count}"
            new_inits[w_new_name] = numpy_helper.from_array(w_fp32, name=w_new_name)
            mm_node = helper.make_node(
                "MatMul",
                inputs=[x_fp32, w_new_name],
                outputs=[mul_out_node.output[0]],
                name=f"DeqMatMul_{mm_count}",
            )
            new_nodes.append((mul_out_node, mm_node))
            mm_count += 1

        removed_nodes.add(id(n))
        removed_nodes.add(id(cast_node))
        removed_nodes.add(id(mul_out_node))
        removed_nodes.add(id(scale_mul))

    # 2. Replace DynamicQuantizeLSTM -> standard ONNX LSTM
    lstm_count = 0
    for n in g.node:
        if n.op_type != "DynamicQuantizeLSTM":
            continue
        # Inputs: X, W_q, R_q, B, seq_lens, init_h, init_c, P, W_scale, W_zp, R_scale, R_zp
        x_in = n.input[0]
        w_q = get_const_or_init(n.input[1], inits, const_nodes)
        r_q = get_const_or_init(n.input[2], inits, const_nodes)
        b_name = n.input[3]
        seq_lens = n.input[4]
        init_h = n.input[5]
        init_c = n.input[6]
        w_scale = get_const_or_init(n.input[8], inits, const_nodes)
        w_zp = get_const_or_init(n.input[9], inits, const_nodes)
        r_scale = get_const_or_init(n.input[10], inits, const_nodes)
        r_zp = get_const_or_init(n.input[11], inits, const_nodes)

        # DynamicQuantizeLSTM stores W/R as [num_dir, input_or_hidden, 4*hidden];
        # standard ONNX LSTM expects [num_dir, 4*hidden, input_or_hidden].
        w_fp32 = ((w_q.astype(np.float32) - w_zp.astype(np.float32)) * w_scale.astype(np.float32)).transpose(0, 2, 1).copy()
        r_fp32 = ((r_q.astype(np.float32) - r_zp.astype(np.float32)) * r_scale.astype(np.float32)).transpose(0, 2, 1).copy()

        w_name = f"deq_lstm_W_{lstm_count}"
        r_name = f"deq_lstm_R_{lstm_count}"
        new_inits[w_name] = numpy_helper.from_array(w_fp32, name=w_name)
        new_inits[r_name] = numpy_helper.from_array(r_fp32, name=r_name)

        hidden_size = w_fp32.shape[1] // 4
        lstm_node = helper.make_node(
            "LSTM",
            inputs=[x_in, w_name, r_name, b_name, seq_lens, init_h, init_c],
            outputs=list(n.output),
            name=f"DeqLSTM_{lstm_count}",
            hidden_size=hidden_size,
        )
        new_nodes.append((n, lstm_node))
        removed_nodes.add(id(n))
        lstm_count += 1

    # 3. Also dequantize any standalone DequantizeLinear(const_q, scale, zp) into FP32 initializer
    deq_lin_count = 0
    for n in g.node:
        if n.op_type != "DequantizeLinear":
            continue
        x_val = get_const_or_init(n.input[0], inits, const_nodes)
        sc_val = get_const_or_init(n.input[1], inits, const_nodes)
        zp_val = get_const_or_init(n.input[2], inits, const_nodes) if len(n.input) > 2 else np.array(0, dtype=np.float32)
        if x_val is not None and sc_val is not None:
            fp32 = (x_val.astype(np.float32) - zp_val.astype(np.float32)) * sc_val.astype(np.float32)
            new_inits[n.output[0]] = numpy_helper.from_array(fp32, name=n.output[0])
            removed_nodes.add(id(n))
            deq_lin_count += 1

    # Rebuild node list in topological order
    replace_map = {id(anchor): replacement for anchor, replacement in new_nodes}
    rebuilt_nodes = []
    for n in g.node:
        if id(n) in replace_map:
            rebuilt_nodes.append(replace_map[id(n)])
        elif id(n) not in removed_nodes:
            rebuilt_nodes.append(n)

    # Prune now-unused DynamicQuantizeLinear nodes and unused initializers
    used_tensors = set(o.name for o in g.output)
    for n in rebuilt_nodes:
        for inp in n.input:
            used_tensors.add(inp)

    final_nodes = []
    for n in rebuilt_nodes:
        if n.op_type == "DynamicQuantizeLinear":
            if not any(o in used_tensors for o in n.output):
                continue
        final_nodes.append(n)

    # Recompute used tensors after removing dead DQL
    used_tensors = set(o.name for o in g.output)
    for n in final_nodes:
        for inp in n.input:
            used_tensors.add(inp)

    del g.node[:]
    g.node.extend(final_nodes)

    kept_inits = [i for i in g.initializer if i.name in used_tensors and i.name not in new_inits]
    del g.initializer[:]
    g.initializer.extend(kept_inits)
    g.initializer.extend(new_inits.values())

    # Clear old opset imports for com.microsoft if no longer needed
    del m.opset_import[:]
    m.opset_import.append(helper.make_opsetid("", 17))

    print(f"[dequant] Replaced {mm_count} MatMulInteger, {conv_count} ConvInteger, {lstm_count} DynamicQuantizeLSTM, {deq_lin_count} DequantizeLinear -> saving {out_path}", flush=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    onnx.save(m, out_path, save_as_external_data=(os.path.getsize(in_path) > 500_000_000))
    return m


def export_metadata(encoder_onnx_path: str, out_json_path: str):
    m = onnx.load(encoder_onnx_path, load_external_data=False)
    meta = {p.key: p.value for p in m.metadata_props}
    if "prompt_dictionary" in meta:
        try:
            meta["prompt_dictionary"] = json.loads(meta["prompt_dictionary"])
        except Exception:
            pass
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"[meta] Saved {out_json_path} ({len(meta)} keys)", flush=True)


def run_mnn_convert(onnx_path: str, mnn_path: str, weight_bits: int = 8, fp16: bool = True, extra_args=None):
    cmd = [
        "/Users/scsonic/miniconda3/bin/MNNConvert",
        "-f", "ONNX",
        "--modelFile", onnx_path,
        "--MNNModel", mnn_path,
        "--bizCode", "nemotron",
    ]
    if weight_bits in (4, 8):
        cmd += [f"--weightQuantBits={weight_bits}", "--weightQuantAsymmetric=1"]
    if fp16:
        cmd += ["--fp16"]
    if extra_args:
        cmd += list(extra_args)
    print("[MNNConvert]", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)
    sz_mb = os.path.getsize(mnn_path) / (1024 * 1024)
    print(f"[MNNConvert] Output: {mnn_path} ({sz_mb:.1f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default="/Users/scsonic/Documents/NewAsr/models/nemotron-3.5-multihot-320ms-int8")
    ap.add_argument("--tmp-dir", default="/Users/scsonic/.gemini/antigravity/brain/6120c909-0e41-476a-b132-733ca84e56d2/scratch/deq_onnx")
    ap.add_argument("--out-dir", default="/Users/scsonic/Documents/NewAsr/models/nemotron-3.5-multihot-320ms-mnn")
    ap.add_argument("--weight-bits", type=int, default=8, choices=[0, 4, 8])
    args = ap.parse_args()

    os.makedirs(args.tmp_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    export_metadata(os.path.join(args.src_dir, "encoder.int8.onnx"), os.path.join(args.out_dir, "model_config.json"))
    # Copy tokens.txt
    import shutil
    shutil.copy2(os.path.join(args.src_dir, "tokens.txt"), os.path.join(args.out_dir, "tokens.txt"))

    for stem in ["joiner", "decoder", "encoder"]:
        src = os.path.join(args.src_dir, f"{stem}.int8.onnx")
        deq = os.path.join(args.tmp_dir, f"{stem}.fp32.onnx")
        dequantize_onnx_model(src, deq)
        bits = args.weight_bits if stem == "encoder" else 8
        mnn_out = os.path.join(args.out_dir, f"{stem}.mnn")
        extra = ["--useOriginRNNImpl"] if stem == "decoder" else []
        run_mnn_convert(deq, mnn_out, weight_bits=bits, fp16=True, extra_args=extra)

    print("\nALL MNN MODELS CONVERTED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
