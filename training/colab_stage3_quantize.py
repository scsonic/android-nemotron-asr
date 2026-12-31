import gc, json, os
from pathlib import Path
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic

out_dir = Path("/content/nemotron_multihot_onnx")
print("Existing files:", [(p.name, round(p.stat().st_size/1e6, 2)) for p in sorted(out_dir.iterdir())], flush=True)

# Quantize each ONNX file one by one with zero PyTorch model in RAM
for name in ["encoder", "decoder", "joiner"]:
    src = out_dir / f"{name}.onnx"
    dst = out_dir / f"{name}.int8.onnx"
    if dst.exists() and dst.stat().st_size > 1_000_000:
        print(f"SKIP {dst.name} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
        continue
    print(f"Quantizing {src.name} -> {dst.name} ...", flush=True)
    quantize_dynamic(
        str(src),
        str(dst),
        weight_type=QuantType.QUInt8,
        use_external_data_format=(name == "encoder" and src.stat().st_size > 1_500_000_000),
    )
    print(f"DONE {dst.name} ({dst.stat().st_size/1e6:.1f} MB)", flush=True)
    gc.collect()

# Copy exact metadata from original Nemotron 3.5 320ms config + add prompt_mode=multihot
import nemo.collections.asr as nemo_asr
from omegaconf import OmegaConf
asr_model = nemo_asr.models.ASRModel.from_pretrained("nvidia/nemotron-3.5-asr-streaming-0.6b", map_location="cpu")
asr_model.encoder.set_default_att_context_size([56, 3])
scfg = asr_model.encoder.streaming_cfg
pre_encode = scfg.pre_encode_cache_size[1] if isinstance(scfg.pre_encode_cache_size, list) else int(scfg.pre_encode_cache_size)
chunk_sz = scfg.chunk_size[1] if isinstance(scfg.chunk_size, list) else int(scfg.chunk_size)
window_size = chunk_sz + pre_encode
prompt_dict = {str(k): int(v) for k, v in OmegaConf.to_container(asr_model.cfg.model_defaults.prompt_dictionary, resolve=True).items()}
norm_type = str(asr_model.cfg.preprocessor.normalize)
if norm_type == "NA":
    norm_type = ""

meta = {
    "vocab_size": str(asr_model.decoder.vocab_size),
    "window_size": str(window_size),
    "chunk_size_ms": "320",
    "chunk_shift": str(chunk_sz),
    "normalize_type": norm_type,
    "pred_rnn_layers": str(asr_model.decoder.pred_rnn_layers),
    "pred_hidden": str(asr_model.decoder.pred_hidden),
    "subsampling_factor": str(asr_model.encoder.subsampling_factor),
    "feat_dim": str(int(asr_model.cfg.preprocessor.features)),
    "cache_last_channel_dim1": str(len(asr_model.encoder.layers)),
    "cache_last_channel_dim2": str(int(scfg.last_channel_cache_size)),
    "cache_last_channel_dim3": str(int(asr_model.encoder.d_model)),
    "cache_last_time_dim1": str(len(asr_model.encoder.layers)),
    "cache_last_time_dim2": str(int(asr_model.encoder.d_model)),
    "cache_last_time_dim3": str(int(asr_model.encoder.conv_context_size[0])),
    "model_type": "EncDecRNNTBPEModel",
    "version": "1",
    "model_author": "nvidia+multihot-allowlist",
    "prompt_dictionary": json.dumps(prompt_dict),
    "auto_prompt_id": str(prompt_dict.get("auto", 101)),
    "num_prompts": str(int(asr_model.num_prompts)),
    "prompt_mode": "multihot",
}

# Save tokens.txt
with open(out_dir / "tokens.txt", "w", encoding="utf-8") as f:
    for i, s in enumerate(asr_model.joint.vocabulary):
        f.write(f"{s} {i}\n")
    f.write(f"<blk> {len(asr_model.joint.vocabulary)}\n")

del asr_model
gc.collect()

# Attach metadata to encoder.int8.onnx
enc_int8 = str(out_dir / "encoder.int8.onnx")
model = onnx.load(enc_int8)
while len(model.metadata_props):
    model.metadata_props.pop()
for k, v in meta.items():
    m = model.metadata_props.add()
    m.key = k
    m.value = str(v)
onnx.save(model, enc_int8)
print("ALL INT8 ONNX FILES & METADATA READY:", [(p.name, round(p.stat().st_size/1e6, 2)) for p in sorted(out_dir.iterdir()) if ".int8." in p.name or p.name == "tokens.txt"], flush=True)
