#!/usr/bin/env python3
"""
Modify NVIDIA Nemotron 3.5 ASR Streaming 0.6B architecture from 1-hot scalar
`prompt_index` to native 128-dim Multi-Hot `prompt_mask`, fine-tune on our
4-track multilingual + code-switching + cross-lingual phonetic dataset, verify
live phonetic switching ("moshi" -> different phonetic output per allowlist),
and export streaming 320ms INT8 ONNX (`encoder.int8.onnx`, `decoder.int8.onnx`,
`joiner.int8.onnx`, `tokens.txt`) with `prompt_mask: float32[batch, 128]`.
"""

import inspect
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List

import nemo.collections.asr as nemo_asr
import onnx
import soundfile as sf
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch.utils.data import DataLoader, Dataset

DATA_ROOT = Path("/content/multihot_data")
OUT_DIR = Path("/content/nemotron_multihot_onnx")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def normalize_prompt_dict(asr_model) -> Dict[str, int]:
    from omegaconf import OmegaConf
    pd = OmegaConf.to_container(asr_model.cfg.model_defaults.prompt_dictionary, resolve=True)
    return {str(k): int(v) for k, v in pd.items()}


def build_multihot_vector(allowed_langs: List[str], prompt_dict: Dict[str, int], num_prompts: int) -> torch.Tensor:
    vec = torch.zeros(num_prompts, dtype=torch.float32)
    auto_id = prompt_dict.get("auto", 101)
    if not allowed_langs or "*" in allowed_langs or "auto" in allowed_langs:
        vec[auto_id] = 1.0
        return vec
    valid_ids = []
    for l in allowed_langs:
        if l in prompt_dict:
            valid_ids.append(prompt_dict[l])
    if not valid_ids:
        vec[auto_id] = 1.0
        return vec
    # L1-normalized multi-hot vector (preserves exact pretrained 1-hot scale!)
    w = 1.0 / float(len(valid_ids))
    for pid in valid_ids:
        vec[pid] = w
    return vec


class MultiHotAsrDataset(Dataset):
    def __init__(self, manifest_path: Path, tokenizer, prompt_dict: Dict[str, int], num_prompts: int):
        self.items = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.items.append(json.loads(line))
        self.tokenizer = tokenizer
        self.prompt_dict = prompt_dict
        self.num_prompts = num_prompts

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        wav, sr = sf.read(it["audio_filepath"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        # Add 0.15s leading + 0.25s trailing silence for streaming stability
        pad_l = int(sr * 0.15)
        pad_r = int(sr * 0.25)
        wav = torch.cat([torch.zeros(pad_l), torch.from_numpy(wav), torch.zeros(pad_r)])
        tokens = self.tokenizer.text_to_ids(it["text"])
        if len(tokens) == 0:
            tokens = [0]
        pmask = build_multihot_vector(it["allowed_langs"], self.prompt_dict, self.num_prompts)
        return wav, len(wav), torch.tensor(tokens, dtype=torch.long), len(tokens), pmask


def collate_fn(batch):
    wavs, wlens, toks, tlens, pmasks = zip(*batch)
    max_w = max(wlens)
    max_t = max(tlens)
    B = len(batch)
    wav_pad = torch.zeros(B, max_w, dtype=torch.float32)
    tok_pad = torch.zeros(B, max_t, dtype=torch.long)
    for i in range(B):
        wav_pad[i, :wlens[i]] = wavs[i]
        tok_pad[i, :tlens[i]] = toks[i]
    return (
        wav_pad,
        torch.tensor(wlens, dtype=torch.long),
        tok_pad,
        torch.tensor(tlens, dtype=torch.long),
        torch.stack(pmasks, dim=0),
    )


def apply_multihot_prompt(asr_model, encoded: torch.Tensor, prompt_mask: torch.Tensor) -> torch.Tensor:
    """
    Replace scalar 1-hot prompt_index with continuous 128-dim Multi-Hot prompt_mask:
      encoded:     (B, D, T)
      prompt_mask: (B, num_prompts)
      returns:     (B, D, T)
    """
    out_dtype = encoded.dtype
    enc_t = encoded.transpose(1, 2)  # (B, T, D)
    B, T, _ = enc_t.shape
    pm = prompt_mask.to(device=enc_t.device, dtype=enc_t.dtype).unsqueeze(1).expand(B, T, -1)
    fused = asr_model.prompt_kernel(torch.cat([enc_t, pm], dim=-1)).to(out_dtype)
    return fused.transpose(1, 2)


@torch.no_grad()
def greedy_decode_sample(asr_model, wav_path: str, allowed_langs: List[str], prompt_dict: Dict[str, int], device) -> str:
    asr_model.eval()
    wav, sr = sf.read(wav_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = torch.cat([torch.zeros(int(sr * 0.15)), torch.from_numpy(wav), torch.zeros(int(sr * 0.25))])
    sig = wav.unsqueeze(0).to(device)
    sig_len = torch.tensor([len(wav)], dtype=torch.long, device=device)
    pmask = build_multihot_vector(allowed_langs, prompt_dict, int(asr_model.num_prompts)).unsqueeze(0).to(device)

    feats, feat_len = asr_model.preprocessor(input_signal=sig, length=sig_len)
    enc, enc_len = asr_model.encoder(audio_signal=feats, length=feat_len)
    enc = apply_multihot_prompt(asr_model, enc, pmask)

    # Simple greedy RNN-T decoding
    blank_id = len(asr_model.joint.vocabulary)
    T = int(enc_len[0].item())
    y = None
    states = None
    emitted = []
    for t in range(T):
        enc_t = enc[:, :, t:t+1]
        for _ in range(8):
            if y is None:
                pred_res = asr_model.decoder.predict(y=None, state=None, add_sos=True, batch_size=1)
            else:
                pred_res = asr_model.decoder.predict(
                    y=torch.tensor([[y]], dtype=torch.long, device=device),
                    state=states,
                    add_sos=False,
                    batch_size=1,
                )
            dec_out, states = pred_res[0], pred_res[-1]
            # dec_out is (B, D, 1) and enc_t is (B, D, 1); joint() expects (B, T, D) & (B, U, D)
            e_in = enc_t.transpose(1, 2) if enc_t.shape[1] == asr_model.encoder.d_model else enc_t
            d_in = dec_out.transpose(1, 2) if dec_out.shape[1] == asr_model.decoder.pred_hidden else dec_out
            logits = asr_model.joint.joint(e_in, d_in)
            tok = int(logits[0, 0, 0].argmax().item())
            if tok == blank_id:
                break
            emitted.append(tok)
            y = tok
    return asr_model.tokenizer.ids_to_text(emitted)


class MultiHotStreamingEncoder(nn.Module):
    """ONNX-exportable cache-aware FastConformer encoder with native 128-dim Multi-Hot prompt_mask."""

    def __init__(self, asr_model):
        super().__init__()
        self.encoder = asr_model.encoder
        self.prompt_kernel = asr_model.prompt_kernel
        self.num_prompts = int(asr_model.num_prompts)

    def forward(
        self,
        audio_signal,
        length,
        cache_last_channel,
        cache_last_time,
        cache_last_channel_len,
        prompt_mask,
    ):
        encoded, encoded_len, channel_next, time_next, channel_len_next = (
            self.encoder.forward_for_export(
                audio_signal=audio_signal,
                length=length,
                cache_last_channel=cache_last_channel,
                cache_last_time=cache_last_time,
                cache_last_channel_len=cache_last_channel_len,
            )
        )
        out_dtype = encoded.dtype
        encoded = encoded.transpose(1, 2)  # (B, T, D)
        batch_size, time_steps, _ = encoded.shape
        pm = prompt_mask.to(encoded.dtype).unsqueeze(1).expand(batch_size, time_steps, self.num_prompts)
        encoded = self.prompt_kernel(torch.cat([encoded, pm], dim=-1)).to(out_dtype)
        encoded = encoded.transpose(1, 2)  # (B, D, T)
        return encoded, encoded_len, channel_next, time_next, channel_len_next


def add_meta_data(filename: str, meta_data: Dict[str, str]):
    model = onnx.load(filename)
    while len(model.metadata_props):
        model.metadata_props.pop()
    for k, v in meta_data.items():
        m = model.metadata_props.add()
        m.key = k
        m.value = str(v)
    onnx.save(model, filename)


def export_multihot_onnx(asr_model, prompt_dict: Dict[str, int], out_dir: Path):
    print("\n==> Exporting modified Multi-Hot Nemotron 3.5 (320ms chunk) to ONNX INT8 ...", flush=True)
    asr_model = asr_model.cpu().float().eval()
    # Set exact 320ms chunk streaming config matching sherpa-onnx export_onnx.py
    asr_model.encoder.set_default_att_context_size([56, 3])

    scfg = asr_model.encoder.streaming_cfg
    pre_encode = scfg.pre_encode_cache_size[1] if isinstance(scfg.pre_encode_cache_size, list) else int(scfg.pre_encode_cache_size)
    chunk_sz = scfg.chunk_size[1] if isinstance(scfg.chunk_size, list) else int(scfg.chunk_size)
    window_size = chunk_sz + pre_encode
    chunk_shift = chunk_sz

    c_ch_d1 = len(asr_model.encoder.layers)
    c_ch_d2 = int(scfg.last_channel_cache_size)
    c_ch_d3 = int(asr_model.encoder.d_model)
    c_tm_d1 = len(asr_model.encoder.layers)
    c_tm_d2 = int(asr_model.encoder.d_model)
    c_tm_d3 = int(asr_model.encoder.conv_context_size[0])

    asr_model.set_export_config({"cache_support": True})

    feat_dim = int(asr_model.cfg.preprocessor.features)
    num_prompts = int(asr_model.num_prompts)

    enc_wrap = MultiHotStreamingEncoder(asr_model).eval()
    audio_signal = torch.zeros(1, feat_dim, window_size, dtype=torch.float32)
    length = torch.full((1,), window_size, dtype=torch.int64)
    c_ch = torch.zeros(1, c_ch_d1, c_ch_d2, c_ch_d3, dtype=torch.float32)
    c_tm = torch.zeros(1, c_tm_d1, c_tm_d2, c_tm_d3, dtype=torch.float32)
    c_len = torch.zeros(1, dtype=torch.int64)
    prompt_mask = torch.zeros(1, num_prompts, dtype=torch.float32)
    prompt_mask[0, prompt_dict.get("auto", 101)] = 1.0

    enc_fp32 = str(out_dir / "encoder.onnx")
    enc_int8 = str(out_dir / "encoder.int8.onnx")
    export_kwargs = {}
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(
        enc_wrap,
        (audio_signal, length, c_ch, c_tm, c_len, prompt_mask),
        enc_fp32,
        input_names=["audio_signal", "length", "cache_last_channel", "cache_last_time", "cache_last_channel_len", "prompt_mask"],
        output_names=["outputs", "encoded_lengths", "cache_last_channel_next", "cache_last_time_next", "cache_last_channel_next_len"],
        opset_version=13,
        dynamic_axes={
            "audio_signal": {0: "batch", 2: "time"},
            "length": {0: "batch"},
            "cache_last_channel": {0: "batch", 2: "cache_channel_time"},
            "cache_last_time": {0: "batch", 3: "cache_time_width"},
            "cache_last_channel_len": {0: "batch"},
            "prompt_mask": {0: "batch"},
            "outputs": {0: "batch", 2: "time"},
            "encoded_lengths": {0: "batch"},
            "cache_last_channel_next": {0: "batch", 2: "cache_channel_time"},
            "cache_last_time_next": {0: "batch", 3: "cache_time_width"},
            "cache_last_channel_next_len": {0: "batch"},
        },
        **export_kwargs,
    )

    # Export decoder & joiner via NeMo's built-in export
    dec_fp32 = str(out_dir / "decoder.onnx")
    join_fp32 = str(out_dir / "joiner.onnx")
    dec_int8 = str(out_dir / "decoder.int8.onnx")
    join_int8 = str(out_dir / "joiner.int8.onnx")

    asr_model.decoder.export(dec_fp32)
    asr_model.joint.export(join_fp32)

    # Quantize all 3 components to INT8
    for src, dst in [(enc_fp32, enc_int8), (dec_fp32, dec_int8), (join_fp32, join_int8)]:
        print(f"Quantizing {Path(src).name} -> {Path(dst).name} ...", flush=True)
        quantize_dynamic(src, dst, weight_type=QuantType.QUInt8)
        Path(src).unlink(missing_ok=True)
        for p in out_dir.glob("*.data"):
            p.unlink(missing_ok=True)

    norm_type = str(asr_model.cfg.preprocessor.normalize)
    if norm_type == "NA":
        norm_type = ""

    # Write sherpa-onnx metadata into encoder.int8.onnx
    meta = {
        "vocab_size": str(asr_model.decoder.vocab_size),
        "window_size": str(window_size),
        "chunk_size_ms": "320",
        "chunk_shift": str(chunk_shift),
        "normalize_type": norm_type,
        "pred_rnn_layers": str(asr_model.decoder.pred_rnn_layers),
        "pred_hidden": str(asr_model.decoder.pred_hidden),
        "subsampling_factor": str(asr_model.encoder.subsampling_factor),
        "feat_dim": str(feat_dim),
        "cache_last_channel_dim1": str(c_ch_d1),
        "cache_last_channel_dim2": str(c_ch_d2),
        "cache_last_channel_dim3": str(c_ch_d3),
        "cache_last_time_dim1": str(c_tm_d1),
        "cache_last_time_dim2": str(c_tm_d2),
        "cache_last_time_dim3": str(c_tm_d3),
        "model_type": "EncDecRNNTBPEModel",
        "version": "1",
        "model_author": "nvidia+multihot-allowlist",
        "prompt_dictionary": json.dumps(prompt_dict),
        "auto_prompt_id": str(prompt_dict.get("auto", 101)),
        "num_prompts": str(num_prompts),
        "prompt_mode": "multihot",
    }
    add_meta_data(enc_int8, meta)

    # Save tokens.txt
    with open(out_dir / "tokens.txt", "w", encoding="utf-8") as f:
        for i, s in enumerate(asr_model.joint.vocabulary):
            f.write(f"{s} {i}\n")
        f.write(f"<blk> {len(asr_model.joint.vocabulary)}\n")

    print("==> Export complete! Files:", [p.name for p in out_dir.iterdir()], flush=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    print("Loading nvidia/nemotron-3.5-asr-streaming-0.6b ...", flush=True)
    asr_model = nemo_asr.models.ASRModel.from_pretrained("nvidia/nemotron-3.5-asr-streaming-0.6b")
    asr_model = asr_model.to(device)

    prompt_dict = normalize_prompt_dict(asr_model)
    num_prompts = int(asr_model.num_prompts)
    print(f"Loaded! num_prompts={num_prompts}, vocab={len(asr_model.joint.vocabulary)}", flush=True)

    # Freeze lower encoder layers (0..19) to preserve 40-lang acoustics;
    # train prompt_kernel + upper encoder layers (20..23) + decoder + joint!
    for p in asr_model.parameters():
        p.requires_grad = False
    for p in asr_model.prompt_kernel.parameters():
        p.requires_grad = True
    for p in asr_model.decoder.parameters():
        p.requires_grad = True
    for p in asr_model.joint.parameters():
        p.requires_grad = True
    for layer_idx in range(max(0, len(asr_model.encoder.layers) - 4), len(asr_model.encoder.layers)):
        for p in asr_model.encoder.layers[layer_idx].parameters():
            p.requires_grad = True

    trainable = sum(p.numel() for p in asr_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in asr_model.parameters())
    print(f"Trainable params: {trainable/1e6:.1f}M / {total/1e6:.1f}M ({100*trainable/total:.1f}%)", flush=True)

    train_ds = MultiHotAsrDataset(DATA_ROOT / "train_manifest.jsonl", asr_model.tokenizer, prompt_dict, num_prompts)
    val_ds = MultiHotAsrDataset(DATA_ROOT / "val_manifest.jsonl", asr_model.tokenizer, prompt_dict, num_prompts)
    print(f"Dataset: train={len(train_ds)}, val={len(val_ds)}", flush=True)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0
    batch_size = 4 if vram_gb < 20 else 12
    grad_accum = 2 if vram_gb < 20 else 1
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0, drop_last=True)

    optimizer = torch.optim.AdamW([
        {"params": asr_model.prompt_kernel.parameters(), "lr": 5e-4},
        {"params": [p for n, p in asr_model.named_parameters() if p.requires_grad and not n.startswith("prompt_kernel")], "lr": 1e-4},
    ], weight_decay=1e-4)

    epochs = 2 if vram_gb < 20 else 3
    total_steps = max(1, (epochs * len(train_loader)) // grad_accum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=5e-6)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=(amp_dtype == torch.float16))
    print(f"Training config: vram={vram_gb:.1f}GB, batch_size={batch_size}, grad_accum={grad_accum}, epochs={epochs}, steps/ep={len(train_loader)}", flush=True)

    # Probe clips to watch live phonetic switching every epoch!
    moshi_wav = str(DATA_ROOT / "wavs/h_moshi_hello_v0.wav")
    camera_wav = str(DATA_ROOT / "wavs/h_camera_ja_v0.wav")
    cs_wav = str(DATA_ROOT / "wavs/cs_00_v0.wav")

    for ep in range(1, epochs + 1):
        asr_model.train()
        asr_model.preprocessor.eval()
        running_loss = 0.0
        steps = 0
        optimizer.zero_grad(set_to_none=True)
        for b_idx, (wavs, wlens, toks, tlens, pmasks) in enumerate(train_loader, 1):
            wavs, wlens = wavs.to(device), wlens.to(device)
            toks, tlens = toks.to(device), tlens.to(device)
            pmasks = pmasks.to(device)

            with torch.cuda.amp.autocast(dtype=amp_dtype):
                with torch.no_grad():
                    feats, feat_len = asr_model.preprocessor(input_signal=wavs, length=wlens)
                enc, enc_len = asr_model.encoder(audio_signal=feats, length=feat_len)
                enc = apply_multihot_prompt(asr_model, enc, pmasks)
                dec, dec_len, _ = asr_model.decoder(targets=toks, target_length=tlens)
                if getattr(asr_model.joint, "fuse_loss_wer", False):
                    j_res = asr_model.joint(
                        encoder_outputs=enc,
                        decoder_outputs=dec,
                        encoder_lengths=enc_len,
                        transcripts=toks,
                        transcript_lengths=tlens,
                        compute_wer=False,
                    )
                    loss = j_res[0] if isinstance(j_res, tuple) else j_res
                else:
                    joint_out = asr_model.joint(encoder_outputs=enc, decoder_outputs=dec)
                    loss = asr_model.loss(
                        log_probs=joint_out,
                        targets=toks,
                        input_lengths=enc_len,
                        target_lengths=tlens,
                    )
                loss = loss / grad_accum

            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                running_loss += float(loss.item()) * grad_accum
                steps += 1
                if b_idx % grad_accum == 0 or b_idx == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(asr_model.parameters(), 2.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
            if b_idx % 50 == 0:
                print(f"  [Ep {ep} step {b_idx}/{len(train_loader)}] avg_loss={running_loss/max(1,steps):.4f}", flush=True)

        avg_loss = running_loss / max(1, steps)
        print(f"\n=== Epoch {ep}/{epochs} | train_loss={avg_loss:.4f} ===", flush=True)
        for label, wp, al in [
            ("moshi [only ja]", moshi_wav, ["ja-JP"]),
            ("moshi [only en]", moshi_wav, ["en-US"]),
            ("moshi [only zh]", moshi_wav, ["zh-CN"]),
            ("moshi [en+fr+de]", moshi_wav, ["en-US", "fr-FR", "de-DE"]),
            ("camera_ja [only en]", camera_wav, ["en-US"]),
            ("camera_ja [only ja]", camera_wav, ["ja-JP"]),
            ("camera_ja [only zh]", camera_wav, ["zh-CN"]),
            ("cs_ja_en [ja+en]", cs_wav, ["ja-JP", "en-US"]),
        ]:
            try:
                hyp = greedy_decode_sample(asr_model, wp, al, prompt_dict, device)
            except Exception as e:
                hyp = f"[probe err: {e}]"
            print(f"  PROBE {label:20s} -> {hyp}", flush=True)

    # Free optimizer state before CPU ONNX export
    del optimizer, scheduler, scaler
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    export_multihot_onnx(asr_model, prompt_dict, OUT_DIR)


if __name__ == "__main__":
    main()
