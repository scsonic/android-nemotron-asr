import subprocess, sys

# First verify dataset counts
with open("/content/multihot_data/train_manifest.jsonl") as f:
    n_train = sum(1 for _ in f)
with open("/content/multihot_data/val_manifest.jsonl") as f:
    n_val = sum(1 for _ in f)
print(f"Dataset ready: train={n_train}, val={n_val}", flush=True)

# Run training + INT8 ONNX export, streaming stdout/stderr live
proc = subprocess.Popen(
    [sys.executable, "-u", "/content/train_nemotron_multihot.py"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
with open("/content/train.log", "w", encoding="utf-8") as logf:
    for line in proc.stdout:
        logf.write(line)
        logf.flush()
        # Filter noisy NeMo/ONNX info spam, keep all our progress & probe lines
        if any(k in line for k in [
            "Using device", "Loading ", "Loaded!", "Trainable params", "Dataset:",
            "Training config:", "[Ep ", "=== Epoch", "PROBE ", "==> Exporting",
            "Quantizing ", "==> Export complete", "Error", "Exception",
            "Traceback", "RuntimeError", "OutOfMemory"
        ]):
            print(line, end="", flush=True)
rc = proc.wait()
print(f"\nTRAIN_EXIT_CODE={rc}", flush=True)
if rc != 0:
    print("=== LAST 40 LINES OF /content/train.log ===", flush=True)
    with open("/content/train.log") as f:
        lines = f.readlines()
    print("".join(lines[-40:]), flush=True)
    raise RuntimeError(f"Training failed with exit code {rc}")
