import subprocess, sys

def sh(cmd):
    print("$", cmd, flush=True)
    r = subprocess.run(cmd, shell=True)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {cmd}")

sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
sh("pip install -q edge-tts pykakasi pypinyin soundfile onnx onnxruntime 'nemo_toolkit[asr]'")
sh("python3 /content/build_dataset.py")
