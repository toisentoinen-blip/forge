"""Prepare and optionally run a separate Krea 2-capable Forge Neo installation.

No model weights are downloaded or copied by this tool. Run with Python 3.13
for --launch. The default action only prepares the separate upstream checkout.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys


NEO_URL = "https://github.com/Haoming02/sd-webui-forge-classic.git"
NEO_TAG = "2.34"
NEO_SHA = "e943d2fcf2b58b556ec19053f2d77084131f7eb6"
CHECKPOINT = "lustify-v10-krea-turbo-Q4_0.gguf"
TORCH_INDEX = "https://download.pytorch.org/whl/cu126"
TORCH_PACKAGES = ("torch==2.10.0+cu126", "torchvision==0.25.0+cu126")
CUDA_TEST = """
import torch
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, flush=True)
if not torch.__version__.endswith("+cu126") or torch.version.cuda != "12.6":
    raise RuntimeError("Expected the CUDA 12.6 PyTorch build.")
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available. Check the NVIDIA driver.")
print("GPU:", torch.cuda.get_device_name(0),
      "capability:", torch.cuda.get_device_capability(0), flush=True)
# is_available() alone does not detect missing GPU kernels.
x = torch.ones(32, device="cuda", dtype=torch.float16)
assert x.sum().item() == 32
torch.cuda.synchronize()
print("CUDA FP16 smoke test passed.", flush=True)
"""


def validate_paths(source, destination):
    source, destination = source.resolve(), destination.resolve()
    # Do not let a mistaken destination reuse or nest inside the old install.
    if (source == destination or source in destination.parents
            or destination in source.parents):
        raise ValueError("Source and destination must be separate directories.")
    model = source / "models" / "Stable-diffusion" / CHECKPOINT
    if not model.is_file():
        raise FileNotFoundError(f"Existing checkpoint not found: {model}")
    with model.open("rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{model} does not have a GGUF header.")
    return source, destination


def git_output(destination, *args):
    return subprocess.check_output(
        ["git", "-C", str(destination), *args], text=True
    ).strip()


def prepare_checkout(destination):
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", NEO_TAG,
             NEO_URL, str(destination)], check=True
        )
    else:
        if not (destination / ".git").is_dir():
            raise ValueError(f"Destination is not a standalone Git clone: {destination}")
    if git_output(destination, "remote", "get-url", "origin") != NEO_URL:
        raise ValueError("Destination has an unexpected Git origin; refusing to reuse it.")
    if git_output(destination, "rev-parse", "HEAD") != NEO_SHA:
        raise ValueError(
            f"Destination is not the verified Neo {NEO_TAG} revision. "
            "Choose a fresh destination; existing files were not reset."
        )
    if git_output(destination, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Neo has tracked local modifications; refusing to launch it.")
    if not (destination / "backend" / "diffusion_engine" / "krea.py").is_file():
        raise ValueError("Krea 2 engine is missing from this checkout.")


def launch_neo(source, destination):
    if sys.version_info[:2] != (3, 13):
        raise ValueError("For --launch, run this script using Python 3.13 (e.g. py -3.13).")
    venv = destination / "venv"
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if venv.exists() and not python.is_file():
        raise ValueError("An incomplete Neo virtual environment exists; inspect it first.")
    # Do not bootstrap or launch through a venv symlink/junction pointing at
    # another existing install. On Unix, venv bin/python normally is a symlink.
    if venv.resolve() != venv:
        raise ValueError("Neo venv must reside inside the separate destination.")
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "COMMANDLINE_ARGS"):
        env.pop(key, None)
    env["TORCH_INDEX_URL"] = TORCH_INDEX
    env["TORCH_COMMAND"] = "pip install " + " ".join(TORCH_PACKAGES) + " --index-url " + TORCH_INDEX
    if not venv.exists():
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True, env=env)
    # This is a dedicated environment, not the original Forge's Python.
    subprocess.run(
        [str(python), "-m", "pip", "install", *TORCH_PACKAGES,
         "--index-url", TORCH_INDEX], check=True, env=env
    )
    subprocess.run([str(python), "-c", CUDA_TEST], check=True, env=env)
    # Use the old model directories without copying multi-GB weights.
    # Upstream sets up its dependencies and separate config/output directories.
    subprocess.run(
        [str(python), "launch.py", "--forge-ref-a1111-home", str(source),
         "--port", "7861", "--lowvram"],
        cwd=destination, check=True, env=env
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Existing Forge webui directory")
    parser.add_argument("--destination", type=Path, required=True, help="Separate Neo directory")
    parser.add_argument("--launch", action="store_true", help="Install dedicated dependencies, test CUDA and launch Neo")
    args = parser.parse_args(argv)
    try:
        if args.launch and sys.version_info[:2] != (3, 13):
            raise ValueError("For --launch use Python 3.13 (e.g. py -3.13).")
        source, destination = validate_paths(args.source, args.destination)
        prepare_checkout(destination)
        print(f"Forge Neo {NEO_TAG} checkout verified: {destination}", flush=True)
        print(f"Existing models: {source / 'models'}", flush=True)
        if args.launch:
            launch_neo(source, destination)
        else:
            print("No dependencies installed. Re-run with Python 3.13 and --launch when ready.")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Krea 2 setup stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
