# Lustify v10 / Krea 2 GGUF

## What broke

The original error in `huggingface_guess.guess()` assigns
`unet_key_prefix` to `None` after architecture detection fails. This
checkout pins an older huggingface_guess and supports SD 1.x/2.x, SDXL,
SD3.5, FLUX.1 and Chroma, but has no Krea 2 diffusion engine. Krea 2 is
not FLUX.1 Krea. The `Q4_0` quantization itself is supported here for
compatible architectures; merely changing the extension or quantization
cannot turn this model into a supported architecture.

This branch detects the Krea 2 tensor signature before copying GGUF
weights into RAM, preserves the real loading exceptions, and points to
the separate Neo route. It does **not** implement Krea 2 inference in the
legacy engine.

## Try the actual Krea 2 engine (Windows)

This is an isolated evaluation installation, not an upgrade of the
existing working Forge. Requires Git, Python 3.13, an appropriate NVIDIA
driver and enough RAM/disk. Close the other Forge instance before
generating to avoid competing for GPU memory. The script pins the
published upstream [Neo 2.34 release](https://github.com/Haoming02/sd-webui-forge-classic/releases/tag/2.34)
and checks its exact commit and origin. It uses port 7861 and references
your existing model directories instead of copying checkpoint files.

From this fix branch's repository root, first prepare the checkout:

```powershell
py -3.13 tools\krea2_neo.py --source "P:\ForgeUI\webui" --destination "P:\ForgeNeo-Krea2"
```

This does not install dependencies or launch anything. When ready
(it may download several GB of software dependencies), run:

```powershell
py -3.13 tools\krea2_neo.py --source "P:\ForgeUI\webui" --destination "P:\ForgeNeo-Krea2" --launch
```

It creates a dedicated virtual environment in the new directory, installs
the older CUDA 12.6 PyTorch pair recommended in the upstream [Older
PyTorch instructions](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Extra-Installations#older-pytorch),
runs a real FP16 CUDA kernel test, then lets the upstream launcher set
up its own dependencies. CUDA 13 wheels cannot be used on Maxwell GPUs
such as the GTX 960. The test only checks the initial GPU runtime,
not that the complete Krea 2 engine works with an older PyTorch.
If installation or the CUDA test fails, stop and inspect the console;
do not skip the CUDA check.

Open http://127.0.0.1:7861 after startup. Select the existing
`lustify-v10-krea-turbo-Q4_0.gguf` in the checkpoint selector. A
diffusion-only Krea 2 checkpoint also needs the Krea-compatible
Qwen3-VL 4B text encoder and VAE. See the upstream
[models list](https://github.com/Haoming02/sd-webui-forge-classic/wiki/Download-Models)
(Krea2 row) for the corresponding modules and their locations:
`models/text_encoder` and `models/VAE`. Select them in the Neo modules
selector. The setup script only references files and does not download
model weights or overwrite the legacy installation. Third-party GGUF
exports are not guaranteed compatible with Neo.

Start with a small text-to-image test, batch size 1, no Hires fix,
LoRAs or extra extensions. Low-VRAM mode is enabled. GTX 960 has only
4 GB VRAM and a 16 GB RAM system may still be unable to run this 12B DiT
plus the 4B encoder and VAE even with quantization/offloading.
A successful CUDA test is not a successful image-generation test.
Use smaller supported SD 1.5 models if this system cannot run Krea 2.

## Rollback

Close Neo. Keep using the original `P:\ForgeUI\webui` installation
unchanged. The new `P:\ForgeNeo-Krea2` directory can be removed separately
after saving any new outputs you want to keep. Do not remove your old
model directories.

## Automated checks

```console
python -m unittest discover -s tests -v
```

These CPU-only tests check tensor-signature rejection, the actual legacy
GGUF loader's preflight ordering, unchanged supported-model guessing,
error propagation, isolated checkout safety and mocked CUDA/launch
ordering. They do not download or run the real Lustify model or install
Neo. Full validation requires the model, modules, Windows and the GPU.
