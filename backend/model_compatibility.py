"""Model detection diagnostics for the legacy Forge backend (no torch dependency)."""
import os


class UnsupportedModelArchitecture(ValueError):
    """The checkpoint cannot be handled by this model engine."""


# Match the tensor signature used by Forge Neo's Krea2 detector, not a filename.
# Include the first projection so an unrelated file containing one key is not
# classified as Krea2. Both original and prefixed diffusion-only files exist.
_KREA2_SIGNATURE = ("txtfusion.projector.weight", "first.weight")
_PREFIXES = ("", "model.diffusion_model.", "diffusion_model.")
_NEO_DOC = "https://github.com/Haoming02/sd-webui-forge-classic/tree/neo"


def ensure_supported_architecture(tensor_names, checkpoint):
    names = set(tensor_names)
    if any(all(prefix + key in names for key in _KREA2_SIGNATURE)
           for prefix in _PREFIXES):
        raise UnsupportedModelArchitecture(
            f"{os.path.basename(checkpoint)}: Krea 2 model detected. "
            "This legacy Forge engine does not implement Krea 2 (GGUF or "
            "safetensors). Use the Krea 2-capable Forge Neo with the matching "
            "Qwen3-VL 4B text encoder and VAE. See docs/krea2-neo.md or "
            f"{_NEO_DOC}. Renaming the file cannot add architecture support."
        )


def guess_supported_model(state_dict, checkpoint, guess_model):
    ensure_supported_architecture(state_dict, checkpoint)
    try:
        guess = guess_model(state_dict)
    except AttributeError as exc:
        # The pinned huggingface_guess helper assigns unet_key_prefix to
        # None when the architecture cannot be matched. Do not mask unrelated
        # AttributeErrors (for example bugs in shape handling).
        # Attribute assignment on None does not always populate .name.
        unknown_config = (exc.obj is None and (
            exc.name == "unet_key_prefix"
            or str(exc) == "'NoneType' object has no attribute 'unet_key_prefix'"
        ))
        if not unknown_config:
            raise
        raise UnsupportedModelArchitecture(
            f"{os.path.basename(checkpoint)}: Failed to recognize model type! "
            "The checkpoint architecture may be unsupported, or the file may "
            "contain only a text encoder, VAE or LoRA. Check the original model "
            "requirements and select the diffusion checkpoint."
        ) from exc
    if guess is None:
        raise UnsupportedModelArchitecture(
            f"{os.path.basename(checkpoint)}: Failed to recognize model type! "
            "No supported diffusion architecture was detected."
        )
    return guess
