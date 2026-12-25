"""CPU-only regression tests; no PyTorch/model weights are required."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from backend.model_compatibility import (
    UnsupportedModelArchitecture, ensure_supported_architecture,
    guess_supported_model,
)


ROOT = Path(__file__).resolve().parents[1]
KREA_KEYS = ("txtfusion.projector.weight", "first.weight")


def extracted_function(file, name, globals_dict):
    """Run the exact loader function without importing GPU-heavy dependencies."""
    tree = ast.parse((ROOT / file).read_text(encoding="utf-8"))
    function = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == name)
    function.decorator_list = []
    code = compile(ast.Module(body=[function], type_ignores=[]), str(file), "exec")
    exec(code, globals_dict)
    return globals_dict[name]


class ModelCompatibilityTests(unittest.TestCase):
    def test_krea2_signatures(self):
        for prefix in ("", "model.diffusion_model.", "diffusion_model."):
            with self.subTest(prefix=prefix):
                with self.assertRaisesRegex(UnsupportedModelArchitecture, "Krea 2 model detected"):
                    ensure_supported_architecture(
                        (prefix + k for k in KREA_KEYS), "renamed.Q4_0.gguf"
                    )

    def test_no_false_positive_by_filename_or_single_key(self):
        for keys in (("double_blocks.0.img_attn.qkv.weight",),
                     ("txtfusion.projector.weight",),
                     ("first.weight",)):
            with self.subTest(keys=keys):
                ensure_supported_architecture(keys, "lustify-v10-krea-turbo-Q4_0.gguf")

    def test_krea2_avoids_guessing(self):
        guess = Mock()
        with self.assertRaises(UnsupportedModelArchitecture):
            guess_supported_model(dict.fromkeys(KREA_KEYS), "model.gguf", guess)
        guess.assert_not_called()

    def test_existing_sd_and_flux_models_pass_through(self):
        for key in ("model.diffusion_model.input_blocks.0.0.weight",
                    "model.diffusion_model.double_blocks.0.img_attn.qkv.weight"):
            with self.subTest(key=key):
                state_dict = {key: object()}
                expected = object()
                guess = Mock(return_value=expected)
                self.assertIs(guess_supported_model(state_dict, "model.gguf", guess), expected)
                guess.assert_called_once_with(state_dict)

    def test_original_recognition_crash_becomes_actionable_error(self):
        def old_guess(_):
            result = None
            result.unet_key_prefix = ["model.diffusion_model."]
        with self.assertRaisesRegex(UnsupportedModelArchitecture, "Failed to recognize model type") as cm:
            guess_supported_model({}, "unknown.gguf", old_guess)
        self.assertIsInstance(cm.exception.__cause__, AttributeError)

    def test_none_return_is_handled(self):
        with self.assertRaises(UnsupportedModelArchitecture):
            guess_supported_model({}, "unknown.gguf", lambda _: None)

    def test_unrelated_attribute_error_is_not_swallowed(self):
        def broken_guess(_):
            return None.shape
        with self.assertRaisesRegex(AttributeError, "shape"):
            guess_supported_model({}, "broken.gguf", broken_guess)

    def test_unrelated_runtime_error_is_not_swallowed(self):
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            guess_supported_model({}, "huge.gguf", Mock(side_effect=RuntimeError("out of memory")))

    def make_gguf_loader(self, keys):
        tensors = [SimpleNamespace(name=name) for name in keys]
        reader = Mock(return_value=SimpleNamespace(tensors=tensors))
        parameter = Mock(side_effect=lambda tensor: ("wrapped", tensor.name))
        function = extracted_function("backend/utils.py", "load_torch_file", {
            "torch": SimpleNamespace(device=lambda _: SimpleNamespace(type="cpu")),
            "gguf": SimpleNamespace(GGUFReader=reader),
            "ParameterGGUF": parameter,
            "ensure_supported_architecture": ensure_supported_architecture,
        })
        return function, reader, parameter

    def test_gguf_rejected_before_weights_are_wrapped(self):
        loader, reader, parameter = self.make_gguf_loader(KREA_KEYS)
        with self.assertRaisesRegex(UnsupportedModelArchitecture, "Krea 2"):
            loader("lustify-v10-krea-turbo-Q4_0.gguf", check_architecture=True)
        reader.assert_called_once()
        parameter.assert_not_called()

    def test_compatible_gguf_loading_unchanged(self):
        keys = ["double_blocks.0.img_attn.qkv.weight", "img_in.weight"]
        loader, _, parameter = self.make_gguf_loader(keys)
        self.assertEqual(loader("flux.gguf", check_architecture=True),
                         {k: ("wrapped", k) for k in keys})
        self.assertEqual(parameter.call_count, len(keys))

    def test_other_gguf_loading_is_not_changed_by_default(self):
        loader, _, parameter = self.make_gguf_loader(KREA_KEYS)
        self.assertEqual(len(loader("module.gguf")), 2)
        self.assertEqual(parameter.call_count, 2)

    def test_safetensors_prefixed_krea2_rejected_before_guessing(self):
        raw = dict.fromkeys("diffusion_model." + k for k in KREA_KEYS)
        function = extracted_function("backend/utils.py", "load_torch_file", {
            "torch": SimpleNamespace(device=lambda _: SimpleNamespace(type="cpu")),
            "safetensors": SimpleNamespace(torch=SimpleNamespace(load_file=Mock(return_value=raw))),
            "ensure_supported_architecture": ensure_supported_architecture,
        })
        with self.assertRaisesRegex(UnsupportedModelArchitecture, "Krea 2"):
            function("krea.safetensors", check_architecture=True)

    def test_split_calls_preflight(self):
        loader = Mock(side_effect=UnsupportedModelArchitecture("Krea 2"))
        split = extracted_function("backend/loader.py", "split_state_dict", {"load_torch_file": loader})
        with self.assertRaisesRegex(UnsupportedModelArchitecture, "Krea 2"):
            split("model.gguf")
        loader.assert_called_once_with("model.gguf", check_architecture=True)

    def test_forge_loader_preserves_original_failure(self):
        for error in (UnsupportedModelArchitecture("Krea 2"),
                      FileNotFoundError("missing file"), RuntimeError("CUDA out of memory")):
            with self.subTest(error=error):
                function = extracted_function("backend/loader.py", "forge_loader", {
                    "split_state_dict": Mock(side_effect=error),
                })
                with self.assertRaises(type(error)) as cm:
                    function("model.gguf")
                self.assertIs(cm.exception, error)


if __name__ == "__main__":
    unittest.main()
