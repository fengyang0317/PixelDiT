import unittest
from pathlib import Path

import torch
import yaml

from pixdit_core.pixeldit_c2i import LocalPiTBlock, PixDiT


class LocalPiTBlockTests(unittest.TestCase):
    def _run_block(self, post_modulation: bool):
        block = LocalPiTBlock(
            pixel_hidden_size=16,
            patch_hidden_size=32,
            patch_size=4,
            num_heads=2,
            adaln_post_modulation=post_modulation,
        )
        seen = []
        handle = block.attn.register_forward_pre_hook(
            lambda _module, inputs, kwargs: seen.append(
                (tuple(inputs[0].shape), tuple(inputs[1].shape), kwargs.get("mask"))
            ),
            with_kwargs=True,
        )
        x = torch.randn(6, 16, 16, requires_grad=True)
        s_cond = torch.randn(6, 32, requires_grad=True)
        output = block(x, s_cond)
        handle.remove()

        self.assertEqual(output.shape, x.shape)
        self.assertEqual(seen, [((6, 16, 16), (16, 4), None)])
        self.assertTrue(torch.isfinite(output).all())

        output.square().mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(s_cond.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(s_cond.grad).all())

        state_keys = block.state_dict().keys()
        self.assertFalse(any("compress_to_attn" in key for key in state_keys))
        self.assertFalse(any("expand_from_attn" in key for key in state_keys))

    def test_pre_modulation_local_attention(self):
        self._run_block(post_modulation=False)

    def test_post_modulation_local_attention(self):
        self._run_block(post_modulation=True)

    def test_constructor_rejects_invalid_layouts(self):
        with self.assertRaisesRegex(ValueError, "patch_size must be positive"):
            LocalPiTBlock(16, 32, patch_size=0, num_heads=2)
        with self.assertRaisesRegex(ValueError, "divisible by pixel_num_heads"):
            LocalPiTBlock(16, 32, patch_size=4, num_heads=3)
        with self.assertRaisesRegex(ValueError, "head_dim must be divisible by 4"):
            LocalPiTBlock(16, 32, patch_size=4, num_heads=8)

    def test_forward_rejects_misaligned_shapes(self):
        block = LocalPiTBlock(16, 32, patch_size=4, num_heads=2)
        with self.assertRaisesRegex(ValueError, r"shape \[BL, P2, C\]"):
            block(torch.randn(6, 16), torch.randn(6, 32))
        with self.assertRaisesRegex(ValueError, "expected pixel_dim=16"):
            block(torch.randn(6, 16, 8), torch.randn(6, 32))
        with self.assertRaisesRegex(ValueError, "expected P2=16"):
            block(torch.randn(6, 15, 16), torch.randn(6, 32))
        with self.assertRaisesRegex(ValueError, "expected s_cond shape"):
            block(torch.randn(6, 16, 16), torch.randn(5, 32))


class HybridPixDiTTests(unittest.TestCase):
    @staticmethod
    def _small_model(pixel_depth=2):
        return PixDiT(
            in_channels=3,
            num_groups=2,
            hidden_size=16,
            pixel_hidden_size=16,
            pixel_num_heads=2,
            patch_depth=1,
            pixel_depth=pixel_depth,
            patch_size=4,
            num_classes=10,
        )

    def test_parallel_stacks_have_equal_depth_and_fuse_residuals_before_final_layer(self):
        model = self._small_model(pixel_depth=2).eval()
        compact_attention_shapes = []
        local_attention_shapes = []
        embedded = []
        compact_inputs = []
        local_inputs = []
        compact_outputs = []
        local_outputs = []
        final_inputs = []

        handles = [
            model.pixel_embedder.register_forward_hook(
                lambda _module, _inputs, output: embedded.append(output.detach().clone())
            ),
            model.pixel_blocks[0].register_forward_pre_hook(
                lambda _module, inputs: compact_inputs.append(inputs[0].detach().clone())
            ),
            model.local_pixel_blocks[0].register_forward_pre_hook(
                lambda _module, inputs: local_inputs.append(inputs[0].detach().clone())
            ),
            model.pixel_blocks[-1].register_forward_hook(
                lambda _module, _inputs, output: compact_outputs.append(output.detach().clone())
            ),
            model.local_pixel_blocks[-1].register_forward_hook(
                lambda _module, _inputs, output: local_outputs.append(output.detach().clone())
            ),
            model.final_layer.register_forward_pre_hook(
                lambda _module, inputs: final_inputs.append(inputs[0].detach().clone())
            ),
        ]
        for block in model.pixel_blocks:
            handles.append(
                block.attn.register_forward_pre_hook(
                    lambda _module, inputs: compact_attention_shapes.append(tuple(inputs[0].shape))
                )
            )
        for block in model.local_pixel_blocks:
            handles.append(
                block.attn.register_forward_pre_hook(
                    lambda _module, inputs: local_attention_shapes.append(tuple(inputs[0].shape))
                )
            )

        with torch.no_grad():
            output = model(
                torch.randn(1, 3, 8, 12),
                torch.tensor([0.5]),
                torch.tensor([1]),
            )
        for handle in handles:
            handle.remove()

        self.assertEqual(len(model.pixel_blocks), 2)
        self.assertEqual(len(model.local_pixel_blocks), 2)
        self.assertEqual(output.shape, (1, 3, 8, 12))
        self.assertEqual(compact_attention_shapes, [(1, 6, 16), (1, 6, 16)])
        self.assertEqual(local_attention_shapes, [(6, 16, 16), (6, 16, 16)])
        torch.testing.assert_close(compact_inputs[0], embedded[0])
        torch.testing.assert_close(local_inputs[0], embedded[0])
        torch.testing.assert_close(
            final_inputs[0], compact_outputs[0] + local_outputs[0] - embedded[0]
        )

        state_keys = model.state_dict().keys()
        self.assertTrue(any(key.startswith("pixel_blocks.0.compress_to_attn") for key in state_keys))
        self.assertTrue(any(key.startswith("local_pixel_blocks.0.attn") for key in state_keys))

    def test_gradients_reach_both_pixel_branches(self):
        torch.manual_seed(0)
        model = self._small_model(pixel_depth=2)
        with torch.no_grad():
            torch.nn.init.normal_(model.final_layer.linear.weight, std=0.1)
            for block in list(model.pixel_blocks) + list(model.local_pixel_blocks):
                block.adaLN_modulation[0].bias.fill_(0.1)

        output = model(
            torch.randn(1, 3, 8, 8),
            torch.tensor([0.5]),
            torch.tensor([1]),
        )
        output.square().mean().backward()

        for blocks in (model.pixel_blocks, model.local_pixel_blocks):
            for block in blocks:
                grad = block.attn.qkv.weight.grad
                self.assertIsNotNone(grad)
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().sum().item(), 0.0)


class C2IConfigTests(unittest.TestCase):
    def test_tracked_configs_construct_hybrid_model_on_meta_device(self):
        root = Path(__file__).resolve().parents[1]
        config_names = (
            "pix256_xl.yaml",
            "pix256_xl_pit_post_modulation.yaml",
            "pix512_xl.yaml",
            "pix512_xl_pit_post_modulation.yaml",
        )
        for config_name in config_names:
            with self.subTest(config=config_name):
                with (root / "c2i" / "configs" / config_name).open() as config_file:
                    config = yaml.safe_load(config_file)
                init_args = config["model"]["denoiser"]["init_args"]
                self.assertEqual(init_args["pixel_num_heads"], 2)
                with torch.device("meta"):
                    model = PixDiT(**init_args)
                self.assertEqual(len(model.pixel_blocks), init_args["pixel_depth"])
                self.assertEqual(len(model.local_pixel_blocks), init_args["pixel_depth"])


if __name__ == "__main__":
    unittest.main()
