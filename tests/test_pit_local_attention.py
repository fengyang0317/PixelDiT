import unittest

import torch

from pixdit_core.pixeldit_c2i import PiTBlock, PixDiT
from pixdit_core.pixeldit_t2i import PixDiT_T2I


class PiTBlockLocalAttentionTests(unittest.TestCase):
    def _run_block(self, post_modulation: bool):
        block = PiTBlock(
            pixel_hidden_size=16,
            patch_hidden_size=32,
            patch_size=4,
            num_heads=2,
            adaln_post_modulation=post_modulation,
        )
        seen = []
        handle = block.attn.register_forward_pre_hook(
            lambda _module, inputs: seen.append((tuple(inputs[0].shape), tuple(inputs[1].shape)))
        )
        x = torch.randn(6, 16, 16, requires_grad=True)
        s_cond = torch.randn(6, 32, requires_grad=True)
        output = block(x, s_cond)
        handle.remove()

        self.assertEqual(output.shape, x.shape)
        self.assertEqual(seen, [((6, 16, 16), (16, 4))])
        self.assertTrue(torch.isfinite(output).all())

        output.square().mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(s_cond.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(s_cond.grad).all())

        state_keys = block.state_dict().keys()
        self.assertFalse(any("compress_to_attn" in key for key in state_keys))
        self.assertFalse(any("expand_from_attn" in key for key in state_keys))

    def test_pre_modulation_uses_local_attention(self):
        self._run_block(post_modulation=False)

    def test_post_modulation_uses_local_attention(self):
        self._run_block(post_modulation=True)

    def test_constructor_rejects_invalid_head_layouts(self):
        with self.assertRaisesRegex(ValueError, "divisible by pixel_num_heads"):
            PiTBlock(16, 32, patch_size=4, num_heads=3)
        with self.assertRaisesRegex(ValueError, "head_dim must be divisible by 4"):
            PiTBlock(16, 32, patch_size=4, num_heads=8)

    def test_forward_rejects_misaligned_shapes(self):
        block = PiTBlock(16, 32, patch_size=4, num_heads=2)
        with self.assertRaisesRegex(ValueError, "expected P2=16"):
            block(torch.randn(6, 15, 16), torch.randn(6, 32))
        with self.assertRaisesRegex(ValueError, "expected s_cond shape"):
            block(torch.randn(6, 16, 16), torch.randn(5, 32))


class LocalAttentionModelSmokeTests(unittest.TestCase):
    @staticmethod
    def _capture_attention_shape(model):
        seen = []
        handle = model.pixel_blocks[0].attn.register_forward_pre_hook(
            lambda _module, inputs: seen.append(tuple(inputs[0].shape))
        )
        return seen, handle

    def test_c2i_non_square_image_keeps_patch_local_windows(self):
        model = PixDiT(
            in_channels=3,
            num_groups=4,
            hidden_size=16,
            pixel_hidden_size=16,
            pixel_num_heads=2,
            patch_depth=1,
            pixel_depth=1,
            patch_size=4,
            num_classes=10,
        ).eval()
        seen, handle = self._capture_attention_shape(model)
        with torch.no_grad():
            output = model(
                torch.randn(1, 3, 8, 12),
                torch.tensor([0.5]),
                torch.tensor([1]),
            )
        handle.remove()

        self.assertEqual(output.shape, (1, 3, 8, 12))
        self.assertEqual(seen, [(6, 16, 16)])

    def test_t2i_square_image_keeps_patch_local_windows(self):
        model = PixDiT_T2I(
            in_channels=3,
            num_groups=4,
            hidden_size=16,
            pixel_hidden_size=16,
            pixel_num_heads=2,
            patch_depth=1,
            pixel_depth=1,
            patch_size=4,
            txt_embed_dim=8,
            txt_max_length=5,
        ).eval()
        seen, handle = self._capture_attention_shape(model)
        with torch.no_grad():
            output = model(
                torch.randn(1, 3, 8, 8),
                torch.tensor([0.5]),
                torch.randn(1, 3, 8),
            )
        handle.remove()

        self.assertEqual(output.shape, (1, 3, 8, 8))
        self.assertEqual(seen, [(4, 16, 16)])


if __name__ == "__main__":
    unittest.main()
