"""Unit tests for inducks_dbi.vision metadata parsing and consensus filtering."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from inducks_dbi.vision.vision import CoverCharacterDetector


class VisionTests(unittest.TestCase):
    def test_loads_json_string_metadata_and_skips_dash_dash(self):
        try:
            import numpy as np
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("numpy/torch not installed")

        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "char_emb.npz"
            embs = np.array([[1.0, 0.0], [1.0, 0.0], [0.9, 0.1]], dtype=np.float32)
            meta_json = json.dumps([
                {"hero": "--"},
                {"hero": "PK"},
                {"hero": "PK"},
            ])
            np.savez(npz_path, embeddings=embs, metadata=np.array(meta_json))

            with mock.patch("torch.hub.load", return_value=mock.MagicMock()):
                det = CoverCharacterDetector(npz_path)

            self.assertIsInstance(det.metadata, list)
            self.assertEqual(det.metadata[1]["hero"], "PK")

    def test_hybrid_classifiers_detect_and_skip_bg(self):
        try:
            import io
            import numpy as np
            import torch
            from PIL import Image
            from inducks_dbi.vision.vision import _build_character_mlp, _build_global_cover_mlp
        except ImportError:
            self.skipTest("numpy/torch/PIL not installed")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            npz_path = tmp_dir / "character_embeddings.npz"
            np.savez(
                npz_path,
                embeddings=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
                metadata=np.array(json.dumps([{"hero": "DD"}])),
            )

            g_net = _build_global_cover_mlp(4, 2, hidden=8)
            with torch.no_grad():
                for p in g_net.parameters():
                    p.zero_()
                g_net.net[-1].bias[0] = 5.0  # sigmoid ~ 0.993 for US
                g_net.net[-1].bias[1] = -5.0
            torch.save({
                "state_dict": g_net.state_dict(),
                "classes": ["US", "GO"],
                "in_dim": 4,
                "hidden": 8,
            }, str(tmp_dir / "global_cover_classifier.pt"))

            l_net = _build_character_mlp(4, 2, hidden=8)
            with torch.no_grad():
                for p in l_net.parameters():
                    p.zero_()
                l_net.net[-1].bias[0] = 5.0  # softmax ~ 0.999 for PK
                l_net.net[-1].bias[1] = -5.0  # __BG__
            torch.save({
                "state_dict": l_net.state_dict(),
                "classes": ["PK", "__BG__"],
                "in_dim": 4,
                "hidden": 8,
            }, str(tmp_dir / "character_classifier.pt"))

            from torchvision import transforms

            fake_dino = mock.MagicMock()
            fake_dino.side_effect = lambda batch: torch.ones((batch.shape[0], 4), dtype=torch.float32)
            fake_tfm = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor()])

            with mock.patch("inducks_dbi.vision.vision._get_dinov2", return_value=(fake_dino, fake_tfm, "cpu")):
                det = CoverCharacterDetector(npz_path)

            buf = io.BytesIO()
            Image.new("RGB", (240, 320), color=(255, 255, 255)).save(buf, format="PNG")
            res = det.detect(buf.getvalue())
            self.assertEqual(set(res), {"US", "PK"})


if __name__ == "__main__":
    unittest.main()
