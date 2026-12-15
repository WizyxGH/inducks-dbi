"""Unit tests for inducks_dbi.vision metadata parsing and consensus filtering."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from inducks_dbi.vision.vision import ArtistStyleDetector, CoverCharacterDetector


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

    def test_artist_style_detector_loads_prototypes(self):
        try:
            import numpy as np
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("numpy/torch not installed")

        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "artist_emb.npz"
            np.savez(
                npz_path,
                prototypes=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
                prototype_artists=np.array(json.dumps(["CB", "DR"])),
                origin_prototypes=np.array([[1.0, 0.0]], dtype=np.float32),
                origin_codes=np.array(json.dumps(["W"])),
            )
            with mock.patch("inducks_dbi.vision.vision._get_dinov2", return_value=(mock.MagicMock(), mock.MagicMock(), "cpu")):
                det = ArtistStyleDetector(npz_path)
            self.assertEqual(det.artists, ["CB", "DR"])
            self.assertEqual(det.origin_codes, ["W"])


if __name__ == "__main__":
    unittest.main()
