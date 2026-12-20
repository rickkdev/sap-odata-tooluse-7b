import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import publish


class ArtifactFreshnessTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.target = Path(directory.name)
        self.adapter = self.target / "adapter"
        self.adapter.mkdir()
        self.artifacts = ("fine_tuned.json", "gguf-smoke.json",
                          *(publish.filename(quant) for quant in publish.QUANTS))
        self.write(self.adapter / "adapter_config.json", 1)
        self.write(self.adapter / "adapter_model.safetensors", 1)
        for name in self.artifacts:
            self.write(self.target / name, 2)

    @staticmethod
    def write(path, seconds):
        path.write_text("fixture", encoding="utf-8")
        os.utime(path, (seconds, seconds))

    def test_publish_rejects_outputs_after_retraining(self):
        self.write(self.adapter / "adapter_model.safetensors", 3)
        with (patch("sys.argv", ["publish.py", "--target", str(self.target)]),
              patch.object(publish, "hf_hub_download") as download,
              patch.object(publish, "HfApi") as api):
            with self.assertRaisesRegex(RuntimeError, "Artifacts older than the adapter") as error:
                publish.main()
            for name in self.artifacts:
                self.assertIn(name, str(error.exception))
            download.assert_not_called()
            api.assert_not_called()

    def test_each_stale_output_is_rejected_even_if_others_are_current(self):
        for name in self.artifacts:
            with self.subTest(artifact=name):
                path = self.target / name
                self.write(path, 0)
                with self.assertRaisesRegex(RuntimeError, "Artifacts older than the adapter") as error:
                    publish.check_artifact_freshness(self.target)
                self.assertIn(name, str(error.exception))
                self.write(path, 2)

    def test_current_outputs_are_accepted(self):
        publish.check_artifact_freshness(self.target)


if __name__ == "__main__":
    unittest.main()
