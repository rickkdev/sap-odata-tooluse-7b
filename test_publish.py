import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import export_gguf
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
        merged = self.target / "merged"
        merged.mkdir()
        self.shard = merged / "model-00001-of-00002.safetensors"
        self.write(self.shard, 2)
        self.write(merged / "model-00002-of-00002.safetensors", 2)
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

    def test_export_and_publish_reject_stale_shard_even_with_fresh_ggufs(self):
        self.write(self.shard, 0)
        with (patch("sys.argv", ["export_gguf.py", "llama.cpp", "--target", str(self.target)]),
              patch.object(export_gguf.subprocess, "run") as run):
            with self.assertRaisesRegex(RuntimeError, "Merged checkpoint is missing or older than the adapter"):
                export_gguf.main()
            run.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "Merged checkpoint is missing or older than the adapter"):
            publish.check_artifact_freshness(self.target)

    def test_publisher_rejects_ggufs_exported_before_remerge(self):
        self.write(self.shard, 3)
        with self.assertRaisesRegex(RuntimeError, "GGUF files older than the merged checkpoint"):
            publish.check_artifact_freshness(self.target)


if __name__ == "__main__":
    unittest.main()
