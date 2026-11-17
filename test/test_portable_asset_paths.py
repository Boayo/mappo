"""Resource relocation tests; standard library only, no torch/CARLA."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("portable_assets", ROOT / "src/cleanrl_mappo/utils/portable_asset_paths.py")
assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)


class PortableAssetPathsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name) / "server_project"
        self.file = self.repo / "artifacts" / "network" / "best.pt"
        self.file.parent.mkdir(parents=True)
        self.file.write_bytes(b"same-model")

    def test_foreign_posix_and_windows_absolute_paths(self):
        for original in ("/old/mappo/artifacts/network/best.pt", "Z:/old/mappo/artifacts/network/best.pt"):
            with self.subTest(original=original):
                self.assertEqual(Path(assets.resolve_project_resource(original, self.repo)), self.file)

    def test_current_project_wins_even_when_old_absolute_file_exists(self):
        old = Path(self.temp.name) / "old_project/artifacts/network/best.pt"
        old.parent.mkdir(parents=True)
        old.write_bytes(b"old-model")
        self.assertEqual(Path(assets.resolve_project_resource(str(old), self.repo)), self.file)

    def test_relative_paths_use_project_root(self):
        self.assertEqual(Path(assets.resolve_project_resource("artifacts/network/best.pt", self.repo)), self.file)

    def test_existing_absolute_resource_is_preserved(self):
        external = Path(self.temp.name) / "external.pt"
        external.write_bytes(b"explicit-resource")
        self.assertEqual(Path(assets.resolve_project_resource(str(external), self.repo)), external)

    def test_missing_absolute_resource_fails_without_basename_guessing(self):
        with self.assertRaises(FileNotFoundError):
            assets.resolve_project_resource("/old/artifacts/other/best.pt", self.repo)

    def test_config_copy_keeps_nonpath_settings_and_checkpoint_unchanged(self):
        saved = {"resnet_pretrained_checkpoint": "/old/artifacts/network/best.pt",
                 "router_goal_progress_weight": 4.0, "seed": 1, "use_lstm": True,
                 "run_name": "original_run", "shared_ppo_critic_manifest": None}
        result = assets.relocate_config_resources(saved, self.repo)
        self.assertEqual(Path(result["resnet_pretrained_checkpoint"]), self.file)
        self.assertEqual(saved["resnet_pretrained_checkpoint"], "/old/artifacts/network/best.pt")
        for key in saved.keys() - {"resnet_pretrained_checkpoint"}:
            self.assertEqual(result[key], saved[key])

    def test_ambiguous_project_suffix_is_rejected(self):
        first = self.repo / "artifacts/logs/model.pt"
        second = self.repo / "logs/model.pt"
        for item in (first, second):
            item.parent.mkdir(parents=True, exist_ok=True)
            item.write_bytes(b"model")
        with self.assertRaises(ValueError):
            assets.resolve_project_resource("/old/artifacts/logs/model.pt", self.repo)


if __name__ == "__main__":
    unittest.main()
