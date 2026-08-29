import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.run_merge import validate_merge_config


class TestMergeConfigs(unittest.TestCase):
    def test_validate_slerp_config(self):
        config_path = "configs/merge/slerp_example.yaml"
        config = validate_merge_config(config_path)
        self.assertEqual(config["merge_method"], "slerp")
        self.assertIn("slices", config)
        self.assertGreater(len(config["slices"]), 0)

    def test_validate_dare_ties_config(self):
        config_path = "configs/merge/dare_ties_example.yaml"
        config = validate_merge_config(config_path)
        self.assertEqual(config["merge_method"], "dare_ties")
        self.assertIn("models", config)
        self.assertGreaterEqual(len(config["models"]), 2)

    def test_validate_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            validate_merge_config("configs/merge/non_existent.yaml")


if __name__ == "__main__":
    unittest.main()
