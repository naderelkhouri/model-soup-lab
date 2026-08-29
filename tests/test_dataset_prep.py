import json
import unittest
from pathlib import Path
import sys

# Ensure src is in sys.path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset_prep import validate_and_format_record, process_dataset


class TestDatasetPrep(unittest.TestCase):
    def test_validate_alpaca_format(self):
        sample = {
            "instruction": "Traduza para inglês.",
            "input": "Olá mundo",
            "output": "Hello world",
        }
        result = validate_and_format_record(sample)
        self.assertEqual(result["instruction"], "Traduza para inglês.")
        self.assertEqual(result["input"], "Olá mundo")
        self.assertEqual(result["output"], "Hello world")
        self.assertEqual(len(result["messages"]), 2)
        self.assertEqual(result["messages"][0]["role"], "user")
        self.assertEqual(result["messages"][1]["role"], "assistant")

    def test_validate_sharegpt_format(self):
        sample = {
            "conversations": [
                {"from": "human", "value": "Qual a capital do Brasil?"},
                {"from": "gpt", "value": "Brasília."},
            ]
        }
        result = validate_and_format_record(sample)
        self.assertEqual(len(result["messages"]), 2)
        self.assertEqual(result["messages"][0]["content"], "Qual a capital do Brasil?")
        self.assertEqual(result["messages"][1]["content"], "Brasília.")

    def test_validate_missing_output(self):
        invalid_sample = {"instruction": "Pergunta sem resposta."}
        with self.assertRaises(ValueError):
            validate_and_format_record(invalid_sample)

    def test_process_dataset_end_to_end(self):
        tmp_dir = Path("/tmp/test_dataset_prep")
        tmp_dir.mkdir(parents=True, exist_ok=True)
        input_file = tmp_dir / "raw.jsonl"
        output_dir = tmp_dir / "processed"

        data = [
            {"instruction": f"Questão {i}", "input": "", "output": f"Resposta {i}"}
            for i in range(10)
        ]
        with open(input_file, "w", encoding="utf-8") as f:
            for d in data:
                f.write(json.dumps(d) + "\n")

        process_dataset(str(input_file), str(output_dir), val_split=0.2, seed=42)

        self.assertTrue((output_dir / "train.jsonl").exists())
        self.assertTrue((output_dir / "val.jsonl").exists())

        with open(output_dir / "train.jsonl") as f:
            train_lines = f.readlines()
        with open(output_dir / "val.jsonl") as f:
            val_lines = f.readlines()

        self.assertEqual(len(train_lines), 8)
        self.assertEqual(len(val_lines), 2)


if __name__ == "__main__":
    unittest.main()
