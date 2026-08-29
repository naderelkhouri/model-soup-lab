#!/usr/bin/env python3
"""
Dataset Preparation & Sanitization Tool.
Loads raw JSONL/CSV, validates schema, standardizes into ChatML / Alpaca format,
and splits into training and validation sets.
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List


def validate_and_format_record(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalizes a record into a standard instruction/input/output and messages format.
    Supports Alpaca format (instruction, input, output) and ShareGPT (conversations).
    """
    if "conversations" in row:
        # ShareGPT format
        messages = []
        for turn in row["conversations"]:
            role = "user" if turn.get("from") in ["human", "user"] else "assistant"
            messages.append({"role": role, "content": turn.get("value", "").strip()})
        return {
            "messages": messages,
            "instruction": messages[0]["content"] if messages else "",
            "output": messages[1]["content"] if len(messages) > 1 else "",
        }

    # Alpaca / Instruction format
    instruction = row.get("instruction", "").strip()
    input_text = row.get("input", "").strip()
    output_text = row.get("output", "").strip()

    if not instruction and not input_text:
        raise ValueError("Record is missing both 'instruction' and 'input'")
    if not output_text:
        raise ValueError("Record is missing 'output'")

    user_content = f"{instruction}\n\n{input_text}".strip() if input_text else instruction
    messages = [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": output_text},
    ]

    return {
        "instruction": instruction,
        "input": input_text,
        "output": output_text,
        "messages": messages,
    }


def process_dataset(
    input_path: str,
    output_dir: str,
    val_split: float = 0.1,
    seed: int = 42,
) -> None:
    """Reads input JSONL, validates, splits and saves train/val sets."""
    input_file = Path(input_path)
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    records: List[Dict[str, Any]] = []
    skipped = 0

    with open(input_file, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                formatted = validate_and_format_record(data)
                records.append(formatted)
            except Exception as e:
                print(f"[Warning] Line {idx + 1} skipped due to error: {e}")
                skipped += 1

    print(f"Total valid records: {len(records)} | Skipped: {skipped}")

    if not records:
        raise ValueError("No valid records found in dataset!")

    random.seed(seed)
    random.shuffle(records)

    val_size = int(len(records) * val_split)
    val_records = records[:val_size]
    train_records = records[val_size:]

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_file = out_path / "train.jsonl"
    val_file = out_path / "val.jsonl"

    with open(train_file, "w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with open(val_file, "w", encoding="utf-8") as f:
        for r in val_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"✅ Treino salvo em: {train_file} ({len(train_records)} amostras)")
    print(f"✅ Validação salva em: {val_file} ({len(val_records)} amostras)")


def main():
    parser = argparse.ArgumentParser(description="Dataset Preparation & Sanitization")
    parser.add_argument("--input", type=str, required=True, help="Path to input .jsonl file")
    parser.add_argument("--output-dir", type=str, default="data/processed", help="Output directory")
    parser.add_argument("--val-split", type=float, default=0.1, help="Validation set split ratio (default: 0.1)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    process_dataset(args.input, args.output_dir, args.val_split, args.seed)


if __name__ == "__main__":
    main()
