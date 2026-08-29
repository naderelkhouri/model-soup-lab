#!/usr/bin/env python3
"""
Simple Benchmark & Prompt Comparison Tool.
Compares responses across base model, fine-tuned model, or merged soup model.
"""

import argparse
import json
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

DEFAULT_PROMPTS = [
    "Explique o que é uma função de alta ordem em Python com um exemplo curto.",
    "Qual a diferença prática entre fine-tuning QLoRA e Model Merging?",
    "Escreva um resumo conciso sobre inteligência artificial generativa.",
]


def evaluate_model(
    model_path: str,
    prompts: list,
    temperature: float = 0.7,
    max_new_tokens: int = 256,
) -> None:
    """Generates responses for a list of evaluation prompts."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"🔍 Carregando modelo para avaliação: {model_path}")
    hf_token = os.getenv("HUGGINGFACE_TOKEN")

    tokenizer = AutoTokenizer.from_pretrained(model_path, token=hf_token, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else "cpu",
        token=hf_token,
        trust_remote_code=True,
    )

    print("\n" + "=" * 60)
    print(f"📊 AVALIAÇÃO DE RESPOSTAS - [{model_path}]")
    print("=" * 60 + "\n")

    for idx, prompt in enumerate(prompts, 1):
        print(f"❓ [Prompt {idx}]: {prompt}")
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0.0,
                pad_token_id=tokenizer.eos_token_id,
            )
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1] :], skip_special_tokens=True)
        print(f"💡 [Resposta]:\n{response.strip()}\n")
        print("-" * 60)


def main():
    parser = argparse.ArgumentParser(description="Model Benchmark Evaluation")
    parser.add_argument("--model", type=str, required=True, help="Path or Hugging Face ID of the model to evaluate")
    parser.add_argument("--prompts-file", type=str, default=None, help="Optional JSON file with list of prompts")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    args = parser.parse_args()

    prompts = DEFAULT_PROMPTS
    if args.prompts_file and os.path.exists(args.prompts_file):
        with open(args.prompts_file, "r", encoding="utf-8") as f:
            prompts = json.load(f)

    evaluate_model(args.model, prompts, temperature=args.temperature)


if __name__ == "__main__":
    main()
