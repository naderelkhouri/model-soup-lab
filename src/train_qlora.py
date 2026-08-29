#!/usr/bin/env python3
"""
QLoRA Fine-Tuning Engine.
Trains HuggingFace Causal LM with 4-bit Quantization and LoRA adapters.
Configured via declarative YAML.
"""

import argparse
import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def train_qlora(config_path: str) -> None:
    """Executes QLoRA fine-tuning using HuggingFace Transformers, PEFT, and TRL."""
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainingArguments,
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import SFTTrainer
    from datasets import load_dataset

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model_cfg = config.get("model", {})
    lora_cfg = config.get("lora", {})
    train_cfg = config.get("training", {})

    base_model_name = model_cfg.get("base_model_name")
    output_dir = train_cfg.get("output_dir", "./outputs/lora_model")

    print(f"🚀 Iniciando Treinamento QLoRA")
    print(f"📦 Modelo Base: {base_model_name}")
    print(f"📁 Diretório de Saída: {output_dir}")

    # Check CUDA Availability
    device_map = "auto" if torch.cuda.is_available() else "cpu"
    print(f"💻 Device Map: {device_map} (CUDA Disponível: {torch.cuda.is_available()})")

    # 1. BitsAndBytes 4-bit Config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=model_cfg.get("load_in_4bit", True),
        bnb_4bit_quant_type=model_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=getattr(torch, model_cfg.get("bnb_4bit_compute_dtype", "bfloat16")),
        bnb_4bit_use_double_quant=model_cfg.get("bnb_4bit_use_double_quant", True),
    )

    # 2. Tokenizer
    hf_token = os.getenv("HUGGINGFACE_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, token=hf_token, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 3. Model
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config if torch.cuda.is_available() else None,
        device_map=device_map,
        token=hf_token,
        trust_remote_code=True,
    )

    if torch.cuda.is_available():
        model = prepare_model_for_kbit_training(model)

    # 4. LoRA Config
    peft_config = LoraConfig(
        r=lora_cfg.get("r", 16),
        lora_alpha=lora_cfg.get("lora_alpha", 32),
        lora_dropout=lora_cfg.get("lora_dropout", 0.05),
        bias=lora_cfg.get("bias", "none"),
        task_type=lora_cfg.get("task_type", "CAUSAL_LM"),
        target_modules=lora_cfg.get("target_modules", ["q_proj", "v_proj"]),
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 5. Datasets
    train_data_path = train_cfg.get("train_data_path", "data/processed/train.jsonl")
    val_data_path = train_cfg.get("val_data_path", "data/processed/val.jsonl")

    dataset = load_dataset("json", data_files={"train": train_data_path, "validation": val_data_path})

    # 6. Training Arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=train_cfg.get("num_train_epochs", 3),
        per_device_train_batch_size=train_cfg.get("per_device_train_batch_size", 2),
        gradient_accumulation_steps=train_cfg.get("gradient_accumulation_steps", 4),
        learning_rate=float(train_cfg.get("learning_rate", 2e-4)),
        lr_scheduler_type=train_cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.05),
        logging_steps=train_cfg.get("logging_steps", 10),
        save_strategy=train_cfg.get("save_strategy", "epoch"),
        fp16=(torch.cuda.is_available() and not torch.cuda.is_bf16_supported()),
        bf16=(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        seed=train_cfg.get("seed", 42),
        report_to="none",
    )

    # 7. SFT Trainer
    def formatting_func(example):
        if "messages" in example:
            return tokenizer.apply_chat_template(example["messages"], tokenize=False)
        return f"### Instrução:\n{example.get('instruction', '')}\n\n### Resposta:\n{example.get('output', '')}"

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        peft_config=peft_config,
        dataset_text_field="text",
        formatting_func=formatting_func,
        max_seq_length=train_cfg.get("max_seq_length", 2048),
        tokenizer=tokenizer,
        args=training_args,
    )

    print("\n🏁 Iniciando loop de treinamento...")
    trainer.train()

    print(f"\n💾 Salvando adaptadores LoRA em: {output_dir}")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("✅ Treinamento finalizado com sucesso!")


def main():
    parser = argparse.ArgumentParser(description="QLoRA Fine-Tuning Script")
    parser.add_argument("--config", type=str, required=True, help="Path to training config YAML")
    args = parser.parse_args()

    train_qlora(args.config)


if __name__ == "__main__":
    main()
