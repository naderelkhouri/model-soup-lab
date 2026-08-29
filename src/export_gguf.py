#!/usr/bin/env python3
"""
Model Export & Ollama Integration.
1. Merges LoRA adapter weights with the base model into a standalone checkpoint.
2. Generates an Ollama Modelfile for immediate local inference.
"""

import argparse
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def export_and_generate_modelfile(
    base_model_name: str,
    lora_dir: str,
    output_dir: str,
    ollama_name: str = "custom-llm",
    system_prompt: str = "Você é um assistente de IA especialista e prestativo.",
) -> None:
    """Merges LoRA into base model and outputs Ollama Modelfile."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"📦 Carregando modelo base: {base_model_name}")
    hf_token = os.getenv("HUGGINGFACE_TOKEN")
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, token=hf_token, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16,
        device_map="auto" if torch.cuda.is_available() else "cpu",
        token=hf_token,
        trust_remote_code=True,
    )

    print(f"🧩 Fundindo adaptadores LoRA de: {lora_dir}")
    model = PeftModel.from_pretrained(base_model, lora_dir)
    merged_model = model.merge_and_unload()

    print(f"💾 Salvando modelo fundido em: {output_dir}")
    merged_model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)

    # Gerar Modelfile para o Ollama
    modelfile_path = out_path / "Modelfile"
    modelfile_content = f"""# Modelfile gerado automaticamente pelo model-soup-lab
FROM {output_dir}

TEMPLATE \"\"\"{{{{ if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}{{{{ if .Prompt }}}}<|im_start|>user
{{{{ .Prompt }}}}<|im_end|>
<|im_start|>assistant
{{{{ .Response }}}}<|im_end|>
\"\"\"

SYSTEM \"\"\"{system_prompt}\"\"\"

PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER temperature 0.7
PARAMETER top_p 0.9
"""
    with open(modelfile_path, "w", encoding="utf-8") as f:
        f.write(modelfile_content)

    print(f"\n✅ Modelfile criado em: {modelfile_path}")
    print("\n👉 Para rodar no Ollama:")
    print(f"   ollama create {ollama_name} -f {modelfile_path}")
    print(f"   ollama run {ollama_name}\n")


def main():
    parser = argparse.ArgumentParser(description="Export LoRA & Ollama Modelfile")
    parser.add_argument("--base-model", type=str, required=True, help="Base model name on Hugging Face")
    parser.add_argument("--lora-dir", type=str, required=True, help="Directory containing trained LoRA adapter")
    parser.add_argument("--output-dir", type=str, default="./export", help="Output directory for merged model")
    parser.add_argument("--ollama-name", type=str, default="meu-modelo-personalizado", help="Name for Ollama model")
    parser.add_argument("--system-prompt", type=str, default="Você é um assistente útil e preciso.", help="System prompt")
    args = parser.parse_args()

    export_and_generate_modelfile(
        base_model_name=args.base_model,
        lora_dir=args.lora_dir,
        output_dir=args.output_dir,
        ollama_name=args.ollama_name,
        system_prompt=args.system_prompt,
    )


if __name__ == "__main__":
    main()
