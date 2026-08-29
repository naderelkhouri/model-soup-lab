#!/usr/bin/env python3
"""
Model Soup Execution Engine (MergeKit CLI Wrapper).
Validates YAML merge configuration and orchestrates MergeKit execution.
Supports CPU and CUDA/GPU modes.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
import yaml


def validate_merge_config(config_path: str) -> dict:
    """Validates the structure of a MergeKit YAML configuration."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Merge config file not found: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if not isinstance(config, dict):
        raise ValueError("Invalid YAML configuration format (must be a dictionary).")

    if "merge_method" not in config:
        raise ValueError("Configuration missing 'merge_method' (e.g., slerp, ties, dare_ties, linear).")

    if "slices" not in config and "models" not in config:
        raise ValueError("Configuration must define either 'slices' or 'models'.")

    return config


def run_merge(
    config_path: str,
    output_dir: str,
    use_cuda: bool = False,
    copy_tokenizer: bool = True,
    lazy_unpickle: bool = True,
) -> None:
    """Executes mergekit-yaml with the specified configuration."""
    config = validate_merge_config(config_path)
    merge_method = config.get("merge_method")
    print(f"🍲 Iniciando Model Soup com o método: [{merge_method}]")
    print(f"📄 Arquivo de Configuração: {config_path}")
    print(f"📁 Diretório de Saída: {output_dir}")

    cmd = ["mergekit-yaml", config_path, output_dir]

    if use_cuda:
        cmd.append("--cuda")
        print("⚡ Aceleração CUDA (GPU NVIDIA) ativada.")
    else:
        print("💻 Executando em CPU / RAM de sistema.")

    if copy_tokenizer:
        cmd.append("--copy-tokenizer")

    if lazy_unpickle:
        cmd.append("--lazy-unpickle")

    print(f"\n🚀 Executando comando: {' '.join(cmd)}\n")

    try:
        subprocess.run(cmd, check=True)
        print(f"\n✅ Fusão concluída com sucesso! Modelo salvo em: {output_dir}")
    except FileNotFoundError:
        print("\n❌ Erro: 'mergekit-yaml' não foi encontrado no PATH.")
        print("Certifique-se de que o MergeKit está instalado: pip install mergekit")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Erro durante a execução do MergeKit (Código {e.returncode}).")
        sys.exit(e.returncode)


def main():
    parser = argparse.ArgumentParser(description="Model Soup Runner (MergeKit Engine)")
    parser.add_argument("--config", type=str, required=True, help="Path to merge configuration YAML")
    parser.add_argument("--output-dir", type=str, default="./merged_model", help="Path to save merged model")
    parser.add_argument("--cuda", action="store_true", help="Enable CUDA acceleration for GPU merging")
    parser.add_argument("--no-tokenizer", action="store_true", help="Do not copy tokenizer")
    args = parser.parse_args()

    run_merge(
        config_path=args.config,
        output_dir=args.output_dir,
        use_cuda=args.cuda,
        copy_tokenizer=not args.no_tokenizer,
    )


if __name__ == "__main__":
    main()
