# Graph Report - model-soup-lab  (2026-08-29)

## Corpus Check
- 11 files · ~3,818 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 69 nodes · 77 edges · 9 communities
- Extraction: 100% EXTRACTED · 0% INFERRED · 0% AMBIGUOUS
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Community 0|Community 0]]
- [[_COMMUNITY_Community 1|Community 1]]
- [[_COMMUNITY_Community 2|Community 2]]
- [[_COMMUNITY_Community 3|Community 3]]
- [[_COMMUNITY_Community 4|Community 4]]
- [[_COMMUNITY_Community 5|Community 5]]
- [[_COMMUNITY_Community 6|Community 6]]
- [[_COMMUNITY_Community 7|Community 7]]
- [[_COMMUNITY_Community 8|Community 8]]

## God Nodes (most connected - your core abstractions)
1. `validate_and_format_record()` - 8 edges
2. `🍲 Model Soup & Fine-Tuning Lab (`model-soup-lab`)` - 8 edges
3. `validate_merge_config()` - 7 edges
4. `process_dataset()` - 6 edges
5. `SPEC: Model Soup & Fine-Tuning Lab (`model-soup-lab`)` - 6 edges
6. `TestDatasetPrep` - 5 edges
7. `3. Especificação dos Módulos` - 5 edges
8. `run_merge()` - 4 edges
9. `TestMergeConfigs` - 4 edges
10. `🗺️ Roadmap de Desenvolvimento: `model-soup-lab`` - 4 edges

## Surprising Connections (you probably didn't know these)
- None detected - all connections are within the same source files.

## Import Cycles
- None detected.

## Communities (9 total, 0 thin omitted)

### Community 0 - "Community 0"
Cohesion: 0.26
Nodes (7): Any, main(), process_dataset(), Normalizes a record into a standard instruction/input/output and messages format, Reads input JSONL, validates, splits and saves train/val sets., validate_and_format_record(), TestDatasetPrep

### Community 1 - "Community 1"
Cohesion: 0.15
Nodes (12): 1. Clonar e configurar ambiente, 2. Configurar variáveis de ambiente (`.env`), 📂 Estrutura do Repositório, 🚀 Funcionalidades, 🛠️ Guia de Uso Passo a Passo, ⚡ Instalação Rápida, 📄 Licença, 🍲 Model Soup & Fine-Tuning Lab (`model-soup-lab`) (+4 more)

### Community 2 - "Community 2"
Cohesion: 0.18
Nodes (10): 1. Visão Geral e Objetivos, 2. Arquitetura do Sistema, 3.1 `src/dataset_prep.py`, 3.2 `src/run_merge.py`, 3.3 `src/train_qlora.py`, 3.4 `src/export_gguf.py`, 3. Especificação dos Módulos, 4. Requisitos de Hardware (+2 more)

### Community 3 - "Community 3"
Cohesion: 0.29
Nodes (6): main(), Validates the structure of a MergeKit YAML configuration., Executes mergekit-yaml with the specified configuration., run_merge(), validate_merge_config(), TestMergeConfigs

### Community 4 - "Community 4"
Cohesion: 0.40
Nodes (4): 🎯 Fase 1: Fundação e Core Engine (Concluído / V1.0), 🚀 Fase 2: Automação e Otimização para RTX (Próximos Passos), 🔬 Fase 3: Benchmarks e Avaliação Automatizada, 🗺️ Roadmap de Desenvolvimento: `model-soup-lab`

### Community 5 - "Community 5"
Cohesion: 0.50
Nodes (3): 📌 Contexto e Objetivos da Sessão, 📦 Entregas Realizadas, 📊 Resumo de Sessão: Inicialização do `model-soup-lab`

### Community 6 - "Community 6"
Cohesion: 0.67
Nodes (3): evaluate_model(), main(), Generates responses for a list of evaluation prompts.

### Community 7 - "Community 7"
Cohesion: 0.67
Nodes (3): export_and_generate_modelfile(), main(), Merges LoRA into base model and outputs Ollama Modelfile.

### Community 8 - "Community 8"
Cohesion: 0.67
Nodes (3): main(), Executes QLoRA fine-tuning using HuggingFace Transformers, PEFT, and TRL., train_qlora()

## Knowledge Gaps
- **23 isolated node(s):** `Any`, `🌟 O que é Model Soup?`, `🚀 Funcionalidades`, `📂 Estrutura do Repositório`, `1. Clonar e configurar ambiente` (+18 more)
  These have ≤1 connection - possible missing edges or undocumented components.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **What connects `Generates responses for a list of evaluation prompts.`, `Any`, `Normalizes a record into a standard instruction/input/output and messages format` to the rest of the system?**
  _30 weakly-connected nodes found - possible documentation gaps or missing edges._