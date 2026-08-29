# SPEC: Model Soup & Fine-Tuning Lab (`model-soup-lab`)

**Versão:** 1.0.0  
**Status:** Aprovado  
**Autor:** Nader El Khouri & Antigravity  
**Data:** 2026-08-29  

---

## 1. Visão Geral e Objetivos

O **`model-soup-lab`** é um framework modular em Python projetado para simplificar, acelerar e democratizar o ciclo de vida de criação de modelos de linguagem personalizados. Ele unifica duas das técnicas mais eficientes e econômicas da comunidade de IA aberta:

1. **Model Soups / Merging (Fusão de Pesos Neurais):** Criação de modelos híbridos fundindo checkpoints existentes sem necessidade de treinamento caro em GPU.
2. **QLoRA / PEFT (Ajuste Fino Eficiente):** Treinamento leve em 4-bits com adaptadores de baixo rank (LoRA), executável em GPUs locais (NVIDIA RTX) ou Google Colab.

---

## 2. Arquitetura do Sistema

```mermaid
graph TD
    subgraph Entrada
        RawData[data/raw/*.jsonl]
        HFModels[HuggingFace Hub Models]
    end

    subgraph "Camada 1: Dataset Lab"
        Prep[src/dataset_prep.py]
        ProcData[data/processed/train.jsonl & val.jsonl]
        RawData --> Prep --> ProcData
    end

    subgraph "Camada 2: Treinamento QLoRA"
        Trainer[src/train_qlora.py]
        LoRAAdapters[outputs/lora_adapters]
        ProcData --> Trainer
        HFModels --> Trainer
        Trainer --> LoRAAdapters
    end

    subgraph "Camada 3: Model Soup Engine"
        MergeRunner[src/run_merge.py]
        ConfigsMerge[configs/merge/*.yaml]
        MergedModel[outputs/merged_model]
        HFModels --> MergeRunner
        LoRAAdapters --> MergeRunner
        ConfigsMerge --> MergeRunner
        MergeRunner --> MergedModel
    end

    subgraph "Camada 4: Exportação & Deploy"
        Exporter[src/export_gguf.py]
        Modelfile[export/Modelfile]
        GGUF[export/*.gguf]
        MergedModel --> Exporter
        LoRAAdapters --> Exporter
        Exporter --> Modelfile
        Exporter --> GGUF
    end
```

---

## 3. Especificação dos Módulos

### 3.1 `src/dataset_prep.py`
- **Entrada:** Arquivos JSONL/CSV com esquemas flexíveis (Alpaca: `instruction`, `input`, `output` ou ShareGPT: `conversations`).
- **Validação:** Checagem de nulos, tokens vazios, comprimento máximo de contexto.
- **Saída:** Divisão estratificada em `train.jsonl` e `val.jsonl` com formatação ChatML padronizada.

### 3.2 `src/run_merge.py`
- **Engine:** Integração com `mergekit`.
- **Métodos Suportados:**
  - `slerp`: Interpolação esférica (ideal para 2 modelos).
  - `dare_ties`: Pruning e resolução de conflitos de parâmetros (ideal para 3+ modelos).
  - `linear`: Média aritmética simples de pesos.
- **Aceleração:** Execução acelerada por CUDA (GPU RTX) ou fallback para CPU/RAM.

### 3.3 `src/train_qlora.py`
- **Engine:** `transformers` + `peft` + `bitsandbytes` + `trl`.
- **Quantização:** 4-bit NormalFloat (NF4) com Double Quantization.
- **Targets LoRA:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
- **Hiperparâmetros configuráveis via YAML:** `learning_rate`, `batch_size`, `gradient_accumulation_steps`, `lora_r`, `lora_alpha`.

### 3.4 `src/export_gguf.py`
- **Função:** Fazer o unmerge dos adaptadores LoRA no modelo base (16-bit) e gerar o `Modelfile` para integração instantânea com o **Ollama**.

---

## 4. Requisitos de Hardware

| Cenário | VRAM Mínima | Hardware Recomendado |
| :--- | :--- | :--- |
| **Model Soup (MergeKit CPU)** | 0 GB VRAM | 16 GB - 32 GB RAM de sistema |
| **Model Soup (MergeKit GPU)** | 8 GB VRAM | NVIDIA RTX 3060 / 4060 ou superior |
| **QLoRA Fine-Tuning (Modelos 7B/8B)** | 8 GB - 12 GB VRAM | NVIDIA RTX 3060 (12GB) / RTX 4070 / RTX 3080/3090/4090 |
| **QLoRA Fine-Tuning (Modelos 14B)** | 16 GB - 24 GB VRAM | NVIDIA RTX 3090 / RTX 4090 ou 2x GPUs |

---

## 5. Critérios de Aceite e Qualidade
- [x] Suporte a receitas YAML declarativas para merges.
- [x] Suporte a fine-tuning reproduzível com sementes fixas (`seed=42`).
- [x] Validação automatizada de datasets com relatório de contagem de tokens e sanity checks.
- [x] Testes unitários cobrindo parser de configs e integridade de pipeline.
