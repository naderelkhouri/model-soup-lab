# 🍲 Model Soup & Fine-Tuning Lab (`model-soup-lab`)

Um kit de ferramentas completo, modular e de baixo custo para **fusão de pesos neurais (Model Soups)**, **ajuste fino acelerado (QLoRA)** e **exportação local (GGUF / Ollama)** de Modelos de Linguagem (LLMs).

Projetado para rodar com eficiência tanto em computadores com **GPUs NVIDIA GeForce RTX** (3060/3080/3090/4060/4070/4080/4090) quanto no **Google Colab** ou **CPU pura** para merges.

---

## 🌟 O que é Model Soup?

O conceito de **Model Soups** (fusão de modelos) permite combinar os pesos de múltiplos modelos pré-treinados ou especializados (ex: um em código + um em conversação em português) em um único modelo final superior, **sem custo de treinamento adicional**.

```mermaid
flowchart TD
    A[Dataset Lab<br/><code>data/raw/</code> & <code>src/dataset_prep.py</code>] --> B[Fine-Tuning QLoRA<br/><code>src/train_qlora.py</code>]
    B --> C[Adaptadores LoRA]
    C --> D[Model Soup Engine<br/><code>src/run_merge.py</code> + MergeKit]
    E[Modelos Base / HF Hub] --> D
    D --> F[Exportador GGUF / Ollama<br/><code>src/export_gguf.py</code>]
    F --> G[Inferência Local<br/>Ollama / vLLM / LM Studio]
```

---

## 🚀 Funcionalidades

1. **Model Merging (MergeKit):**
   - **SLERP (Spherical Linear Interpolation):** Mistura perfeita entre 2 modelos mantendo geometria de tensores.
   - **DARE & TIES-Merging:** Fusão de múltiplos modelos com eliminação de ruído e resolução de conflito de parâmetros.
   - **Linear Averaging:** Média ponderada tradicional de checkpoints.
2. **QLoRA Fine-Tuning Local / Nuvem:**
   - Quantização 4-bit (bitsandbytes) para economizar VRAM.
   - Suporte nativo para Llama 3, Qwen 2.5, Mistral e DeepSeek.
   - Compatível com Unsloth e Hugging Face PEFT + TRL.
3. **Dataset Lab:**
   - Validação, tokenização e conversão de dados em formatos padronizados (Alpaca, ShareGPT, ChatML).
4. **Exportação Automatizada:**
   - Fusão de adaptadores LoRA com o modelo base.
   - Geração de `Modelfile` para carregar direto no **Ollama** com 1 comando.

---

## 📂 Estrutura do Repositório

```text
model-soup-lab/
├── configs/
│   ├── merge/                 # Receitas de merge (SLERP, DARE, TIES, Linear)
│   └── training/              # Configurações de treino QLoRA
├── data/
│   ├── raw/                   # Dados brutos em JSONL / CSV
│   └── processed/             # Dados tratados prontos para o treino
├── docs/
│   ├── specs/                 # Especificação técnica completa
│   ├── roadmaps/              # Roadmap e melhorias futuras
│   └── reports/               # Relatórios de sessões e testes
├── notebooks/                 # Quickstarts para Google Colab e Jupyter
├── src/
│   ├── dataset_prep.py        # Limpeza, validação e split de datasets
│   ├── run_merge.py           # CLI para execução do MergeKit
│   ├── train_qlora.py         # Script de treinamento QLoRA
│   ├── export_gguf.py         # Fusão de LoRA e criação de Modelfile
│   └── benchmark_eval.py      # Avaliação de prompts e comparação de modelos
├── tests/                     # Testes automatizados (pytest)
├── Makefile                   # Comandos de atalho para automação
├── requirements.txt           # Dependências Python
└── README.md
```

---

## ⚡ Instalação Rápida

### 1. Clonar e configurar ambiente
```bash
git clone https://github.com/naderelkhouri/model-soup-lab.git
cd model-soup-lab

# Criar ambiente virtual
python3 -m venv .venv
source .venv/bin/activate

# Instalar dependências
pip install -r requirements.txt
cp .env.example .env
```

### 2. Configurar variáveis de ambiente (`.env`)
Adicione seu token do Hugging Face para baixar modelos restritos (ex: Llama 3):
```env
HUGGINGFACE_TOKEN=seu_token_aqui
```

---

## 🛠️ Guia de Uso Passo a Passo

### Opção A: Fazer um Model Soup (Fusão sem treino)
Escolha ou edite uma receita em `configs/merge/slerp_example.yaml` e execute:
```bash
python src/run_merge.py --config configs/merge/slerp_example.yaml --output-dir ./merged_model --cuda
```
*Dica:* Se estiver em máquina sem GPU, remova a flag `--cuda` para executar em CPU/RAM.

---

### Opção B: Treinar seu Próprio Modelo (QLoRA)
1. **Preparar os dados:**
   Coloque seus exemplos em `data/raw/` e execute:
   ```bash
   python src/dataset_prep.py --input data/raw/sample_conversations.jsonl --output-dir data/processed/
   ```

2. **Iniciar o Treinamento:**
   ```bash
   python src/train_qlora.py --config configs/training/qlora_qwen25.yaml
   ```

3. **Exportar para Ollama:**
   ```bash
   python src/export_gguf.py --base-model Qwen/Qwen2.5-7B-Instruct --lora-dir ./outputs/qwen25-lora --output-dir ./export --ollama-name meu-modelo-personalizado
   ```

4. **Rodar no Ollama:**
   ```bash
   ollama create meu-modelo-personalizado -f export/Modelfile
   ollama run meu-modelo-personalizado
   ```

---

## 🧪 Testes Automatizados

Para validar o ambiente e as configurações:
```bash
pytest tests/ -v
```

---

## 📄 Licença
Distribuído sob a licença Apache 2.0. Veja `LICENSE` para mais detalhes.
