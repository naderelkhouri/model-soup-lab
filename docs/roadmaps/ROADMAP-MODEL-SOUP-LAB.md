# 🗺️ Roadmap de Desenvolvimento: `model-soup-lab`

**Versão Inicial:** 1.0.0  
**Última Atualização:** 2026-08-29  

---

## 🎯 Fase 1: Fundação e Core Engine (Concluído / V1.0)
- [x] Estruturação modular do repositório (`configs/`, `data/`, `src/`, `tests/`, `docs/`).
- [x] Receitas YAML para os métodos mais eficazes de fusão (`slerp`, `dare_ties`, `linear`).
- [x] Pipeline de sanitização e conversão de datasets em `src/dataset_prep.py`.
- [x] Script de execução QLoRA configurável via YAML em `src/train_qlora.py`.
- [x] Script de merge de adaptadores e geração de `Modelfile` para Ollama em `src/export_gguf.py`.
- [x] Testes automatizados cobrindo validações de config e parsing de dados.

---

## 🚀 Fase 2: Automação e Otimização para RTX (Próximos Passos)
- [ ] **Integração com Unsloth:** Adicionar flag `--engine unsloth` para acelerar o treino em até 5x e reduzir consumo de VRAM em 80%.
- [ ] **Quantização GGUF nativa (llama.cpp):** Script automatizado para compilar e quantizar direto para `Q4_K_M`, `Q5_K_M` e `Q8_0`.
- [ ] **Suporte a Direct Preference Optimization (DPO):** Permitir alinhamento de preferências humanas (DPO) após o SFT.
- [ ] **Interface Web / Dashboard (Gradio):** Criar uma UI visual para configurar merges e acompanhar loss de treino em tempo real.

---

## 🔬 Fase 3: Benchmarks e Avaliação Automatizada
- [ ] **LLM-as-a-Judge:** Pipeline de avaliação automática comparando o modelo gerado contra GPT-4 / Claude / Gemini em um conjunto fixo de perguntas em Português.
- [ ] **Detecção de esquecimento catastrófico:** Testes sintéticos de raciocínio lógico pré e pós-merge.
- [ ] **Leaderboard Local:** Relatório comparativo de latência, perplexidade e score dos modelos mesclados.
