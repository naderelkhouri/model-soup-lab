.PHONY: help install test format clean merge train export

help:
	@echo "Comandos disponíveis:"
	@echo "  make install     - Instala dependências do requirements.txt"
	@echo "  make test        - Executa testes automatizados com pytest"
	@echo "  make format      - Formata e lint o código com ruff"
	@echo "  make data-prep   - Prepara e valida os datasets brutos"
	@echo "  make merge       - Executa receita padrão de Model Soup (SLERP)"
	@echo "  make clean       - Limpa caches e arquivos temporários"

install:
	pip install -r requirements.txt

test:
	pytest tests/ -v

format:
	ruff format src/ tests/
	ruff check --fix src/ tests/

data-prep:
	python src/dataset_prep.py --input data/raw/sample_conversations.jsonl --output-dir data/processed/

merge:
	python src/run_merge.py --config configs/merge/slerp_example.yaml --output-dir ./merged_model --cuda

clean:
	rm -rf .pytest_cache .coverage htmlcov __pycache__ src/__pycache__ tests/__pycache__
