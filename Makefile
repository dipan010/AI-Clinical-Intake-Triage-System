.PHONY: setup run demo eval test lint clean docker-build docker-run

PYTHON ?= python
VENV_DIR ?= .venv
PORT ?= 8000

setup:
	$(PYTHON) -m venv $(VENV_DIR)
	$(VENV_DIR)/bin/pip install --upgrade pip
	$(VENV_DIR)/bin/pip install -r requirements.txt
	$(VENV_DIR)/bin/python -m src.knowledge.build_vectordb
	@echo "Setup complete. Activate venv: source $(VENV_DIR)/bin/activate"

run:
	$(VENV_DIR)/bin/python -m uvicorn src.app.main:app --host 0.0.0.0 --port $(PORT)

demo:
	SVASTHYA_INFERENCE_MODE=mock $(VENV_DIR)/bin/python -m uvicorn src.app.main:app --host 0.0.0.0 --port $(PORT) --reload

eval:
	$(VENV_DIR)/bin/python eval/run_eval.py

test:
	$(VENV_DIR)/bin/python -m pytest tests/ -v --tb=short

lint:
	$(VENV_DIR)/bin/python -m py_compile src/config.py
	$(VENV_DIR)/bin/python -m py_compile src/app/main.py
	@echo "Lint checks passed"

clean:
	rm -rf $(VENV_DIR) __pycache__ .pytest_cache .mypy_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .chroma *.db eval/results/

docker-build:
	docker build -t svasthya-sathi .

docker-run:
	docker run -p $(PORT):8000 -v ./data:/app/data -v ./models:/app/models svasthya-sathi
