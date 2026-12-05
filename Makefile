COMPOSE ?= docker compose
PY ?= python

.PHONY: help up up-mock down ps logs test train test-local train-local export-evidence status rollback

help:
	@grep -E '^[a-z-]+:.*?##' $(MAKEFILE_LIST) | sed 's/:.*##/ -> /'

up: ## build + start app, mlflow, prometheus, alertmanager, grafana (mode from .env)
	$(COMPOSE) up --build -d

up-mock: ## same + local mock instructor API (set DATA_MODE=replay, MARKET_API_URL=http://mock-market:9000 in .env)
	$(COMPOSE) --profile mock up --build -d

down: ## stop containers (named volumes are kept)
	$(COMPOSE) --profile mock down

ps:
	$(COMPOSE) ps

logs:
	$(COMPOSE) logs -f app

test: ## run the test suite INSIDE the deployment image
	$(COMPOSE) run --rm --no-deps -e AGENT_AUTOSTART=false app python -m pytest -q

train: ## train+gate+promote/reject INSIDE the running deployment (offline: CSV, replay: visible data)
	$(COMPOSE) exec app python -m nvda.train

test-local: ## run tests on the host (needs pip install -r requirements.txt)
	PYTHONPATH=src $(PY) -m pytest -q

train-local:
	PYTHONPATH=src $(PY) -m nvda.train

status: ## agent status + latest prediction
	@curl -s localhost:8000/agent/status; echo; curl -s localhost:8000/prediction/latest; echo

export-evidence: ## copy runtime evidence (logs, receipts, models, manifest, snapshots) into ./evidence/runtime
	rm -rf evidence/runtime && $(COMPOSE) cp app:/evidence ./evidence/runtime
	@echo "exported to evidence/runtime (state.db and *.joblib are included for verification)"

rollback: ## manual rollback to the previous promoted model (emergency only)
	$(COMPOSE) exec app python -c "from nvda.registry import Registry; print(Registry('/evidence/models').rollback(reason='manual'))"
	$(COMPOSE) restart app
