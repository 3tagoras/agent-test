#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = agent-test
PYTHON_VERSION = 3.12
PYTHON_INTERPRETER = python3
UV = uv
UV_ENV = .venv-$(shell uname -s 2>/dev/null || echo windows)

#################################################################################
# COMMANDS                                                                      #
#################################################################################


## Install Python dependencies
.PHONY: requirements
requirements:
	UV_PROJECT_ENVIRONMENT=$(UV_ENV) $(UV) sync


## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete


## Lint using ruff (use `make format` to do formatting)
.PHONY: lint
lint:
	UV_PROJECT_ENVIRONMENT=$(UV_ENV) $(UV) run ruff format --check
	UV_PROJECT_ENVIRONMENT=$(UV_ENV) $(UV) run ruff check

## Format source code with ruff
.PHONY: format
format:
	UV_PROJECT_ENVIRONMENT=$(UV_ENV) $(UV) run ruff check --fix
	UV_PROJECT_ENVIRONMENT=$(UV_ENV) $(UV) run ruff format


## Set up Python interpreter environment
.PHONY: create_environment
create_environment:
	UV_PROJECT_ENVIRONMENT=$(UV_ENV) $(UV) venv --python $(PYTHON_VERSION)
	@echo ">>> New venv created at $(UV_ENV). Activate with $(UV_ENV)/Scripts/activate (Windows) or source $(UV_ENV)/bin/activate (Unix)"



#################################################################################
# PROJECT RULES                                                                 #
#################################################################################


## Make dataset
.PHONY: data
data: requirements
	UV_PROJECT_ENVIRONMENT=$(UV_ENV) $(UV) run python agent_system_test/dataset.py

## Run the local KYC agent
.PHONY: agent
agent: requirements
	UV_PROJECT_ENVIRONMENT=$(UV_ENV) $(UV) run python agent_system_test/agent.py

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@UV_PROJECT_ENVIRONMENT=$(UV_ENV) $(UV) run python -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)