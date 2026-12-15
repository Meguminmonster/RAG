# **************************************************************************** #
#                                                                              #
#                                                         :::      ::::::::    #
#    Makefile                                           :+:      :+:    :+:    #
#                                                     +:+ +:+         +:+      #
#    By: jpedra-v <marvin@42.fr>                    +#+  +:+       +#+         #
#                                                 +#+#+#+#+#+   +#+            #
#    Created: 2026/10/07 14:58:24 by jpedra-v          #+#    #+#              #
#    Updated: 2026/10/07 15:04:23 by jpedra-v         ###   ########.fr        #
#                                                                              #
# **************************************************************************** #

.PHONY: install install-dataset run debug clean lint lint-strict

export UV_CACHE_DIR = /sgoinfre/students/jpedra-v/uv_cache
export HF_HOME = /sgoinfre/students/jpedra-v/hf_cache
EXCLUDE = .git,__pycache__,.venv,data,.mypy_cache

install:
	uv sync
	@if [ -f vllm-0.10.1.zip ]; then \
		mkdir -p data/raw; \
		unzip -q vllm-0.10.1.zip -d data/raw; \
		echo "vllm-0.10.1.zip extracted successfully"; \
	fi
	@if [ -f datasets_public.zip ]; then \
		mkdir -p data/datasets; \
		unzip -q datasets_public.zip -d data/datasets_tmp; \
		cp -r data/datasets_tmp/datasets_public/public/* data/datasets/; \
		rm -rf data/datasets_tmp; \
		echo "datasets_public.zip extracted successfully"; \
	fi

run:
	uv run python -m src $(ARGS)

debug:
	uv run python -m pdb -m src $(ARGS)

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	rm -rf __pycache__ .mypy_cache .pytest_cache

fclean: clean
	rm -rf data

lint:
	uv run flake8 . --exclude $(EXCLUDE)
	uv run mypy . --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs \
		--check-untyped-defs

lint-strict:
	uv run flake8 . --exclude $(EXCLUDE)
	uv run mypy . --strict
