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

.PHONY: install run debug clean lint lint-strict

export UV_CACHE_DIR = /sgoinfre/students/jpedra-v/uv_cache
export HF_HOME = /sgoinfre/students/jpedra-v/hf_cache

install:
	uv sync

run:
	uv run python -m src $(ARGS)

debug:
	uv run python -m pdb -m src $(ARGS)

clean:
	find . -type d \( -name __pycache__ -o -name .mypy_cache \
		-o -name .pytest_cache \) -prune -exec rm -rf {} +

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs \
		--check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict
