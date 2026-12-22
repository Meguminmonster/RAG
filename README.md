*This project has been created as part of the 42 curriculum by jpedra-v.*

# RAG against the machine

## Description

A Retrieval-Augmented Generation (RAG) system that answers questions about a codebase.

It indexes the source code and documentation, retrieves the most relevant
snippets for a question with BM25, and passes them to a small local model
(`Qwen/Qwen3-0.6B`) that writes an answer based on that context. Each retrieved
source is a file path plus a character range, so retrieval quality can be
measured with recall@k.

## Instructions

### Installation

Place `vllm-0.10.1.zip` and `datasets_public.zip` at the repository root, then:

```bash
make install
```

This runs `uv sync`, extracts the corpus into `data/raw/` and the datasets into
`data/datasets/`.

The `Makefile` stores the uv and Hugging Face caches under
`/sgoinfre/students/jpedra-v/` (42 campus storage). On another machine, change
or remove the two `export` lines at the top of the `Makefile`. When calling
`uv run` directly instead of `make`, export `UV_CACHE_DIR` and `HF_HOME` in
your shell if you need the same locations.

The model is downloaded from Hugging Face the first time an `answer` command
runs.

### Makefile rules

| Rule | Action |
|---|---|
| `make install` | Install dependencies and extract the archives |
| `make run ARGS="..."` | Run `python -m src` with the given arguments |
| `make debug ARGS="..."` | Same, under `pdb` |
| `make lint` | `flake8` and `mypy` with the flags required by the subject |
| `make lint-strict` | `flake8` and `mypy --strict` |
| `make clean` | Remove Python and mypy caches |
| `make fclean` | `clean`, then delete the whole `data/` directory |

## Example usage

All commands are run from the repository root as
`uv run python -m src <command>`.

### 1. Build the index

```bash
uv run python -m src index --max_chunk_size 2000
```

```
Ingestion complete! Indexed <N> chunks under data/processed/
```

### 2. Search a single question

```bash
uv run python -m src search "How to configure the OpenAI server?" --k 5
```

Example output (results depend on the indexed corpus):

```
data/raw/vllm-0.10.1/docs/design/arch_overview.md [1474:2157]
data/raw/vllm-0.10.1/docs/getting_started/quickstart.md [8079:9263]
data/raw/vllm-0.10.1/docs/deployment/frameworks/dstack.md [1936:3170]
data/raw/vllm-0.10.1/vllm/entrypoints/openai/api_server.py [3237:5212]
data/raw/vllm-0.10.1/docs/serving/openai_compatible_server.md [0:1953]
```

### 3. Search a whole dataset

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

### 4. Evaluate recall@k

```bash
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

### 5. Generate answers

```bash
uv run python -m src answer "What does max_model_len control?" --k 10

uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

### Error handling

Invalid input produces a one-line message instead of a traceback:

```
$ uv run python -m src search ""
Error: The query is empty
$ uv run python -m src search hello --k 0
Error: k must be a positive integer
$ uv run python -m src index --max_chunk_size 3000
Error: max_chunk_size must be between 1 and 2000
```

## System architecture

```
INDEXING
  data/raw/ -> chunking -> tokenizer -> BM25 -> data/processed/
                                                (chunks.json, bm25.pkl)

QUERYING
  question -> tokenizer -> BM25 search -> top-k sources -> JSON
                                                |
                                                v
                               context builder -> Qwen3-0.6B -> answer
```

| Module | Responsibility |
|---|---|
| `cli.py` | Python Fire commands, argument checks, error handling |
| `chunking.py` | Splits files into chunks with exact character offsets |
| `tokenizer.py` | Tokenization shared by indexing and querying |
| `bm25.py` | BM25 ranking over an inverted index |
| `indexer.py` | Builds, saves and loads the index |
| `retriever.py` | Turns a question into ranked source locations |
| `generator.py` | Builds the context and generates the answer |
| `evaluator.py` | Computes recall@k |
| `models.py` | Pydantic models exchanged between stages |
| `io_utils.py` | Loads and saves validated JSON files |

## Chunking strategy

The indexer reads `.py`, `.md`, `.rst` and `.txt` files and skips `.git`,
`__pycache__` and `node_modules`. A chunk is never longer than
`max_chunk_size` (2000 characters by default, which is also the maximum).
Chunks do not overlap, and `text == file_content[first:last]` always holds.

**Python files** are parsed with `ast`:

- The file is cut where each top-level function or class starts, decorators
  included. Imports and module docstrings before the first definition form
  their own chunk.
- A class that is too large is cut again at each method.
- A function that is still too large is split at a blank line or a line break.
- A file that cannot be parsed is split as plain text.

**Markdown and text files** are cut at `#` headings. Lines inside fenced code
blocks are ignored, so a shell comment is not mistaken for a heading. Large
sections are split at a blank line, then at a line break, then at the size
limit. `.rst` and `.txt` files go through the same function; reStructuredText
underlined headings are not detected.

## Retrieval method

Retrieval uses **Okapi BM25**, implemented in `bm25.py` without an external
ranking library.

For each query term `t` found in chunk `d`:

```
idf(t)     = ln(1 + (N - df + 0.5) / (df + 0.5))
score(d,t) = idf(t) * f * (k1 + 1) / (f + k1 * (1 - b + b * |d| / avgdl))
```

where `N` is the number of chunks, `df` the number of chunks containing `t`,
`f` the frequency of `t` in `d`, `|d|` the chunk length in tokens and `avgdl`
the average length. We use `k1 = 1.5` and `b = 0.75`. A chunk's score is the
sum over the distinct query terms, and the `k` highest scores are returned.

The index is inverted (term to list of chunks), so a query only visits chunks
that contain at least one of its terms.

**Tokenization:**

- Identifiers are kept whole and also split into their snake_case and camelCase
  parts: `max_model_len` gives `max_model_len`, `max`, `model`, `len`.
- Tokens are lowercased; one-character tokens and common English stopwords are
  removed.
- The words of the file path are added to each chunk's tokens, so a question
  that names a feature can match the file about it.

## Performance analysis

Recall@k is the share of expected sources found in the top-k results. A source
is found when a result is in the same file and their spans have an IoU of at
least 0.05. For a short reference span fully inside a 2000-character chunk,
this means the reference must be at least 100 characters long.

| Metric | Requirement | Measured |
|---|---|---|
| Indexing time | at most 5 min | TODO |
| Retrieval of 200 questions | at most 90 s | TODO |
| Recall@5, docs questions | at least 80 % | TODO |
| Recall@5, code questions | at least 50 % | TODO |

Effect of the chunk size:

| `max_chunk_size` | Recall@5 docs | Recall@5 code |
|---|---|---|
| 2000 | TODO | TODO |
| 1000 | TODO | TODO |
| 500 | TODO | TODO |

**Limitations.** BM25 matches words, not meaning. It works best when a question
quotes an identifier or uses the vocabulary of the documentation, and it can
miss a paraphrase that shares no term with the relevant chunk.

## Design decisions

- **BM25 rather than TF-IDF:** it limits the effect of repeated terms and
  normalizes by chunk length, which matters because chunk sizes vary a lot.
- **Structure-aware chunking:** cutting at definitions and headings keeps
  related lines together.
- **Persisted index:** chunks are stored as JSON and BM25 statistics with
  `pickle`, so queries do not re-read the corpus. Only load index files that you
  built yourself, since `pickle` is unsafe with untrusted data.
- **Lazy loading of the model:** `torch` and `transformers` are imported only by
  the `answer` commands, which keeps indexing and search fast to start.
- **Grounded generation:** the system prompt restricts the model to the given
  context and asks it to say when the answer is not there. If no context is
  found, the model is not called.
- **Bounded context:** sources are added in rank order up to 6000 characters, so
  only the best-ranked chunks reach the model even when `k` is larger.
- **Predictable output:** greedy decoding, thinking mode disabled and at most
  256 new tokens.

## Challenges faced

Character offsets must match the original files -> Files are read with `newline=""`, so line endings are not translated.
Some classes and functions exceed 2000 characters -> Recursive cut at methods, then at blank lines.
`#` comments in code blocks look like Markdown headings -> Track fenced code blocks while scanning.
Questions and code use different words -> Split identifiers and index file paths.
A failed generation should not lose a whole batch -> `answer_dataset` logs a warning and stores an empty answer for that question.

## Resources

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/)
- [Python `ast` module](https://docs.python.org/3/library/ast.html)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [vLLM documentation](https://docs.vllm.ai)
- [Python Fire](https://github.com/google/python-fire)
- [Pydantic](https://docs.pydantic.dev)
- [uv](https://docs.astral.sh/uv/)

### Use of AI

- gather info about the concepts.
- draft a README.
- check command-line edge cases and linting.
