"""Answer generation with Qwen/Qwen3-0.6B."""
import re
from typing import Any

from .models import MinimalSource

MODEL_NAME = "Qwen/Qwen3-0.6B"
MAX_CONTEXT_CHARS = 6000
MAX_NEW_TOKENS = 256
NO_CONTEXT_ANSWER = "No relevant context was found to answer this question."
SYSTEM_PROMPT = (
    "You are an expert on the vLLM codebase and documentation. "
    "Answer the question using ONLY the context provided. "
    "Be concise and precise (2 to 5 sentences) and mention the relevant "
    "file, function or option names. If the context does not contain "
    "the answer, say that you could not find it in the provided context."
)


def read_source(source: MinimalSource) -> str:
    """Read the text a source points to (empty string on failure)."""
    try:
        with open(source.file_path, encoding="utf-8", newline="") as file:
            text = file.read()
    except (OSError, UnicodeDecodeError):
        return ""
    return text[source.first_character_index:source.last_character_index]


def build_context(
    sources: list[MinimalSource], max_chars: int = MAX_CONTEXT_CHARS
) -> str:
    """Join the sources, in rank order, within a character budget."""
    parts: list[str] = []
    remaining = max_chars
    for rank, source in enumerate(sources, start=1):
        if remaining <= 0:
            break
        snippet = read_source(source)[:remaining]
        if not snippet.strip():
            continue
        parts.append(f"[{rank}] {source.file_path}\n{snippet}")
        remaining -= len(snippet)
    return "\n\n".join(parts)


class Generator:
    """Wraps the language model that writes the final answer."""

    def __init__(
        self,
        model_name: str = MODEL_NAME,
        max_new_tokens: int = MAX_NEW_TOKENS,
        max_context_chars: int = MAX_CONTEXT_CHARS,
    ) -> None:
        """Load the tokenizer and the model (GPU if available)."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_cls: Any = AutoModelForCausalLM
        tokenizer_cls: Any = AutoTokenizer

        self.max_new_tokens = max_new_tokens
        self.max_context_chars = max_context_chars
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer: Any = tokenizer_cls.from_pretrained(model_name)
        self.model: Any = model_cls.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

    def answer(self, question: str, sources: list[MinimalSource]) -> str:
        """Generate an answer grounded in the given sources."""
        import torch

        context = build_context(sources, self.max_context_chars)
        if not context:
            return NO_CONTEXT_ANSWER
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer([prompt], return_tensors="pt")
        inputs = inputs.to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        text: str = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
