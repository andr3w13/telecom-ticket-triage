"""LLM client with pluggable backends and an on-disk response cache.

Backends (``backend`` in configs/llm.yaml):

* ``mock``         -- deterministic extractive "LLM": copies steps of the best
                      matching article from the prompt and cites it. Runs on CPU,
                      used in tests, as an extractive baseline and in offline demos.
* ``cache``        -- offline replay of a real model: returns cached answers of
                      ``model_id``; on a cache miss falls back to ``mock``.
* ``transformers`` -- a Hugging Face chat model on GPU (Colab T4), optionally
                      4-bit (bitsandbytes). torch/transformers are imported lazily.

Every answer of a real model is cached in ``cache_dir`` under a hash of
(model_id, messages, generation params), so repeated runs are fast and
reproducible (temperature 0 = greedy decoding).

Environment overrides (no config edits needed):
``TRIAGE_LLM_BACKEND``, ``TRIAGE_LLM_PROFILE``, ``TRIAGE_LLM_MODEL_ID``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from triage.generation import prompts
from triage.generation.text import content_tokens
from triage.utils import ROOT

logger = logging.getLogger(__name__)

BACKENDS = ("mock", "cache", "transformers")
GEN_PARAMS = ("max_new_tokens", "temperature", "top_p")


class LLMUnavailableError(RuntimeError):
    """The configured LLM cannot be used (no GPU, missing packages, load error...)."""


def resolve_llm_config(cfg: dict) -> dict:
    """Apply the selected profile and environment overrides to an llm.yaml dict."""
    profiles = cfg.get("profiles") or {}
    resolved = {k: v for k, v in cfg.items() if k != "profiles"}
    profile = os.environ.get("TRIAGE_LLM_PROFILE") or resolved.get("profile")
    if profile:
        if profile not in profiles:
            raise ValueError(f"Unknown LLM profile '{profile}'. Known: {sorted(profiles)}")
        resolved.update(profiles[profile])
        resolved["profile"] = profile
    if os.environ.get("TRIAGE_LLM_BACKEND"):
        resolved["backend"] = os.environ["TRIAGE_LLM_BACKEND"]
    if os.environ.get("TRIAGE_LLM_MODEL_ID"):
        resolved["model_id"] = os.environ["TRIAGE_LLM_MODEL_ID"]
    return resolved


def cache_key(model_id: str, messages: list[dict], params: dict) -> str:
    """Stable hash of everything that determines the model output."""
    payload = json.dumps(
        {"model_id": model_id, "messages": messages, "params": params},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LLMClient:
    """Thin wrapper around a chat LLM. Use :meth:`from_config` to build it."""

    def __init__(
        self,
        backend: str = "mock",
        model_id: str | None = None,
        params: dict | None = None,
        cache_dir: str | Path | None = None,
        use_cache: bool = True,
        load_in_4bit: bool = True,
        allow_cpu: bool = False,
        seed: int = 42,
    ) -> None:
        if backend not in BACKENDS:
            raise ValueError(f"Unknown LLM backend '{backend}'. Use one of {BACKENDS}")
        if backend in ("transformers", "cache") and not model_id:
            raise ValueError(f"backend '{backend}' requires model_id in configs/llm.yaml")
        self.backend = backend
        self.model_id = model_id or "mock"
        self.params = {"max_new_tokens": 256, "temperature": 0.0, "top_p": 1.0, **(params or {})}
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir and not self.cache_dir.is_absolute():
            self.cache_dir = ROOT / self.cache_dir
        self.use_cache = use_cache and self.cache_dir is not None
        self.load_in_4bit = load_in_4bit
        self.allow_cpu = allow_cpu
        self.seed = seed
        self._model = None
        self._tokenizer = None
        # Diagnostics of the last call (shown in eval traces / UI).
        self.last_from_cache = False
        self.last_latency_ms = 0.0

    # ------------------------------------------------------------------ build
    @classmethod
    def from_config(cls, cfg: dict) -> LLMClient:
        """Build a client from a configs/llm.yaml dict (profiles/env applied)."""
        cfg = resolve_llm_config(cfg)
        backend = cfg.get("backend", "mock")
        return cls(
            backend=backend,
            model_id=cfg.get("model_id") if backend != "mock" else "mock",
            params={k: cfg[k] for k in GEN_PARAMS if k in cfg},
            cache_dir=cfg.get("cache_dir"),
            use_cache=cfg.get("use_cache", True),
            load_in_4bit=cfg.get("load_in_4bit", True),
            allow_cpu=cfg.get("allow_cpu", False),
            seed=cfg.get("seed", 42),
        )

    @property
    def name(self) -> str:
        """Short label for reports, e.g. 'Qwen2.5-7B-Instruct' or 'mock'."""
        return self.model_id.split("/")[-1]

    # --------------------------------------------------------------- generate
    def generate(self, messages: list[dict], **kwargs: Any) -> str:
        """Return the assistant reply for chat ``messages``.

        ``kwargs`` override generation params (max_new_tokens, temperature, top_p).
        Raises :class:`LLMUnavailableError` if the backend cannot run.
        """
        params = {**self.params, **{k: v for k, v in kwargs.items() if k in GEN_PARAMS}}
        t0 = time.perf_counter()
        self.last_from_cache = False

        key = cache_key(self.model_id, messages, params)
        cached = self._cache_get(key) if self.backend != "mock" else None
        if cached is not None:
            self.last_from_cache = True
            response = cached
        elif self.backend == "mock":
            response = mock_generate(messages)
        elif self.backend == "cache":
            logger.info("LLM cache miss for %s, falling back to mock", self.model_id)
            response = mock_generate(messages)
        else:
            response = self._transformers_generate(messages, params)
            self._cache_put(key, messages, params, response)

        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        return response

    # ------------------------------------------------------------------ cache
    def _cache_path(self, key: str) -> Path:
        assert self.cache_dir is not None
        return self.cache_dir / f"{key}.json"

    def _cache_get(self, key: str) -> str | None:
        if not self.use_cache:
            return None
        path = self._cache_path(key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))["response"]
        except (json.JSONDecodeError, KeyError, OSError):
            logger.warning("Broken cache entry %s, ignoring", path)
            return None

    def _cache_put(self, key: str, messages: list[dict], params: dict, response: str) -> None:
        if not self.use_cache:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        record = {"model_id": self.model_id, "params": params, "messages": messages, "response": response}
        tmp = self._cache_path(key).with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self._cache_path(key))  # atomic: safe if Colab disconnects mid-write

    # ----------------------------------------------------------- transformers
    def load(self) -> None:
        """Load the HF model (transformers backend only). Called lazily by generate()."""
        if self.backend != "transformers" or self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:  # local CPU venv has no torch/transformers
            raise LLMUnavailableError(f"transformers/torch not installed: {e}") from e
        if not torch.cuda.is_available() and not self.allow_cpu:
            raise LLMUnavailableError("CUDA GPU not available (set allow_cpu: true to force CPU)")

        token = _hf_token()
        quant = None
        if self.load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError as e:
                raise LLMUnavailableError(f"bitsandbytes support missing: {e}") from e
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,  # T4 has no bf16
                bnb_4bit_use_double_quant=True,
            )
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, token=token)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id,
                token=token,
                quantization_config=quant,
                torch_dtype=torch.float16,
                device_map="auto",
            )
            self._model.eval()
        except Exception as e:  # noqa: BLE001 - any load failure means "unavailable"
            self._model = self._tokenizer = None
            raise LLMUnavailableError(f"failed to load {self.model_id}: {e}") from e

    def _apply_chat_template(self, messages: list[dict]) -> str:
        tok = self._tokenizer
        try:
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:  # noqa: BLE001 - some templates (e.g. Gemma) reject the system role
            system = "\n".join(m["content"] for m in messages if m["role"] == "system")
            rest = [dict(m) for m in messages if m["role"] != "system"]
            if system and rest:
                rest[0]["content"] = f"{system}\n\n{rest[0]['content']}"
            return tok.apply_chat_template(rest, tokenize=False, add_generation_prompt=True)

    def _transformers_generate(self, messages: list[dict], params: dict) -> str:
        self.load()
        import torch

        prompt = self._apply_chat_template(messages)
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        do_sample = float(params.get("temperature", 0.0)) > 0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(params.get("max_new_tokens", 256)),
            "do_sample": do_sample,
            "pad_token_id": self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
        }
        if do_sample:
            torch.manual_seed(self.seed)
            gen_kwargs.update(temperature=float(params["temperature"]), top_p=float(params.get("top_p", 1.0)))
        else:  # silence "temperature is set but do_sample=False" warnings
            gen_kwargs.update(temperature=None, top_p=None, top_k=None)
        try:
            with torch.no_grad():
                out = self._model.generate(**inputs, **gen_kwargs)
        except torch.cuda.OutOfMemoryError as e:
            torch.cuda.empty_cache()
            raise LLMUnavailableError(f"CUDA OOM during generation: {e}") from e
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def _hf_token() -> str | None:
    """HF token from the environment or a local .env file (never hard-coded)."""
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass
    return os.environ.get("HF_TOKEN") or None


# ---------------------------------------------------------------- mock backend
_ARTICLE_RE = re.compile(r"^\[(KB-\d+)\] Title: (.*)$")
_STEP_RE = re.compile(r"^\d+\.\s+(.*)$")


def _parse_prompt(user_prompt: str) -> tuple[list[dict], str]:
    """Extract articles and the customer message from a prompt built by prompts.build_messages."""
    articles: list[dict] = []
    message_lines: list[str] = []
    section = None
    for line in user_prompt.splitlines():
        if line == prompts.ARTICLES_HEADER:
            section = "articles"
            continue
        if line in (prompts.CONVERSATION_HEADER, prompts.INSTRUCTION_FOOTER):
            section = None
            continue
        if line == prompts.MESSAGE_HEADER:
            section = "message"
            continue
        if section == "articles":
            m = _ARTICLE_RE.match(line)
            if m:
                articles.append({"kb_id": m.group(1), "title": m.group(2), "symptoms": "", "steps": []})
            elif articles and line.startswith("Applies when: "):
                articles[-1]["symptoms"] = line[len("Applies when: "):]
            elif articles and _STEP_RE.match(line):
                articles[-1]["steps"].append(_STEP_RE.match(line).group(1))
        elif section == "message":
            message_lines.append(line)
    return articles, "\n".join(message_lines).strip()


def mock_generate(messages: list[dict], max_steps: int = 3) -> str:
    """Deterministic extractive answer: steps of the best-overlapping article.

    Returns the refusal marker when no article shares enough words with the
    customer message. This is a weak baseline, not a real model.
    """
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    marker_match = re.search(r"exactly one word: (\S+)", system)
    marker = marker_match.group(1) if marker_match else prompts.DEFAULT_REFUSAL_MARKER
    user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    articles, message = _parse_prompt(user)

    query = content_tokens(message)
    best, best_overlap = None, 0
    for article in articles:
        overlap = len(query & content_tokens(f"{article['title']} {article['symptoms']}"))
        if overlap > best_overlap:
            best, best_overlap = article, overlap
    enough = best_overlap >= 2 or (query and best_overlap / len(query) >= 0.34)
    if best is None or not best["steps"] or not enough:
        return marker

    kb_id = best["kb_id"]
    sentences = ["Thank you for contacting Union Mobile, I am happy to help."]
    for step in best["steps"][:max_steps]:
        sentences.append(f"{step.rstrip('.')} [{kb_id}].")
    return " ".join(sentences)
