"""Silver labeling with an open LLM (runs in Colab on a GPU; never run it on a laptop CPU).

Flow (``run_label``):
  unlabeled_sample.jsonl -> prompts -> LLM (batched) -> parse + validate (retry with the error message)
  -> append to a resume cache (jsonl on Google Drive) -> silver_labeled.jsonl (contract format).

The cache is append-only and keyed by ``id`` + ``prompt_version``: if Colab disconnects, run the
same cell again and only missing examples are labelled.

torch / transformers / vllm are imported lazily inside the backends.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Iterable

from triage.data.io import read_jsonl, write_jsonl
from triage.labeling.parse import entities_to_spans, extract_json, merge_sub_intent, validate_label
from triage.labeling.prompt import PROMPT_VERSION, build_messages, json_schema
from triage.utils import ROOT, load_config, set_seed


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


# ---------------------------------------------------------------------------
# Resume cache
# ---------------------------------------------------------------------------
class LabelCache:
    """Append-only jsonl cache: one line per labelled example (the last line for an id wins)."""

    def __init__(self, path: str | Path, prompt_version: str = PROMPT_VERSION):
        self.path = _resolve(path)
        self.prompt_version = prompt_version
        self.items: dict[str, dict] = {}
        if self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:  # a half-written last line after a crash
                        continue
                    if rec.get("prompt_version") == prompt_version:
                        self.items[rec["id"]] = rec

    def __contains__(self, item_id: str) -> bool:
        return item_id in self.items

    def add(self, rec: dict) -> None:
        rec = {**rec, "prompt_version": self.prompt_version}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
        self.items[rec["id"]] = rec


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
class TransformersBackend:
    """HF transformers + bitsandbytes 4-bit, batched greedy generation (works on a Colab T4)."""

    def __init__(self, cfg: dict):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.cfg = cfg
        # Optional local copy of the already-quantized model (e.g. on Google Drive), so a new Colab
        # runtime loads ~5.5 GB of 4-bit weights instead of downloading ~15 GB of fp16 weights again.
        local_dir = cfg.get("local_model_dir") or os.environ.get("TRIAGE_LABELING_MODEL_DIR")
        has_local = bool(local_dir) and (Path(local_dir) / "config.json").exists()
        source = local_dir if has_local else cfg["model_id"]
        print(f"[label] loading model from {'local copy ' + local_dir if has_local else 'HF Hub ' + source}")

        self.tok = AutoTokenizer.from_pretrained(source)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        quant = None
        if cfg.get("load_in_4bit", True) and not has_local:  # a saved 4-bit copy carries its own quant config
            quant = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        self.model = AutoModelForCausalLM.from_pretrained(
            source, quantization_config=quant, device_map="auto", torch_dtype=torch.float16
        )
        self.model.eval()
        if local_dir and not has_local:
            print(f"[label] saving quantized model to {local_dir} (one time, ~5.5 GB)")
            self.model.save_pretrained(local_dir)
            self.tok.save_pretrained(local_dir)
        self.name = cfg["model_id"]  # cache entries keep the original model id

    def generate(self, batch_messages: list[list[dict]]) -> list[str]:
        """Generate answers; on CUDA OOM split the batch in halves instead of failing."""
        import torch

        try:
            return self._generate(batch_messages)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(batch_messages) == 1:
                raise
            mid = len(batch_messages) // 2
            print(f"[label] CUDA OOM on batch of {len(batch_messages)}, retrying as {mid} + {len(batch_messages) - mid}")
            return self.generate(batch_messages[:mid]) + self.generate(batch_messages[mid:])

    def _generate(self, batch_messages: list[list[dict]]) -> list[str]:
        import torch

        prompts = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch_messages]
        enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(
                **enc, max_new_tokens=self.cfg.get("max_new_tokens", 320), do_sample=False,
                pad_token_id=self.tok.pad_token_id,
            )
        return self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


class VLLMBackend:
    """vLLM + AWQ checkpoint with guided JSON decoding and prefix caching (faster; needs `pip install vllm`)."""

    def __init__(self, cfg: dict, schema: dict):
        from vllm import LLM, SamplingParams

        self.cfg = cfg
        self.llm = LLM(
            model=cfg["vllm_model_id"], dtype="half", max_model_len=cfg.get("max_model_len", 4096),
            gpu_memory_utilization=0.90, enable_prefix_caching=True, seed=42,
        )
        kwargs = {"temperature": cfg.get("temperature", 0.0), "max_tokens": cfg.get("max_new_tokens", 320)}
        try:  # vLLM <= 0.10
            from vllm.sampling_params import GuidedDecodingParams

            kwargs["guided_decoding"] = GuidedDecodingParams(json=schema)
        except ImportError:
            try:  # newer vLLM
                from vllm.sampling_params import StructuredOutputsParams

                kwargs["structured_outputs"] = StructuredOutputsParams(json=schema)
            except ImportError:
                print("[label] guided decoding not available in this vLLM version: relying on the prompt")
        self.params = SamplingParams(**kwargs)
        self.name = cfg["vllm_model_id"]

    def generate(self, batch_messages: list[list[dict]]) -> list[str]:
        outs = self.llm.chat(batch_messages, self.params, use_tqdm=False)
        return [o.outputs[0].text for o in outs]


# One loaded model per process: a second run_label() call in the same notebook (smoke test, then the full run)
# reuses it instead of loading another copy into GPU memory.
_BACKENDS: dict[tuple, object] = {}


def make_backend(cfg: dict, taxonomy: dict):
    """Return the backend named in ``cfg['backend']``, loading it only once per process."""
    key = (cfg.get("backend", "transformers"), cfg.get("model_id"), cfg.get("vllm_model_id"), cfg.get("load_in_4bit", True))
    if key not in _BACKENDS:
        _BACKENDS[key] = _create_backend(cfg, taxonomy)
    return _BACKENDS[key]


def _create_backend(cfg: dict, taxonomy: dict):
    """Create the backend named in ``cfg['backend']`` (``auto`` = vllm if importable, else transformers)."""
    name = cfg.get("backend", "transformers")
    if name in ("vllm", "auto"):
        try:
            return VLLMBackend(cfg, json_schema(taxonomy))
        except Exception as e:  # noqa: BLE001 - fall back on any vLLM problem
            if name == "vllm":
                raise
            print(f"[label] vLLM unavailable ({type(e).__name__}: {e}); using transformers")
    return TransformersBackend(cfg)


# ---------------------------------------------------------------------------
# Labeling loop
# ---------------------------------------------------------------------------
def _batches(items: list, size: int) -> Iterable[list]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def label_one_answer(raw: str, record: dict, taxonomy: dict) -> tuple[dict | None, list[str], list[dict]]:
    """Parse + validate one raw answer and compute entity spans for ``record['text']``."""
    label, errors = validate_label(extract_json(raw), taxonomy)
    dropped: list[dict] = []
    if label is not None:
        spans, dropped = entities_to_spans(record["text"], label.pop("entities"))
        label["entities"] = spans
    return label, errors, dropped


def label_records(records: list[dict], backend, cache: LabelCache, taxonomy: dict, cfg: dict,
                  log_every: int = 10) -> None:
    """Label all records that are not in the cache yet (resumable)."""
    todo = [r for r in records if r["id"] not in cache]
    # similar lengths in one batch -> less padding
    todo.sort(key=lambda r: len(r["text"]) + sum(len(t["text"]) for t in r.get("context", [])))
    print(f"[label] {len(records) - len(todo)} cached, {len(todo)} to label with {backend.name}")
    t0, done = time.time(), 0
    bs = cfg.get("batch_size", 8)
    for bi, batch in enumerate(_batches(todo, bs)):
        msgs = [build_messages(r["text"], r.get("context"), taxonomy) for r in batch]
        answers = backend.generate(msgs)
        state = []
        for r, m, raw in zip(batch, msgs, answers):
            label, errors, dropped = label_one_answer(raw, r, taxonomy)
            state.append({"record": r, "messages": m, "raw": raw, "label": label, "errors": errors,
                          "dropped": dropped, "attempts": 1})
        for _ in range(cfg.get("max_retries", 2)):
            bad = [s for s in state if s["label"] is None]
            if not bad:
                break
            retry_msgs = [
                s["messages"] + [
                    {"role": "assistant", "content": s["raw"]},
                    {"role": "user", "content": "Your answer is invalid: " + "; ".join(s["errors"])
                     + ". Return the corrected JSON object only."},
                ]
                for s in bad
            ]
            for s, raw in zip(bad, backend.generate(retry_msgs)):
                label, errors, dropped = label_one_answer(raw, s["record"], taxonomy)
                s.update(raw=raw, label=label, errors=errors, dropped=dropped, attempts=s["attempts"] + 1)
        for s in state:
            cache.add({
                "id": s["record"]["id"], "model": backend.name, "raw": s["raw"], "label": s["label"],
                "valid": s["label"] is not None, "errors": s["errors"], "dropped_entities": s["dropped"],
                "attempts": s["attempts"],
            })
        done += len(batch)
        if bi % log_every == 0:
            rate = done / max(time.time() - t0, 1e-6)
            eta = (len(todo) - done) / max(rate, 1e-6) / 60
            print(f"[label] {done}/{len(todo)}  {rate:.2f} ex/s  ETA {eta:.0f} min")


_PLACEHOLDER_RX = re.compile(r"<[A-Z_]+>")


def build_silver(records: list[dict], cache: LabelCache, taxonomy: dict | None = None) -> tuple[list[dict], dict]:
    """Merge unlabeled records with cached LLM labels into contract-style rows (``label_source='llm'``).

    Invalid answers are kept out of the output and counted in the stats.
    ``split`` is ``unassigned`` here; ``make_splits`` sets train / val / test later.
    Sub-intents merged in taxonomy revision 1.1 are renamed, so an old cache needs no re-labeling.
    """
    taxonomy = taxonomy or load_config("taxonomy")
    stats = {"total": len(records), "labelled": 0, "invalid": 0, "missing": 0, "dropped_entities": 0,
                   "placeholder_entities": 0}
    rows = []
    for r in records:
        c = cache.items.get(r["id"])
        if c is None:
            stats["missing"] += 1
            continue
        if not c.get("valid"):
            stats["invalid"] += 1
            continue
        stats["labelled"] += 1
        stats["dropped_entities"] += len(c.get("dropped_entities", []))
        lab = c["label"]
        # PII placeholders (<ID>, <NAME>, ...) are masking artefacts, not entities
        entities = [e for e in lab["entities"] if not _PLACEHOLDER_RX.search(e["text"])]
        stats["placeholder_entities"] += len(lab["entities"]) - len(entities)
        rows.append({
            "id": r["id"], "conversation_id": r["conversation_id"], "turn_idx": r["turn_idx"],
            "context": r.get("context", []), "text": r["text"],
            "intent": lab["intent"], "sub_intent": merge_sub_intent(lab["intent"], lab["sub_intent"], taxonomy),
            "sentiment": lab["sentiment"], "urgency": lab["urgency"], "entities": entities,
            "label_source": "llm", "split": "unassigned",
            "pool": r.get("pool"), "pre_label": r.get("pre_label"), "llm_model": c.get("model"),
        })
    return rows, stats


def run_label(limit: int | None = None, cache_path: str | None = None, backend: str | None = None,
              input_path: str | None = None, output_path: str | None = None) -> Path:
    """CLI / notebook hook: label ``unlabeled_sample.jsonl`` and write ``silver_labeled.jsonl``.

    ``limit`` labels only the first N examples (smoke test). ``cache_path`` lets Colab keep the cache
    on Google Drive. Re-running continues where it stopped.
    """
    cfg = load_config("labeling")
    if backend:
        cfg["backend"] = backend
    set_seed(42)
    taxonomy = load_config("taxonomy")
    records = read_jsonl(_resolve(input_path or cfg["input"]))
    if limit:
        records = records[:limit]
    cache = LabelCache(cache_path or cfg["cache_path"], cfg.get("prompt_version", PROMPT_VERSION))
    if any(r["id"] not in cache for r in records):
        llm = make_backend(cfg, taxonomy)
        label_records(records, llm, cache, taxonomy, cfg)
    rows, stats = build_silver(records, cache, taxonomy)
    out = _resolve(output_path or cfg["output"])
    write_jsonl(rows, out)
    print(f"[label] stats: {stats} -> {out}")
    return out
