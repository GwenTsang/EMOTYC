#!/usr/bin/env python3
"""
Compare EMOTYC_1 and EMOTYC_2 with adjacent strings injected without BCA tags.

The target row i is evaluated against the gold labels of row i, while the model
input may include TEXT[i-1] and TEXT[i+1]. No before/current/after template is
used in these context variants.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_DIR = SCRIPT_DIR.parent
EVAL_EMOTYC_DIR = WORKSPACE_DIR / "Eval-EMOTYC"
if str(EVAL_EMOTYC_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_EMOTYC_DIR))

from common import (  # noqa: E402
    ALL_LABELS,
    EMOTION_LABELS,
    compute_group_f1_from_per_label,
    compute_metrics,
    load_gold_xlsx,
    write_json,
)


MODEL_REPO_REL = Path("model_onnx") / "EMOTYC_ONNX_repo"
DEFAULT_XLSX = Path("data") / "CyberAdoAgg_gold_global_total_latest.xlsx"
DEFAULT_MODEL_1_PATH = MODEL_REPO_REL / "EMOTYC_1" / "model.onnx"
DEFAULT_MODEL_2_PATH = MODEL_REPO_REL / "EMOTYC_2" / "model.onnx"
DEFAULT_CONFIG_PATH = MODEL_REPO_REL / "config.json"
DEFAULT_TOKENIZER_PATH = MODEL_REPO_REL / "tokenizer.json"
DEFAULT_OUT_DIR = (
    Path("experimentations")
    / "error_analysis_results"
    / "comparaison_context_no_template"
)


def resolve_repo_path(path: Path) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (SCRIPT_DIR / path).resolve()


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(SCRIPT_DIR))
    except ValueError:
        return str(path)


def labels_from_config(config_path: Path) -> list[str]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    raw = config.get("id2label", {})
    return [raw.get(str(index), f"LABEL_{index}") for index in range(len(raw))]


def assert_label_order(config_path: Path) -> None:
    labels = labels_from_config(config_path)
    if labels != ALL_LABELS:
        raise SystemExit(f"Ordre des labels incompatible dans {config_path}")


def load_tokenizer(tokenizer_path: Path) -> Any:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.enable_truncation(max_length=512)
    return tokenizer


def sigmoid(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float32, copy=False)
    out = np.empty_like(x, dtype=np.float32)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    return out


def encode_batch(
    *,
    tokenizer: Any,
    texts: list[str],
    pad_id: int,
    input_names: set[str],
) -> dict[str, np.ndarray]:
    encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
    max_len = max((len(encoding.ids) for encoding in encodings), default=1)
    max_len = max(max_len, 1)

    input_ids = np.full((len(encodings), max_len), pad_id, dtype=np.int64)
    attention_mask = np.zeros((len(encodings), max_len), dtype=np.int64)

    for row_index, encoding in enumerate(encodings):
        ids = encoding.ids or [pad_id]
        input_ids[row_index, : len(ids)] = ids
        attention_mask[row_index, : len(ids)] = 1

    inputs: dict[str, np.ndarray] = {"input_ids": input_ids}
    if "attention_mask" in input_names:
        inputs["attention_mask"] = attention_mask
    if "token_type_ids" in input_names:
        inputs["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
    return inputs


def load_onnx_session(model_path: Path, intra_threads: int) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = intra_threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.enable_cpu_mem_arena = True
    options.enable_mem_pattern = True
    options.log_severity_level = 3

    providers = ["CPUExecutionProvider"]
    available_providers = ort.get_available_providers()
    if "CUDAExecutionProvider" in available_providers:
        providers.insert(0, "CUDAExecutionProvider")
    return ort.InferenceSession(str(model_path), sess_options=options, providers=providers)


def predict_with_session(
    *,
    session: Any,
    texts: list[str],
    tokenizer: Any,
    batch_size: int,
) -> np.ndarray:
    input_names = {inp.name for inp in session.get_inputs()}
    pad_id = tokenizer.token_to_id("<pad>")
    if pad_id is None:
        pad_id = 1

    all_logits: list[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        inputs = encode_batch(
            tokenizer=tokenizer,
            texts=texts[start : start + batch_size],
            pad_id=int(pad_id),
            input_names=input_names,
        )
        logits = np.asarray(session.run(None, inputs)[0], dtype=np.float32)
        if logits.ndim == 1:
            logits = logits.reshape(1, -1)
        all_logits.append(logits)

    return sigmoid(np.vstack(all_logits))


def nonempty(parts: list[str]) -> list[str]:
    return [part.strip() for part in parts if part and part.strip()]


def current_only(prev_text: str, text: str, next_text: str) -> str:
    return text


def context_space(prev_text: str, text: str, next_text: str) -> str:
    return " ".join(nonempty([prev_text, text, next_text]))


def context_period(prev_text: str, text: str, next_text: str) -> str:
    return ". ".join(nonempty([prev_text, text, next_text]))


def context_eos_compact(prev_text: str, text: str, next_text: str) -> str:
    return "</s>".join(nonempty([prev_text, text, next_text]))


def context_eos_spaced(prev_text: str, text: str, next_text: str) -> str:
    return " </s> ".join(nonempty([prev_text, text, next_text]))


def context_s_eos_wrapped(prev_text: str, text: str, next_text: str) -> str:
    return "".join(f"<s>{part}</s>" for part in nonempty([prev_text, text, next_text]))


VARIANT_BUILDERS: dict[str, Callable[[str, str, str], str]] = {
    "current_only_raw": current_only,
    "ctx_space": context_space,
    "ctx_period": context_period,
    "ctx_eos_compact": context_eos_compact,
    "ctx_eos_spaced": context_eos_spaced,
    "ctx_s_eos_wrapped": context_s_eos_wrapped,
}

DEFAULT_VARIANTS = [
    "current_only_raw",
    "ctx_space",
    "ctx_period",
    "ctx_eos_compact",
    "ctx_eos_spaced",
    "ctx_s_eos_wrapped",
]


def build_variant_inputs(sentences: list[str], variant: str) -> list[str]:
    builder = VARIANT_BUILDERS[variant]
    n = len(sentences)
    texts = []
    for index, sentence in enumerate(sentences):
        prev_sentence = sentences[index - 1] if index > 0 else ""
        next_sentence = sentences[index + 1] if index < n - 1 else ""
        texts.append(builder(prev_sentence, sentence, next_sentence))
    return texts


def compact_global_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    keys = ("micro_f1", "macro_f1", "exact_match", "exact_match_count", "n_samples", "n_labels")
    compact = {}
    for key in keys:
        if key not in metrics:
            continue
        value = metrics[key]
        compact[key] = round(value, 4) if isinstance(value, float) and math.isfinite(value) else value
    return compact


def subset_binary_metrics(
    *,
    gold: np.ndarray,
    pred: np.ndarray,
    labels: list[str],
) -> dict[str, Any]:
    indices = [ALL_LABELS.index(label) for label in labels]
    g = gold[:, indices].astype(np.int8)
    p = pred[:, indices].astype(np.int8)
    tp = int(((g == 1) & (p == 1)).sum())
    fp = int(((g == 0) & (p == 1)).sum())
    fn = int(((g == 1) & (p == 0)).sum())
    errors = int((g != p).sum())
    denom = 2 * tp + fp + fn
    return {
        "n_labels": len(indices),
        "micro_f1": round(float(2 * tp / denom), 4) if denom else 0.0,
        "hamming": round(float(errors / g.size), 4) if g.size else 0.0,
        "exact_match": round(float((g == p).all(axis=1).mean()), 4) if len(g) else 0.0,
        "errors": errors,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def build_summary(
    *,
    model_name: str,
    model_path: Path,
    variant: str,
    probs: np.ndarray,
    gold: np.ndarray,
    threshold: float,
    source_xlsx: Path,
    tokenizer_path: Path,
) -> dict[str, Any]:
    pred = (probs >= threshold).astype(np.int8)
    per_label, global_metrics = compute_metrics(gold, pred, ALL_LABELS)
    group_macro_f1 = compute_group_f1_from_per_label(per_label)
    return {
        "model_name": model_name,
        "model_path": display_path(model_path),
        "source_xlsx": display_path(source_xlsx),
        "variant": variant,
        "template": None,
        "use_context": variant != "current_only_raw",
        "input_policy": "no_bca_adjacent_strings" if variant != "current_only_raw" else "raw_current_only",
        "threshold": threshold,
        "add_special_tokens": False,
        "tokenizer_path": display_path(tokenizer_path),
        "global_metrics": compact_global_metrics(global_metrics),
        "group_macro_f1": group_macro_f1,
        "emotions_12_metrics": {
            "macro_f1": group_macro_f1.get("emotions"),
            **subset_binary_metrics(gold=gold, pred=pred, labels=EMOTION_LABELS),
        },
        "per_label": per_label,
    }


def write_summary_csv(path: Path, summaries: list[dict[str, Any]]) -> None:
    rows = []
    for summary in summaries:
        global_metrics = summary["global_metrics"]
        emotions = summary["emotions_12_metrics"]
        groups = summary["group_macro_f1"]
        rows.append(
            {
                "variant": summary["variant"],
                "model": summary["model_name"],
                "all19_micro_f1": global_metrics["micro_f1"],
                "all19_macro_f1": global_metrics["macro_f1"],
                "all19_exact_match": global_metrics["exact_match"],
                "emotions12_micro_f1": emotions["micro_f1"],
                "emotions12_macro_f1": emotions["macro_f1"],
                "emotions12_hamming": emotions["hamming"],
                "emotions12_exact_match": emotions["exact_match"],
                "meta_macro_f1": groups.get("meta"),
                "modes_macro_f1": groups.get("modes"),
                "types_macro_f1": groups.get("types"),
            }
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare EMOTYC_1 and EMOTYC_2 with adjacent context but no BCA template."
    )
    parser.add_argument("--xlsx", type=Path, default=DEFAULT_XLSX, help="Gold XLSX file")
    parser.add_argument("--model-1-name", default="EMOTYC_1")
    parser.add_argument("--model-2-name", default="EMOTYC_2")
    parser.add_argument("--model-1-path", type=Path, default=DEFAULT_MODEL_1_PATH)
    parser.add_argument("--model-2-path", type=Path, default=DEFAULT_MODEL_2_PATH)
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--tokenizer-path", type=Path, default=DEFAULT_TOKENIZER_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--intra-threads", type=int, default=2)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=sorted(VARIANT_BUILDERS),
        default=DEFAULT_VARIANTS,
        help="Input variants to evaluate",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    xlsx_path = resolve_repo_path(args.xlsx)
    model_paths = {
        args.model_1_name: resolve_repo_path(args.model_1_path),
        args.model_2_name: resolve_repo_path(args.model_2_path),
    }
    config_path = resolve_repo_path(args.config_path)
    tokenizer_path = resolve_repo_path(args.tokenizer_path)
    out_dir = resolve_repo_path(args.out_dir)

    assert_label_order(config_path)
    _, sentences, gold = load_gold_xlsx(str(xlsx_path))
    tokenizer = load_tokenizer(tokenizer_path)

    sessions = {}
    for model_name, model_path in model_paths.items():
        print(f"Loading {model_name}: {display_path(model_path)}", flush=True)
        sessions[model_name] = load_onnx_session(model_path, args.intra_threads)

    summaries: list[dict[str, Any]] = []
    for variant in args.variants:
        texts = build_variant_inputs(sentences, variant)
        print(f"\nVariant {variant}: {len(texts)} inputs", flush=True)
        for model_name, session in sessions.items():
            print(f"  Inference {model_name}...", flush=True)
            probs = predict_with_session(
                session=session,
                texts=texts,
                tokenizer=tokenizer,
                batch_size=args.batch_size,
            )
            summary = build_summary(
                model_name=model_name,
                model_path=model_paths[model_name],
                variant=variant,
                probs=probs,
                gold=gold,
                threshold=args.threshold,
                source_xlsx=xlsx_path,
                tokenizer_path=tokenizer_path,
            )
            summaries.append(summary)
            write_json(out_dir / f"{variant}__{model_name}_summary.json", summary)

    comparison = {
        "source_xlsx": display_path(xlsx_path),
        "conditions": {
            "template": None,
            "context": "adjacent strings i-1 and i+1 for context variants",
            "threshold": args.threshold,
            "add_special_tokens": False,
            "tokenizer_path": display_path(tokenizer_path),
            "config_path": display_path(config_path),
            "variants": args.variants,
        },
        "models": {name: display_path(path) for name, path in model_paths.items()},
        "metrics": summaries,
    }
    write_json(out_dir / "comparison_summary.json", comparison)
    write_summary_csv(out_dir / "summary_metrics.csv", summaries)

    print("\nComparaison globale")
    print(
        "variant\tmodel\tall19_micro\tall19_macro\tall19_exact\t"
        "emo12_micro\temo12_macro\temo12_hamming"
    )
    for summary in summaries:
        global_metrics = summary["global_metrics"]
        emotions = summary["emotions_12_metrics"]
        print(
            f"{summary['variant']}\t{summary['model_name']}\t"
            f"{global_metrics['micro_f1']:.4f}\t{global_metrics['macro_f1']:.4f}\t"
            f"{global_metrics['exact_match']:.4f}\t{emotions['micro_f1']:.4f}\t"
            f"{emotions['macro_f1']:.4f}\t{emotions['hamming']:.4f}"
        )
    print(f"\nSummaries written to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
