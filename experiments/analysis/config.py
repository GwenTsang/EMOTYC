# -*- coding: utf-8 -*-
"""
Configuration — Constants, Paths, Label Mappings, Thresholds
═══════════════════════════════════════════════════════════════

Single source of truth for all constants used across the pipeline.
"""

from pathlib import Path

from EMOTYC.common.common import (
    ALL_19,
    ANNOTATION_GROUPS,
    BASIC_EMOTIONS,
    COMPLEX_EMOTIONS,
    EMOTION_12,
    FULL_GOLD_TO_EMOTYC,
    GOLD_COLUMN_ALIASES,
    META_LABELS,
    MODES_4,
    THRESHOLD,
    TYPES_2,
)

# ═══════════════════════════════════════════════════════════════════════════
#  PATHS
# ═══════════════════════════════════════════════════════════════════════════

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

XLSX_PATH = PROJECT_ROOT / "data" / "CyberAdoAgg_gold_global_total_latest.xlsx"


def resolve_xlsx_path(xlsx_path=None):
    """Resolve the single input XLSX path from the CLI value or the default."""
    path = Path(xlsx_path).expanduser() if xlsx_path is not None else XLSX_PATH
    if not path.is_absolute() and not path.exists():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(f"Input XLSX file not found: {path}")
    if path.suffix.lower() != ".xlsx":
        raise ValueError(f"Input file must be an .xlsx file: {path}")

    return path


DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experimentations" / "error_analysis_results"

# ═══════════════════════════════════════════════════════════════════════════
#  FEATURE DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════════

BINARY_FEATURES = [
    "elongation", "ironie", "insulte", "mépris / haine",
    "argot", "abréviation", "interjection",
]

QUALITATIVE_FEATURES = [
    "ROLE", "HATE", "TARGET", "VERBAL_ABUSE",
    "INTENTION", "CONTEXT", "SENTIMENT", "nature_linguistique",
]

TEXT_FEATURES = [
    "text_length", "word_count", "pct_uppercase",
    "has_exclamation", "has_question",
    "mean_span_avg_tok_len", "n_frag_words_in_spans",
    "mean_text_avg_tok_len", "n_frag_words_in_text",
    "n_text_elongated_words", "ratio_text_elongated_words",
]

# Valid values for each qualitative feature (for cleaning)
VALID_VALUES = {
    "ROLE":         {"bully", "victim", "bully_support", "victim_support", "conciliator"},
    "HATE":         {"OAG", "CAG", "NAG"},
    "SENTIMENT":    {"POS", "NEG", "NEU"},
    "TARGET":       {"bully", "victim", "bully_support", "victim_support", "conciliator"},
    "VERBAL_ABUSE": {"BLM", "NCG", "THR", "DNG", "OTH"},
    "INTENTION":    {"ATK", "DFN", "CNS", "AIN", "GSL", "EMP", "CR", "OTH"},
    "CONTEXT":      {"ATK", "DFN", "CNS", "AIN", "GSL", "EMP", "CR", "OTH"},
}
