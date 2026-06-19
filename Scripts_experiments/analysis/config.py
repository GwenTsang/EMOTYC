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

XLSX_PATHS = {
    "CyberAggAdo": PROJECT_ROOT / "data" / "CyberAdoAgg_gold_global_total_latest.xlsx",
}


def resolve_xlsx_paths(xlsx_dir=None, overrides=None):
    """Resolve the four domain XLSX paths from defaults, a directory, and/or explicit overrides."""
    paths = {domain: Path(path) for domain, path in XLSX_PATHS.items()}

    if xlsx_dir is not None:
        root = Path(xlsx_dir)
        if not root.exists():
            raise FileNotFoundError(f"Input XLSX directory not found: {root}")

        for domain, filenames in XLSX_FILENAMES_BY_DOMAIN.items():
            slug = domain.lower()
            candidates = [root / filename for filename in filenames]
            candidates.extend(root.glob(f"{slug}/**/*.xlsx"))
            candidates.extend(root.glob(f"**/{slug}*.xlsx"))

            chosen = next((candidate for candidate in candidates if Path(candidate).exists()), None)
            if chosen is None:
                raise FileNotFoundError(
                    f"Could not resolve an XLSX file for domain '{domain}' from directory: {root}"
                )
            paths[domain] = Path(chosen)

    if overrides:
        for domain, path in overrides.items():
            if path is None:
                continue
            canonical_domain = canonicalize_domain_name(domain)
            if canonical_domain not in XLSX_PATHS:
                raise KeyError(f"Unknown domain for XLSX override: {domain}")
            paths[canonical_domain] = Path(path)

    missing = [f"{domain}: {path}" for domain, path in paths.items() if not Path(path).exists()]
    if missing:
        raise FileNotFoundError(
            "Some XLSX inputs do not exist:\n - " + "\n - ".join(missing)
        )

    return paths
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
