"""Package canonique pour les workflows locaux d'évaluation EMOTYC."""

from EMOTYC.common.common import (
    ALL_LABELS,
    ANNOTATION_GOLD_TO_EMOTYC,
    DISPLAY_NAMES,
    EMOTYC_LABEL2ID,
    THRESHOLD,
    EmotycPredictor,
    build_context_texts,
    compute_group_metrics,
    compute_metrics,
    format_input,
    get_predictor,
    labels_to_gold_matrix,
    load_gold_xlsx,
)

__all__ = [
    "ALL_LABELS",
    "ANNOTATION_GOLD_TO_EMOTYC",
    "DISPLAY_NAMES",
    "EMOTYC_LABEL2ID",
    "THRESHOLD",
    "EmotycPredictor",
    "build_context_texts",
    "compute_group_metrics",
    "compute_metrics",
    "format_input",
    "get_predictor",
    "labels_to_gold_matrix",
    "load_gold_xlsx",
]
