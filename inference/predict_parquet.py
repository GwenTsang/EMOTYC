#!/usr/bin/env python3
"""
Inférence EMOTYC sur fichier Parquet avec ONNX.
Charge le modèle EMOTYC au format ONNX, applique les prédictions
sur le corpus de test TTK au format Parquet, et exporte un résumé JSON.
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd

from EMOTYC.common.common import (
    ALL_LABELS,
    EMOTYC_LABEL2ID,
    THRESHOLD,
    compute_group_metrics,
    get_predictor,
    write_json,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARQUET_PATH = os.path.join(REPO_ROOT, "golds", "TTK_test.parquet")
OUT_DIR      = os.path.join(REPO_ROOT, "results")
BATCH_SIZE   = 910

# Mapping colonne parquet → labels EMOTYC qu'elle alimente
_PARQUET_COL_TO_LABELS = {
    "Emo":        ["Emo"],
    "types":      ["Base", "Complexe"],
    "modes":      ["Comportementale", "Designee", "Montree", "Suggeree"],
    "categories": [
        "Admiration", "Autre", "Colere", "Culpabilite", "Degout",
        "Embarras", "Fierte", "Jalousie", "Joie", "Peur",
        "Surprise", "Tristesse",
    ],
}


def format_inputs(df):
    eos = "</s>"
    texts = []
    for prev, sent, nxt in zip(
        df["previous_sentence"], df["target_sentence"], df["next_sentence"]
    ):
        prev = prev if isinstance(prev, str) else eos
        nxt  = nxt  if isinstance(nxt, str)  else eos
        texts.append(f"before:{prev}{eos}current: {sent}{eos}after:{nxt}{eos}")
    return texts


def build_gold(df):
    N = len(df)
    gold = np.zeros((N, 19), dtype=np.int8)

    # Emo : chaîne "0"/"1"
    gold[:, EMOTYC_LABEL2ID["Emo"]] = df["Emo"].astype(int).values

    # Colonnes array (types, modes, categories)
    for col, labels in _PARQUET_COL_TO_LABELS.items():
        if col == "Emo":
            continue
        series = df[col]
        for label in labels:
            idx = EMOTYC_LABEL2ID[label]
            gold[:, idx] = series.apply(lambda arr: int(label in arr)).values

    return gold


# ── Main ────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Inférence EMOTYC ONNX sur le test TTK parquet.")
    parser.add_argument("--parquet", default=PARQUET_PATH, help="Fichier parquet TTK.")
    parser.add_argument("--out-dir", default=OUT_DIR, help="Dossier de sortie.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Taille du batch.")
    parser.add_argument("--model-dir", default=None, help="Dossier des artefacts ONNX (défaut: ./model_onnx)")
    parser.add_argument("--model-name", default="EMOTYC_2", help="Nom du sous-modèle ONNX si dépôt EMOTYC_1/EMOTYC_2")
    args = parser.parse_args()

    if not os.path.exists(args.parquet):
        sys.exit(f"ERREUR : Fichier Parquet introuvable à {args.parquet}")

    # 1. Gold
    df = pd.read_parquet(args.parquet)
    gold = build_gold(df)
    N = len(df)
    print(f"Gold chargé : {N} phrases, 19 labels")

    # 2. Modèle
    try:
        predictor = get_predictor(model_dir=args.model_dir or None, model_name=args.model_name)
    except Exception as e:
        sys.exit(f"ERREUR lors du chargement du modèle : {e}")

    # 3. Inputs formatés (contexte utilisé car présent dans le parquet)
    texts = format_inputs(df)

    # 4. Inférence
    print(f"Inférence sur {N} phrases (batch_size={args.batch_size})…")
    probs = predictor.predict_texts(texts, batch_size=args.batch_size)
    pred = (probs >= THRESHOLD).astype(np.int8)
    print(f"Inférence terminée — shape: {probs.shape}")

    # 5. Métriques par groupe
    group_metrics = compute_group_metrics(gold, pred, ALL_LABELS)

    for group, m in group_metrics.items():
        print(f"\n── {m['display_name']} ({', '.join(m['labels'])}) ──")
        print(f"   Macro F1  : {m['macro_f1']}")
        print(f"   Precision : {m['precision']}")
        print(f"   Recall    : {m['recall']}")

    # 6. Export JSON
    os.makedirs(args.out_dir, exist_ok=True)
    summary = {
        "source": os.path.basename(args.parquet),
        "n_samples": N,
        "threshold": THRESHOLD,
        "group_metrics": group_metrics,
    }
    out = os.path.join(args.out_dir, "emotyc_parquet_summary.json")
    write_json(out, summary)
    print(f"Résumé exporté : {out}")


if __name__ == "__main__":
    main()
