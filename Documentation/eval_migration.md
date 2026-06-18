# Migration du code Eval-EMOTYC

Ce document trace la consolidation du code utile de `Eval-EMOTYC` dans ce
depot. Les donnees, resultats generes et documents LaTeX de restitution n'ont
pas ete importes en bloc.

## Code migre

Le code migre vit dans le package `emotyc_eval/` et s'execute depuis la racine
du depot avec `python -m`.

| Ancien fichier `Eval-EMOTYC` | Nouveau module `EMOTYC` | Role |
|:--|:--|:--|
| `common.py` | `emotyc_eval.common` | labels, metriques, format BCA, inference ONNX |
| `emotyc_predict.py` | `emotyc_eval.predict_xlsx` | inference ONNX sur XLSX gold |
| `emotyc_predict_parquet.py` | `emotyc_eval.predict_parquet` | inference ONNX sur parquet TTK |
| `orchestrate_emotyc_folder.py` | `emotyc_eval.orchestrate_folder` | inference sur un dossier de XLSX |
| `baseline_classifiers.py` | `emotyc_eval.baseline_classifiers` | baselines TF-IDF/SVM/RF |
| `prepare_xlsx_samples.py` | `emotyc_eval.prepare_xlsx_samples` | echantillonnage XLSX |
| `dataviz_scripts/*.py` | `emotyc_eval.dataviz.*` | rapports HTML/SVG, heatmap, tables/plots |

Les scripts `Comparaison_templateBCA_NoContext.py` et
`Comparaison_ContextNoTemplate.py` importent maintenant `emotyc_eval.common` au
lieu d'ajouter `/workspaces/workspace/Eval-EMOTYC` au `sys.path`.

## Commandes principales

Inference ONNX sur un fichier XLSX :

```bash
python -m emotyc_eval.predict_xlsx \
  --xlsx data/CyberAdoAgg_gold_global_total_latest.xlsx \
  --out_dir results/cyberaggado_onnx \
  --model-name EMOTYC_2
```

Inference ONNX sur un dossier de XLSX :

```bash
python -m emotyc_eval.orchestrate_folder \
  results/prepared_xlsx_samples/subsets \
  --groups \
  --model-name EMOTYC_2
```

Preparation d'echantillons a partir de `new_golds/` :

```bash
python -m emotyc_eval.prepare_xlsx_samples \
  --sample-size 50 \
  --seed 42 \
  --out-dir results/prepared_xlsx_samples/subsets
```

Baselines TF-IDF :

```bash
python -m emotyc_eval.baseline_classifiers \
  --xlsx data/CyberAdoAgg_gold_global_total_latest.xlsx \
  --emotyc-summary results/cyberaggado_onnx/emotyc_predictions_summary.json
```

Conversion d'un resume JSON en HTML :

```bash
python -m emotyc_eval.dataviz.json_summary_to_html \
  --json results/cyberaggado_onnx/emotyc_predictions_summary.json \
  --out results/cyberaggado_onnx/rapport.html \
  --groups
```

## Modeles ONNX supportes

`emotyc_eval.common.resolve_model_artifacts` supporte les deux dispositions
locales existantes :

- `model_onnx/model.onnx`, `model_onnx/tokenizer.json`, `model_onnx/config.json`
- `model_onnx/EMOTYC_ONNX_repo/EMOTYC_1/model.onnx` ou
  `model_onnx/EMOTYC_ONNX_repo/EMOTYC_2/model.onnx`, avec tokenizer/config a la
  racine du depot ONNX

Les variables d'environnement `EMOTYC_MODEL_DIR`, `EMOTYC_MODEL_NAME`,
`EMOTYC_ONNX_PATH`, `EMOTYC_TOKENIZER_PATH` et `EMOTYC_CONFIG_PATH` restent
prises en charge.

## Non migre volontairement

- `latex/` de `Eval-EMOTYC` : support de presentation, pas code runtime.
- `results/` de `Eval-EMOTYC` : sorties regenerables.
- `golds/TTK_test.parquet` et `golds/emotexttokids_gold_flat.xlsx` : donnees
  d'evaluation externes. Les scripts acceptent des chemins CLI pour les fournir.
