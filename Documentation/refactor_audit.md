# Audit de refactorisation EMOTYC

Audit realise apres migration du code utile de `Eval-EMOTYC` vers
`emotyc_eval/`.

## Etat observe

- Taille du workspace local : environ 904 Mo, principalement due aux deux ONNX
  locaux dans `model_onnx/EMOTYC_ONNX_repo/`.
- Fichiers de resultats suivis par Git : 242 chemins sous `results/` et
  `experimentations/error_analysis_results/`.
- Code Python suivi avant migration : 19 fichiers, environ 8 078 lignes.
- Code Python total apres migration : environ 14 981 lignes en incluant
  `emotyc_eval/`.
- Dependances : 17 dependances directes dans `requirements.txt`, toutes non
  bornees.
- Tests : aucun fichier de test detecte.

## Priorites

### P0 - Stabiliser les frontieres de code

Le depot contient maintenant deux familles de code :

- `scripts/` et `experimentations/`, historiques et orientes execution directe.
- `emotyc_eval/`, package reutilisable migre depuis `Eval-EMOTYC`.

Prochaine etape recommandee : faire de `emotyc_eval` le package canonique pour
les constantes, l'inference ONNX, les metriques et les entrees CLI simples. Les
scripts historiques doivent devenir des wrappers minces ou etre deplaces dans le
package.

Indices locaux :

- `scripts/emotyc_batch_predict.py` et `scripts/emotyc_pipeline.py` modifient
  encore `sys.path` pour importer un script voisin.
- `Comparaison_*.py` contiennent encore de la logique ONNX dupliquee malgre le
  remplacement de l'import croise vers `Eval-EMOTYC`.

### P1 - Centraliser le schema des labels

Les labels et mappings sont dupliques dans plusieurs endroits :

- `emotyc_eval/common.py`
- `scripts/emotyc_predict.py`
- `scripts/emotyc_batch_predict.py`
- `experimentations/analysis/config.py`
- `experimentations/distribution_analysis.py`

Risque : divergence silencieuse entre ordre modele, noms accentues et noms ASCII.
Action conseillee : creer `emotyc_eval/schema.py`, y placer `EMOTYC_LABEL2ID`,
les groupes, les aliases gold et les noms d'affichage, puis migrer les imports.

### P1 - Unifier les chemins d'inference

Trois implementations d'inference coexistent :

- PyTorch/Hugging Face dans `scripts/emotyc_predict.py`
- ONNX migree dans `emotyc_eval/common.py`
- ONNX specifique analyse d'erreurs dans `experimentations/analysis/inference.py`

Risque : resultats differents selon le script, seuils et templates divergents,
maintenance triple. Action conseillee : garder une seule implementation ONNX
canonique et faire appeler cette implementation par les pipelines.

### P1 - Sortir les artefacts generes du suivi Git

Le depot suit beaucoup de sorties d'experimentation : CSV, JSON, PNG, rapports
generes. Ces artefacts rendent le depot difficile a relire et augmentent le
bruit de diff.

Action conseillee :

- garder seulement les rapports de reference rediges dans `Documentation/` ;
- deplacer les sorties regenerables vers `results/` ignore ou vers un stockage
  d'artefacts ;
- supprimer les `.pyc` du suivi Git. Cette migration supprime deja les deux
  `.pyc` suivis et ajoute les regles Python dans `.gitignore`.

### P2 - Clarifier l'installation

Deux scripts d'installation coexistent :

- `setup.sh`, qui telecharge `model_onnx/model.onnx`
- `setup_onnx_repo.sh`, qui telecharge
  `model_onnx/EMOTYC_ONNX_repo/{EMOTYC_1,EMOTYC_2}/model.onnx`

Le code actuel supporte les deux dispositions, mais l'experience utilisateur
reste ambigue. Action conseillee : garder un seul setup documente, avec une
option explicite `--model-name` ou variable `EMOTYC_MODEL_NAME`.

### P2 - Encadrer les dependances

`requirements.txt` n'a aucune borne de version. C'est fragile pour `pandas`,
`scikit-learn`, `onnxruntime`, `tokenizers`, `torch`, `transformers`, `shap` et
`mlxtend`.

Action conseillee :

- creer `requirements.in` ou `pyproject.toml` ;
- separer les extras : `inference`, `analysis`, `dev`, `docs` ;
- figer un lockfile pour les runs reproductibles.

### P2 - Ajouter des tests de fumee

Tests minimum utiles :

- ordre des 19 labels et groupes ;
- mapping gold accentue vers labels ASCII ;
- `resolve_model_artifacts` avec les deux layouts ONNX ;
- `compute_metrics` sur un petit exemple ;
- `python -m ... --help` pour les CLI ;
- chargement d'un XLSX minimal.

### P3 - Nettoyer les scripts morts ou redondants

Candidats a fusionner ou deprecier apres validation fonctionnelle :

- `scripts/emotyc_predict.py` face a `emotyc_eval.predict_xlsx`
- `scripts/emotyc_batch_predict.py` et `scripts/emotyc_pipeline.py` face a
  `emotyc_eval.orchestrate_folder` et au sanity check
- `Comparaison_templateBCA_NoContext.py` et `Comparaison_ContextNoTemplate.py`,
  qui devraient devenir un seul module parametre
- `experimentations/distribution_analysis.py`, qui reference des chemins Windows
  historiques et un ordre de labels local

## Plan de refactor recommande

1. Extraire `emotyc_eval/schema.py` et migrer tous les imports de labels.
2. Extraire `emotyc_eval/inference.py` depuis `emotyc_eval.common` et
   `experimentations/analysis/inference.py`.
3. Transformer les scripts racine en wrappers `python -m`.
4. Deplacer ou ignorer les sorties regenerables.
5. Ajouter une suite `tests/` de fumee avant toute suppression de code.
6. Supprimer les chemins historiques ou les garder avec avertissement de
   deprecation pendant une version.

