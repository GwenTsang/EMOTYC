# Rapport comparatif — EMOTYC_1 vs EMOTYC_2

Date d’exécution : 2026-06-18. Ce rapport compare deux exports ONNX successifs de la famille EMOTYC, dans l’ordre chronologique fourni : Camembert-base -> EMOTYC_1 -> EMOTYC_2.

## Résumé exécutif

- Les deux modèles ont été évalués sur le même jeu consolidé `CyberAggAdo` : 781 lignes, 12 labels émotionnels utilisés pour `hamming_12`, et sorties ONNX de dimension 19 validées au smoke test.
- `EMOTYC_2` réduit le Hamming moyen de 0.0689 à 0.0635 (-0.5 pts), soit 51 erreurs binaires émotionnelles en moins.
- Le taux d’exact match passe de 41.2% à 47.0% : 99 lignes gagnent un exact match et 54 le perdent.
- Le changement le plus massif concerne les violations de cohérence sur les 19 sorties : `any_violation` tombe de 50.7% à 15.6%.
- La progression n’est pas uniforme : `EMOTYC_2` améliore surtout `Joie`, `Surprise`, `Peur`, `Embarras`, `Autre` et `Colère` en F1, mais dégrade notamment `Tristesse` et `Fierté`, ainsi que certains scores de calibration.

## Conditions expérimentales

| Élément | Valeur |
|---|---|
| Script orchestrateur | `experimentations/error_analysis.py` |
| Étapes exécutées | 23 étapes, de chargement/nettoyage à export structuré |
| Dataset | `/workspaces/workspace/EMOTYC/data/CyberAdoAgg_gold_global_total_latest.xlsx` |
| Nombre de lignes | 781 |
| Domaine | CyberAggAdo |
| Tokenizer | `model_onnx/EMOTYC_ONNX_repo/tokenizer.json` |
| Modèle 1 | `model_onnx/EMOTYC_ONNX_repo/EMOTYC_1/model.onnx` |
| Modèle 2 | `model_onnx/EMOTYC_ONNX_repo/EMOTYC_2/model.onnx` |
| SHA-256 modèle 1 | `e0c18514933453452929c9f699d68e1fd253414dd44046cc9ea77c445fcfd642` |
| SHA-256 modèle 2 | `98b3e840ca62584b41540e9c2231688e83c69f63827d4032501aab968fb7a672` |
| Taille modèle 1 | 442,769,218 octets |
| Taille modèle 2 | 442,769,189 octets |
| Seuil de décision | 0.5 |
| Batch size | 64 |
| Contexte | `use_context=False`; dans l’état courant, l’inférence ONNX envoie les phrases brutes de `TEXT` au modèle |
| Device | CPU, `device=None` |

Commandes exécutées :

```bash
python experimentations/error_analysis.py --model-name EMOTYC_1 --model-path model_onnx/EMOTYC_ONNX_repo/EMOTYC_1/model.onnx --tokenizer-path model_onnx/EMOTYC_ONNX_repo/tokenizer.json --out-dir experimentations/error_analysis_results/EMOTYC_1 --batch-size 64
python experimentations/error_analysis.py --model-name EMOTYC_2 --model-path model_onnx/EMOTYC_ONNX_repo/EMOTYC_2/model.onnx --tokenizer-path model_onnx/EMOTYC_ONNX_repo/tokenizer.json --out-dir experimentations/error_analysis_results/EMOTYC_2 --batch-size 64
```

## Lecture des métriques

- `hamming_12`, `jaccard_error_12` et les erreurs par label portent sur les 12 labels émotionnels évaluables dans le CSV : les 11 émotions de base/complexes plus `Autre`.
- Les violations de schéma utilisent les 19 sorties binaires du modèle : `Emo`, 4 modes, `Base`, `Complexe`, les 11 émotions et `Autre`.
- Les Brier scores exportés couvrent 16 labels : les 12 émotions et les 4 modes. Les colonnes `Base`, `Complexe` et `Emo` interviennent dans les violations mais ne sont pas incluses dans le tableau Brier actuel de la pipeline.

## Résultats globaux

| Métrique | Sens attendu | EMOTYC_1 | EMOTYC_2 | Delta EMOTYC_2 - EMOTYC_1 |
|---|---:|---:|---:|---:|
| Hamming moyen 12 émotions | lower | 0.0689 | 0.0635 | -0.0054 |
| Nombre moyen d’erreurs / échantillon | lower | 0.8271 | 0.7618 | -0.0653 |
| Nombre total d’erreurs 12 émotions | lower | 646 | 595 | -51 |
| Jaccard error moyen | lower | 0.5770 | 0.5033 | -0.0737 |
| Hamming pondéré moyen | lower | 0.0271 | 0.0171 | -0.0100 |
| Exact match rate | higher | 0.4123 | 0.4699 | +0.0576 |
| Exact matches | higher | 322 | 367 | +45 |
| Taux medium/high error | lower | 0.2061 | 0.1857 | -0.0205 |

Interprétation : `EMOTYC_2` gagne sur toutes les métriques globales principales. La baisse absolue du Hamming moyen est modeste en valeur normalisée (-0,0054), mais elle correspond à 51 erreurs binaires émotionnelles en moins sur 9 372 décisions binaires évaluées (781 x 12). Le gain d’exact match est plus visible : 45 échantillons exacts supplémentaires.

### Distribution du nombre d’erreurs

| n erreurs sur 12 | EMOTYC_1 | EMOTYC_2 | Delta |
|---:|---:|---:|---:|
| 0 | 322 (41.2%) | 367 (47.0%) | +45 |
| 1 | 298 (38.2%) | 269 (34.4%) | -29 |
| 2 | 135 (17.3%) | 115 (14.7%) | -20 |
| 3 | 26 (3.3%) | 25 (3.2%) | -1 |
| 4 | 0 (0.0%) | 4 (0.5%) | +4 |
| 5 | 0 (0.0%) | 1 (0.1%) | +1 |

La distribution se déplace vers moins d’erreurs avec `EMOTYC_2` : plus de cas à 0 erreur et moins de cas à 1 ou 2 erreurs. En revanche, quelques cas rares à 4 ou 5 erreurs apparaissent avec `EMOTYC_2`, ce qui indique que le checkpoint plus récent n’est pas strictement dominant échantillon par échantillon.

### Transitions échantillon par échantillon

| Transition | Count | Rate |
|---|---:|---:|
| improved_fewer_errors | 151 | 19.3% |
| unchanged_error_count | 529 | 67.7% |
| worsened_more_errors | 101 | 12.9% |
| gained_exact_match | 99 | 12.7% |
| lost_exact_match | 54 | 6.9% |
| exact_both | 268 | 34.3% |
| exact_neither | 360 | 46.1% |

`EMOTYC_2` améliore le nombre d’erreurs pour 151 lignes et le dégrade pour 101 lignes. Le solde total est de 51 erreurs binaires émotionnelles en moins. Ce solde est favorable, mais 101 cas doivent être conservés pour l’analyse qualitative des régressions.

## Comparaison par label émotionnel

| Label | Prévalence | F1 E1 | F1 E2 | Delta F1 | Accuracy E1 | Accuracy E2 | Delta accuracy | FP E1->E2 | FN E1->E2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joie | 3.8% | 0.2000 | 0.4706 | +0.2706 | 0.9590 | 0.9654 | +0.0064 | 6->9 | 26->18 |
| Surprise | 0.6% | 0.0000 | 0.2500 | +0.2500 | 0.9910 | 0.9846 | -0.0064 | 2->9 | 5->3 |
| Peur | 0.5% | 0.0533 | 0.2857 | +0.2324 | 0.9091 | 0.9872 | +0.0781 | 69->8 | 2->2 |
| Embarras | 0.3% | 0.1081 | 0.2353 | +0.1272 | 0.9577 | 0.9834 | +0.0256 | 33->13 | 0->0 |
| Autre | 7.9% | 0.0877 | 0.1892 | +0.1015 | 0.8668 | 0.8464 | -0.0205 | 47->72 | 57->48 |
| Colère | 37.0% | 0.2434 | 0.3341 | +0.0907 | 0.6338 | 0.6428 | +0.0090 | 43->60 | 243->219 |
| Dégoût | 10.2% | 0.0000 | 0.0000 | +0.0000 | 0.8976 | 0.8976 | +0.0000 | 0->0 | 80->80 |
| Admiration | 0.0% | 0.0000 | 0.0000 | +0.0000 | 1.0000 | 1.0000 | +0.0000 | 0->0 | 0->0 |
| Jalousie | 0.8% | 0.0000 | 0.0000 | +0.0000 | 0.9923 | 0.9923 | +0.0000 | 0->0 | 6->6 |
| Culpabilité | 0.4% | 0.0000 | 0.0000 | +0.0000 | 0.9962 | 0.9962 | +0.0000 | 0->0 | 3->3 |
| Tristesse | 1.8% | 0.2069 | 0.1600 | -0.0469 | 0.9706 | 0.9462 | -0.0243 | 12->32 | 11->10 |
| Fierté | 0.4% | 0.8571 | 0.5714 | -0.2857 | 0.9987 | 0.9962 | -0.0026 | 1->2 | 0->1 |

Les gains F1 les plus nets sont `Joie`, `Surprise`, `Peur`, `Embarras`, `Autre` et `Colère`. Les labels très rares ou difficiles restent fragiles : `Dégoût`, `Admiration`, `Culpabilité` et `Jalousie` restent à F1 nul, essentiellement parce que les positifs ne sont pas récupérés au seuil 0,5. `Tristesse` recule en F1 malgré un modèle globalement meilleur.

### Plus fortes améliorations F1

| Label | Delta F1 | F1 EMOTYC_1 | F1 EMOTYC_2 |
|---|---:|---:|---:|
| Joie | +0.2706 | 0.2000 | 0.4706 |
| Surprise | +0.2500 | 0.0000 | 0.2500 |
| Peur | +0.2324 | 0.0533 | 0.2857 |
| Embarras | +0.1272 | 0.1081 | 0.2353 |
| Autre | +0.1015 | 0.0877 | 0.1892 |
| Colère | +0.0907 | 0.2434 | 0.3341 |

### Plus fortes régressions F1

| Label | Delta F1 | F1 EMOTYC_1 | F1 EMOTYC_2 |
|---|---:|---:|---:|
| Fierté | -0.2857 | 0.8571 | 0.5714 |
| Tristesse | -0.0469 | 0.2069 | 0.1600 |
| Admiration | +0.0000 | 0.0000 | 0.0000 |
| Dégoût | +0.0000 | 0.0000 | 0.0000 |
| Jalousie | +0.0000 | 0.0000 | 0.0000 |
| Culpabilité | +0.0000 | 0.0000 | 0.0000 |

## Cohérence structurelle sur les 19 sorties

| Violation | EMOTYC_1 | EMOTYC_2 | Delta count | Delta rate |
|---|---:|---:|---:|---:|
| emo_no_emotion | 256 (32.8%) | 22 (2.8%) | -234 | -30.0 pts |
| emotion_no_emo | 4 (0.5%) | 7 (0.9%) | +3 | +0.4 pts |
| base_no_basic | 168 (21.5%) | 18 (2.3%) | -150 | -19.2 pts |
| basic_no_base | 13 (1.7%) | 8 (1.0%) | -5 | -0.6 pts |
| complex_no_cpx | 4 (0.5%) | 3 (0.4%) | -1 | -0.1 pts |
| cpx_no_complex | 55 (7.0%) | 84 (10.8%) | +29 | +3.7 pts |
| mode_no_emotion | 45 (5.8%) | 19 (2.4%) | -26 | -3.3 pts |
| emotion_no_mode | 119 (15.2%) | 66 (8.5%) | -53 | -6.8 pts |
| any_violation | 396 (50.7%) | 122 (15.6%) | -274 | -35.1 pts |
| n_violations | 664 (85.0%) | 227 (29.1%) | -437 | -56.0 pts |

Le progrès principal de `EMOTYC_2` se situe ici. Les violations `emo_no_emotion` chutent de 256 à 22 et `base_no_basic` de 168 à 18. Cela suggère que le checkpoint ultérieur apprend mieux les contraintes implicites entre labels méta/type et labels émotionnels. La seule régression notable dans ce bloc est `cpx_no_complex`, qui augmente de 55 à 84 : `EMOTYC_2` active plus souvent une émotion complexe sans activer `Complexe`.

## Calibration et Brier scores

| Groupe | Brier E1 | Brier E2 | Delta | ECE E1 | ECE E2 | Delta ECE |
|---|---:|---:|---:|---:|---:|---:|
| 12 émotions | 0.0621 | 0.0575 | -0.0046 | 0.0668 | 0.0591 | -0.0077 |
| 4 modes | 0.1315 | 0.1362 | +0.0047 | 0.1200 | 0.1332 | +0.0133 |
| 16 labels Brier | 0.0795 | 0.0772 | -0.0023 | 0.0801 | 0.0776 | -0.0025 |

Au niveau moyen, `EMOTYC_2` améliore le Brier sur les 12 émotions et l’ensemble des 16 labels Brier, mais dégrade légèrement les modes. La calibration ECE moyenne des émotions baisse peu, tandis que celle des modes augmente. Le gain global vient donc surtout de certaines émotions, pas d’une amélioration uniforme de calibration.

### Brier par label, trié par amélioration

| Label | Brier E1 | Brier E2 | Delta | ECE E1 | ECE E2 | Delta ECE |
|---|---:|---:|---:|---:|---:|---:|
| Peur | 0.0665 | 0.0108 | -0.0556 | 0.1136 | 0.0137 | -0.0999 |
| Embarras | 0.0288 | 0.0099 | -0.0189 | 0.0395 | 0.0172 | -0.0222 |
| Colère | 0.3447 | 0.3289 | -0.0159 | 0.3406 | 0.3215 | -0.0192 |
| Joie | 0.0404 | 0.0319 | -0.0084 | 0.0402 | 0.0336 | -0.0066 |
| Désignée | 0.0704 | 0.0629 | -0.0076 | 0.0575 | 0.0604 | +0.0029 |
| Montrée | 0.3314 | 0.3307 | -0.0007 | 0.3222 | 0.3231 | +0.0010 |
| Jalousie | 0.0077 | 0.0076 | -0.0000 | 0.0075 | 0.0074 | -0.0001 |
| Culpabilité | 0.0039 | 0.0039 | +0.0000 | 0.0025 | 0.0028 | +0.0003 |
| Dégoût | 0.1008 | 0.1011 | +0.0003 | 0.0994 | 0.0995 | +0.0002 |
| Admiration | 0.0000 | 0.0012 | +0.0012 | 0.0008 | 0.0052 | +0.0044 |
| Fierté | 0.0009 | 0.0026 | +0.0016 | 0.0039 | 0.0033 | -0.0006 |
| Surprise | 0.0088 | 0.0142 | +0.0054 | 0.0087 | 0.0163 | +0.0076 |
| Comportementale | 0.0480 | 0.0545 | +0.0065 | 0.0257 | 0.0514 | +0.0257 |
| Tristesse | 0.0273 | 0.0418 | +0.0144 | 0.0304 | 0.0474 | +0.0170 |
| Suggérée | 0.0762 | 0.0966 | +0.0204 | 0.0745 | 0.0980 | +0.0235 |
| Autre | 0.1156 | 0.1366 | +0.0210 | 0.1142 | 0.1410 | +0.0268 |

Les améliorations Brier les plus nettes concernent `Peur`, `Embarras`, `Colère`, `Joie` et `Désignée`. Les dégradations les plus visibles concernent `Autre`, `Suggérée`, `Tristesse`, `Surprise`, `Comportementale`, `Admiration` et `Fierté`.

## Séparation des probabilités et churn des prédictions

| Label | Changement prédiction | Delta proba moyen signé | Delta proba absolu moyen |
|---|---:|---:|---:|
| Colère | 117 (15.0%) | +0.0455 | 0.1507 |
| Autre | 104 (13.3%) | +0.0420 | 0.1378 |
| Peur | 67 (8.6%) | -0.1009 | 0.1114 |
| Tristesse | 25 (3.2%) | +0.0188 | 0.0370 |
| Embarras | 24 (3.1%) | -0.0222 | 0.0290 |
| Joie | 19 (2.4%) | +0.0111 | 0.0307 |
| Surprise | 11 (1.4%) | +0.0188 | 0.0226 |
| Fierté | 2 (0.3%) | -0.0008 | 0.0058 |
| Dégoût | 0 (0.0%) | -0.0002 | 0.0035 |
| Admiration | 0 (0.0%) | +0.0044 | 0.0051 |
| Culpabilité | 0 (0.0%) | -0.0003 | 0.0011 |
| Jalousie | 0 (0.0%) | +0.0001 | 0.0002 |

Parmi les 12 labels émotionnels exportés dans `analysis_data.csv`, les décisions changent surtout pour `Colère`, `Autre`, `Peur`, puis plus modérément pour `Tristesse`, `Embarras` et `Joie`. Le churn confirme que `EMOTYC_2` n’est pas une simple petite perturbation : les scores changent substantiellement pour plusieurs labels.

### Séparation logit/probabilité

| Label | Séparation E1 | Séparation E2 | Delta séparation | Overlap E1 | Overlap E2 | Delta overlap |
|---|---:|---:|---:|---:|---:|---:|
| Surprise | -0.5329 | 5.0065 | +5.5394 | 0.9871 | 0.4554 | -0.5317 |
| Jalousie | 1.0998 | 4.6926 | +3.5928 | 1.0000 | 1.0000 | +0.0000 |
| Peur | 4.1846 | 7.4634 | +3.2788 | 0.5347 | 0.2539 | -0.2808 |
| Désignée | 3.5536 | 6.4699 | +2.9163 | 0.5278 | 0.4667 | -0.0611 |
| Joie | 2.8382 | 5.6500 | +2.8118 | 0.7813 | 0.5506 | -0.2307 |
| Emo | 1.4522 | 3.5701 | +2.1179 | 0.7302 | 0.6731 | -0.0571 |
| Base | 1.5650 | 2.8891 | +1.3241 | 0.7468 | 0.7009 | -0.0459 |
| Culpabilité | 1.5899 | 2.3336 | +0.7437 | 0.9679 | 0.9871 | +0.0192 |
| Autre | 0.5222 | 1.2587 | +0.7365 | 0.8663 | 0.7998 | -0.0665 |
| Comportementale | 2.9982 | 3.7144 | +0.7162 | 0.5276 | 0.6280 | +0.1004 |
| Colère | 1.5249 | 2.1819 | +0.6570 | 0.8366 | 0.7859 | -0.0507 |
| Suggérée | 0.2644 | 0.7820 | +0.5176 | 0.8684 | 0.7377 | -0.1307 |
| Embarras | 12.0931 | 12.4092 | +0.3161 | 0.0090 | 0.0013 | -0.0077 |
| Montrée | 2.0753 | 1.9740 | -0.1013 | 0.7868 | 0.8040 | +0.0172 |
| Complexe | 7.2855 | 6.8377 | -0.4478 | 0.4429 | 0.4468 | +0.0039 |
| Tristesse | 4.6073 | 4.0867 | -0.5206 | 0.6559 | 0.6611 | +0.0052 |
| Dégoût | 2.0827 | 1.4234 | -0.6593 | 0.8564 | 0.9432 | +0.0868 |
| Fierté | 13.4564 | 8.4008 | -5.0556 | 0.0000 | 0.3333 | +0.3333 |
| Admiration | NA | NA | NA | NA | NA | NA |

La séparation augmente surtout pour `Surprise`, `Jalousie`, `Peur`, `Désignée`, `Joie`, `Emo`, `Base`, `Autre` et `Colère`, ce qui explique une partie des gains en F1 et Brier. Elle diminue pour `Fierté`, `Dégoût`, `Tristesse`, `Complexe` et `Montrée`; `Admiration` reste non informative ici car aucun positif gold n’est présent.

## Analyse des cas améliorés et dégradés

Les tableaux ci-dessous listent des exemples par `_original_idx`. Les textes sont tronqués pour garder le rapport lisible; le CSV `sample_level_error_delta.csv` contient toutes les lignes.

### Plus fortes améliorations

| idx | Texte tronqué | Erreurs E1 | Erreurs E2 | Delta |
|---:|---|---:|---:|---:|
| 0 | Ho pk vous insulter Paul ? | 2 | 0 | -2 |
| 14 | mais frere t insulte Paul | 2 | 0 | -2 |
| 28 | en quoi c drole | 2 | 0 | -2 |
| 170 | pas les insultes juste arrete vous faites chauffer | 2 | 0 | -2 |
| 292 | tg jai pas envie dexploser | 2 | 0 | -2 |
| 447 | on aime pas les juifs | 2 | 0 | -2 |
| 419 | au pire les harceleurs allez vous faire foutre | 2 | 0 | -2 |
| 392 | grv on s'en fou | 2 | 0 | -2 |

### Plus fortes dégradations

| idx | Texte tronqué | Erreurs E1 | Erreurs E2 | Delta |
|---:|---|---:|---:|---:|
| 403 | mais laisse tomber ils sont jaloux | 2 | 5 | +3 |
| 633 | t trop jalouse qu aucun mec te trouves belle | 1 | 4 | +3 |
| 780 | c'est les homophobes qu'on dégage pas nous | 0 | 2 | +2 |
| 94 | ta résons toi t con | 0 | 2 | +2 |
| 21 | vous voulez pas arreter au pire | 0 | 2 | +2 |
| 727 | c'est bon chacun fait ce qu'il veut aucune d'entre vous n'aimerait faire faire insulter alors pourquoi vous... | 1 | 3 | +2 |
| 595 | vous irez en efer enfer* | 1 | 3 | +2 |
| 683 | mais olalala frr assume t'aime les ch*ttes mais tu dégoute meme anna elle le dit | 2 | 4 | +2 |

## Conclusion

Sur cette exécution, `EMOTYC_2` est globalement supérieur à `EMOTYC_1` pour l’analyse d’erreurs de performance : moins d’erreurs émotionnelles, plus d’exact matches, meilleur Jaccard error, meilleur Hamming pondéré, et surtout beaucoup moins de violations structurelles sur les 19 sorties. Le gain est cohérent avec une poursuite d’entraînement ou un checkpoint plus avancé.

La conclusion doit toutefois rester nuancée. `EMOTYC_2` n’améliore pas tous les labels : certains labels rares restent non récupérés au seuil 0,5, et des régressions existent pour `Tristesse`, `Fierté`, certains scores de calibration (`Autre`, `Suggérée`, `Comportementale`) et la contrainte `cpx_no_complex`. Pour une mise en production, la priorité devrait être de réévaluer les seuils par label, notamment pour les labels rares, et de traiter explicitement les contraintes logiques entre `Emo`, `Base`, `Complexe`, modes et émotions.

## Artefacts générés

| Artefact | Chemin |
|---|---|
| global_metrics_comparison.csv | `experimentations/error_analysis_results/comparaison_modeles/global_metrics_comparison.csv` |
| error_distribution_comparison.csv | `experimentations/error_analysis_results/comparaison_modeles/error_distribution_comparison.csv` |
| sample_transition_counts.csv | `experimentations/error_analysis_results/comparaison_modeles/sample_transition_counts.csv` |
| sample_level_error_delta.csv | `experimentations/error_analysis_results/comparaison_modeles/sample_level_error_delta.csv` |
| per_label_metrics_comparison.csv | `experimentations/error_analysis_results/comparaison_modeles/per_label_metrics_comparison.csv` |
| annotation_violation_comparison.csv | `experimentations/error_analysis_results/comparaison_modeles/annotation_violation_comparison.csv` |
| brier_comparison.csv | `experimentations/error_analysis_results/comparaison_modeles/brier_comparison.csv` |
| prediction_churn_comparison.csv | `experimentations/error_analysis_results/comparaison_modeles/prediction_churn_comparison.csv` |
| logit_distribution_comparison.csv | `experimentations/error_analysis_results/comparaison_modeles/logit_distribution_comparison.csv` |
| conditional_global_f1_comparison.csv | `experimentations/error_analysis_results/comparaison_modeles/conditional_global_f1_comparison.csv` |
| summary.json | `experimentations/error_analysis_results/comparaison_modeles/summary.json` |
| Rapport individuel EMOTYC_1 | `experimentations/error_analysis_results/EMOTYC_1/rapport_error_analysis.md` |
| Rapport individuel EMOTYC_2 | `experimentations/error_analysis_results/EMOTYC_2/rapport_error_analysis.md` |

## Limites

- Le rapport compare les deux modèles sur un seul dataset consolidé actuellement configuré par la pipeline (`CyberAggAdo`). Les anciens chemins par domaine ne sont pas utilisés par défaut dans `config.py` dans l’état courant du dépôt.
- Le seuil fixe 0,5 est conservé pour tous les labels. Il pénalise probablement les labels rares; les résultats ne doivent pas être lus comme une comparaison de seuils optimisés.
- Les métriques globales `hamming_12` et `jaccard_error_12` ne couvrent pas directement les 19 labels; elles couvrent les 12 labels émotionnels. Les autres sorties interviennent dans les violations et les Brier scores partiels.
- Les deux runs ont émis des avertissements Pandas de fragmentation et des avertissements Matplotlib/Seaborn non bloquants. Ils n’ont pas interrompu les 23 étapes ni les exports.
