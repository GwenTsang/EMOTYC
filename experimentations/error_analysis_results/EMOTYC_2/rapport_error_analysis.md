# EMOTYC Error Analysis — Comprehensive Report

> Generated: 2026-06-18 09:41
> Configuration: `context=no, thresholds=0.5, model=EMOTYC_2`

**Dataset**: 781 samples across 1 domains

| Domain | N | % |
|--------|--:|--:|
| CyberAggAdo | 781 | 100.0% |

**Labels evaluated**: 12 (Colère, Dégoût, Joie, Peur, Surprise, Tristesse...)


## 1. Global Error Metrics

| Metric | Value |
|--------|------:|
| Hamming Error (mean) | 0.0635 |
| Hamming Error (median) | 0.0833 |
| Jaccard Error (mean) | 0.5033 |
| Weighted Hamming (mean) | 0.0171 |
| Exact Match rate | 0.4699 |


### Per-domain breakdown

| Domain | Mean | Median | Exact Match |
|--------|-----:|-------:|------------:|
| CyberAggAdo | 0.0635 | 0.0833 | 0.4699 |


## 2. Per-Label Error Decomposition

| Label | Prevalence | FP rate | FN rate | Accuracy | n_FP | n_FN |
|-------|----------:|---------:|--------:|---------:|-----:|-----:|
| Colère | 0.370 | 0.0768 | 0.2804 | 0.6428 | 60 | 219 |
| Dégoût | 0.102 | 0.0000 | 0.1024 | 0.8976 | 0 | 80 |
| Joie | 0.038 | 0.0115 | 0.0230 | 0.9654 | 9 | 18 |
| Peur | 0.005 | 0.0102 | 0.0026 | 0.9872 | 8 | 2 |
| Surprise | 0.006 | 0.0115 | 0.0038 | 0.9846 | 9 | 3 |
| Tristesse | 0.018 | 0.0410 | 0.0128 | 0.9462 | 32 | 10 |
| Admiration | 0.000 | 0.0000 | 0.0000 | 1.0000 | 0 | 0 |
| Culpabilité | 0.004 | 0.0000 | 0.0038 | 0.9962 | 0 | 3 |
| Embarras | 0.003 | 0.0166 | 0.0000 | 0.9834 | 13 | 0 |
| Fierté | 0.004 | 0.0026 | 0.0013 | 0.9962 | 2 | 1 |
| Jalousie | 0.008 | 0.0000 | 0.0077 | 0.9923 | 0 | 6 |
| Autre | 0.079 | 0.0922 | 0.0615 | 0.8464 | 72 | 48 |

![Per-label error decomposition](plots/per_label_error_decomposition.png)


## 3. Annotation Scheme Violations

> [!WARNING]
> These violations indicate structural inconsistencies in the model's predictions.

| Violation Type | Count | Rate |
|----------------|------:|-----:|
| emo_no_emotion | 22 | 2.8% |
| emotion_no_emo | 7 | 0.9% |
| base_no_basic | 18 | 2.3% |
| basic_no_base | 8 | 1.0% |
| complex_no_cpx | 3 | 0.4% |
| cpx_no_complex | 84 | 10.8% |
| mode_no_emotion | 19 | 2.4% |
| emotion_no_mode | 66 | 8.5% |
| **ANY violation** | **122** | **15.6%** |

> [!IMPORTANT]
> The dominant violation is **emotion without mode** (8.5%), confirming the structural weakness identified in previous sanity checks.


## 4. Brier Score Decomposition

The Brier score decomposes as: `BS = reliability − resolution + uncertainty`

- **Reliability** (↓ better): calibration error
- **Resolution** (↑ better): discriminative power
- **Uncertainty**: inherent data entropy (fixed)

| Label | Brier | Reliability | Resolution | Uncertainty | ECE |
|-------|------:|----------:|----------:|----------:|----:|
| Colère | 0.3289 | 0.1066 | 0.0102 | 0.2331 | 0.3215 |
| Dégoût | 0.1011 | 0.0099 | 0.0000 | 0.0919 | 0.0995 |
| Joie | 0.0319 | 0.0054 | 0.0102 | 0.0369 | 0.0336 |
| Peur | 0.0108 | 0.0076 | 0.0018 | 0.0051 | 0.0137 |
| Surprise | 0.0142 | 0.0085 | 0.0008 | 0.0064 | 0.0163 |
| Tristesse | 0.0418 | 0.0254 | 0.0010 | 0.0176 | 0.0474 |
| Admiration | 0.0012 | 0.0012 | 0.0000 | 0.0000 | 0.0052 |
| Culpabilité | 0.0039 | 0.0000 | 0.0000 | 0.0038 | 0.0028 |
| Embarras | 0.0099 | 0.0078 | 0.0005 | 0.0026 | 0.0172 |
| Fierté | 0.0026 | 0.0012 | 0.0025 | 0.0038 | 0.0033 |
| Jalousie | 0.0076 | 0.0001 | 0.0000 | 0.0076 | 0.0074 |
| Autre | 0.1366 | 0.0650 | 0.0018 | 0.0731 | 0.1410 |
| Comportementale | 0.0545 | 0.0161 | 0.0052 | 0.0440 | 0.0514 |
| Désignée | 0.0629 | 0.0139 | 0.0168 | 0.0655 | 0.0604 |
| Montrée | 0.3307 | 0.1074 | 0.0139 | 0.2366 | 0.3231 |
| Suggérée | 0.0966 | 0.0331 | 0.0008 | 0.0644 | 0.0980 |

> [!NOTE]
> Mean ECE for emotions = 0.0591, for modes = 0.1332. Modes are worse calibrated.


## 5. Conditional Error Analysis (Modes ↔ Emotions)


### Which modes degrade emotion detection?

Δ F1 = F1(emotion | mode present) − F1(emotion global). **Negative = degradation** when this mode is present.

![Conditional: emotion given mode](plots/conditional_emotion_given_mode.png)

**Top degradations** (mode → emotion):

- `Comportementale` → `Fierté`: Δ F1 = -0.571 (F1=0.000, n=36)
- `Montrée` → `Fierté`: Δ F1 = -0.571 (F1=0.000, n=300)
- `Suggérée` → `Fierté`: Δ F1 = -0.571 (F1=0.000, n=54)
- `Montrée` → `Joie`: Δ F1 = -0.371 (F1=0.100, n=300)
- `Suggérée` → `Peur`: Δ F1 = -0.286 (F1=0.000, n=54)
- `Comportementale` → `Surprise`: Δ F1 = -0.250 (F1=0.000, n=36)
- `Montrée` → `Surprise`: Δ F1 = -0.250 (F1=0.000, n=300)
- `Suggérée` → `Surprise`: Δ F1 = -0.250 (F1=0.000, n=54)


### Which emotions degrade mode detection?

![Conditional: mode given emotion](plots/conditional_mode_given_emotion.png)


## 6. Interaction & Combination Analysis

**Interaction effect** = observed error − expected error under additivity.

- **Positive (conflict)**: the combination performs *worse* than expected
- **Negative (synergy)**: the combination performs *better* than expected

![Interaction matrix](plots/interaction_emotion_mode.png)


### Top Conflicts (worse than expected)

| Emotion | Mode | Observed | Expected | Δ | n |
|---------|------|--------:|---------:|--:|--:|
| Joie | Suggérée | 0.183 | 0.173 | +0.010 | 5 |
| Dégoût | Comportementale | 0.191 | 0.190 | +0.001 | 7 |
| Joie | Montrée | 0.155 | 0.154 | +0.001 | 14 |


### Top Synergies (better than expected)

| Emotion | Mode | Observed | Expected | Δ | n |
|---------|------|--------:|---------:|--:|--:|
| Autre | Désignée | 0.071 | 0.191 | -0.120 | 7 |
| Joie | Désignée | 0.078 | 0.157 | -0.079 | 16 |
| Tristesse | Désignée | 0.097 | 0.168 | -0.070 | 6 |
| Dégoût | Montrée | 0.155 | 0.206 | -0.052 | 69 |
| Jalousie | Désignée | 0.250 | 0.299 | -0.049 | 6 |
| Colère | Suggérée | 0.121 | 0.169 | -0.048 | 40 |
| Tristesse | Montrée | 0.117 | 0.165 | -0.048 | 5 |
| Colère | Montrée | 0.106 | 0.151 | -0.044 | 249 |
| Colère | Comportementale | 0.091 | 0.134 | -0.042 | 31 |
| Tristesse | Suggérée | 0.146 | 0.184 | -0.038 | 8 |

![Error co-occurrence](plots/error_cooccurrence.png)


### Combination Profiles

64 unique label configurations found.

**Highest-error profiles:**

| Active Labels | n | Mean Error | Density |
|---------------|--:|-----------:|--------:|
| Dégoût, Joie, Montrée, Suggérée | 1 | 0.333 | 4 |
| Jalousie, Désignée | 6 | 0.250 | 2 |
| Dégoût, Autre, Suggérée | 1 | 0.250 | 3 |
| Tristesse, Autre, Désignée, Suggérée | 1 | 0.250 | 4 |
| Colère, Dégoût, Autre, Montrée, Suggérée | 1 | 0.250 | 5 |


## 7. Logit & Calibration Analysis


### Logit Separation

Higher separation = better discriminability. Labels with low separation cannot be reliably classified regardless of threshold.

| Label | n+ | n− | Separation | p̄(gold=1) | p̄(gold=0) | Overlap |
|-------|---:|---:|-----------:|----------:|---------:|--------:|
| Colère | 289 | 492 | +2.18 | 0.239 | 0.117 | 0.786 |
| Dégoût | 80 | 701 | +1.42 | 0.007 | 0.002 | 0.943 |
| Joie | 30 | 751 | +5.65 | 0.398 | 0.015 | 0.551 |
| Peur | 4 | 777 | +7.46 | 0.485 | 0.015 | 0.254 |
| Surprise | 5 | 776 | +5.01 | 0.399 | 0.020 | 0.455 |
| Tristesse | 14 | 767 | +4.09 | 0.289 | 0.043 | 0.661 |
| Admiration | 0 | 781 | N/A | N/A | N/A | N/A |
| Culpabilité | 3 | 778 | +2.33 | 0.001 | 0.001 | 0.987 |
| Embarras | 2 | 779 | +12.41 | 0.662 | 0.018 | 0.001 |
| Fierté | 3 | 778 | +8.40 | 0.545 | 0.004 | 0.333 |
| Jalousie | 6 | 775 | +4.69 | 0.002 | 0.000 | 1.000 |
| Autre | 62 | 719 | +1.26 | 0.214 | 0.108 | 0.800 |
| Comportementale | 36 | 745 | +3.71 | 0.201 | 0.029 | 0.628 |
| Désignée | 55 | 726 | +6.47 | 0.426 | 0.034 | 0.467 |
| Montrée | 300 | 481 | +1.97 | 0.242 | 0.105 | 0.804 |
| Suggérée | 54 | 727 | +0.78 | 0.080 | 0.075 | 0.738 |
| Emo | 398 | 383 | +3.57 | 0.482 | 0.204 | 0.673 |
| Base | 363 | 418 | +2.89 | 0.367 | 0.137 | 0.701 |
| Complexe | 14 | 767 | +6.84 | 0.373 | 0.025 | 0.447 |

![Logit distributions](plots/logit_distributions.png)


### Calibration

![Calibration diagrams](plots/calibration_diagrams.png)


## 8. Density & Length Stratification


### Density-stratified performance

**Spearman correlation** (density vs Hamming): ρ = 0.709, p = 3.41e-120 ***

| Density Bin | Range | n | Mean Error | Exact Match |
|-------------|-------|--:|-----------:|-----------:|
| 0 | [0, 0] | 383 | 0.0178 | 0.807 |
| 1 | [1, 1] | 310 | 0.0914 | 0.181 |
| 2 | [2, 2] | 76 | 0.1579 | 0.026 |
| 3 | [3, 3] | 12 | 0.2014 | 0.000 |

![Density stratification](plots/density_stratification.png)


### Domain-controlled density effect

Testing whether the density→error relationship survives within individual domains:

| Domain | n | Mean Density | Mean Error | ρ | p |
|--------|--:|------------:|-----------:|--:|--:|
| CyberAggAdo | 781 | 0.64 | 0.0635 | 0.709 | 3.41e-120 *** |


### Length-stratified performance

**Spearman correlation** (word_count vs Hamming): ρ = 0.299, p = 1.37e-17 ***

Kruskal-Wallis: H=70.981, p=3.86e-16, direction=increasing

| Length Bin | Range | n | Mean Error | Exact Match |
|-----------|-------|--:|-----------:|-----------:|
| short | [0, 4] | 264 | 0.0420 | 0.614 |
| medium | [5, 8] | 277 | 0.0581 | 0.513 |
| long | [9, 32] | 240 | 0.0934 | 0.263 |


### Cross-stratification (Density × Length)

![Cross-stratification](plots/cross_stratification.png)

> [!CAUTION]
> **Danger zones** — combinations with highest error rates:
>
> - density=2+, length=short: mean_error=0.1667 (n=14)
> - density=2+, length=medium: mean_error=0.1667 (n=23)
> - density=2+, length=long: mean_error=0.1618 (n=51)


## 9. Feature Importance & Explainability


### Univariate Analysis

Features ranked by statistical significance (effect on Hamming error):

| Feature | Test | p-value | η² | Top Level | Mean Error |
|---------|------|--------:|---:|-----------|-----------:|
| HATE | Kruskal-Wallis | 9.85e-11 *** | 0.057 | OAG | 0.0790 |
| insulte | Mann-Whitney U | 1.09e-10 *** | 95.630 | 1 | 0.0904 |
| SENTIMENT | Kruskal-Wallis | 1.21e-07 *** | 0.038 | POS | 0.0741 |
| mépris / haine | Mann-Whitney U | 2.56e-07 *** | 77.373 | 1 | 0.0795 |
| INTENTION | Kruskal-Wallis | 1.71e-06 *** | 0.042 | AIN | 0.0741 |
| elongation | Mann-Whitney U | 2.25e-04 *** | 4.313 | 1 | 0.1324 |
| argot | Mann-Whitney U | 3.08e-04 *** | 51.800 | 1 | 0.0796 |
| abréviation | Mann-Whitney U | 3.99e-04 *** | 29.030 | 1 | 0.0863 |
| VERBAL_ABUSE | Kruskal-Wallis | 4.61e-03 ** | 0.019 | DNG | 0.1002 |
| interjection | Mann-Whitney U | 1.24e-02 * | 42.517 | 1 | 0.0803 |
| ROLE | Kruskal-Wallis | 2.21e-02 * | 0.010 | bully | 0.0811 |
| ironie | Mann-Whitney U | 1.66e-01 ns | 23.795 | 1 | 0.0731 |


### Random Forest Regressor

- OOB R²: 0.4025

![RF Feature Importance](plots/rf_feature_importance.png)

| Rank | Feature | MDI Importance |
|-----:|---------|---------------:|
| 1 | mean_span_avg_tok_len | 0.6833 |
| 2 | text_length | 0.0566 |
| 3 | mean_text_avg_tok_len | 0.0440 |
| 4 | VERBAL_ABUSE_DNG | 0.0316 |
| 5 | ratio_text_nonstandard_words | 0.0310 |
| 6 | mépris / haine | 0.0249 |
| 7 | word_count | 0.0151 |
| 8 | TARGET_victim | 0.0116 |
| 9 | n_text_nonstandard_words | 0.0098 |
| 10 | insulte | 0.0082 |
| 11 | nature_linguistique_MISSING | 0.0067 |
| 12 | VERBAL_ABUSE_OTH | 0.0054 |
| 13 | INTENTION_ATK | 0.0053 |
| 14 | CONTEXT_DFN | 0.0035 |
| 15 | ROLE_victim_support | 0.0033 |


### SHAP Analysis

![SHAP Summary](plots/shap_summary.png)

![SHAP Bar](plots/shap_bar.png)

| Rank | Feature | mean \|SHAP\| |
|-----:|---------|-------------:|
| 1 | mean_span_avg_tok_len | 0.0422 |
| 2 | text_length | 0.0051 |
| 3 | mépris / haine | 0.0044 |
| 4 | VERBAL_ABUSE_DNG | 0.0033 |
| 5 | ratio_text_nonstandard_words | 0.0022 |
| 6 | mean_text_avg_tok_len | 0.0017 |
| 7 | TARGET_victim | 0.0016 |
| 8 | nature_linguistique_MISSING | 0.0011 |
| 9 | n_text_nonstandard_words | 0.0011 |
| 10 | word_count | 0.0008 |
| 11 | insulte | 0.0008 |
| 12 | INTENTION_ATK | 0.0005 |
| 13 | TARGET_bully_support | 0.0004 |
| 14 | VERBAL_ABUSE_OTH | 0.0004 |
| 15 | nature_linguistique_Syntagme nominal | 0.0004 |


### Association Rules (High-Error Subset)

FP-Growth is run only on samples above the high-error threshold. The rules below describe co-occurring profiles inside failures; they are not causal effects or lift against the full corpus.

| Antecedent | Consequent | Support | Confidence | Lift |
|------------|------------|--------:|-----------:|-----:|
| INTENTION=DFN ∧ ROLE=victim_support ∧ SENTIMENT=NEG | TARGET=bully ∧ mépris / haine=1 | 0.097 | 0.667 | 5.69 |
| TARGET=bully ∧ mépris / haine=1 | INTENTION=DFN ∧ ROLE=victim_support ∧ SENTIMENT=NEG | 0.097 | 0.824 | 5.69 |
| HATE=NAG ∧ text_long | SENTIMENT=NEU | 0.090 | 0.765 | 5.54 |
| SENTIMENT=NEU | HATE=NAG ∧ text_long | 0.090 | 0.650 | 5.54 |
| SENTIMENT=NEG ∧ TARGET=bully ∧ mépris / haine=1 | INTENTION=DFN ∧ ROLE=victim_support | 0.097 | 0.824 | 5.43 |
| INTENTION=DFN ∧ ROLE=victim_support | SENTIMENT=NEG ∧ TARGET=bully ∧ mépris / haine=1 | 0.097 | 0.636 | 5.43 |
| INTENTION=DFN ∧ ROLE=victim_support | TARGET=bully ∧ mépris / haine=1 | 0.097 | 0.636 | 5.43 |
| TARGET=bully ∧ mépris / haine=1 | INTENTION=DFN ∧ ROLE=victim_support | 0.097 | 0.824 | 5.43 |
| ROLE=victim_support ∧ SENTIMENT=NEG | TARGET=bully ∧ mépris / haine=1 | 0.097 | 0.609 | 5.19 |
| ROLE=victim_support ∧ SENTIMENT=NEG | INTENTION=DFN ∧ TARGET=bully ∧ mépris / haine=1 | 0.097 | 0.609 | 5.19 |
| INTENTION=DFN ∧ TARGET=bully ∧ mépris / haine=1 | ROLE=victim_support ∧ SENTIMENT=NEG | 0.097 | 0.824 | 5.19 |
| TARGET=bully ∧ mépris / haine=1 | ROLE=victim_support ∧ SENTIMENT=NEG | 0.097 | 0.824 | 5.19 |


### Decision Tree Rules (depth=4)

```
|--- mean_span_avg_tok_len <= 0.50
|   |--- text_length <= 40.50
|   |   |--- ratio_text_nonstandard_words <= 0.13
|   |   |   |--- text_length <= 23.50
|   |   |   |   |--- value: [0.00]
|   |   |   |--- text_length >  23.50
|   |   |   |   |--- value: [0.02]
|   |   |--- ratio_text_nonstandard_words >  0.13
|   |   |   |--- ratio_text_nonstandard_words <= 0.24
|   |   |   |   |--- value: [0.03]
|   |   |   |--- ratio_text_nonstandard_words >  0.24
|   |   |   |   |--- value: [0.01]
|   |--- text_length >  40.50
|   |   |--- mean_text_avg_tok_len <= 4.20
|   |   |   |--- mean_text_avg_tok_len <= 3.82
|   |   |   |   |--- value: [0.05]
|   |   |   |--- mean_text_avg_tok_len >  3.82
|   |   |   |   |--- value: [0.02]
|   |   |--- mean_text_avg_tok_len >  4.20
|   |   |   |--- ratio_text_nonstandard_words <= 0.08
|   |   |   |   |--- value: [0.04]
|   |   |   |--- ratio_text_nonstandard_words >  0.08
|   |   |   |   |--- value: [0.08]
|--- mean_span_avg_tok_len >  0.50
|   |--- VERBAL_ABUSE_DNG <= 0.50
|   |   |--- mépris / haine <= 0.50
|   |   |   |--- mean_span_avg_tok_len <= 5.58
|   |   |   |   |--- value: [0.09]
|   |   |   |--- mean_span_avg_tok_len >  5.58
|   |   |   |   |--- value: [0.13]
|   |   |--- mépris / haine >  0.50
|   |   |   |--- text_length <= 25.50
|   |   |   |   |--- value: [0.14]
|   |   |   |--- text_length >  25.50
|   |   |   |   |--- value: [0.11]
|   |--- VERBAL_ABUSE_DNG >  0.50
|   |   |--- text_length <= 33.50
|   |   |   |--- value: [0.11]
|   |   |--- text_length >  33.50
|   |   |   |--- TARGET_victim <= 0.50
|   |   |   |   |--- value: [0.14]
|   |   |   |--- TARGET_victim >  0.50
|   |   |   |   |--- value: [0.18]

```


### Bivariate Interactions

| Pair | Error Range | Max | Min |
|------|----------:|----|----:|
| VERBAL_ABUSE × CONTEXT | 0.133 | 0.167 | 0.033 |
| CONTEXT × abréviation | 0.125 | 0.150 | 0.025 |
| ROLE × CONTEXT | 0.119 | 0.119 | 0.000 |
| CONTEXT × SENTIMENT | 0.117 | 0.117 | 0.000 |
| CONTEXT × insulte | 0.113 | 0.141 | 0.028 |
| HATE × elongation | 0.112 | 0.153 | 0.041 |
| HATE × CONTEXT | 0.109 | 0.117 | 0.008 |
| elongation × abréviation | 0.106 | 0.167 | 0.060 |
| VERBAL_ABUSE × abréviation | 0.104 | 0.146 | 0.042 |
| CONTEXT × interjection | 0.103 | 0.131 | 0.028 |


## 10. Synthesis & Recommendations


### Key Findings

1. **Dominant error label**: `Colère` has the highest FN rate (0.280), indicating the model frequently misses this emotion.

2. **Structural weakness**: 66/781 samples (8.5%) have an emotion predicted without any expression mode — the most prevalent annotation scheme violation.

3. **Density-error relationship**: Error increases with label density (ρ=0.709), confirming the hypothesis that denser vectors degrade performance.

### Recommendations

1. **Post-processing cascade**: Implement logical rules after thresholding to enforce annotation scheme consistency (∀ emotion → Emo=1; ∀ emotion → at least one mode).

2. **Fixed threshold monitoring**: Keep the decision threshold at 0.5 and monitor calibration drift through the probability and Brier analyses.

3. **Context disabled for OOD**: Based on prior sanity checks, context should be disabled for OOD data (−9pp coherence degradation).

4. **Monitor density at inference time**: Inputs with high label density (many concurrent emotions) should be flagged for potential degraded performance.
