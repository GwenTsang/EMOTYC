# EMOTYC Error Analysis — Comprehensive Report

> Generated: 2026-06-18 09:40
> Configuration: `context=no, thresholds=0.5, model=EMOTYC_1`

**Dataset**: 781 samples across 1 domains

| Domain | N | % |
|--------|--:|--:|
| CyberAggAdo | 781 | 100.0% |

**Labels evaluated**: 12 (Colère, Dégoût, Joie, Peur, Surprise, Tristesse...)


## 1. Global Error Metrics

| Metric | Value |
|--------|------:|
| Hamming Error (mean) | 0.0689 |
| Hamming Error (median) | 0.0833 |
| Jaccard Error (mean) | 0.5770 |
| Weighted Hamming (mean) | 0.0271 |
| Exact Match rate | 0.4123 |


### Per-domain breakdown

| Domain | Mean | Median | Exact Match |
|--------|-----:|-------:|------------:|
| CyberAggAdo | 0.0689 | 0.0833 | 0.4123 |


## 2. Per-Label Error Decomposition

| Label | Prevalence | FP rate | FN rate | Accuracy | n_FP | n_FN |
|-------|----------:|---------:|--------:|---------:|-----:|-----:|
| Colère | 0.370 | 0.0551 | 0.3111 | 0.6338 | 43 | 243 |
| Dégoût | 0.102 | 0.0000 | 0.1024 | 0.8976 | 0 | 80 |
| Joie | 0.038 | 0.0077 | 0.0333 | 0.9590 | 6 | 26 |
| Peur | 0.005 | 0.0883 | 0.0026 | 0.9091 | 69 | 2 |
| Surprise | 0.006 | 0.0026 | 0.0064 | 0.9910 | 2 | 5 |
| Tristesse | 0.018 | 0.0154 | 0.0141 | 0.9706 | 12 | 11 |
| Admiration | 0.000 | 0.0000 | 0.0000 | 1.0000 | 0 | 0 |
| Culpabilité | 0.004 | 0.0000 | 0.0038 | 0.9962 | 0 | 3 |
| Embarras | 0.003 | 0.0423 | 0.0000 | 0.9577 | 33 | 0 |
| Fierté | 0.004 | 0.0013 | 0.0000 | 0.9987 | 1 | 0 |
| Jalousie | 0.008 | 0.0000 | 0.0077 | 0.9923 | 0 | 6 |
| Autre | 0.079 | 0.0602 | 0.0730 | 0.8668 | 47 | 57 |

![Per-label error decomposition](plots/per_label_error_decomposition.png)


## 3. Annotation Scheme Violations

> [!WARNING]
> These violations indicate structural inconsistencies in the model's predictions.

| Violation Type | Count | Rate |
|----------------|------:|-----:|
| emo_no_emotion | 256 | 32.8% |
| emotion_no_emo | 4 | 0.5% |
| base_no_basic | 168 | 21.5% |
| basic_no_base | 13 | 1.7% |
| complex_no_cpx | 4 | 0.5% |
| cpx_no_complex | 55 | 7.0% |
| mode_no_emotion | 45 | 5.8% |
| emotion_no_mode | 119 | 15.2% |
| **ANY violation** | **396** | **50.7%** |

> [!IMPORTANT]
> The dominant violation is **emotion without mode** (15.2%), confirming the structural weakness identified in previous sanity checks.


## 4. Brier Score Decomposition

The Brier score decomposes as: `BS = reliability − resolution + uncertainty`

- **Reliability** (↓ better): calibration error
- **Resolution** (↑ better): discriminative power
- **Uncertainty**: inherent data entropy (fixed)

| Label | Brier | Reliability | Resolution | Uncertainty | ECE |
|-------|------:|----------:|----------:|----------:|----:|
| Colère | 0.3447 | 0.1185 | 0.0064 | 0.2331 | 0.3406 |
| Dégoût | 0.1008 | 0.0099 | 0.0000 | 0.0919 | 0.0994 |
| Joie | 0.0404 | 0.0069 | 0.0032 | 0.0369 | 0.0402 |
| Peur | 0.0665 | 0.0610 | 0.0001 | 0.0051 | 0.1136 |
| Surprise | 0.0088 | 0.0024 | 0.0000 | 0.0064 | 0.0087 |
| Tristesse | 0.0273 | 0.0114 | 0.0015 | 0.0176 | 0.0304 |
| Admiration | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0008 |
| Culpabilité | 0.0039 | 0.0000 | 0.0000 | 0.0038 | 0.0025 |
| Embarras | 0.0288 | 0.0265 | 0.0004 | 0.0026 | 0.0395 |
| Fierté | 0.0009 | 0.0009 | 0.0038 | 0.0038 | 0.0039 |
| Jalousie | 0.0077 | 0.0001 | 0.0000 | 0.0076 | 0.0075 |
| Autre | 0.1156 | 0.0434 | 0.0014 | 0.0731 | 0.1142 |
| Comportementale | 0.0480 | 0.0092 | 0.0055 | 0.0440 | 0.0257 |
| Désignée | 0.0704 | 0.0141 | 0.0091 | 0.0655 | 0.0575 |
| Montrée | 0.3314 | 0.1063 | 0.0119 | 0.2366 | 0.3222 |
| Suggérée | 0.0762 | 0.0127 | 0.0004 | 0.0644 | 0.0745 |

> [!NOTE]
> Mean ECE for emotions = 0.0668, for modes = 0.1200. Modes are worse calibrated.


## 5. Conditional Error Analysis (Modes ↔ Emotions)


### Which modes degrade emotion detection?

Δ F1 = F1(emotion | mode present) − F1(emotion global). **Negative = degradation** when this mode is present.

![Conditional: emotion given mode](plots/conditional_emotion_given_mode.png)

**Top degradations** (mode → emotion):

- `Comportementale` → `Fierté`: Δ F1 = -0.857 (F1=0.000, n=36)
- `Montrée` → `Fierté`: Δ F1 = -0.857 (F1=0.000, n=300)
- `Comportementale` → `Tristesse`: Δ F1 = -0.207 (F1=0.000, n=36)
- `Suggérée` → `Tristesse`: Δ F1 = -0.207 (F1=0.000, n=54)
- `Comportementale` → `Joie`: Δ F1 = -0.200 (F1=0.000, n=36)
- `Montrée` → `Joie`: Δ F1 = -0.200 (F1=0.000, n=300)
- `Suggérée` → `Fierté`: Δ F1 = -0.190 (F1=0.667, n=54)
- `Désignée` → `Colère`: Δ F1 = -0.118 (F1=0.125, n=55)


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
| Colère | Désignée | 0.167 | 0.159 | +0.008 | 7 |


### Top Synergies (better than expected)

| Emotion | Mode | Observed | Expected | Δ | n |
|---------|------|--------:|---------:|--:|--:|
| Tristesse | Désignée | 0.111 | 0.185 | -0.073 | 6 |
| Autre | Désignée | 0.143 | 0.208 | -0.065 | 7 |
| Joie | Désignée | 0.115 | 0.173 | -0.058 | 16 |
| Dégoût | Désignée | 0.159 | 0.213 | -0.054 | 11 |
| Jalousie | Désignée | 0.139 | 0.187 | -0.048 | 6 |
| Dégoût | Comportementale | 0.191 | 0.238 | -0.047 | 7 |
| Colère | Suggérée | 0.123 | 0.170 | -0.047 | 40 |
| Tristesse | Montrée | 0.133 | 0.180 | -0.046 | 5 |
| Colère | Comportementale | 0.137 | 0.183 | -0.046 | 31 |
| Colère | Montrée | 0.109 | 0.153 | -0.045 | 249 |

![Error co-occurrence](plots/error_cooccurrence.png)


### Combination Profiles

64 unique label configurations found.

**Highest-error profiles:**

| Active Labels | n | Mean Error | Density |
|---------------|--:|-----------:|--------:|
| Tristesse, Autre, Désignée, Suggérée | 1 | 0.250 | 4 |
| Tristesse, Autre, Suggérée | 1 | 0.250 | 3 |
| Dégoût, Autre, Suggérée | 1 | 0.250 | 3 |
| Colère, Dégoût, Autre, Comportementale, Montrée, Suggérée | 1 | 0.250 | 6 |
| Colère, Dégoût, Autre, Montrée, Suggérée | 1 | 0.250 | 5 |


## 7. Logit & Calibration Analysis


### Logit Separation

Higher separation = better discriminability. Labels with low separation cannot be reliably classified regardless of threshold.

| Label | n+ | n− | Separation | p̄(gold=1) | p̄(gold=0) | Overlap |
|-------|---:|---:|-----------:|----------:|---------:|--------:|
| Colère | 289 | 492 | +1.52 | 0.161 | 0.091 | 0.837 |
| Dégoût | 80 | 701 | +2.08 | 0.009 | 0.002 | 0.856 |
| Joie | 30 | 751 | +2.84 | 0.142 | 0.014 | 0.781 |
| Peur | 4 | 777 | +4.18 | 0.452 | 0.117 | 0.535 |
| Surprise | 5 | 776 | -0.53 | 0.000 | 0.004 | 0.987 |
| Tristesse | 14 | 767 | +4.61 | 0.246 | 0.024 | 0.656 |
| Admiration | 0 | 781 | N/A | N/A | N/A | N/A |
| Culpabilité | 3 | 778 | +1.59 | 0.002 | 0.001 | 0.968 |
| Embarras | 2 | 779 | +12.09 | 0.880 | 0.040 | 0.009 |
| Fierté | 3 | 778 | +13.46 | 0.900 | 0.004 | 0.000 |
| Jalousie | 6 | 775 | +1.10 | 0.000 | 0.000 | 1.000 |
| Autre | 62 | 719 | +0.52 | 0.097 | 0.073 | 0.866 |
| Comportementale | 36 | 745 | +3.00 | 0.265 | 0.044 | 0.528 |
| Désignée | 55 | 726 | +3.55 | 0.298 | 0.049 | 0.528 |
| Montrée | 300 | 481 | +2.08 | 0.258 | 0.123 | 0.787 |
| Suggérée | 54 | 727 | +0.26 | 0.025 | 0.018 | 0.868 |
| Emo | 398 | 383 | +1.45 | 0.713 | 0.560 | 0.730 |
| Base | 363 | 418 | +1.56 | 0.501 | 0.352 | 0.747 |
| Complexe | 14 | 767 | +7.29 | 0.440 | 0.044 | 0.443 |

![Logit distributions](plots/logit_distributions.png)


### Calibration

![Calibration diagrams](plots/calibration_diagrams.png)


## 8. Density & Length Stratification


### Density-stratified performance

**Spearman correlation** (density vs Hamming): ρ = 0.718, p = 1.81e-124 ***

| Density Bin | Range | n | Mean Error | Exact Match |
|-------------|-------|--:|-----------:|-----------:|
| 0 | [0, 0] | 383 | 0.0235 | 0.723 |
| 1 | [1, 1] | 310 | 0.0941 | 0.142 |
| 2 | [2, 2] | 76 | 0.1721 | 0.013 |
| 3 | [3, 3] | 12 | 0.2153 | 0.000 |

![Density stratification](plots/density_stratification.png)


### Domain-controlled density effect

Testing whether the density→error relationship survives within individual domains:

| Domain | n | Mean Density | Mean Error | ρ | p |
|--------|--:|------------:|-----------:|--:|--:|
| CyberAggAdo | 781 | 0.64 | 0.0689 | 0.718 | 1.81e-124 *** |


### Length-stratified performance

**Spearman correlation** (word_count vs Hamming): ρ = 0.201, p = 1.47e-08 ***

Kruskal-Wallis: H=26.3953, p=1.85e-06, direction=increasing

| Length Bin | Range | n | Mean Error | Exact Match |
|-----------|-------|--:|-----------:|-----------:|
| short | [0, 4] | 264 | 0.0543 | 0.492 |
| medium | [5, 8] | 277 | 0.0671 | 0.426 |
| long | [9, 32] | 240 | 0.0872 | 0.308 |


### Cross-stratification (Density × Length)

![Cross-stratification](plots/cross_stratification.png)

> [!CAUTION]
> **Danger zones** — combinations with highest error rates:
>
> - density=2+, length=short: mean_error=0.1905 (n=14)
> - density=2+, length=long: mean_error=0.1765 (n=51)
> - density=2+, length=medium: mean_error=0.1739 (n=23)


## 9. Feature Importance & Explainability


### Univariate Analysis

Features ranked by statistical significance (effect on Hamming error):

| Feature | Test | p-value | η² | Top Level | Mean Error |
|---------|------|--------:|---:|-----------|-----------:|
| insulte | Mann-Whitney U | 8.98e-12 *** | 97.049 | 1 | 0.0983 |
| HATE | Kruskal-Wallis | 1.14e-10 *** | 0.056 | OAG | 0.0837 |
| SENTIMENT | Kruskal-Wallis | 1.06e-06 *** | 0.033 | POS | 0.0833 |
| INTENTION | Kruskal-Wallis | 5.88e-06 *** | 0.038 | GSL | 0.0885 |
| mépris / haine | Mann-Whitney U | 5.29e-04 *** | 83.505 | 1 | 0.0807 |
| VERBAL_ABUSE | Kruskal-Wallis | 4.38e-03 ** | 0.020 | DNG | 0.0966 |
| nature_linguistique | Kruskal-Wallis | 1.16e-02 * | 0.043 | Syntagme adjectival | 0.1944 |
| argot | Mann-Whitney U | 1.16e-02 * | 54.968 | 1 | 0.0812 |
| abréviation | Mann-Whitney U | 1.57e-02 * | 31.564 | 1 | 0.0853 |
| elongation | Mann-Whitney U | 2.59e-02 * | 5.881 | 1 | 0.1029 |
| interjection | Mann-Whitney U | 3.58e-02 * | 41.645 | 1 | 0.0823 |
| TARGET | Kruskal-Wallis | 5.28e-02 ns | 0.010 | victim | 0.0841 |


### Random Forest Regressor

- OOB R²: 0.4153

![RF Feature Importance](plots/rf_feature_importance.png)

| Rank | Feature | MDI Importance |
|-----:|---------|---------------:|
| 1 | mean_span_avg_tok_len | 0.6857 |
| 2 | TARGET_victim | 0.0555 |
| 3 | text_length | 0.0402 |
| 4 | mean_text_avg_tok_len | 0.0388 |
| 5 | ratio_text_nonstandard_words | 0.0338 |
| 6 | mépris / haine | 0.0171 |
| 7 | word_count | 0.0140 |
| 8 | insulte | 0.0115 |
| 9 | nature_linguistique_Autre | 0.0084 |
| 10 | VERBAL_ABUSE_OTH | 0.0069 |
| 11 | CONTEXT_DFN | 0.0048 |
| 12 | CONTEXT_MISSING | 0.0048 |
| 13 | INTENTION_CNS | 0.0046 |
| 14 | INTENTION_DFN | 0.0042 |
| 15 | nature_linguistique_MISSING | 0.0041 |


### SHAP Analysis

![SHAP Summary](plots/shap_summary.png)

![SHAP Bar](plots/shap_bar.png)

| Rank | Feature | mean \|SHAP\| |
|-----:|---------|-------------:|
| 1 | mean_span_avg_tok_len | 0.0434 |
| 2 | TARGET_victim | 0.0071 |
| 3 | ratio_text_nonstandard_words | 0.0027 |
| 4 | insulte | 0.0021 |
| 5 | text_length | 0.0017 |
| 6 | mépris / haine | 0.0016 |
| 7 | mean_text_avg_tok_len | 0.0013 |
| 8 | word_count | 0.0010 |
| 9 | nature_linguistique_Autre | 0.0009 |
| 10 | VERBAL_ABUSE_OTH | 0.0008 |
| 11 | VERBAL_ABUSE_DNG | 0.0006 |
| 12 | has_question | 0.0006 |
| 13 | CONTEXT_DFN | 0.0005 |
| 14 | INTENTION_DFN | 0.0005 |
| 15 | nature_linguistique_MISSING | 0.0004 |


### Association Rules (High-Error Subset)

FP-Growth is run only on samples above the high-error threshold. The rules below describe co-occurring profiles inside failures; they are not causal effects or lift against the full corpus.

| Antecedent | Consequent | Support | Confidence | Lift |
|------------|------------|--------:|-----------:|-----:|
| INTENTION=DFN ∧ ROLE=victim_support ∧ text_long | SENTIMENT=NEG ∧ TARGET=bully ∧ mépris / haine=1 | 0.081 | 0.813 | 6.88 |
| INTENTION=DFN ∧ ROLE=victim_support ∧ text_long | TARGET=bully ∧ mépris / haine=1 | 0.081 | 0.813 | 6.88 |
| INTENTION=DFN ∧ ROLE=victim_support ∧ SENTIMENT=NEG ∧ text_long | TARGET=bully ∧ mépris / haine=1 | 0.081 | 0.813 | 6.88 |
| TARGET=bully ∧ mépris / haine=1 | INTENTION=DFN ∧ ROLE=victim_support ∧ text_long | 0.081 | 0.684 | 6.88 |
| SENTIMENT=NEG ∧ TARGET=bully ∧ mépris / haine=1 | INTENTION=DFN ∧ ROLE=victim_support ∧ text_long | 0.081 | 0.684 | 6.88 |
| TARGET=bully ∧ mépris / haine=1 | INTENTION=DFN ∧ ROLE=victim_support ∧ SENTIMENT=NEG ∧ text_long | 0.081 | 0.684 | 6.88 |
| INTENTION=DFN ∧ TARGET=bully ∧ text_long | ROLE=victim_support ∧ SENTIMENT=NEG ∧ mépris / haine=1 | 0.081 | 0.619 | 6.64 |
| ROLE=victim_support ∧ mépris / haine=1 | INTENTION=DFN ∧ SENTIMENT=NEG ∧ TARGET=bully ∧ text_long | 0.081 | 0.867 | 6.64 |
| INTENTION=DFN ∧ SENTIMENT=NEG ∧ TARGET=bully ∧ text_long | ROLE=victim_support ∧ mépris / haine=1 | 0.081 | 0.619 | 6.64 |
| INTENTION=DFN ∧ TARGET=bully ∧ text_long | ROLE=victim_support ∧ mépris / haine=1 | 0.081 | 0.619 | 6.64 |
| ROLE=victim_support ∧ mépris / haine=1 | INTENTION=DFN ∧ TARGET=bully ∧ text_long | 0.081 | 0.867 | 6.64 |
| ROLE=victim_support ∧ SENTIMENT=NEG ∧ mépris / haine=1 | INTENTION=DFN ∧ TARGET=bully ∧ text_long | 0.081 | 0.867 | 6.64 |


### Decision Tree Rules (depth=4)

```
|--- mean_span_avg_tok_len <= 0.50
|   |--- ratio_text_nonstandard_words <= 0.35
|   |   |--- text_length <= 6.50
|   |   |   |--- value: [0.06]
|   |   |--- text_length >  6.50
|   |   |   |--- ratio_text_nonstandard_words <= 0.16
|   |   |   |   |--- value: [0.02]
|   |   |   |--- ratio_text_nonstandard_words >  0.16
|   |   |   |   |--- value: [0.04]
|   |--- ratio_text_nonstandard_words >  0.35
|   |   |--- text_length <= 9.50
|   |   |   |--- value: [0.02]
|   |   |--- text_length >  9.50
|   |   |   |--- word_count <= 3.50
|   |   |   |   |--- value: [0.01]
|   |   |   |--- word_count >  3.50
|   |   |   |   |--- value: [0.00]
|--- mean_span_avg_tok_len >  0.50
|   |--- TARGET_victim <= 0.50
|   |   |--- nature_linguistique_Autre <= 0.50
|   |   |   |--- CONTEXT_MISSING <= 0.50
|   |   |   |   |--- value: [0.09]
|   |   |   |--- CONTEXT_MISSING >  0.50
|   |   |   |   |--- value: [0.12]
|   |   |--- nature_linguistique_Autre >  0.50
|   |   |   |--- value: [0.13]
|   |--- TARGET_victim >  0.50
|   |   |--- mépris / haine <= 0.50
|   |   |   |--- value: [0.10]
|   |   |--- mépris / haine >  0.50
|   |   |   |--- ratio_text_nonstandard_words <= 0.08
|   |   |   |   |--- value: [0.16]
|   |   |   |--- ratio_text_nonstandard_words >  0.08
|   |   |   |   |--- value: [0.14]

```


### Bivariate Interactions

| Pair | Error Range | Max | Min |
|------|----------:|----|----:|
| ROLE × CONTEXT | 0.119 | 0.119 | 0.000 |
| INTENTION × insulte | 0.110 | 0.150 | 0.040 |
| VERBAL_ABUSE × CONTEXT | 0.110 | 0.146 | 0.036 |
| CONTEXT × insulte | 0.106 | 0.147 | 0.041 |
| CONTEXT × SENTIMENT | 0.106 | 0.117 | 0.010 |
| INTENTION × CONTEXT | 0.099 | 0.125 | 0.026 |
| TARGET × interjection | 0.096 | 0.137 | 0.042 |
| HATE × CONTEXT | 0.089 | 0.114 | 0.025 |
| INTENTION × SENTIMENT | 0.086 | 0.096 | 0.010 |
| TARGET × VERBAL_ABUSE | 0.082 | 0.118 | 0.036 |


## 10. Synthesis & Recommendations


### Key Findings

1. **Dominant error label**: `Colère` has the highest FN rate (0.311), indicating the model frequently misses this emotion.

2. **Structural weakness**: 119/781 samples (15.2%) have an emotion predicted without any expression mode — the most prevalent annotation scheme violation.

3. **Density-error relationship**: Error increases with label density (ρ=0.718), confirming the hypothesis that denser vectors degrade performance.

### Recommendations

1. **Post-processing cascade**: Implement logical rules after thresholding to enforce annotation scheme consistency (∀ emotion → Emo=1; ∀ emotion → at least one mode).

2. **Fixed threshold monitoring**: Keep the decision threshold at 0.5 and monitor calibration drift through the probability and Brier analyses.

3. **Context disabled for OOD**: Based on prior sanity checks, context should be disabled for OOD data (−9pp coherence degradation).

4. **Monitor density at inference time**: Inputs with high label density (many concurrent emotions) should be flagged for potential degraded performance.
