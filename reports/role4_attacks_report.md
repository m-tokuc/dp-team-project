# Role 4 — Membership Inference Attacks: Evaluation Report

## 1. Threat Model and Objective

A hospital trains a binary diabetes risk classifier (`Diabetes_binary` $\in \{0, 1\}$) on $N \in \{500, 2000, 10000\}$ patient records sampled from the cleaned CDC BRFSS 2015 population ($69,057$ unique individuals) using the 21 clinical and demographic features defined in `data/model_schema.json`. Synthetic identity metadata (`record_id`, `synthetic_name`, `synthetic_id`, `synthetic_city`) is excluded from training and used solely for demonstration.

Under a **black-box Membership Inference Attack (MIA)** threat model, an adversary holding a target individual's 21 features $x_i$ and true label $y_i$ queries the hospital's prediction API and observes the output probability vector $\hat{p}(x_i) = [P(y=0 \mid x_i), P(y=1 \mid x_i)]$. The adversary's objective is to infer whether individual $i$ was included in the hospital's training set ($m_i = 1$, **Member**) or not ($m_i = 0$, **Non-Member**).

> **Privacy Interpretation:** Because the training split contains both diabetic and non-diabetic individuals (50/50 balanced), inferring membership does not solely reveal diabetes status—it discloses that **the person is a registered patient of that hospital clinic**, which is itself protected medical information.

---

## 2. Attack Methodologies (`attacks/mia.py`, `attacks/run_attacks.py`)

We evaluate all **30 real models** trained by Role 2 (`normal`, `tuned`) and Role 3 (`dp_eps_*` across $\epsilon \in \{10.0, 5.0, 2.0, 1.0, 0.5, 0.1, 0.05, 0.01\}$) on Role 1's disjoint member/non-member splits (`data/splits/{500,2000,10000}`):

1. **Threshold Attack (`threshold_attack` / `esik_saldirisi`):**
   Exploits model memorization by scoring each record with the target model's confidence on the true class:
   $$s_{\text{thresh}}(x_i, y_i) = P_{f_{\text{target}}}(y = y_i \mid x_i)$$
   Performance is measured via **ROC AUC** over the balanced evaluation set ($N$ members vs. $N$ non-members), where $0.50$ indicates random guessing (no leakage) and $1.00$ indicates perfect membership recovery.

2. **Shadow Model Attack (`shadow_attack` / `shadow_saldirisi`, Shokri et al., 2017):**
   Constructs $K = 5$ synthetic ("shadow") hospitals from Role 1's disjoint auxiliary pool (`data/shadow_pool.csv`, $44,057$ records). Each shadow hospital uses $2,000$ in-training records (`1`) and $2,000$ held-out records (`0`) to train a shadow `RandomForestClassifier` matching the target family. From the $5 \times 4,000 = 20,000$ shadow outputs, we extract 6 meta-features—true-class probability $p_{\text{true}}$, wrong-class probability $1 - p_{\text{true}}$, cross-entropy loss $-\log(p_{\text{true}})$, predictive entropy, true label $y$, and prediction correctness—and train a `LogisticRegression` attack classifier that is subsequently evaluated on the real hospital model.

3. **Low-False-Positive Leakage ($\text{TPR @ } 1\% \text{ FPR}$, Carlini et al., 2022):**
   Measures the fraction of true hospital patients an adversary can identify while keeping false accusations at $\le 1\%$.

---

## 3. Experimental Results Across All 30 Models

Full machine-readable results are stored in `results/attack_results.csv` and visualized in `results/fig_mia_privacy_utility.png`.

### Table 1: Attack Performance and Utility Trade-off (All 3 Hospital Sizes)

| Hospital Size ($N$) | Model | $\epsilon$ | Train Acc | Test Acc | Overfit Gap | Threshold AUC | Shadow AUC | Threshold Acc |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Small (500)** | **Normal (Unprotected)** | $\infty$ | 100.00% | 71.60% | +28.40% | **0.8223** | **0.8208** | 75.00% |
| **Small (500)** | Tuned (`max_depth=6`) | $\infty$ | 77.60% | 73.40% | +4.20% | 0.5514 | 0.5564 | 54.40% |
| **Small (500)** | DP Random Forest | 10.0 | 70.20% | 70.20% | 0.00% | 0.5061 | 0.5062 | 51.00% |
| **Small (500)** | DP Random Forest | 1.0 | 67.00% | 66.40% | +0.60% | **0.5041** | **0.5041** | 51.50% |
| **Small (500)** | DP Random Forest | 0.5 | 68.60% | 70.40% | -1.80% | **0.4822** | **0.4807** | 50.00% |
| **Small (500)** | DP Random Forest | 0.1 | 56.60% | 58.20% | -1.60% | 0.5019 | 0.5006 | 51.30% |
| **Small (500)** | DP Random Forest | 0.01 | 56.60% | 58.80% | -2.20% | 0.4886 | 0.4881 | 50.00% |
| **Medium (2,000)** | **Normal (Unprotected)** | $\infty$ | 99.95% | 72.90% | +27.05% | **0.8016** | **0.7995** | 73.75% |
| **Medium (2,000)** | Tuned (`max_depth=6`) | $\infty$ | 77.25% | 73.65% | +3.60% | 0.5280 | 0.5280 | 52.88% |
| **Medium (2,000)** | DP Random Forest | 10.0 | 68.90% | 68.45% | +0.45% | 0.5063 | 0.5057 | 51.38% |
| **Medium (2,000)** | DP Random Forest | 1.0 | 68.80% | 70.05% | -1.25% | **0.5031** | **0.5023** | 50.80% |
| **Medium (2,000)** | DP Random Forest | 0.5 | 71.15% | 70.95% | +0.20% | **0.5072** | **0.5068** | 51.18% |
| **Medium (2,000)** | DP Random Forest | 0.1 | 61.50% | 60.00% | +1.50% | 0.5075 | 0.5070 | 51.20% |
| **Medium (2,000)** | DP Random Forest | 0.01 | 49.90% | 48.15% | +1.75% | 0.5036 | 0.5032 | 50.85% |
| **Large (10,000)** | **Normal (Unprotected)** | $\infty$ | 99.91% | 74.12% | +25.79% | **0.7934** | **0.7924** | 72.52% |
| **Large (10,000)** | Tuned (`max_depth=6`) | $\infty$ | 74.95% | 74.83% | +0.12% | 0.5042 | 0.5038 | 50.71% |
| **Large (10,000)** | DP Random Forest | 10.0 | 69.33% | 70.53% | -1.20% | 0.4964 | 0.4965 | 50.00% |
| **Large (10,000)** | DP Random Forest | 1.0 | 69.63% | 70.90% | -1.27% | **0.4967** | **0.4967** | 50.00% |
| **Large (10,000)** | DP Random Forest | 0.5 | 69.96% | 70.85% | -0.89% | **0.4965** | **0.4965** | 50.00% |
| **Large (10,000)** | DP Random Forest | 0.1 | 68.82% | 69.51% | -0.69% | 0.4958 | 0.4957 | 50.00% |
| **Large (10,000)** | DP Random Forest | 0.01 | 62.20% | 61.65% | +0.55% | 0.5013 | 0.5014 | 50.47% |

### Key Takeaways
1. **Severe Memorization in Unprotected Models:** Default `RandomForestClassifier` achieves $99.91\%-100.00\%$ training accuracy versus $71.60\%-74.12\%$ test accuracy, enabling both Threshold and Shadow attacks to achieve **$0.7924 - 0.8223$ ROC AUC** ($\sim 73\%-75\%$ attack accuracy).
2. **Hospital Size Effect:** Leakage decreases monotonically as hospital size grows: **Small ($0.8223$) > Medium ($0.8016$) > Large ($0.7934$)**. Smaller clinics memorize individual patients more strongly.
3. **Differential Privacy Eliminates Leakage:** Across all 24 DP models, both Threshold and Shadow attack AUCs collapse to **$0.48 - 0.51$** (indistinguishable from random guessing). At $\epsilon = 1.0$ on the Medium hospital, attack AUC drops from **$0.8016$ to $0.5031$** at a modest test accuracy cost of only **$2.85$ percentage points** ($72.90\% \rightarrow 70.05\%$). Severe utility degradation only appears at extreme privacy budgets ($\epsilon \le 0.1$, dropping to $48.15\%$ at $\epsilon = 0.01$).

---

## 4. Heuristic API Defenses vs. Differential Privacy (Extra Goal #2)

Using the exact response modes implemented in Role 5's FastAPI backend (`full_probability`, `rounded_risk`, `label_only`) plus decimal rounding, Table 2 (`results/naive_defense_results.csv`, `results/fig_naive_vs_dp.png`) shows that **post-hoc output obfuscation does not eliminate membership leakage**:

| Defense Mechanism (Medium Hospital, $N = 2,000$) | Threshold Attack AUC | Privacy Outcome |
| :--- | :---: | :--- |
| `full_probability` (Exact API Probability) | **0.8016** | Severe leakage |
| Rounding to 2 Decimal Places (`0.01`) | **0.8016** | Ineffective |
| Rounding to 1 Decimal Place (`0.1`) | **0.7914** | Ineffective |
| `rounded_risk` (3 Risk Tiers: Low / Moderate / High) | **0.7334** | **Still leaks strongly** |
| `label_only` (Binary `0/1` Prediction Only) | **0.6320** | **Still leaks membership** |
| **Differential Privacy (`dp_eps_1.0`)** | **0.5031** | **Neutralized ($\approx$ Random Guess)** |

Even when the API hides probabilities completely (`label_only`), an attacker achieves **$0.6320$ AUC** simply because the overfitted model predicts members correctly $99.95\%$ of the time versus $72.90\%$ for non-members.

---

## 5. Disparate Subgroup Vulnerability Analysis (Extra Goal #1)

Stratifying the Threshold Attack on the Medium hospital ($N = 2,000$) by **Diabetes status**, **Income**, and **Age** (`results/subgroup_leakage_{diabetes,income,age}.csv`, `results/fig_subgroup_leakage.png`) reveals striking privacy disparities (consistent with Bagdasaryan et al., 2019):

* **By Disease Status:** Diabetic patients (`Diabetes_binary = 1`) suffer substantially higher membership leakage (**AUC $= 0.8484$**, **TPR @ 1% FPR $= 9.55\%$**) than non-diabetic patients (`Diabetes_binary = 0`, AUC $= 0.7632$, TPR @ 1% FPR $= 0.00\%$).
* **By Income Bracket:** The lowest-income group (`Income = 1`, `< $10k`, $n=86$ members) exhibits the **highest leakage** (**AUC $= 0.8654$**, **TPR @ 1% FPR $= 23.26\%$**), whereas the highest-income group (`Income = 8`, `≥ $75k`, $n=592$ members) exhibits the lowest (**AUC $= 0.7746$**, TPR @ 1% FPR $= 0.00\%$).
* **By Age Bracket:** Elderly patients (`Age = 12` [75–79] and `Age = 13` [80+]) experience the highest vulnerability (**AUC $= 0.8738$** with **17.36% TPR @ 1% FPR**, and **AUC $= 0.8824$**), compared to young adults (`Age = 1` [18–24], AUC $= 0.5962$).
* **DP Protection Across All Subgroups:** Applying Differential Privacy ($\epsilon = 1.0$) brings **every demographic subgroup** down to the $\sim 0.46 - 0.57$ random-guess range with **$0.00\%$ TPR @ 1% FPR** across almost all brackets.

---

## 6. Reproducibility

```bash
python attacks/run_attacks.py
```

Outputs generated:
* `results/attack_results.csv` (all 30 models)
* `results/naive_defense_results.csv` (API defense modes across all 3 sizes)
* `results/subgroup_leakage_{age,income,diabetes}.csv`
* `results/fig_mia_privacy_utility.png`, `results/fig_naive_vs_dp.png`, `results/fig_subgroup_leakage.png`
