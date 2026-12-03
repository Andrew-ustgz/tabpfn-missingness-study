# Adapting TabPFN to Missing Data and Class Imbalance

An empirical study of decision thresholds, context ensembles, and preprocessing selection

Data Mining Project Report · 3 December 2026 · Working draft

## Abstract

Tabular foundation models support missing inputs, but this capability does not guarantee reliable class decisions or robustness when missingness changes at deployment. We evaluate a fixed TabPFN v2 checkpoint on eight numerical classification datasets using five paired stratified holdouts and four missing-completely-at-random rates. At 50% missingness, native TabPFN achieves 79.04% mean balanced accuracy, compared with 76.80% for XGBoost, 76.36% for random forests with median imputation, and 72.38% for CatBoost. Dataset-level analysis identifies minority-class recall failures, sensitivity to train-test missingness mismatch, and inconsistent preprocessing benefits. We investigate three independent adaptations: validation-tuned thresholds, missing-context ensembles, and validation-selected preprocessing. On four additional datasets excluded from method development, threshold tuning improves balanced accuracy in all five splits on both strongly imbalanced binary tasks; context ensembles yield smaller gains on selected datasets under mismatch. Preprocessing selection does not improve the initial six-case pilot. Dataset-level exact Wilcoxon tests remain non-significant after Holm correction. The results support targeted adaptation, with the strongest descriptive evidence for decision thresholds on imbalanced tasks.

## 1. Introduction

Tabular classification assigns a label to a row of features. Missing measurements complicate this task by removing information, while class imbalance can conceal poor minority-class performance behind high overall accuracy. A further difficulty arises when deployment data contain more missing measurements than the training data. A model must then operate with less information and a different distribution of observed feature patterns.

TabPFN offers a strong starting point because it learns a prediction algorithm through pretraining on synthetic tables and uses labeled examples as context at inference [1,2]. Its native support for missing feature values avoids a mandatory external imputation step. However, native support alone does not answer three practical questions. RQ1: how does TabPFN perform relative to tree models as missingness increases? RQ2: which observed weaknesses can lightweight adaptations address? RQ3: do improvements persist across repeated splits and transfer to datasets excluded from method development?

We first benchmark eight complete numerical datasets after controlled feature masking. We then diagnose failures using balanced accuracy, class recalls, and probability ranking, rather than treating the average benchmark score as a complete description. This motivates three separate interventions: selecting a binary decision threshold, averaging predictions over differently masked training contexts, and selecting an input preprocessing strategy. The first two are evaluated beyond their development datasets using fixed methods and four additional datasets. The preprocessing selector remains an initial pilot.

The contribution is an empirical account of when adaptation helps an already strong foundation model. Threshold tuning produces large, repeatable balanced-accuracy gains on selected imbalanced tasks; context ensembles show a narrower benefit under missingness mismatch. We report the accompanying accuracy trade-offs, compute-budget controls, negative results, and dataset-level significance tests. These distinctions establish what the completed experiments demonstrate and which follow-up experiments would strengthen the result.

## 2. Background and Related Work

### 2.1. TabPFN as a learned prediction algorithm

TabPFN solves supervised prediction on tabular data by conditioning a pretrained transformer on a labeled training table and an unlabeled query. The original classifier introduced prior-data fitted inference for small numerical datasets [1]. The second-generation model expands its capabilities, including native missing-value support [2]. Our study uses that generation, with fixed pretrained weights throughout the experiments.

The central pretraining objective can be summarized as

$$
\theta^*=\arg\min_\theta\;\mathbb{E}_{(D_{\mathrm{tr}},D_q)\sim\Pi}\!\left[-\sum_{(x,y)\in D_q}\log q_\theta(y\mid x,D_{\mathrm{tr}})\right] \tag{1}
$$

Here θ denotes the transformer parameters; Π is a distribution over synthetic prediction tasks; Dtr contains labeled context examples; and Dq contains query-feature/label pairs used for the pretraining loss. The conditional probability qθ predicts a query label from its features x and the context Dtr. Minimizing expected negative log likelihood teaches the network how to infer labels across many datasets. This is a conceptual summary of prior-data fitted training, not a reconstruction of every implementation detail in the original training pipeline [1,2]. We do not repeat pretraining or optimize θ in this project.

For an observed dataset, prediction is

$$
p_c=q_\theta(y_*=c\mid x_*,D_{\mathrm{tr}}),\qquad\hat y_*=\arg\max_c p_c \tag{2}
$$

The query x* may contain NaNs; c indexes a class, pc is its predicted probability, and the default predicted class is the one with the largest probability. The labeled training set Dtr provides task-specific information through the model input. The v2 architecture exchanges information across features and examples in the table [2]. In our setting, adaptation changes the context, the input representation, or the decision rule while leaving θ fixed.

The prediction target is the class label. Missing feature values are part of the input condition, and we do not evaluate whether TabPFN reconstructs the hidden numerical entries. In this report, “complete” means that the original predictor columns contain no missing values before artificial masking. It does not mean that test labels are visible to the model.

### 2.2. Prediction with missing values and shifted missingness

Prediction quality and imputation accuracy are different objectives. Le Morvan et al. analyze why accurate recovery of missing entries is not a prerequisite for strong prediction, and why the downstream learner matters [3]. Perez-Lebel et al. benchmark native missing-value support, imputation, and missingness indicators in predictive health models [4]. These studies motivate evaluating input treatments by held-out prediction performance rather than assuming that more explicit imputation must help.

Rockenschaub et al. study changes in missingness between model development and deployment, showing that robustness depends on the missingness mechanism and the predictor [5]. Our main shift experiment changes independent masking rates while preserving the underlying dataset and test rows. It tests a controlled loss of observed information; it does not reproduce every form of informative or real-world missingness shift.

Random forests, XGBoost, and CatBoost provide established tree-based comparators [6–8]. Our contribution concerns the behavior of fixed study configurations under common masks. It does not estimate the performance of exhaustively tuned versions of these methods. Decision threshold selection is a standard way to align binary decisions with an evaluation objective [9]. We examine its usefulness for the specific failure modes revealed by the TabPFN benchmark.

## 3. Study Design and Evaluation Protocol

### 3.1. Datasets and their experimental roles

Table 1 describes the eight benchmark datasets and four additional validation datasets. All retained predictors are numerical and complete before masking. The benchmark spans binary and multiclass classification, different feature dimensions, and substantial variation in class balance. The local pilot uses wdbc, pc4, and vehicle. Five-split targeted validation focuses on threshold tuning for pc4 and context ensembles for vehicle.

Table 1. Source dataset characteristics before masking. The smallest-class percentage is descriptive; all records use OpenML version 1.

|Dataset (OpenML ID)|Rows|Features|Classes|Smallest class (%)|Role|
|---|---|---|---|---|---|
|[wdbc (1510)](https://www.openml.org/d/1510)|569|30|2|37.3|Benchmark|
|[ionosphere (59)](https://www.openml.org/d/59)|351|34|2|35.9|Benchmark|
|[sonar (40)](https://www.openml.org/d/40)|208|60|2|46.6|Benchmark|
|[vehicle (54)](https://www.openml.org/d/54)|846|18|4|23.5|Benchmark|
|[segment (36)](https://www.openml.org/d/36)|2310|19|7|14.3|Benchmark|
|[satimage (182)](https://www.openml.org/d/182)|6430|36|6|9.7|Benchmark|
|[pc4 (1049)](https://www.openml.org/d/1049)|1458|37|2|12.2|Benchmark|
|[qsar-biodeg (1494)](https://www.openml.org/d/1494)|1055|41|2|33.7|Benchmark|
|[blood-transfusion (1464)](https://www.openml.org/d/1464)|748|4|2|23.8|Additional|
|[climate-crashes (1467)](https://www.openml.org/d/1467)|540|18|2|8.5|Additional|
|[banknote (1462)](https://www.openml.org/d/1462)|1372|4|2|44.5|Additional|
|[waveform-5000 (60)](https://www.openml.org/d/60)|5000|40|3|33.1|Additional|



The additional datasets were fixed before their new model scores were inspected. Blood-transfusion and climate-crashes provide imbalanced binary tasks, banknote provides a more balanced binary task, and waveform-5000 provides a multiclass task. The climate study/run identifier columns V1 and V2 were excluded using dataset documentation, leaving 18 predictors. “Additional” means unused in this project's earlier scoring and method development; it does not establish absence from published TabPFN benchmarks. Threshold tuning is evaluated on all three additional binary tasks, and context ensembles on all four additional tasks. Dataset identifiers and versioned source records accompany the report [10].

### 3.2. Paired splits and artificial missingness

Each dataset uses five stratified 80/20 outer train-test holdouts, with split seeds 11, 22, 33, 44, and 55. Corresponding mask seeds are 1729, 2718, 3141, 5772, and 8119, and model seeds are 101–105. The seeds are paired by split index, rather than crossed in a Cartesian product. These repeated holdouts overlap and are not five independent datasets or five disjoint folds.

In the main benchmark, feature cells are independently masked with target probability r in {0, 0.1, 0.3, 0.5}, equally in training and testing. Labels are never masked. The same underlying uniform random matrices are reused across methods and nested across missing rates. We denote a setting by rtr/rte, so 50%/50% is matched severe missingness and 10%/50% is a mismatch with more complete training data. The additional validation evaluates both settings and shares test masks between them. Masking probabilities are design values; realized fractions fluctuate around them.

All model selection is confined to each outer training partition. For threshold and preprocessing selection, that partition is split again into 75% fitting data and 25% validation data using stratification and seed 10000 plus the outer split seed. Inner fitting missingness follows rtr; inner validation missingness is fixed at the declared deployment scenario of 50%. This uses a known target scenario, not outer test labels. Selected choices are fixed before outer test evaluation and applied after refitting on the full outer training set.

### 3.3. Models and preprocessing

The baseline is TabPFN 2.2.1 with the fixed v2 checkpoint, four estimators, CUDA inference, low-memory fit mode, and one job. Its internal preprocessing is retained. We compare native NaNs with median imputation and median imputation plus a missingness indicator for every original feature. Imputation statistics are learned from training data only; empty features are retained and assigned zero. No external feature selection or scaling is added.

The tree configurations use 100 random-forest trees with median imputation, 100 XGBoost boosting rounds with native missing values and CPU histogram construction, and 100 CatBoost iterations with depth six, native missing values, and automatic learning rate. They are fixed configurations without per-dataset hyperparameter search. The initial five-configuration benchmark contains 800 fits; adding CatBoost contributes another 160. Further protocol and software details appear in Appendix A.

### 3.4. Metrics and statistical analysis

The primary metric is balanced accuracy,

$$
\mathrm{BA}=\frac{1}{K}\sum_{k=1}^{K}\frac{\mathrm{TP}_k}{\mathrm{TP}_k+\mathrm{FN}_k} \tag{3}
$$

where K is the number of classes, TPk is the number of correctly predicted examples of class k, and FNk is the number of its missed examples. Balanced accuracy weights class recalls equally. We also retain accuracy, macro-F1, and binary ROC-AUC; accuracy and class recall are central to interpreting threshold effects. Scores are reported in percent and improvements in percentage points (pp). An effect of +8 pp means an increase of 0.08 on the 0–1 score scale.

For a method-reference comparison, Δds = 100(BA_method,ds − BA_reference,ds) is the paired difference for dataset d and split s. Tables show its five-split mean and sample standard deviation, along with positive/tied/negative split counts. Error bars describe variation across the five repeats; they are not confidence intervals. Aggregate scores give each dataset equal weight. Relative degradation is computed against each model's own complete-data score within each dataset/split and then averaged, rather than inferred from a ratio of aggregate means.

Following the dataset-level comparison principle discussed by Demšar [11], we first average paired differences across splits within a dataset. Exact two-sided Wilcoxon signed-rank tests then use these dataset means as the analysis units. Zero differences are removed, tied absolute differences receive average ranks, and the exact null distribution is obtained by enumerating sign assignments. Holm correction controls multiplicity over all 30 benchmark comparisons: 12 performance, nine relative-degradation, and nine preprocessing comparisons. A separate family contains six exploratory additional-dataset comparisons, covering two missingness settings and three contrasts. These post hoc analyses are not presented as preregistered confirmatory tests. Appendix B gives the reported test statistics and an independently checked calculation.

## 4. Benchmark Findings and Motivation

### 4.1. A strong average baseline with heterogeneous failures

Figure 1 shows that native TabPFN has the highest mean balanced accuracy at all four matched missingness rates. On complete data its mean is 89.34%, compared with 85.75% for XGBoost, 84.88% for random forests, and 85.37% for CatBoost. At 50% missingness, its 79.04% exceeds the respective tree scores of 76.80%, 76.36%, and 72.38%. TabPFN has the best score among these four configurations on six of the eight datasets at this rate. The full dataset-level comparison is in Appendix C.

![Figure 1. Matched-missingness benchmark. Lines show equally weighted mean balanced accuracy across eight datasets, after averaging five holdouts within each dataset. These are mean curves without confidence intervals; paired dataset-level tests are reported separately.](assets/02_benchmark.png)

Figure 1. Matched-missingness benchmark. Lines show equally weighted mean balanced accuracy across eight datasets, after averaging five holdouts within each dataset. These are mean curves without confidence intervals; paired dataset-level tests are reported separately.

The average advantage does not imply uniform robustness. TabPFN's mean relative degradation at 50% is 11.99%, compared with 10.68% for XGBoost and 10.45% for random forests. Its relative degradation is smaller than XGBoost's on five datasets and larger on three. Vehicle and pc4 are prominent cases where its degradation is larger. The substantive finding is dataset-dependent sensitivity within a model that remains strong overall, rather than a general failure of TabPFN on incomplete inputs.

### 4.2. Minority-class decisions can fail despite useful ranking

Pc4 illustrates why the evaluation metric matters. With 50% missingness, default TabPFN decisions yield 88.29% accuracy but only 57.04% balanced accuracy. Minority-class recall falls from about 55.6% on complete data to 15.6%, while majority recall remains about 98.5%. At the same missingness level, binary ROC-AUC is approximately 0.859, compared with 0.831 for XGBoost. Thus, the probabilities still contain useful ranking information even though the default class decisions recover few minority examples.

This diagnosis motivates changing the decision threshold while retaining the probability model. It does not prove a particular calibration defect: no calibration-error decomposition was performed. The directly supported problem is a mismatch between the default decision rule and a metric that values both class recalls equally.

### 4.3. Missingness mismatch and preprocessing motivate separate interventions

On wdbc, vehicle, and pc4, the original 10%/50% shift experiment yields 68.81% mean balanced accuracy for native TabPFN, compared with 66.49% for random forests and 66.16% for XGBoost. TabPFN is about 2.21 pp below its matched 50%/50% result on the same three datasets and test masks. The comparison holds the test missingness fixed, isolating the effect of the training-context condition within this design. Averaging contexts with different observed-feature patterns is a simple intervention to investigate this sensitivity.

External imputation is also dataset dependent. At 50% matched missingness, mean balanced accuracy is 79.04% with native NaNs, 78.83% with median imputation, and 78.31% with median imputation plus indicators. Median imputation helps segment by approximately 0.61 pp, but the aggregate results favor native input. We test whether internal validation can select a useful representation without inspecting the outer test results. This yields three distinct hypotheses about decisions, context, and representation, each evaluated separately.

## 5. Lightweight Adaptation Methods

### 5.1. Validation-tuned decision thresholds

For a binary task, let p1 be the probability of encoded class 1. We select

$$
t^*=\arg\max_{t\in\mathcal{T}}\mathrm{BA}_{\mathrm{val}}(t),\qquad\hat y_*=\mathbf{1}[p_1\geq t^*] \tag{4}
$$

The grid T contains thresholds from 0.05 to 0.95 in increments of 0.01; BAval(t) is the balanced accuracy on the inner validation set. Ties favor the threshold closest to 0.5 and then the smaller threshold. After the native model is refitted on the full outer training set, the selected t* is applied to its outer probabilities. Default and tuned decisions share exactly the same probabilities, so tuning changes recalls and accuracy but leaves ROC-AUC unchanged.

The encoded class matters. Class 1 is the minority class for pc4 and blood-transfusion, while the minority class in climate-crashes is encoded as 0. A larger threshold can favor the minority class in the latter case. We apply the rule uniformly to all binary validation datasets and do not choose a threshold direction using their test results.

### 5.2. Ensembles over missing training contexts

We construct three context versions: the original incomplete context Dtr(0), a version with an additional 25% of observed entries masked, and a version with an additional 50% masked. Their predictions are averaged:

$$
\bar p_c=\frac{1}{3}\sum_{b=0}^{2}q_\theta(y_*=c\mid x_*,D_{\mathrm{tr}}^{(b)}) \tag{5}
$$

The index b identifies a context version, and qθ is the same pretrained predictor as in Section 2. Existing NaNs, labels, row counts, and query features are preserved. The added masks are nested and use a fixed seed determined by dataset and split. Every version uses four estimators. We compare the resulting ensemble with both a four-estimator native model and a 12-estimator native control.

The motivation is to reduce reliance on a single training-context missingness pattern by combining predictions from contexts with different information availability. This is a hypothesis about the source of any benefit, not a proven invariance property. Additional masking also discards useful information. Starting from 10% missingness, the three expected context rates are 10%, 32.5%, and 55%; starting from 50%, they are 50%, 62.5%, and 75%. This helps explain why the intervention might be more useful under mismatch and harmful when the original context is already severely incomplete.

### 5.3. Validation-selected preprocessing

The selector considers native NaNs, median imputation, and median imputation with indicators:

$$
a^*=\arg\max_{a\in\mathcal{A}}\mathrm{BA}_{\mathrm{val}}(a) \tag{6}
$$

Here A is the three-pipeline candidate set and BAval(a) is its inner-validation balanced accuracy. Ties favor native NaNs, followed by median imputation, then indicators. The chosen pipeline is refitted using the complete outer training partition, including refitting its imputer where applicable. The pipeline choice is made before outer test scores are obtained.

These adaptations are independent alternatives in the completed study. We did not evaluate a combined pipeline that stacks threshold selection, context ensembles, and preprocessing selection. The distinction matters because interactions between them would require a new validation experiment.

## 6. Validation Results

### 6.1. Threshold gains persist on selected imbalanced datasets

Five-split targeted validation on pc4 reproduces the large improvement suggested by the pilot. At 50%/50%, balanced accuracy rises from 57.04% to 77.95%, a paired gain of 20.91 ± 3.17 pp, positive in all five splits. At 10%/50%, the gain is 20.20 ± 2.09 pp, again positive in all five. Table 2 and Figure 2 place these development results beside the additional binary datasets.

Table 2. Threshold results. Native and tuned columns are mean BA (%); gains are paired mean ± SD in pp. The final column counts positive/tied/negative splits. Pc4 is a development dataset.

|Dataset|Train/test (%)|Native|Tuned|Gain ± SD|+/=/-|
|---|---|---|---|---|---|
|pc4|50/50|57.04|77.95|+20.91 ± 3.17|5/0/0|
|blood-transfusion|50/50|51.52|60.09|+8.57 ± 3.28|5/0/0|
|climate-crashes|50/50|50.00|72.73|+22.73 ± 7.38|5/0/0|
|banknote|50/50|81.56|82.03|+0.47 ± 3.06|2/1/2|
|pc4|10/50|57.24|77.44|+20.20 ± 2.09|5/0/0|
|blood-transfusion|10/50|53.04|60.26|+7.22 ± 6.60|5/0/0|
|climate-crashes|10/50|51.11|73.03|+21.92 ± 9.35|5/0/0|
|banknote|10/50|80.17|79.71|-0.46 ± 1.37|3/0/2|



![Figure 2. Threshold tuning across five paired holdouts per dataset and setting. Faint points are split-level gains; diamonds and bars show mean ± sample SD. Pc4 is a development dataset. Blood-transfusion, climate-crashes, and banknote were excluded from method development.](assets/03_threshold_effects.png)

Figure 2. Threshold tuning across five paired holdouts per dataset and setting. Faint points are split-level gains; diamonds and bars show mean ± sample SD. Pc4 is a development dataset. Blood-transfusion, climate-crashes, and banknote were excluded from method development.

On blood-transfusion, the gains are +8.57 ± 3.28 pp at 50%/50% and +7.22 ± 6.60 pp at 10%/50%; both settings improve in every split. Climate-crashes gains +22.73 ± 7.38 pp and +21.92 ± 9.35 pp, also positive in every split. Banknote shows small, mixed effects: +0.47 pp and −0.46 pp, respectively. The equal-dataset mean additional-data gain is +10.59 pp under matched missingness and +9.56 pp under mismatch, but these averages should be read alongside the contrasting banknote result.

The strongest supported pattern is repeatable improvement on the two new strongly imbalanced tasks. It does not establish that every imbalanced dataset benefits, or that class balance alone explains the effect. The independent additional datasets supply evidence beyond the development case without changing the threshold grid or selection objective.

### 6.2. Better balanced accuracy comes with a decision trade-off

Figure 3 shows the matched-setting class recalls. For pc4, threshold tuning raises minority recall from 15.6% to 82.2%, while majority recall decreases from 98.5% to 73.7%. Overall accuracy decreases from 88.3% to 74.7%. Blood-transfusion shows minority recall increasing from 4.4% to 70.0%, while accuracy decreases from 76.0% to 54.9%. Climate-crashes minority recall increases from 0% to 66.7%, with accuracy decreasing from 91.7% to 77.8%.

![Figure 3. Class-recall and accuracy trade-offs at 50%/50% missingness. Bars show mean recalls across five holdouts, with encoded classes mapped to minority and majority roles. Accuracy is printed beneath each panel. Threshold selection optimizes balanced accuracy, not overall accuracy.](assets/05_threshold_tradeoff.png)

Figure 3. Class-recall and accuracy trade-offs at 50%/50% missingness. Bars show mean recalls across five holdouts, with encoded classes mapped to minority and majority roles. Accuracy is printed beneath each panel. Threshold selection optimizes balanced accuracy, not overall accuracy.

These changes are coherent with the chosen objective: both classes receive equal weight in balanced accuracy. They do not show universal improvement across metrics or improved probability ranking. A deployment decision should specify the cost of missed minority examples and false positives before selecting its metric and threshold.

### 6.3. Context ensembles help under mismatch on selected tasks

On the development dataset vehicle, the 10%/50% ensemble improves balanced accuracy from 58.97% to 63.77%, a gain of 4.80 ± 2.30 pp with five positive splits. It also exceeds the native 12-estimator control by 5.03 ± 1.23 pp. At 50%/50%, its gain relative to the four-estimator baseline is −1.24 ± 1.83 pp. This reversal makes the matched setting an informative negative control.

Table 3. Context ensembles under 10%/50% missingness. Scores are BA (%), paired gains are pp, and each row uses five splits. Vehicle is a development dataset.

|Dataset|Native BA|Ensemble BA|Gain vs 4 ± SD|Gain vs 12 ± SD|+/=/- vs 4|
|---|---|---|---|---|---|
|vehicle|58.97|63.77|+4.80 ± 2.30|+5.03 ± 1.23|5/0/0|
|blood-transfusion|53.04|52.63|-0.41 ± 1.55|+0.04 ± 1.42|1/1/3|
|climate-crashes|51.11|51.11|+0.00 ± 0.00|+0.00 ± 0.00|0/5/0|
|banknote|80.17|81.85|+1.68 ± 1.72|+1.80 ± 1.56|4/0/1|
|waveform-5000|76.71|78.01|+1.29 ± 0.67|+1.44 ± 0.77|5/0/0|



![Figure 4. Context-ensemble effects relative to native models with four and 12 estimators. Diamonds and bars show five-split mean ± SD; faint blue points show individual differences against the four-estimator model. Vehicle is a development dataset. All four additional datasets and both settings are retained, including zero and negative results.](assets/04_context_effects.png)

Figure 4. Context-ensemble effects relative to native models with four and 12 estimators. Diamonds and bars show five-split mean ± SD; faint blue points show individual differences against the four-estimator model. Vehicle is a development dataset. All four additional datasets and both settings are retained, including zero and negative results.

Under mismatch, waveform-5000 gains +1.29 ± 0.67 pp against four estimators and +1.44 ± 0.77 pp against 12, improving in all five splits against both controls. Banknote gains +1.68 ± 1.72 pp against four estimators, positive in four splits, and +1.80 ± 1.56 pp against 12. Blood-transfusion averages −0.41 pp against four estimators, and climate-crashes is unchanged. Across the four additional datasets, the equal-dataset mean gain is +0.64 pp against four estimators and +0.82 pp against 12.

Matched severe missingness yields no consistent additional-data improvement: the mean gain is −0.07 pp against four estimators and −0.30 pp against 12. Positive effects on waveform and banknote under mismatch therefore support a condition-dependent context intervention. The 12-estimator comparison shows that their observed gains are not reproduced by simply increasing the baseline estimator count. It is an estimator-budget control, not a strict equal-runtime comparison.

### 6.4. Preprocessing selection remains an unsuccessful pilot

The adaptive preprocessing selector is evaluated on wdbc, pc4, and vehicle using one split and two missingness settings, giving six cases. Three choices leave the outer score unchanged and three reduce it. The decreases are approximately −4.07 pp for wdbc under mismatch and −1.68/−3.01 pp for vehicle under matched/mismatched missingness. Figure 5 reports all six cases.

![Figure 5. Outer-test effects of validation-selected preprocessing in the six-case, single-split pilot. Three cases are unchanged and three decrease. This selector has not undergone the five-split or additional-dataset validation used for the other interventions.](assets/06_preprocessing_selection.png)

Figure 5. Outer-test effects of validation-selected preprocessing in the six-case, single-split pilot. Three cases are unchanged and three decrease. This selector has not undergone the five-split or additional-dataset validation used for the other interventions.

The pilot does not support enabling this selector as a general improvement. It also does not establish that preprocessing is always harmful: fixed-pipeline results show a small benefit on segment. Selection from a small inner validation set can be noisy, and the selected ranking may not persist after refitting on more training examples. These are plausible explanations for the pilot outcome; the current experiment does not separate their contributions.

### 6.5. Dataset-level significance tests

Table 4 reports the three 50%-missingness baseline comparisons. Although TabPFN's mean scores exceed the tree scores, no contrast reaches an adjusted p-value below 0.05 when Holm correction is applied to the complete 30-comparison benchmark family. Across that family, the minimum adjusted p-value is 0.234375.

Table 4. Exact paired Wilcoxon tests at 50% matched missingness. Gain is mean BA difference (pp) across eight dataset units; Holm adjustment uses the full 30-test family.

|Contrast|Datasets|Gain (pp)|W|Raw p|Holm p (30)|
|---|---|---|---|---|---|
|TabPFN − XGBoost|8|+2.23|4|0.054688|1.000000|
|TabPFN − RF|8|+2.67|1|0.015625|0.328125|
|TabPFN − CatBoost|8|+6.65|0|0.007812|0.234375|



Table 5 reports all six exploratory tests on the additional datasets. Their Holm-adjusted p-values are all 1.000. Threshold tests have only three binary dataset units; context tests have four, with effective sample size reduced further by zero dataset-level differences. With three nonzero units, even a perfectly aligned signed-rank result has a minimum two-sided exact p-value of 0.25. Repeating splits cannot overcome this limitation by manufacturing additional independent datasets.

Table 5. All six exploratory additional-dataset tests. N/m gives total/nonzero dataset units; gain is mean paired BA difference in pp. All six Holm-adjusted p-values are 1.000.

|Train/test (%)|Contrast|N/m|Gain|W|Raw p|Holm p (6)|
|---|---|---|---|---|---|---|
|10/50|Threshold vs native|3/3|+9.56|1|0.500|1.000|
|10/50|Context vs 4|4/3|+0.64|1|0.500|1.000|
|10/50|Context vs 12|4/3|+0.82|0|0.250|1.000|
|50/50|Threshold vs native|3/3|+10.59|0|0.250|1.000|
|50/50|Context vs 4|4/3|-0.07|2|0.750|1.000|
|50/50|Context vs 12|4/2|-0.30|0|0.500|1.000|



The statistical conclusion is that this study does not establish a population-level improvement after correction. The descriptive conclusion is more specific: large threshold gains repeat across splits on two additional imbalanced tasks, while context gains are smaller and selective. Non-significance does not establish equivalence between the methods. More independent datasets are the most direct way to strengthen the cross-dataset claim.

## 7. Discussion

### 7.1. What the results establish

RQ1 is answered by a combination of strong average performance and heterogeneous failure modes. TabPFN leads the fixed tree configurations on mean balanced accuracy, yet pc4 exposes poor minority recovery and vehicle exposes sensitivity to the training-context condition. A useful account of robustness must retain both observations.

For RQ2, threshold selection is the most compelling low-cost adaptation in the completed experiments. It changes the decision boundary while preserving the learned probabilities and produces the largest gains where default decisions recover few minority examples. Context ensembles address a different point in the pipeline by modifying the labeled examples available to the model. Their mixed results align with the information-loss trade-off introduced by additional masking. The preprocessing pilot supplies no comparable positive evidence for an adaptive selector.

For RQ3, the new-data results support targeted transfer rather than unconditional improvement. Threshold gains recur on blood-transfusion and climate-crashes, with small mixed effects on banknote. Context gains recur on waveform and banknote under mismatch, while blood-transfusion and climate-crashes show no comparable benefit. Dataset-level inference remains limited by the small number of tasks, as reflected in the exact tests.

### 7.2. Scope, computational cost, and next experiments

The conclusions concern complete numerical source datasets with artificial missingness, a fixed TabPFN v2 checkpoint, and fixed tree configurations. They do not cover arbitrary informative missingness, categorical-heavy tables, newer checkpoints, or extensively tuned tree baselines. The target validation missingness rate is supplied by the experimental design. If deployment missingness is unknown, the threshold and preprocessing selection protocol needs a representative validation scenario or a separately evaluated strategy across several rates.

The local experiments completed on an RTX 4060 Laptop GPU with 8 GB memory. Threshold selection adds an inner fit but reuses the final native probabilities; context ensembles require three four-estimator model calls. Sequential execution controls memory, but the additional inference work remains a practical cost. The study records per-call time and peak allocation, and the 12-estimator control should not be read as proof of equal wall-clock time. Local method effects are paired against local baselines because small numerical differences can occur across the original and local GPU environments.

The immediate next experiment should expand the number of independent binary datasets while retaining the fixed threshold grid, paired masks, and both balanced-accuracy and accuracy reporting. For context ensembles, the next priority is a larger set of tasks under prespecified matched and mismatched rates, including the 12-estimator control. A combined adaptation pipeline should be tested only after defining its inner-selection procedure; the current independent-branch results cannot be added together to predict its benefit. These experiments target the remaining scientific question: which observable task conditions reliably identify when adaptation will help?

## 8. Conclusion

Native TabPFN is a strong baseline for classification with missing numerical features. Its average benchmark advantage coexists with failures in minority-class decisions and sensitivity to missingness mismatch. Validation-tuned thresholds deliver large, repeated balanced-accuracy gains on pc4 and two additional imbalanced datasets, with explicit losses in overall accuracy. Missing-context ensembles deliver smaller gains on selected tasks under mismatch and no consistent benefit under matched severe missingness. Adaptive preprocessing selection remains unsupported by the initial pilot. The completed evidence favors targeted, validation-based adaptation; broader significance requires more independent datasets.

## References

[1] N. Hollmann, S. Müller, K. Eggensperger, and F. Hutter. “TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second.” International Conference on Learning Representations, 2023. <https://arxiv.org/abs/2207.01848>.

[2] N. Hollmann, S. Müller, L. Purucker, A. Krishnakumar, M. Körfer, S. B. Hoo, R. T. Schirrmeister, and F. Hutter. “Accurate predictions on small data with a tabular foundation model.” Nature 637, 319–326, 2025. <https://doi.org/10.1038/s41586-024-08328-6>.

[3] M. Le Morvan, J. Josse, E. Scornet, and G. Varoquaux. “What's a good imputation to predict with missing values?” Advances in Neural Information Processing Systems 34, 2021. <https://proceedings.neurips.cc/paper/2021/hash/5fe8fdc79ce292c39c5f209d734b7206-Abstract.html>.

[4] A. Perez-Lebel, G. Varoquaux, M. Le Morvan, J. Josse, and J.-B. Poline. “Benchmarking missing-values approaches for predictive models on health databases.” GigaScience 11, giac013, 2022. <https://doi.org/10.1093/gigascience/giac013>.

[5] P. Rockenschaub, Z. Xian, A. Zamanian, M. Piperno, O.-A. Ciora, E. Pachl, and N. Ahmidi. “Robust prediction under missingness shifts.” arXiv:2406.16484, 2024. <https://doi.org/10.48550/arXiv.2406.16484>.

[6] L. Breiman. “Random Forests.” Machine Learning 45, 5–32, 2001. <https://doi.org/10.1023/A:1010933404324>.

[7] T. Chen and C. Guestrin. “XGBoost: A Scalable Tree Boosting System.” Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 2016. <https://doi.org/10.1145/2939672.2939785>.

[8] L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush, and A. Gulin. “CatBoost: unbiased boosting with categorical features.” Advances in Neural Information Processing Systems 31, 2018. <https://arxiv.org/abs/1706.09516>.

[9] Scikit-learn developers. “Tuning the decision threshold for class prediction.” Scikit-learn documentation, accessed 3 December 2026. <https://scikit-learn.org/stable/modules/classification_threshold.html>.

[10] OpenML. Dataset version 1 records for IDs 1510, 59, 40, 54, 36, 182, 1049, 1494, 1464, 1467, 1462, and 60. Individual source links appear in the supplied dataset table and provenance manifest. <https://www.openml.org/>.

[11] J. Demšar. “Statistical Comparisons of Classifiers over Multiple Data Sets.” Journal of Machine Learning Research 7(1), 1–30, 2006. <https://jmlr.org/papers/v7/demsar06a.html>.

[12] T. Kassis, V. Agarwal, Y. He, D. Patel, and A. M. Brueckner. “Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents.” arXiv:2609.00065, 2026. <https://doi.org/10.48550/arXiv.2609.00065>.

## Appendix A. Reproducibility and Artifact Guide

The report is assembled from existing experiment outputs; no model was rerun to select or improve a reported score during writing. Main result files are `results/summary_by_dataset.csv`, `results/extensions/catboost_summary_overall.csv`, and `results/extensions/catboost_summary_by_dataset.csv`. Targeted repeated validation uses `results/local_stability_20261120/`; additional-dataset validation uses `results/external_validation_20261120/`; and the preprocessing pilot uses `results/local_pilot_20261120/`. The accompanying package contains the summary tables, all 30 benchmark test results, six additional-data test results, figure assets, report sources, and source hashes.

TabPFN uses `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`. Its SHA-256 is recorded in the provenance manifest. The local environment uses TabPFN 2.2.1, PyTorch 2.5.1+cu124, NumPy 2.1.3, scikit-learn 1.6.1, and SciPy 1.15.3. The original GPU benchmark and local adaptation results are retained as separate experiment stages. The additional validation consists of 40 dataset/split/setting cases, 150 scored method rows, and 190 model calls. Original verification files record successful checks of saved probabilities, metrics, split identities, and validation decisions.

Missingness uses NumPy PCG64 generators, seeded from the dataset ID, split seed, mask seed, and partition code. Training and testing have distinct partition codes. Added context masks use seed 20261120 + dataset ID + 1000 × split index, with split index starting at zero. Median imputation and the all-feature indicators are fitted or constructed within the appropriate fitting partition. Test labels are used for evaluation only.

AI assistance was used for English drafting, code generation, table assembly, and PDF production. The writing workflow adopted K-Dense's open-source scientific-writing skill [12], whose GitHub path and content hash are saved in `research_notes/`. Numerical verification reported in the package is automated source checking; no claim of completed human authorship review or submission approval is made. This is a project-report draft for author review, with no invented author, funding, or institutional declarations.

## Appendix B. Exact Tests and Complete Statistical Outputs

For dataset means δd, remove zeros and rank their absolute values, using average ranks for ties. Let W+ be the sum of ranks with positive δd and R be the total rank sum. For m nonzero datasets, enumerate all 2^m assignments of positive and negative signs and calculate the proportion with |W+ − R/2| at least as large as observed. This is the reported two-sided exact p-value. The table statistic W is min(W+, R − W+). The implementation rounds differences to 12 decimal places only for detecting numerical zeros and tied ranks.

For a family of M ordered p-values p(1) ≤ … ≤ p(M), Holm adjustment uses the running maximum of (M − j + 1)p(j), capped at 1. The baseline table uses M = 30, including relative-degradation and preprocessing comparisons even though only the 50%-missingness performance contrasts are printed in the body. The additional-data table uses its separate exploratory family of M = 6. No family-specific benchmark adjustment is substituted for the 30-test adjustment. Exact calculations are independently checked by a subset-sum enumeration in the report build.

The supplied CSV files preserve every comparison, including dataset counts, effective nonzero counts, effect estimates, rank statistics, raw p-values, and corrected p-values. Split-level differences are supplied for the additional and targeted experiments. These allow readers to inspect the descriptive repeatability without treating overlapping holdouts as independent evidence.

## Appendix C. Dataset-Level Benchmark and Matched-Setting Controls

Table C1. Mean balanced accuracy (%) at 50% matched missingness in the original benchmark. Each cell averages five holdouts.

|Dataset|TabPFN|XGBoost|RF + median|CatBoost|
|---|---|---|---|---|
|wdbc|93.27|92.00|90.34|89.31|
|ionosphere|90.04|84.41|89.61|73.61|
|sonar|77.41|72.95|71.86|72.09|
|vehicle|62.77|62.58|62.88|53.13|
|segment|89.18|87.36|86.67|82.34|
|satimage|85.83|83.03|81.68|78.82|
|pc4|57.04|58.95|53.93|53.78|
|qsar-biodeg|76.74|73.15|73.93|75.98|



Table C2. Matched 50%/50% context-ensemble controls, with the same units and counts as Table 3.

|Dataset|Native BA|Ensemble BA|Gain vs 4 ± SD|Gain vs 12 ± SD|+/=/- vs 4|
|---|---|---|---|---|---|
|vehicle|62.65|61.42|-1.24 ± 1.83|-1.50 ± 1.18|1/1/3|
|blood-transfusion|51.52|51.71|+0.19 ± 1.34|+0.00 ± 0.67|1/3/1|
|climate-crashes|50.00|50.00|+0.00 ± 0.00|+0.00 ± 0.00|0/5/0|
|banknote|81.56|81.51|-0.05 ± 1.20|-0.71 ± 0.82|3/0/2|
|waveform-5000|78.73|78.30|-0.44 ± 0.67|-0.50 ± 0.55|1/0/4|



At matched 50%/50% missingness, context ensembles have mixed or negative mean effects on the additional datasets. Retaining these controls bounds the interpretation of the positive mismatch results. All scores in Table C1 come from the original benchmark stage; adaptation tables use paired local baselines. Small hardware-dependent differences between those baseline stages do not enter any paired method gain.
