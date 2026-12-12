# Breast Cancer Histopathology Classification: Patient-Grouped Transfer Learning and Explainability

Yousef Elsherif and Mahmoud Elmetwally | Student IDs: 202300820 and 202302227

Newgiza University, School of Information Technology | Selected Topics in Artificial Intelligence | Phase 2


## Abstract

This project extends a ten-paper literature review into a reproducible binary breast histopathology classification system. A fresh audit of the supplied BreaKHis archive decoded 7,909 images. Numeric slide identifiers are used as conservative patient proxies, with suffix variants kept together; content duplicates are checked before a seeded group split. A fixed colour-and-gradient representation with logistic regression provides the baseline. ImageNet-pretrained DenseNet121 and MobileNetV3Small provide two transfer-learning representations under the same split. Only the logistic heads are fitted to target data. Validation macro-F1 selects regularization and the champion; three training-only grouped folds summarize internal variability. MLflow records runs and registered versions, and LIME explains the selected classifier using local image perturbations. This design addresses leakage and reproducibility but does not establish clinical validity.

The validation-selected champion was DenseNet121. Its single held-out test accuracy was 0.8071, macro-F1 0.5944, and ROC-AUC 0.7312. These results describe this patient-proxy split and should not be ranked directly against unrelated literature protocols.

The champion identified 90.68% of malignant images but only 26.63% of benign images. Its accuracy was below the 84.43% achieved by always predicting malignant on this imbalanced test set, although its macro-F1 exceeded that constant reference. The median LIME surrogate R-squared was 0.0757, indicating weak explanatory fidelity. These findings motivate cautious interpretation rather than a clinical performance claim.


## I. Introduction

Breast histopathology classification seeks to distinguish benign from malignant tissue using microscopy. Images from the same person share acquisition, staining and tissue characteristics, so image-random splits can overstate generalization. This work therefore prioritizes patient separation, per-class recall, transparent model selection and explanations. Histopathology, ultrasound and mammography are distinct modalities; their benchmark scores are not interchangeable.


## II. Literature Review and Research Gap

The following ten studies preserve the scope of the submitted Phase 1 review. Numerical findings in this section are attributed to that review and are not reproduced results from our project. References [2]-[11] identify the original studies. Reference metadata was retrieved through DOI/Crossref records; this bibliographic check is separate from reproducing each study.

[2] Hybrid CNN-LSTM (2023). Data: BreaKHis. CNN representations followed by LSTM; binary and subtype tasks. The review reports 99% binary and 92.5% subtype accuracy. Patient grouping and external validation must be checked before comparison.

[3] MobileNetV3 (2024). Data: BreaKHis. Compact transfer learning with augmentation and fine-tuning. Phase 1 reports binary F1 of 0.98; uneven subtype performance limits interpretation of an aggregate score.

[4] Transfer-learning comparison (2024). Data: BreaKHis. DenseNet, VGG, Inception and MobileNet comparisons. Phase 1 reports 96.5% accuracy for DenseNet121. Accuracy alone does not describe benign-class performance.

[5] CTransNet (2024). Data: BreaKHis and additional histopathology sets. DenseNet transfer branch, residual branch and feature fusion. Phase 1 reports 98.29% BreaKHis accuracy; the additional public cohorts improve evaluation breadth but do not establish prospective clinical utility.

[6] Spatial and geometric learning (2024). Data: BUSI, BUS and OASBUD ultrasound. CNN and graph representations with federated pretraining. Phase 1 reports AUCs of 0.911, 0.871 and 0.767 across the datasets, illustrating domain shift. These scores are not histopathology baselines.

[7] Segmentation and feature fusion (2024). Data: Ultrasound. Weighted encoder-decoder segmentation followed by feature fusion and meta-classification. Phase 1 does not attribute one comparable numeric score. Segmentation quality and pipeline complexity affect deployment.

[8] Mammogram mastery (2025). Data: Mammography. Deep-learning ensemble with explanation visualizations. The approximately 99% score recorded in Phase 1 belongs to a different imaging modality and evaluation setting.

[9] Feature fusion and attention (2025). Data: Clinical ultrasound and BUSI. MobileNetV2 and DenseNet121 feature fusion with attention. Phase 1 reports AUC 0.9320 and 0.9834 on the respective cohorts; access to the private cohort limits reproduction.

[10] Explainable DNBCD (2025). Data: BreaKHis 400x and ultrasound. DenseNet121 with a custom classifier, weighting and Grad-CAM. The review records 93.97% BreaKHis-400x accuracy. A single magnification subset differs from the full dataset used here.

[11] Lesion context and fine-tuning (2024). Data: BUS-BRA and BUSI ultrasound. Morphological lesion regions and transfer learning; Phase 1 records AUC 1.00 in a specific experimental condition. Region selection and external cohort size limit generalization.

Direct BreaKHis evidence supports DenseNet and MobileNet transfer learning. Contextual studies motivate attention, fusion and external validation, but do not provide directly comparable histopathology scores. The practical research gap addressed here is a controlled, traceable comparison with explicit leakage checks and model explanation diagnostics.


## III. Dataset Audit

The supplied archive contains 7,909 PNG images: 2,480 benign and 5,429 malignant. The full decode audit found 0 corrupt images, 0 missing metadata fields, 0 repeated encoded files and 125 repeated decoded pixel arrays. Existing Python scripts and supplied fold CSVs were ignored. Exact content checks do not detect all near-duplicate images.

There are 81 distinct filename slide IDs and 70 numeric-prefix groups. The published dataset describes 82 patients [1]; filename-derived slide counts do not independently verify that clinical count. Removing trailing slide suffixes is a conservative grouping policy, and may combine slides that are not from the same patient. Related slides are never split apart by this policy.

The subtype codes are adenosis (A), fibroadenoma (F), phyllodes tumour (PT), tubular adenoma (TA), ductal carcinoma (DC), lobular carcinoma (LC), mucinous carcinoma (MC), and papillary carcinoma (PC). Audited image dimensions (width, height, mode) are 74 images at (700, 456, 'RGB'); 7,835 images at (700, 460, 'RGB'). These counts describe the supplied archive, rather than an assumed uniform benchmark size.

![Fig. 1. Audited class and magnification distribution, before any duplicate exclusion.](../results/01_class_magnification.png)

![Fig. 2. Histological subtype distribution. The predictive task remains binary.](../results/03_subtypes.png)

![Fig. 3. Representative benign and malignant images at each magnification.](../results/04_sample_images.png)


## IV. Methodology

A. Leakage-safe partitioning. Split assignment is based on labels and conservative patient groups before fitting any target-data statistics. The first fold of seeded five-fold StratifiedGroupKFold defines the test set. The first fold of a four-fold grouped split on the remaining development set defines validation. The intended image ratio is approximately 60/20/20; group integrity takes precedence over exact ratios. Duplicate-linked groups are connected before partitioning and repeated pixel arrays are excluded deterministically. The manifest records every original image, hash, slide, subtype, magnification and split.

The measured image counts are test: 1,182, train: 5,544, validation: 1,058. Group counts are test: 12, train: 45, validation: 13.

![Fig. 4. Image counts by class and disjoint conservative patient-group counts.](../results/02_patient_split.png)

The achieved unique-image proportions are 71.22% training, 13.59% validation and 15.18% test, rather than an exact 60/20/20 split. The approximate stratification algorithm preserves group boundaries and does not guarantee the intended proportions. Training contains 12 benign and 33 malignant groups; validation contains two benign and 11 malignant groups; test contains two benign and ten malignant groups. These small benign-group counts substantially limit generalization and uncertainty estimates.

| Partition | Benign | Malignant | Groups |
| --- | --- | --- | --- |
| train | 2101 | 3443 | 45 |
| validation | 195 | 863 | 13 |
| test | 184 | 998 | 12 |

Independent checks of the supplied manifest found no split-group, patient-proxy, encoded-file hash or decoded-pixel hash shared across active partitions. All 125 excluded duplicate copies belong to malignant images. The test set contains only DC, F, MC and TA subtypes; A, LC, PC and PT have no test observations. Subtype conclusions therefore apply only to the four represented subtypes.

B. Preprocessing. Images are converted to RGB and resized to 128 x 128 using bilinear interpolation. This input size reduces Colab compute cost, but can remove diagnostic detail. DenseNet uses its fixed ImageNet preprocessing; MobileNetV3 includes its built-in rescaling. No stain normalization, augmentation, SMOTE or target-data feature selection is used. StandardScaler and class-balanced logistic heads learn statistics only from the training images, or the training portion of each internal fold. Frozen ImageNet feature extraction does not fit on validation or test data.

C. Model comparison. The baseline has 38 fixed colour-and-gradient features: eight-bin histograms per RGB channel, three channel means, three channel standard deviations and an eight-bin weighted gradient-orientation histogram. The main models use frozen ImageNet DenseNet121 and MobileNetV3Small pooled features followed by the same standardized, class-balanced logistic head. These are transfer-feature adaptations motivated by Phase 1, not exact reproductions of the reviewed fine-tuned networks. The search evaluates C in {0.01, 0.1, 1.0}, with a preset 0.5 decision threshold. The highest validation macro-F1 wins; ROC-AUC breaks within-family ties and smaller C breaks any remaining tie. Across families, a macro-F1 tie follows preset family order. No stronger result is guaranteed.

D. Evaluation. The selected C for each family is evaluated on three patient-group folds within the original training partition, refitting the scaler and classifier in each fold. Mean and sample standard deviation describe internal development performance; they are not test-fold estimates. All finalists then undergo one locked test evaluation after champion selection. We report image-weighted accuracy, macro-F1, benign recall (specificity), malignant recall (sensitivity), precision, ROC-AUC, average precision, Brier score and confusion matrices. Magnification and subtype analyses reuse the same fixed predictions. Patient-group metrics are reported only when a group has an unambiguous binary label. A patient-group bootstrap attempts 1,000 resamples without retraining or threshold adjustment; 867 resamples containing both classes are retained, and 133 single-class resamples are excluded. The resulting intervals are conditional on retaining both classes and should be interpreted cautiously with only two benign test groups.

E. MLOps. MLflow uses a SQLite tracking/registry backend. Each candidate and cross-validation fit is tracked with settings and metrics. Finalist image-to-probability models include their scaler, classifier and fixed CNN where applicable. All finalists are registered under BreaKHis_Binary, and validation-selected versions receive champion and challenger aliases. Evaluation and explanation load the registered versions; the champion is loaded through its alias. Source code, output notebooks, figures and documentation belong in the group GitHub repository. Model binaries and raw images are retained in Drive rather than committed to GitHub.

The exported tracking table contains 28 finished runs: one audit run, nine validation candidates, nine training-only fold fits, three registered finalists, three final-test runs, one evaluation-artifact run, one LIME run and one environment-record run. Registry version 2 (DenseNet121) is champion and version 1 (ColourTexture) is challenger; MobileNetV3Small is version 3. These assignments were made from validation results before the test evaluation. Five original MLflow interface screenshots accompany the submission: a run list, two parameter/validation-metric comparisons and two registry views showing the aliases. They support the exported run table and registry records.

The executed environment records python 3.13.18, tensorflow 2.21.0, mlflow 3.18.1, numpy 2.4.6, pandas 2.2.3, sklearn 1.6.1. The supplied manifest is the authoritative split. A fixed random seed alone does not guarantee identical grouped assignments across scikit-learn versions; preserve this manifest and the MLflow environment export rather than regenerating a different split.


## V. Results

The table reports one final held-out evaluation per finalist. The champion was chosen before these outcomes were observed.

| Model | Accuracy | Macro-F1 | Benign recall | Malign. recall | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| DenseNet121 | 0.8071 | 0.5944 | 0.2663 | 0.9068 | 0.7312 |
| ColourTexture | 0.7081 | 0.5455 | 0.3533 | 0.7735 | 0.5003 |
| MobileNetV3Small | 0.7073 | 0.5758 | 0.4837 | 0.7485 | 0.6518 |

DenseNet121 correctly classified 49 of 184 benign images and 905 of 998 malignant images. Its 135 false positives and 93 false negatives show the class asymmetry. Balanced accuracy is 0.5866. Predicting malignant for every image gives accuracy 0.8443 and macro-F1 0.4578 on this same test composition. This constant reference is a descriptive check, not an additional tuned model. DenseNet improves macro-F1 over that reference, but its 0.8071 accuracy cannot be presented as strong evidence without the class-specific results.

The validation-selected champion has macro-F1 0.8427 on validation and 0.5944 on test. Its training macro-F1 at the selected C=0.01 is 0.9702. This drop is consistent with overfitting and/or a difficult held-out patient mix; the experiment does not isolate the cause. No threshold, hyperparameter or champion assignment was changed after seeing the test results.

MobileNetV3Small was weaker than the handcrafted baseline on validation macro-F1 (0.5644 versus 0.7208) and mean training-fold macro-F1 (0.6268 versus 0.6929). Its test macro-F1 was slightly higher (0.5758 versus 0.5455), while accuracy remained lower than DenseNet. A more complex architecture therefore did not yield a consistent improvement under this protocol.

| Model | Selected C | Validation macro-F1 |
| --- | --- | --- |
| DenseNet121 | 0.0100 | 0.8427 |
| ColourTexture | 0.0100 | 0.7208 |
| MobileNetV3Small | 1.0000 | 0.5644 |

Training-only three-fold macro-F1 dispersion is shown separately below. This distinguishes fold variability from the single final test outcome.

| Model | Mean macro-F1 | Sample SD |
| --- | --- | --- |
| ColourTexture | 0.6929 | 0.0555 |
| DenseNet121 | 0.8172 | 0.0541 |
| MobileNetV3Small | 0.6268 | 0.0437 |

Champion patient-group bootstrap 95% intervals: accuracy: [0.5913, 0.9405]; macro_f1: [0.4402, 0.8188]; roc_auc: [0.5400, 0.9481]. The intervals remain limited by the number and representativeness of held-out groups.

As a secondary analysis, probabilities are averaged within each of the twelve test groups before applying the fixed threshold. These group-weighted outcomes describe only two benign and ten malignant groups. They do not replace image-level metrics or justify changing the validation-selected champion.

| Model | Group accuracy | Group macro-F1 | Group ROC-AUC |
| --- | --- | --- | --- |
| ColourTexture | 0.7500 | 0.6211 | 0.6000 |
| DenseNet121 | 0.8333 | 0.7000 | 0.8000 |
| MobileNetV3Small | 0.8333 | 0.7000 | 0.9000 |

Within represented test subtypes, DenseNet binary recall is 97.87% for DC, 6.67% for F, 51.30% for MC and 64.06% for TA. Its magnification-specific macro-F1 ranges from 0.5332 at 40x to 0.6627 at 400x. These are descriptive slices of one fixed test set, without a separate significance test or external validation.

![Fig. 5. Validation-only regularization search.](../results/05_validation_search.png)

![Fig. 6. Training-only grouped cross-validation; error bars show sample SD.](../results/06_group_cv.png)

![Fig. 7. Final test confusion matrices.](../results/07_confusion_matrices.png)

![Fig. 8. Final ROC and precision-recall curves.](../results/08_roc_pr.png)

![Fig. 9. Uncalibrated reliability curves; test data are not used to fit calibration.](../results/09_calibration.png)

![Fig. 10. Final macro-F1 by magnification.](../results/10_magnification_results.png)

![Fig. 11. Binary classification recall within each histological subtype.](../results/11_subtype_recall.png)

![Fig. 12. Champion misclassifications in fixed filename order.](../results/12_misclassified_examples.png)

DenseNet121 test macro-F1 minus the baseline is +0.0488. These are descriptive differences on the fixed test set, not evidence for changing the validation-selected champion.

MobileNetV3Small test macro-F1 minus the baseline is +0.0303. These are descriptive differences on the fixed test set, not evidence for changing the validation-selected champion.


## VI. Explainability and Trustworthiness

LIME is selected because it can explain either the colour/texture baseline or a CNN-feature champion [12]. Each 128 x 128 image is partitioned into sixteen contiguous square superpixels. Binary perturbations retain or replace superpixels with gray (127). Malignant probabilities are approximated with a cosine-distance-weighted ridge surrogate; every fifth perturbation is held out to report local surrogate R-squared. Positive coefficients support malignant probability, while negative coefficients oppose it. This is a transparent LIME implementation with fixed grid superpixels, not tissue segmentation.

The global spatial summary averages absolute contributions from one image per group across the first twelve held-out groups in manifest order, or all groups if fewer exist. It is a limited cohort summary rather than a population-wide feature attribution. Local examples include correct and misclassified images from both classes when available. A second perturbation seed measures stability, and randomized classifier coefficients test whether the explanation changes with the model. A border attribution fraction is compared with border area to screen for spatial concentration. Without tissue masks or pathologist review, spatial concentration cannot establish a shortcut or medically valid morphology.

The explanation-seed correlation was 0.7931; the correlation after randomizing the head was -0.5788. The median held-out local-surrogate R-squared was 0.0757. Low or negative R-squared indicates that a local explanation is unreliable even if its heatmap appears plausible. These measured checks are diagnostics, not an automatic pass criterion.

The mean absolute-attribution fraction in the outer 16-pixel border was 0.4017, compared with a border area fraction of 0.4375. A domain reviewer must still inspect stain variation, tissue layout and artifacts before attributing this concentration to a shortcut.

Four of the fourteen explained cases have negative held-out surrogate R-squared. The original sanity-check case has R-squared 0.0818; changing the perturbation seed raises it to 0.2470, which remains limited. The seed correlation of 0.7931 indicates partial stability. A signed correlation of -0.5788 after head randomization shows that coefficients change with the model, but model sensitivity does not compensate for poor local fidelity. The heatmaps should be treated as exploratory, not faithful evidence of diagnostic morphology.

All fourteen explanation cases are at 100x magnification because selection follows filename order, where 100 appears first. The global summary therefore covers twelve groups at one magnification and must not be generalized to all four magnifications. The three sanity panels use independently scaled colour ranges; the numeric correlations, not apparent colour intensity, provide the comparison.

Visual observations from the saved outputs: the correct benign panel has p(malignant)=0.4699, close to the decision threshold, whereas the selected benign error has p(malignant)=0.9959, a confident false positive. The correct malignant panel has probability 0.9547; the selected malignant error has probability 0.4230. The overlays cover broad square regions spanning both stained tissue and pale background. They do not localize individual cells or establish which microscopic diagnostic structures were used.

The measured border attribution fraction (0.4017) is lower than the geometric border area fraction (0.4375). This simple comparison does not support a claim of excess border reliance, but it cannot rule out background, stain or other shortcuts. No diagnostic annotation or clinician assessment was supplied. This visual and computational assessment was written after the run from its saved outputs. It is not a clinical expert assessment, and no diagnostic annotation or pathologist review is claimed.

![Fig. 13. Limited-cohort global spatial LIME summary.](../results/13_lime_global.png)

![Fig. 14. Local correct and erroneous cases; red supports malignant probability.](../results/14_lime_local.png)

![Fig. 15. Explanation stability and randomized-head sanity diagnostic.](../results/15_lime_sanity.png)


## VII. Limitations

Clinical patient identifiers are unavailable; conservative numeric slide grouping may merge distinct patients and cannot rule out every hidden patient relationship. Exact hashes do not detect near duplicates. A single small public cohort cannot establish external or prospective validity. Image resizing may discard tissue detail, frozen ImageNet features may be poorly matched to histology, and linear heads are less expressive than fine-tuned networks. No augmentation or stain harmonization is used. Internal folds have few groups and are not independent studies. LIME gray occlusions can be out of distribution; a coarse grid may miss nuclei and heterogeneous structures. A stable explanation can still reflect an artifact. No pathologist has validated these maps. The ten-paper review includes different modalities and protocols, so reported scores must not be used as a leaderboard for this experiment.


## VIII. Conclusion

The project produced a reproducible patient-proxy grouped comparison of a baseline and two transfer-learning classifiers. DenseNet121 was selected by validation macro-F1 and evaluated once on held-out groups. MLflow records the experiment history and registered model versions; LIME provides local diagnostics with explicit fidelity and sanity checks. Low benign recall, unstable performance across patient groups and weak LIME surrogate fidelity limit the conclusions. External validation and group/domain review remain necessary before any clinical claim.


## References

[1] F. A. Spanhol, L. S. Oliveira, C. Petitjean, and L. Heutte, "A Dataset for Breast Cancer Histopathological Image Classification," IEEE Trans. Biomed. Eng., vol. 63, no. 7, pp. 1455-1462, 2016, doi: 10.1109/TBME.2015.2496264.

[2] M. M. Srikantamurthy, V. P. S. Rallabandi, D. B. Dudekula, S. Natarajan, J. Park, "Classification of benign and malignant subtypes of breast cancer histopathology imaging using hybrid CNN-LSTM based transfer learning," BMC Medical Imaging, vol. 23, no. 1, Art. no. 19, 2023, doi: 10.1186/s12880-023-00964-0.

[3] K. DeVoe, G. Takahashi, E. Tarshizi, A. Sacker, "Evaluation of the precision and accuracy in the classification of breast histopathology images using the MobileNetV3 model," Journal of Pathology Informatics, vol. 15, Art. no. 100377, 2024, doi: 10.1016/j.jpi.2024.100377.

[4] M. P. Ramasamy, T. Subburaj, V. Krishnasamy, V. Mannarsamy, "Performance analysis of breast cancer histopathology image classification using transfer learning models," International Journal of Electrical and Computer Engineering (IJECE), vol. 14, no. 5, pp. 6006, 2024, doi: 10.11591/ijece.v14i5.pp6006-6015.

[5] L. Liu et al., "Collaborative Transfer Network for Multi-Classification of Breast Cancer Histopathological Images," IEEE Journal of Biomedical and Health Informatics, vol. 28, no. 1, pp. 110-121, 2024, doi: 10.1109/JBHI.2023.3283042.

[6] J. Ru, Z. Zhu, J. Shi, "Spatial and geometric learning for classification of breast tumors from multi-center ultrasound images: a hybrid learning approach," BMC Medical Imaging, vol. 24, no. 1, Art. no. 133, 2024, doi: 10.1186/s12880-024-01307-3.

[7] M. H. A. M. H. Himel, P. Chowdhury, M. A. M. Hasan, "A robust encoder decoder based weighted segmentation and dual staged feature fusion based meta classification for breast cancer utilizing ultrasound imaging," Intelligent Systems with Applications, vol. 22, Art. no. 200367, 2024, doi: 10.1016/j.iswa.2024.200367.

[8] P. Kumar Mondal, M. K. Jahan, H. Byeon, "Mammogram mastery: Breast cancer image classification using an ensemble of deep learning with explainable artificial intelligence," Medicine, vol. 104, no. 22, pp. e42242, 2025, doi: 10.1097/MD.0000000000042242.

[9] S. Asif et al., "Improving Breast Cancer Diagnosis in Ultrasound Images Using Deep Learning with Feature Fusion and Attention Mechanism," Academic Radiology, vol. 32, no. 9, pp. 4997-5009, 2025, doi: 10.1016/j.acra.2025.05.007.

[10] M. R. Alom et al., "An explainable AI-driven deep neural network for accurate breast cancer detection from histopathological and ultrasound images," Scientific Reports, vol. 15, no. 1, Art. no. 17531, 2025, doi: 10.1038/s41598-025-97718-5.

[11] I. A. Nastase, S. Moldovanu, K. C. Biswas, L. Moraru, "Role of inter- and extra-lesion tissue, transfer learning, and fine-tuning in the robust classification of breast lesions," Scientific Reports, vol. 14, no. 1, Art. no. 22754, 2024, doi: 10.1038/s41598-024-74316-5.

[12] M. T. Ribeiro, S. Singh, and C. Guestrin, "Why Should I Trust You?: Explaining the Predictions of Any Classifier," Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining, pp. 1135-1144, 2016, doi: 10.1145/2939672.2939778.

[13] MLflow, "Model Registry Workflows," online documentation, https://mlflow.org/docs/latest/ml/model-registry/workflow/.
