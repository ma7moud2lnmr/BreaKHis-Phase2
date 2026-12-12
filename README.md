# BreaKHis breast histopathology classification — Phase 2

**Selected Topics in Artificial Intelligence · Newgiza University**  
Yousef Elsherif — 202300820 · Mahmoud Elmetwally — 202302227

This project compares a colour/gradient baseline with DenseNet121 and MobileNetV3Small transfer features using patient-proxy grouped evaluation. It includes a complete executed notebook, the updated paper, experiment exports, actual MLflow screenshots and LIME diagnostics.

All experiment code is directly visible in [the executed notebook](notebook/BreaKHis_Phase2_Final_Notebook.ipynb). Separate Python source files are not required. Existing scripts and supplied folds inside the dataset archive were ignored.

## Main files

- [Executed notebook with outputs and all 15 figures](notebook/BreaKHis_Phase2_Final_Notebook.ipynb)
- [Updated paper](reports/Phase2_Updated_Paper.pdf)
- [Actual MLflow screenshot evidence](evidence/README.md)
- [Exported MLflow run table](results/mlflow_runs.csv)
- [Split manifest](results/manifest.csv)
- [Final metrics](results/test_metrics.csv) and [fixed test predictions](results/test_predictions.csv)
- [Explanation observations](results/domain_review.json)
- [Discussion preparation](docs/DISCUSSION_GUIDE.md)
- [GitHub and Moodle submission steps](docs/SUBMISSION_STEPS.md)

## Data audit and split

The supplied archive contains 7,909 valid PNGs: 2,480 benign and 5,429 malignant. Exact encoded hashes are all distinct, but 125 additional copies have identical decoded pixels. They are excluded, leaving 7,784 unique images. There are no missing metadata fields or corrupt images in this audit.

Filename slide suffix variants are grouped by a conservative numeric prefix. The 81 filename slide IDs produce 70 patient-proxy groups; these are not independently verified clinical patient IDs. Duplicate-linked groups are connected before splitting. The active partitions share no patient-proxy groups or exact byte/pixel hashes.

| Partition | Benign images | Malignant images | Total images | Groups |
|---|---:|---:|---:|---:|
| Training | 2,101 | 3,443 | 5,544 | 45 |
| Validation | 195 | 863 | 1,058 | 13 |
| Test | 184 | 998 | 1,182 | 12 |

The seeded grouped algorithm aimed at approximately 60/20/20 images but achieved **71.22/13.59/15.18%**. Group boundaries take priority. Validation and test each contain only two benign groups. Use the saved manifest as the authoritative split; a random seed alone does not guarantee identical assignments across scikit-learn versions.

![Actual patient-group split](results/02_patient_split.png)

## Method

Images are resized to 128 × 128. Fixed ImageNet preprocessing is applied per backbone. There is no augmentation, SMOTE, target-data feature selection or stain normalization.

- **ColourTexture baseline:** 38 fixed RGB histogram, channel-moment and gradient-orientation features.
- **DenseNet121:** frozen ImageNet backbone, 1,024 pooled features.
- **MobileNetV3Small:** frozen ImageNet backbone, 576 pooled features.

Every representation uses a StandardScaler and class-balanced logistic head fitted on training rows only. The CNNs are feature extractors, not end-to-end fine-tuned networks. Each family searches `C ∈ {0.01, 0.1, 1}` using validation macro-F1 and a fixed 0.5 threshold. Within-family ties use validation ROC-AUC, then smaller C; family ties follow preset order.

Three grouped folds **inside the original training partition** provide development mean ± sample SD, with a freshly fitted scaler/head in every fold. These are not repeated test results. The champion is fixed from validation before a single test evaluation per finalist. Subgroup analysis and bootstrap intervals reuse those fixed predictions.

## Measured results

| Model | Selected C | Validation macro-F1 | Training-only CV macro-F1, mean ± SD | Test accuracy | Test macro-F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| ColourTexture | 0.01 | 0.7208 | 0.6929 ± 0.0555 | 0.7081 | 0.5455 | 0.5003 |
| DenseNet121 | 0.01 | **0.8427** | **0.8172 ± 0.0541** | **0.8071** | **0.5944** | **0.7312** |
| MobileNetV3Small | 1.00 | 0.5644 | 0.6268 ± 0.0437 | 0.7073 | 0.5758 | 0.6518 |

DenseNet121 was selected from validation. Its test confusion matrix is `[[49,135],[93,905]]` with rows/columns ordered benign, malignant. Malignant recall is **90.68%**, but benign recall is only **26.63%**. Always predicting malignant would yield **84.43% accuracy** and macro-F1 **0.4578** on this test composition. The champion improves macro-F1 over that constant reference, but its overall accuracy is insufficient evidence of reliable classification.

The test includes only DC, F, MC and TA subtypes. A, LC, PC and PT have no test observations. Of 1,000 attempted patient-group bootstrap draws, 867 contain both classes and are retained. The conditional intervals are wide because the held-out groups are few.

![Final confusion matrices](results/07_confusion_matrices.png)

## MLflow evidence and registry

The exported experiment contains **28 finished runs**. These cover auditing, nine validation candidates, nine internal fold fits, three registered finalists, three final-test runs, evaluation artifacts, LIME and the executed environment.

| Registered model | Version | Family | Alias |
|---|---:|---|---|
| BreaKHis_Binary | 1 | ColourTexture | challenger |
| BreaKHis_Binary | 2 | DenseNet121 | champion |
| BreaKHis_Binary | 3 | MobileNetV3Small | — |

Evaluation loads registered versions, and champion evaluation/explanation uses `models:/BreaKHis_Binary@champion`. [Original UI screenshots](evidence/README.md) show the run table, validation metrics, parameters and both aliases. The database, complete trained models and large MLflow artifacts remain in the Drive project rather than this repository. `registry_metadata/` contains their original MLmodel definitions, not model weights.

## Explainability

LIME uses sixteen fixed square superpixels, 256 binary perturbations, gray replacements and a locality-weighted ridge surrogate. Every fifth perturbation is held out to measure local fidelity. The global view averages absolute coefficients from one image per held-out group; local examples include correct and wrong cases from both classes.

The median holdout surrogate R² is **0.0757**, and four of fourteen cases have negative R². Seed correlation is **0.7931**; correlation after head randomization is **−0.5788**. The maps show partial stability and model sensitivity, but their low surrogate fidelity prevents a claim that they faithfully identify diagnostic evidence. All selected cases are **100×**, so the global explanation is not representative of every magnification.

Border attribution mass is 0.4017 versus border area 0.4375. This does not demonstrate excess border reliance and does not exclude other shortcuts. No pathologist review or diagnostic tissue annotation is claimed. [The post-run interpretation](results/domain_review.json) records the observed errors and limitations.

## Reproduce in Colab

1. Open the notebook in Colab, select a GPU runtime and place `archive.zip` in `MyDrive`.
2. Mount Drive. Keep the complete original `MyDrive/BreaKHis_Phase2` folder to inspect this experiment, including `mlflow.db`, `mlartifacts/` and `models/`.
3. The actual environment used Python **3.13.18**. [requirements.txt](requirements.txt) pins the recorded core packages; [the full environment export](environment/requirements-colab-full.txt) preserves the entire original Colab environment. If installing the pinned versions changes already imported packages, restart the runtime before importing them again, not during a training/evaluation session.
4. Run definitions and setup cells in order. Existing validation selection and test-lock records cause downstream cells to display saved results. Do not remove the test lock or retune after seeing test outcomes.
5. The notebook includes the executed Colab UI troubleshooting cell as provided by the authors. Only Markdown headings and explanations were revised in the final notebook; all 37 code cells, execution counts and saved outputs are unchanged from the supplied notebook.

For an independent new reproduction, use a **separate Drive project folder**, the exact environment and the archived split manifest. Do not overwrite or silently replace this experiment's partitions. Live artifact paths in the MLflow database point to the original Colab Drive location; moving that database to another system requires artifact-path migration.

The downloaded full-project ZIP did not contain the DenseNet backbone copies. The authors confirmed that `models/DenseNet121_backbone.keras` remains in Drive. Preserve it and the registered model's corresponding artifact before removing any backups. This repository intentionally omits all model weights.

## Limits and conclusion

The experiment demonstrates an auditable model comparison, validation-based registry management and explicit explanation diagnostics. Patient identity remains a filename-derived proxy, exact hashes miss near duplicates, the cohort is small, class/subtype coverage is uneven, frozen low-resolution ImageNet features may miss tissue detail, and external clinical validation is absent. DenseNet leads this validation comparison, but weak benign recall and low LIME fidelity limit the scientific conclusion.

Dataset reference: F. A. Spanhol et al., “A Dataset for Breast Cancer Histopathological Image Classification,” *IEEE TBME*, vol. 63, no. 7, pp. 1455–1462, 2016, doi:10.1109/TBME.2015.2496264. Cite the dataset and retain its non-commercial research restrictions; raw images are not included here. The paper contains the numbered literature references and LIME citation.
