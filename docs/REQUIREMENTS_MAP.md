# Phase 2 requirement-to-evidence map

The points below are the brief's grading weights, not a prediction of the awarded grade.

| Criterion | Weight | Evidence |
|---|---:|---|
| Data audit and leakage-safe split | 3 | Notebook audit/split code and outputs; results/manifest.csv, audit.json, leakage_checks.json; independent verification JSON |
| Baseline and main models | 3 | ColourTexture baseline and frozen DenseNet121/MobileNetV3Small transfer features; nine tracked validation candidates |
| Evaluation | 3 | Fixed selection/test lock; test metrics and predictions; training-only group-CV mean/SD; conditional group-bootstrap intervals; class/subtype/magnification errors and figures |
| MLflow experiment tracking | 2 | 28-run CSV export, original screenshots of runs, parameters and validation metrics; full database/artifacts retained in Drive |
| MLflow Model Registry | 2 | Three registered versions; version 2 champion and version 1 challenger; two original registry screenshots; downstream registered-model loading in the notebook |
| GitHub repository | 2 | Repository contents prepared; actual repository creation, URL/access verification and individual member contributions remain pending |
| Explainable AI | 3 | LIME global/local views, correct/error cases, held-out surrogate fidelity, seed stability, head randomization, border screen and explicit limitations |
| Updated paper | 2 | reports/Phase2_Updated_Paper.pdf; preserved Phase 1 literature scope, improved layout, methodology/results/XAI/limitations/conclusion and numbered references |
| **Total** | **20** | The group must finish GitHub and Moodle actions and prepare for the discussion. |

The brief requires a fair comparison and an assessment of whether explanations can be trusted. The report therefore retains the observed weak benign recall, the constant-majority reference, uneven subtype coverage and poor LIME fidelity. A high benchmark score or a successful XAI sanity test is not fabricated.
