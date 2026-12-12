# Project discussion guide

Both members should open the executed notebook and explain the real experiment. These notes are study prompts, not a claim about who performed particular work.

## What did we implement?

A fresh binary BreaKHis pipeline with a fixed-feature colour/gradient baseline and two frozen ImageNet feature extractors. Standardized, balanced logistic heads were compared under the same patient-proxy split. We did not fine-tune the CNNs or reproduce the papers' exact architectures.

## Why patient groups rather than random images?

The same person or related slide can appear in many images and magnifications. Image-random splits could allow related tissue and acquisition characteristics into training and test. We conservatively removed slide suffixes when grouping. This policy is a proxy because independent clinical patient metadata is absent.

## What did the audit find?

7,909 readable images; 125 additional copies have identical decoded pixels despite different PNG bytes. Excluding them leaves 7,784 images. No group or exact image hash overlaps active partitions. Exact hashes do not detect every near duplicate.

## Why are the split counts different from 60/20/20?

The grouped stratification is approximate. Our actual split has 5,544/1,058/1,182 images, or 71.22/13.59/15.18%, across 45/13/12 groups. Groups take priority over exact ratios. Validation and test each have only two benign groups. We report this limitation instead of changing the split after observing test results.

## How did preprocessing avoid leakage?

Resizing and fixed ImageNet transforms do not learn target-data statistics. StandardScaler, balanced class weights and logistic heads are fitted on training rows only. Each internal fold gets a newly fitted scaler and head. No augmentation, SMOTE or stain normalization was used.

## How was the champion selected?

Nine validation candidates cover three families and C values 0.01, 0.1 and 1. Validation macro-F1 selects each finalist; the best family is DenseNet121 at C=0.01 with macro-F1 0.8427. ColourTexture is runner-up. Registry aliases were assigned before the final test.

## What do the CV mean and standard deviation mean?

They describe three patient-group folds inside the original training partition, using the selected C. DenseNet macro-F1 is 0.8172 ± 0.0541. These are not three repeated test measurements and are not external-validation estimates.

## What did the final test reveal?

DenseNet test accuracy is 0.8071, macro-F1 0.5944 and ROC-AUC 0.7312. It correctly predicts 49/184 benign and 905/998 malignant images: 135 false positives and 93 false negatives. Malignant recall is 90.68%, but benign recall is 26.63%.

Always predicting malignant gives higher accuracy, 84.43%, but lower macro-F1, 0.4578. This demonstrates why accuracy alone is misleading. We do not claim strong clinical performance. We do not retune the threshold or select another champion using test outcomes.

## Why are uncertainty intervals wide?

There are twelve test groups and only two are benign. Of 1,000 bootstrap draws, 867 contain both classes and are retained. Intervals are conditional on that filtering. Sparse group and subtype coverage limits precision and generalization.

## What does MLflow prove?

The real database and screenshots show 28 finished runs, parameters, validation metrics and three registered versions. DenseNet version 2 is champion and ColourTexture version 1 is challenger. A registered model includes the scaler/head and its backbone where applicable. Later stages load registered versions or the champion alias. The database and large model artifacts are retained in Drive.

## What does LIME show, and can we trust it?

We mask sixteen grid superpixels and fit a local weighted ridge surrogate to malignant probabilities. Positive coefficients support malignant predictions and negative ones oppose them. The global map summarizes twelve held-out groups, while local panels contain correct and incorrect cases.

Median held-out surrogate R² is only 0.0757; four of fourteen cases have negative values. Seed correlation 0.7931 suggests partial stability and head-randomization correlation −0.5788 shows sensitivity to the fitted model. These observations do not overcome poor local fidelity. All selected cases are 100×. The explanations are exploratory, not reliable localization of diagnostic cells.

## Is there a shortcut?

Border attribution mass is 0.4017, below its area fraction 0.4375. This simple screen does not establish excess border dependence. The overlays span tissue and pale background; stain/background and other shortcuts remain possible. No pathologist or tissue annotation confirms diagnostic morphology.

## What would improve a future study?

More verified patient groups, broader subtype coverage, independent external validation and higher-resolution/fine-tuned models under a new prespecified evaluation protocol. A tissue-aware XAI method or better perturbation settings could be examined for faithfulness. Those are future experiments, not changes to the already-observed test protocol.

## Before the discussion

Each member should identify their actual code/review contribution, explain it in the notebook, and connect it to their own GitHub commits. Do not invent authorship or memorize headline accuracy without understanding its limitations.
