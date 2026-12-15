# Focused experiment protocol — 30 October 2026

## Question

Does additional CT image detail improve organ recognition and probability reliability when labeled training examples are scarce?

Compare native 64×64 OrganAMNIST crops against their matching official 28×28 counterparts resized to 64×64. Both enter the same CNN. This controls input shape, parameter count, and nominal model computation; it compares two official preprocessing representations, rather than isolating physical scanner resolution.

## Scope and contribution

Resolution benchmarking already exists (https://www.nature.com/articles/s41598-025-92156-9), and resolution/calibration has also been investigated (https://pubmed.ncbi.nlm.nih.gov/42778755/). Label-budget studies on OrganAMNIST also exist. We claim a reproducible, controlled study with per-organ analysis, not a new architecture or an established novel research gap. A negative result is useful: clearer images may not yield better classification or confidence under this protocol.

## Fixed design

- Two representations: native64 and official28 resized to64 using bilinear interpolation, align_corners=False. Record interpolation and preprocessing explicitly.
- Training budgets: 10%, 30%, 100%; seeds 7, 42, 123. Use matching image indices across representations and nested, class-stratified training subsets within each seed. Total: 18 CNN fits.
- CNN: Conv(1,16,3,pad1), ReLU, MaxPool2; Conv(16,32,3,pad1), ReLU, MaxPool2; AdaptiveAvgPool(7,7); Flatten; Dense64, ReLU; Dense11 logits. Same parameters and initial weights across each representation pair.
- Divide image intensities by255. Train from scratch with Adam(lr0.001), batch64, maximum20 epochs. Select checkpoint by lowest model-selection log loss, with patience5. Compare equal maximum epochs/sample exposure, not equal elapsed compute. Record actual epochs/time.
- Do not use horizontal flipping: the labels distinguish left/right organs and flipping can invalidate labels. No augmentation in the initial experiment.
- Split the official validation partition once, stratified with seed2026, into 50% checkpoint-selection and50% calibration. Reuse the assignments for every run. Fit temperature only on calibration data after checkpoint selection. These are image subsets; without scan identifiers we cannot establish independence between selection and calibration at scan level.
- Primary endpoint: paired difference in test macro recall, native64 minus resized28, at each budget. Report all three paired seed differences and their mean/range; three seeds do not support strong inferential claims.
- Secondary: macroF1, per-organ recall, accuracy, log loss, multiclass Brier score (sum over11 classes per image, then mean), and ECE(15 equal-width bins). Show raw and temperature-scaled probability metrics. Report high-confidence errors at fixed confidence≥0.9 with both count and denominator; do not optimize this threshold on test data.
- Uncertainty: report variation across training seeds. Do not bootstrap images and call the intervals patient-level; correlated slices come from scans, and scan IDs are not currently available in the local archive.
- Audit the64 archive before final runs. Freeze this file, code and saved split indices before any model-based test evaluation. The official test partition is used only after the training/calibration procedure is frozen.

## Expected presentation

One diagram of the matching representations; one plot of macro recall against label budget; one per-organ difference chart; one confidence/reliability figure; one table of training time and parameter count. Explain limitations of pre-cropped images, correlated slices, one dataset, preprocessing differences and three seeds.

## Immediate implementation gate

Implementation details fixed before training: use float32 training with deterministic PyTorch algorithms and identical initial-weight hashes within each pair. Use seed-specific identical shuffle orders across representations. Temperature is fitted by bounded scalar minimization of calibration NLL over log(T) in[-4,4]. Report if the fitted value approaches a bound. Calibration-fit metrics are descriptive fitting outcomes, not independent performance estimates. The untouched test set provides the final evaluation. Save logits, labels, weights, histories and split indices for independent recalculation.

Run a small training/validation-only preflight to confirm both inputs, matching subsets, parameter count, CUDA execution and runtime. Preflight scores are diagnostics. If a software failure requires protocol changes, document it before final test evaluation.

### Implementation correction before completed training

The first full-run attempt stopped on the first backward pass because CUDA adaptive average pooling lacks a deterministic backward implementation in this environment. No full training run or test evaluation had completed. Use deterministic algorithms with warn_only=True: PyTorch selects deterministic implementations where available but permits this pooling operation. Initial-weight hashes and shuffle orders remain paired. Exact bitwise reruns are not promised. Preserve the first freeze as frozen_protocol_attempt1.json and create a new freeze before restarting.
