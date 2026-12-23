# How image degradation changes CT organ classifier performance

Which training representation holds up when test images lose detail, and does clean-data calibration still work? This benchmark compares small CNNs trained on native 64×64 OrganAMNIST crops and enlarged 28×28 crops. The models share an architecture and matched training examples at three data budgets and three seeds per budget.

| Full-data models on identical test crops | Enlarged 28×28 training | Native 64×64 training |
|---|---:|---:|
| Clean 64×64 input | 84.71% | 85.45% |
| Downsampled to 32×32, then enlarged | 80.94% | 64.46% |
| Downsampled to 16×16, then enlarged | 68.81% | 47.38% |

Values are mean macro recall across three seeds. For the enlarged-28×28 models, the identical clean test input differs from their usual representation.

![Macro recall across controlled downsampling conditions](experiments/downsampling_study/downsampling_recall.png)

- **Confidence under noise.** At noise SD 30 on the 0–255 scale, 47.8% of the native models' predictions that remained at least 90% confident were wrong, based on pooled counts across the three full-data runs. Temperature was fitted on clean validation data. [Noise results](experiments/noise_study/Noise%20Results.md)
- **Targeted augmentation.** With 10% of the training data, Gaussian noise augmentation increased mean macro recall by 15.34 percentage points on moderately noisy inputs, with a 0.61-point decrease on clean inputs. [Augmentation results](experiments/augmentation_study/Augmentation%20Results.md)

The comparison uses pre-cropped axial CT images, synthetic image degradation, and repeated evaluations on the OrganAMNIST test set. The degradation studies are exploratory. The results support further testing on real image variation and externally sourced scans.

## Reproduce

Use Python 3.12 and install the dependencies with `python -m pip install -r requirements.txt`. The following commands rebuild the tables and figures from the saved metric files without downloading images or training:

```sh
python run_downsampling_study.py summarize
python run_noise_study.py summarize
python run_augmentation_study.py summarize
```

For a guided training run, download `organamnist_64.npz` from the [official MedMNIST+ release](https://zenodo.org/records/10519652) into the repository root. Run `python reproduce_one_run.py inspect`, then `python reproduce_one_run.py train --device cpu` (or `--device cuda` with a CUDA-enabled PyTorch installation). This reproduces the 10%-data, seed-42 training and validation procedure and writes a fresh run under `reproductions/`. See the [walkthrough](Step%203%20Walkthrough.md) for the training and calibration details.

For a fresh full benchmark, use a separate working copy containing the scripts and [experiment protocol](Experiment%20Protocol.md), with a clean output directory. Add both `organamnist.npz` and `organamnist_64.npz` to that copy. On a CUDA-enabled PyTorch installation, run `python run_experiment.py prepare`, `python run_experiment.py train`, and `python run_experiment.py test` in order. Then use the `--help` of each study script to see its preparation, evaluation, and summarization commands. Small numerical differences can arise from device and library versions.

## What I investigated

After reviewing the training code, I reproduced a run using 10% of the OrganAMNIST training set. To see whether more training would help, I raised the epoch limit from 20 to 30 and increased the early-stopping patience. In my GPU run, training loss kept falling, but validation loss was lowest at epoch 20.

What interested me most was how image quality changed which model performed best. Models trained on higher-resolution images led on clean inputs but fell behind when the images lost detail or noise became severe. For the follow-up study, I wanted to know whether adding noise during training could improve recall on noisy images without hurting performance on clean ones.

Dataset credit: [MedMNIST+](https://zenodo.org/records/10519652) and [MedMNIST v2](https://doi.org/10.1038/s41597-022-01721-8).
