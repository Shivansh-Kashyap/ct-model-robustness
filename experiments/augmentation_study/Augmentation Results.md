# Training augmentation results

All nine fits used the same 3,456 native 64×64 crops within each seed. The augmented arms transformed roughly half of training image presentations, using Gaussian blur at σ1 pixel or Gaussian noise at SD 15 on the 0–255 scale. The test corruption was identical for all models within a condition.

| Test condition | Clean training | Blur training | Noise training |
|---|---:|---:|---:|
|Clean|78.32%|75.80%|77.71%|
|Blur σ1|66.33%|75.14%|71.77%|
|Blur σ2|54.19%|71.99%|63.17%|
|Noise SD 15|60.36%|69.88%|75.70%|
|Noise SD 30|36.65%|57.04%|61.85%|

## Paired macro recall changes versus clean training

| Training arm | Test condition | Seed 7 (pp) | Seed 42 (pp) | Seed 123 (pp) | Mean (pp) |
|---|---|---:|---:|---:|---:|
|blur|Clean|-3.06|-1.49|-3.00|-2.52|
|blur|Blur σ1|+7.77|+6.10|+12.57|+8.81|
|blur|Blur σ2|+17.44|+11.59|+24.39|+17.81|
|blur|Noise SD 15|+5.51|+16.20|+6.83|+9.51|
|blur|Noise SD 30|+29.10|+20.31|+11.76|+20.39|
|noise|Clean|+0.17|-0.80|-1.19|-0.61|
|noise|Blur σ1|+7.09|+6.11|+3.12|+5.44|
|noise|Blur σ2|+12.08|+10.19|+4.68|+8.98|
|noise|Noise SD 15|+8.45|+21.94|+15.62|+15.34|
|noise|Noise SD 30|+25.51|+32.13|+17.96|+25.20|

## Probability quality after temperature scaling

| Training arm | Test condition | Log loss | ECE | Wrong / all predictions with confidence ≥90% |
|---|---|---:|---:|---:|
|clean|Clean|0.6333|0.0419|339.0 / 10117.3|
|clean|Blur σ1|1.2177|0.1278|405.7 / 6221.3|
|clean|Blur σ2|2.2223|0.2523|621.3 / 4730.3|
|clean|Noise SD 15|1.5011|0.1904|1385.0 / 10093.0|
|clean|Noise SD 30|5.4530|0.4408|5215.0 / 12397.7|
|blur|Clean|0.7373|0.0516|360.3 / 9739.0|
|blur|Blur σ1|0.7624|0.0404|261.7 / 8777.7|
|blur|Blur σ2|0.8688|0.0520|242.3 / 7469.0|
|blur|Noise SD 15|0.9293|0.0969|656.7 / 9546.0|
|blur|Noise SD 30|1.6215|0.2079|1725.3 / 9662.3|
|noise|Clean|0.6874|0.0433|286.3 / 9839.0|
|noise|Blur σ1|0.9186|0.0688|297.3 / 7515.7|
|noise|Blur σ2|1.3491|0.1346|423.0 / 5684.0|
|noise|Noise SD 15|0.7410|0.0558|359.3 / 9882.0|
|noise|Noise SD 30|1.4257|0.1828|1385.0 / 9940.3|

Results average three training seeds that share test images. Temperatures and checkpoints were chosen on separate clean validation subsets. The follow-up uses the previously analyzed OrganAMNIST test images, one fixed noise realization and simulated pixel changes. Stronger and cross-corruption results are exploratory.

![Test macro recall by training augmentation and evaluation condition](augmentation_recall.png)
