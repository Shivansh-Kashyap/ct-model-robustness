# Gaussian noise robustness

All 18 saved models were evaluated on clean inputs and three noise strengths after resizing to 64×64. Each pair received the same noise draw before clipping. The original clean-validation temperatures were used for every condition.

| Training data | Noise SD (0–255 scale) | Enlarged 28×28 macro recall | Native 64×64 macro recall | Native minus enlarged (pp) |
|---|---:|---:|---:|---:|
|10%|0|75.92%|77.97%|+2.05|
|10%|5|75.28%|76.29%|+1.00|
|10%|15|70.41%|60.55%|-9.85|
|10%|30|54.29%|37.27%|-17.02|
|30%|0|79.24%|84.18%|+4.95|
|30%|5|78.72%|82.79%|+4.07|
|30%|15|73.97%|61.98%|-11.99|
|30%|30|55.44%|32.16%|-23.28|
|100%|0|83.84%|85.45%|+1.61|
|100%|5|83.60%|83.88%|+0.28|
|100%|15|79.80%|64.31%|-15.50|
|100%|30|57.73%|34.22%|-23.51|

## Confidence with all training data

Counts are means over seeds. The high-confidence error denominator is the number of predictions at or above 90% confidence after temperature scaling.

| Representation | Noise SD | Raw log loss | Scaled log loss | Scaled ECE | Confident errors / confident predictions |
|---|---:|---:|---:|---:|---:|
|Enlarged 28×28|0|0.5830|0.4766|0.0149|214.7 / 10855.0|
|Enlarged 28×28|5|0.5896|0.4803|0.0157|224.3 / 10879.7|
|Enlarged 28×28|15|0.7579|0.5839|0.0377|370.0 / 10807.3|
|Enlarged 28×28|30|2.6765|1.7144|0.2406|2294.7 / 10737.7|
|Native 64×64|0|0.4972|0.4338|0.0241|282.7 / 11853.0|
|Native 64×64|5|0.5461|0.4725|0.0296|328.3 / 11789.0|
|Native 64×64|15|1.9832|1.5853|0.1817|1361.7 / 11147.3|
|Native 64×64|30|11.9325|8.5701|0.4844|6514.7 / 13626.7|

## Change in organ recall at SD 30 with all training data

| Organ | Enlarged 28×28 (pp) | Native 64×64 (pp) |
|---|---:|---:|
|bladder|-46.27|-87.87|
|left femur|-43.54|-82.82|
|right femur|-34.76|-85.67|
|heart|-12.74|-48.58|
|left kidney|-41.91|-68.75|
|right kidney|-61.14|-75.73|
|liver|+1.97|+2.45|
|left lung|+0.32|+1.32|
|right lung|-4.69|-7.10|
|pancreas|-0.66|-41.00|
|spleen|-43.83|-69.85|

The experiment uses one additive Gaussian noise realization per split on processed images. Clipping can change the effective noise by representation. The three model seeds share evaluation images, and this exploratory follow-up uses the previously analyzed test set. These settings describe simulated pixel noise on this benchmark.

![Validation image preview](validation_preview.png)

![Test recall under noise](noise_recognition.png)
