# Controlled downsampling results

Both model groups received identical native CT crops. We reduced each 64×64 crop to 48×48, 32×32 or 16×16 with antialiased bilinear resizing, then enlarged it to 64×64. The clean common input was the original native 64×64 crop.

| Training data | Intermediate size | Enlarged 28×28 trained recall | Native 64×64 trained recall | Native minus enlarged (pp) |
|---|---:|---:|---:|---:|
|10%|64|76.91%|77.97%|+1.06|
|10%|48|76.65%|70.33%|-6.32|
|10%|32|74.99%|62.28%|-12.71|
|10%|16|68.88%|51.36%|-17.52|
|30%|64|80.18%|84.18%|+4.00|
|30%|48|79.18%|71.90%|-7.28|
|30%|32|76.26%|59.50%|-16.76|
|30%|16|67.51%|43.69%|-23.82|
|100%|64|84.71%|85.45%|+0.74|
|100%|48|83.89%|76.02%|-7.87|
|100%|32|80.94%|64.46%|-16.48|
|100%|16|68.81%|47.38%|-21.43|

## Original versus common clean input

| Training data | Enlarged 28×28 trained on usual enlarged inputs | Same models on native 64×64 inputs |
|---|---:|---:|
|10%|75.92%|76.91%|
|30%|79.24%|80.18%|
|100%|83.84%|84.71%|

## Confidence with all training data

| Model training representation | Intermediate size | Scaled log loss | Scaled ECE | Wrong / all predictions with confidence ≥90% |
|---|---:|---:|---:|---:|
|Enlarged 28×28|64|0.4463|0.0167|253.0 / 11561.3|
|Enlarged 28×28|48|0.4891|0.0153|201.3 / 10294.3|
|Enlarged 28×28|32|0.6155|0.0186|213.7 / 8635.3|
|Enlarged 28×28|16|1.1570|0.0829|338.7 / 5463.3|
|Native 64×64|64|0.4338|0.0241|282.7 / 11853.0|
|Native 64×64|48|0.8578|0.0729|470.0 / 7932.0|
|Native 64×64|32|1.4768|0.1815|838.7 / 5871.0|
|Native 64×64|16|2.7565|0.3171|1201.0 / 3866.3|

The table reports means over three training seeds. The temperatures come from the original validation procedure. Per-organ recall and confusion matrices are in the result JSON.

The simulated resizing changes detail and how the input matches the training distribution. The common-input 64×64 baseline has a representation shift for models trained on enlarged 28×28 crops. This comparison concerns processed OrganAMNIST images and the fixed interpolation method.

![Validation image preview](validation_preview.png)

![Test recall curves](downsampling_recall.png)
