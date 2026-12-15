# Reproduce one training run

This exercise uses 3,456 training images at native 64×64 resolution with seed 42. The checkpoint is selected using log loss on 3,245 validation images. Temperature scaling is then fitted using a separate subset of 3,246 validation images. The run does not access the test split.

1. Run `python reproduce_one_run.py inspect`. The script verifies the frozen inputs and prints the class counts, tensor shapes, and starting-weight comparison. Each batch contains up to 64 grayscale images. The CNN outputs 11 logits per image.
2. Run `python reproduce_one_run.py train --device cpu --max-epochs 20 --patience 5` to use the original epoch limit and early-stopping patience. During training, cross-entropy uses the logits and class IDs. The script reloads the weights from the epoch with lowest selection log loss.
3. Read `comparison.json` for the selected epoch, selection macro recall, and fitted temperature. Read the history in `result.json` for selection log loss by epoch. The default learning-run settings are 30 epochs and patience 10. Running with those settings is a useful comparison with the original training procedure.

Temperature scaling changes the predicted probabilities by dividing logits by a positive scalar before softmax. It preserves the predicted class. A temperature below one sharpens the distribution. Calibration learned on clean data can still leave a model overconfident under noise.

The validation subsets contain different images. They may include crops from the same CT scan. CPU and CUDA runs may produce different numerical results.
