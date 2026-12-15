"""Evaluate original OrganAMNIST checkpoints under paired Gaussian pixel noise."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax
import torch
import run_experiment as base
from view_dataset import LABELS

OUT = base.OUT / "noise_study"
LEVELS = (0, 5, 15, 30)
SEEDS = {"val": 202601, "test": 202602}
BUDGETS = (.1, .3, 1.)
ARMS = {"resized28": "Enlarged 28×28", "native64": "Native 64×64"}


def distort(images, noise, level):
    return images if level == 0 else np.clip(images + (level / 255) * noise, 0, 1)


def inputs_to_freeze():
    paths = [Path(__file__), ROOT / "run_experiment.py", ROOT / "organamnist.npz",
             ROOT / "organamnist_64.npz", base.OUT / "test_results.json"]
    for path in sorted(base.OUT.glob("*/weights.pt")):
        paths.extend([path, path.parent / "result.json"])
    assert len(paths) == 41, "Expected 18 original checkpoint and metadata pairs"
    return {path.relative_to(ROOT).as_posix(): base.digest(path) for path in paths}


def prepare():
    OUT.mkdir(exist_ok=True)
    base.verify_frozen()
    protocol = {
        "question": "Does the clean-image advantage of native64 persist under additive Gaussian noise?",
        "noise_standard_deviation_in_8_bit_intensity_units": LEVELS,
        "split_rng_seeds": SEEDS, "generator": "NumPy PCG64, float32 standard_normal",
        "transform": "Add noise after the usual 64x64 input preprocessing and clip to [0,1].",
        "pairing": "One shared standard-normal field per split, image index and pixel across arms, training seeds and strengths.",
        "analysis": "All 18 original checkpoints. Frozen temperatures. Primary metric is test macro recall. Report probability metrics and high-confidence error counts.",
        "scope": "Exploratory follow-up on the previously examined test partition. Simulated pixel noise, with one noise realization per split.",
        "sha256": inputs_to_freeze(),
    }
    with (OUT / "protocol.json").open("x", encoding="utf-8") as target:
        json.dump(protocol, target, indent=2)
    with np.load(ROOT / "organamnist_64.npz") as dataset:
        labels = dataset["val_labels"].ravel()
        indices = [np.flatnonzero(labels == c)[0] for c in (4, 10, 6, 7)]
        images = dataset["val_images"][indices, None].astype(np.float32) / 255
    noise = np.random.default_rng(SEEDS["val"]).standard_normal((len(labels), 1, 64, 64), dtype=np.float32)[indices]
    fig, axes = plt.subplots(4, 4, figsize=(8, 8), layout="constrained")
    for column, level in enumerate(LEVELS):
        for row, image in enumerate(distort(images, noise, level)):
            axes[row, column].imshow(image[0], cmap="gray", vmin=0, vmax=1)
            axes[row, column].set_title(f"{LABELS[labels[indices[row]]]}\n" + (f"Noise SD {level}/255" if level else "Clean"))
            axes[row, column].axis("off")
    fig.savefig(OUT / "validation_preview.png", dpi=150)
    plt.close(fig)


def evaluate(split):
    protocol = json.loads((OUT / "protocol.json").read_text())
    assert protocol["sha256"] == inputs_to_freeze(), "Frozen inputs changed"
    file = OUT / f"{split}_results.json"
    if file.exists():
        raise FileExistsError(file)
    if split == "test" and not (OUT / "val_results.json").exists():
        raise RuntimeError("Complete the validation evaluation first")
    device = torch.device("cuda")
    torch.set_num_threads(6)
    metadata = [json.loads(p.read_text()) for p in sorted(base.OUT.glob("*/result.json"))]
    results = []
    predictions = OUT / f"{split}_predictions"
    predictions.mkdir(exist_ok=True)
    reference_labels = None
    for arm in ARMS:
        clean, labels = base.load_images(arm, split, torch.device("cpu"))
        if reference_labels is None:
            reference_labels = labels
        assert np.array_equal(labels, reference_labels)
        noise = np.random.default_rng(SEEDS[split]).standard_normal(clean.shape, dtype=np.float32)
        for level in LEVELS:
            inputs = torch.from_numpy(distort(clean.numpy(), noise, level)).to(device)
            for run in (r for r in metadata if r["arm"] == arm):
                folder = base.OUT / run["run"]
                model = base.model().to(device)
                model.load_state_dict(torch.load(folder / "weights.pt", map_location=device, weights_only=True))
                logits = base.predict(model, inputs)
                assert np.isfinite(logits).all()
                if level == 0:
                    original = "validation_predictions.npz" if split == "val" else "test_predictions.npz"
                    with np.load(folder / original) as saved:
                        assert np.array_equal(labels, saved["labels"])
                        assert np.max(np.abs(logits - saved["logits"])) < 1e-3
                raw = base.metrics(logits, labels)
                scaled = base.metrics(logits, labels, run["temperature"])
                pred = logits.argmax(1)
                recall = np.bincount(labels[pred == labels], minlength=11) / np.bincount(labels, minlength=11)
                assert np.isclose(recall.mean(), raw["macro_recall"])
                for temperature, metrics in ((1., raw), (run["temperature"], scaled)):
                    probabilities = softmax(logits / temperature, axis=1)
                    # Probability-based log_loss clips extreme values. Check the
                    # unclipped loss used in the original experiment in log space.
                    scores = logits / temperature
                    checked_loss = (np.logaddexp.reduce(scores, axis=1)
                                    - scores[np.arange(len(labels)), labels]).mean()
                    assert np.isclose(checked_loss, metrics["nll"], atol=1e-9)
                    high = probabilities.max(1) >= .9
                    assert high.sum() == metrics["high_confidence_count"]
                    assert (high & (pred != labels)).sum() == metrics["high_confidence_errors"]
                results.append(dict(run=run["run"], arm=arm, budget=run["budget"], seed=run["seed"],
                                    sd=level, raw=raw, scaled=scaled))
                np.savez_compressed(predictions / f'{run["run"]}_sd{level}.npz', logits=logits, labels=labels)
            del inputs
            print(f"{split} {arm} SD {level}/255 complete", flush=True)
    assert len(results) == 72
    base.write_json(file, results)


def summarize():
    results = json.loads((OUT / "test_results.json").read_text())

    def mean(arm, budget, level, metric, kind="raw", organ=None):
        values = [r[kind][metric] for r in results
                  if (r["arm"], r["budget"], r["sd"]) == (arm, budget, level)]
        assert len(values) == 3
        return np.mean(values if organ is None else [value[organ] for value in values])

    lines = ["# Gaussian noise robustness", "",
             "All 18 saved models were evaluated on clean inputs and three noise strengths after resizing to 64×64. Each pair received the same noise draw before clipping. The original clean-validation temperatures were used for every condition.", "",
             "| Training data | Noise SD (0–255 scale) | Enlarged 28×28 macro recall | Native 64×64 macro recall | Native minus enlarged (pp) |",
             "|---|---:|---:|---:|---:|"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout="constrained")
    for ax, budget in zip(axes, BUDGETS):
        curves = [[mean(arm, budget, level, "macro_recall") * 100 for level in LEVELS] for arm in ARMS]
        for arm, values in zip(ARMS, curves):
            ax.plot(LEVELS, values, "-o", label=ARMS[arm])
        ax.set(title=f"{budget:.0%} training data", xlabel="Noise SD on 0–255 scale", xticks=LEVELS)
        ax.grid(alpha=.25)
        for level, a, b in zip(LEVELS, *curves):
            lines.append(f"|{budget:.0%}|{level}|{a:.2f}%|{b:.2f}%|{b-a:+.2f}|")
    axes[0].set_ylabel("Test macro recall (%)")
    axes[0].legend(fontsize=8)
    fig.savefig(OUT / "noise_recognition.png", dpi=170)
    plt.close(fig)
    lines += ["", "## Confidence with all training data", "",
              "Counts are means over seeds. The high-confidence error denominator is the number of predictions at or above 90% confidence after temperature scaling.", "",
              "| Representation | Noise SD | Raw log loss | Scaled log loss | Scaled ECE | Confident errors / confident predictions |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm, name in ARMS.items():
        for level in LEVELS:
            values = [mean(arm, 1., level, metric, kind)
                      for kind, metric in (("raw", "nll"), ("scaled", "nll"), ("scaled", "ece15"),
                                           ("scaled", "high_confidence_errors"), ("scaled", "high_confidence_count"))]
            raw, scaled, ece, errors, count = values
            lines.append(f"|{name}|{level}|{raw:.4f}|{scaled:.4f}|{ece:.4f}|{errors:.1f} / {count:.1f}|")
    lines += ["", "## Change in organ recall at SD 30 with all training data", "",
              "| Organ | Enlarged 28×28 (pp) | Native 64×64 (pp) |", "|---|---:|---:|"]
    for organ, label in enumerate(LABELS):
        changes = [(mean(arm, 1., 30, "per_class_recall", organ=organ)
                    - mean(arm, 1., 0, "per_class_recall", organ=organ)) * 100 for arm in ARMS]
        lines.append(f"|{label}|{changes[0]:+.2f}|{changes[1]:+.2f}|")
    lines += ["", "The experiment uses one additive Gaussian noise realization per split on processed images. Clipping can change the effective noise by representation. The three model seeds share evaluation images, and this exploratory follow-up uses the previously analyzed test set. These settings describe simulated pixel noise on this benchmark.", "",
              "![Validation image preview](validation_preview.png)", "", "![Test recall under noise](noise_recognition.png)"]
    (OUT / "Noise Results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Saved noise report and plot")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "val", "test", "summarize"])
    mode = parser.parse_args().mode
    if mode == "prepare":
        prepare()
    elif mode == "summarize":
        summarize()
    else:
        evaluate(mode)
