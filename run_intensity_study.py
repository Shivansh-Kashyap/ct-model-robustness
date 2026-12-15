"""Measure sensitivity to reduced contrast and directional brightness shifts."""
import argparse
import json
from pathlib import Path

from run_noise_study import ARMS, BUDGETS, LABELS, ROOT, base, inputs_to_freeze
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax
import torch

OUT = base.OUT / "intensity_study"
CONDITIONS = {
    "Clean": (1., 0.),
    "Contrast ×0.80": (.8, 0.),
    "Contrast ×0.60": (.6, 0.),
    "Contrast ×0.40": (.4, 0.),
    "Brightness −40": (1., -40.),
    "Brightness −20": (1., -20.),
    "Brightness +20": (1., 20.),
    "Brightness +40": (1., 40.),
}


def transform(images, condition):
    gain, shift = CONDITIONS[condition]
    if condition == "Clean":
        return images
    return np.clip(.5 + (images - .5) * gain + shift / 255, 0, 1)


def frozen_inputs():
    return {**inputs_to_freeze(), Path(__file__).name: base.digest(Path(__file__))}


def prepare():
    base.verify_frozen()
    OUT.mkdir(exist_ok=True)
    protocol = {
        "conditions": CONDITIONS,
        "formula": "clip(0.5 + gain * (image - 0.5) + shift / 255, 0, 1)",
        "design": "Apply one intensity change at a time after preprocessing each representation to 64x64. Use matched images, 18 original checkpoints and their original temperatures. Evaluate validation first.",
        "primary": "Test macro recall averaged across training seeds at each of three label budgets.",
        "scope": "Exploratory follow-up on previously evaluated test images. Pixel-level changes on grayscale crops.",
        "sha256": frozen_inputs(),
    }
    with (OUT / "protocol.json").open("x", encoding="utf-8") as file:
        json.dump(protocol, file, indent=2)
    with np.load(ROOT / "organamnist_64.npz") as data:
        labels = data["val_labels"].ravel()
        indices = [np.flatnonzero(labels == c)[0] for c in (4, 10, 6, 7)]
        images = data["val_images"][indices].astype(np.float32) / 255
    examples = ["Clean", "Contrast ×0.60", "Brightness −40", "Brightness +40"]
    fig, axes = plt.subplots(4, 4, figsize=(8, 8), layout="constrained")
    for col, label in enumerate(examples):
        for row, image in enumerate(transform(images, label)):
            axes[row, col].imshow(image, cmap="gray", vmin=0, vmax=1)
            axes[row, col].set_title(f"{LABELS[labels[indices[row]]]}\n{label}")
            axes[row, col].axis("off")
    fig.savefig(OUT / "validation_preview.png", dpi=150)
    plt.close(fig)


def evaluate(split):
    protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    assert protocol["sha256"] == frozen_inputs()
    destination = OUT / f"{split}_results.json"
    if destination.exists():
        raise FileExistsError(destination)
    if split == "test" and not (OUT / "val_results.json").exists():
        raise RuntimeError("Run validation before test")
    torch.set_num_threads(6)
    device = torch.device("cuda")
    metadata = [json.loads(p.read_text()) for p in sorted(base.OUT.glob("*/result.json"))]
    saved_logits = {}
    results = []
    for arm in ARMS:
        clean, labels = base.load_images(arm, split, torch.device("cpu"))
        for condition_idx, condition in enumerate(CONDITIONS):
            inputs = torch.from_numpy(transform(clean.numpy(), condition)).to(device)
            for run in (item for item in metadata if item["arm"] == arm):
                model = base.model().to(device)
                folder = base.OUT / run["run"]
                model.load_state_dict(torch.load(folder / "weights.pt", map_location=device, weights_only=True))
                logits = base.predict(model, inputs)
                assert np.isfinite(logits).all()
                if condition == "Clean":
                    name = "test_predictions.npz" if split == "test" else "validation_predictions.npz"
                    with np.load(folder / name) as original:
                        assert np.array_equal(labels, original["labels"])
                        assert np.max(np.abs(logits - original["logits"])) < .001
                raw = base.metrics(logits, labels)
                scaled = base.metrics(logits, labels, run["temperature"])
                pred = logits.argmax(1)
                right = pred == labels
                recall = np.bincount(labels[right], minlength=11) / np.bincount(labels, minlength=11)
                assert np.allclose(recall, raw["per_class_recall"])
                for temperature, metrics in ((1., raw), (run["temperature"], scaled)):
                    scores = logits / temperature
                    nll = (np.logaddexp.reduce(scores, axis=1) - scores[np.arange(len(labels)), labels]).mean()
                    high = softmax(scores, axis=1).max(1) >= .9
                    assert np.isclose(nll, metrics["nll"], atol=1e-9)
                    assert int(high.sum()) == metrics["high_confidence_count"]
                    assert int((high & ~right).sum()) == metrics["high_confidence_errors"]
                key = f'{run["run"]}_condition{condition_idx}'
                saved_logits[key] = logits
                results.append(dict(run=run["run"], arm=arm, budget=run["budget"], seed=run["seed"],
                                    condition=condition, raw=raw, scaled=scaled, logits_key=key))
            del inputs
            print(f"{split} {arm} condition {condition_idx} complete", flush=True)
    assert len(results) == 18 * len(CONDITIONS)
    np.savez_compressed(OUT / f"{split}_predictions.npz", labels=labels, **saved_logits)
    base.write_json(destination, results)


def summarize():
    results = json.loads((OUT / "test_results.json").read_text(encoding="utf-8"))

    def mean(arm, budget, condition, metric, kind="raw"):
        values = [r[kind][metric] for r in results
                  if (r["arm"], r["budget"], r["condition"]) == (arm, budget, condition)]
        assert len(values) == 3
        return np.mean(values, axis=0)

    lines = ["# Contrast and brightness robustness", "",
             "We applied each transform separately to the usual 64×64 model inputs. The contrast multiplier scales pixels around the fixed midpoint 0.5. Brightness adds the stated offset on a 0–255 intensity scale. Values are clipped to the valid pixel range. All 18 checkpoints retain their original temperatures.", "",
             "| Training data | Condition | Enlarged 28×28 recall | Native 64×64 recall | Native minus enlarged (pp) |",
             "|---|---|---:|---:|---:|"]
    for budget in BUDGETS:
        for condition in CONDITIONS:
            a, b = [mean(arm, budget, condition, "macro_recall") * 100 for arm in ARMS]
            lines.append(f"|{budget:.0%}|{condition}|{a:.2f}%|{b:.2f}%|{b-a:+.2f}|")
    lines += ["", "## Confidence with all training data", "",
              "| Representation | Condition | Scaled log loss | Scaled ECE | Confident errors / confident predictions |",
              "|---|---|---:|---:|---:|"]
    for arm, label in ARMS.items():
        for condition in CONDITIONS:
            nll, ece, errors, count = [mean(arm, 1., condition, metric, "scaled") for metric in
                                      ("nll", "ece15", "high_confidence_errors", "high_confidence_count")]
            lines.append(f"|{label}|{condition}|{nll:.4f}|{ece:.4f}|{errors:.1f} / {count:.1f}|")
    lines += ["", "Confidence counts are means across seeds, using the original temperatures and a 90% confidence threshold. Per-organ scores and confusion matrices for every condition are in the result JSON.", "",
              "The transforms simulate intensity changes on processed crops. Scaling around a fixed midpoint can also move an image's mean intensity, and clipping can make brightening and darkening asymmetric. These exploratory results describe the tested images and models.", "",
              "![Validation preview](validation_preview.png)", "", "![Test macro recall](intensity_recognition.png)"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True, layout="constrained")
    groups = ([0, 1, 2, 3], [4, 5, 0, 6, 7])
    for row, indices in enumerate(groups):
        conditions = [list(CONDITIONS)[i] for i in indices]
        settings = [[1, .8, .6, .4], [-40, -20, 0, 20, 40]][row]
        for ax, budget in zip(axes[row], BUDGETS):
            for (arm, label), color in zip(ARMS.items(), ("#a64b13", "#126b84")):
                values = [100 * mean(arm, budget, condition, "macro_recall") for condition in conditions]
                ax.plot(settings, values, "-o", color=color, label=label)
            ax.set(title=f"{budget:.0%} training data", xticks=settings,
                   xlabel=["Contrast multiplier", "Brightness offset (0–255 scale)"][row])
            if row == 0:
                ax.invert_xaxis()
            ax.grid(alpha=.25)
        axes[row, 0].set_ylabel("Test macro recall (%)")
    axes[0, 0].legend(fontsize=8)
    fig.savefig(OUT / "intensity_recognition.png", dpi=170)
    plt.close(fig)
    (OUT / "Intensity Results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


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
