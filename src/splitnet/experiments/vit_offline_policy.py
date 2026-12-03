"""Offline confidence-escalation analysis from saved per-image predictions.

Policy: send ``base`` tokens; if the cloud's max-softmax confidence on that
image is below a threshold, resend the image at 196 tokens and use that answer.
Bytes per image = bytes(base) + bytes(196) for escalated images.

Protocol (no tuning on TEST):
1. Sweep thresholds on the TRAIN budget-validation images.
2. For each base, pick the largest threshold whose validation mean bytes do
   not exceed always sending 147 tokens (a matched-bytes comparison).
3. Apply that frozen threshold to the 10,000 TEST images and compare with
   fixed-147 on the same images (paired interval and exact McNemar).

    python -m splitnet.experiments.vit_accuracy --split train      # once, for step 1
    python -m splitnet.experiments.vit_offline_policy              # results/vit/offline_policy/
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from splitnet.models.vit import payload_bytes
from splitnet.experiments.vit_accuracy import mcnemar_exact, paired_drop_ci

THRESHOLDS = np.round(np.linspace(0.0, 1.0, 201), 4)
BASES = (49, 98, 147)


def load(path):
    d = np.load(path)
    cases = [str(c) for c in d["cases"]]
    return {c: (d["correct"][i].astype(bool), d["confidence"][i]) for i, c in enumerate(cases)}


def evaluate(data, base, threshold):
    correct_base, conf_base = data[str(base)]
    correct_full = data["196"][0]
    escalate = conf_base < threshold
    correct = np.where(escalate, correct_full, correct_base)
    nbytes = payload_bytes(base) + escalate * payload_bytes(196)
    return correct, float(nbytes.mean()), float(escalate.mean())


def sweep(data, split):
    rows = []
    for base in BASES:
        for t in THRESHOLDS:
            correct, mean_bytes, rate = evaluate(data, base, t)
            rows.append(dict(split=split, base=base, threshold=float(t), accuracy_pct=round(100 * correct.mean(), 3),
                             mean_bytes=round(mean_bytes, 1), escalation_rate=round(rate, 4)))
    for fixed in (49, 98, 147, 196):
        c = data[str(fixed)][0]
        rows.append(dict(split=split, base=f"fixed-{fixed}", threshold="", accuracy_pct=round(100 * c.mean(), 3),
                         mean_bytes=payload_bytes(fixed), escalation_rate=0.0))
    return rows


def save_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--validation", default="results/vit/accuracy_train_validation/train_validation_predictions.npz")
    parser.add_argument("--test", default="results/vit/accuracy_full/test_predictions.npz")
    parser.add_argument("--output", default="results/vit/offline_policy")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    val, test = load(args.validation), load(args.test)
    save_csv(out / "frontier.csv", sweep(val, "train_validation") + sweep(test, "test"))

    target = payload_bytes(147)
    reference = test["147"][0]
    chosen = []
    for base in BASES[:2]:  # escalating from 147 cannot stay within 147's bytes
        ok = [t for t in THRESHOLDS if evaluate(val, base, t)[1] <= target]
        t = float(max(ok))
        val_correct, val_bytes, val_rate = evaluate(val, base, t)
        correct, mean_bytes, rate = evaluate(test, base, t)
        drop, low, high, b, c = paired_drop_ci(reference, correct)  # fixed-147 minus policy
        chosen.append(dict(
            base=base, threshold=t, rule="largest threshold with validation mean bytes <= fixed-147",
            validation_accuracy_pct=round(100 * val_correct.mean(), 3), validation_mean_bytes=round(val_bytes, 1),
            validation_escalation_rate=round(val_rate, 4),
            test_accuracy_pct=round(100 * correct.mean(), 3), test_mean_bytes=round(mean_bytes, 1),
            test_escalation_rate=round(rate, 4),
            fixed147_test_accuracy_pct=round(100 * reference.mean(), 3), fixed147_bytes=target,
            policy_minus_fixed147_pts=round(-drop, 3), ci95_low=round(-high, 3), ci95_high=round(-low, 3),
            mcnemar_p=f"{mcnemar_exact(b, c):.3g}",
        ))
    save_csv(out / "matched_bytes.csv", chosen)
    (out / "run.json").write_text(json.dumps(dict(
        validation=args.validation, test=args.test, thresholds=f"{THRESHOLDS[0]}..{THRESHOLDS[-1]} step 0.005",
        selection="On TRAIN validation only; TEST used once with the frozen thresholds.",
        escalation_bytes="bytes(base) + bytes(196) for each escalated image; no partial resend.",
    ), indent=2) + "\n")
    for row in chosen:
        print(row)


if __name__ == "__main__":
    main()
