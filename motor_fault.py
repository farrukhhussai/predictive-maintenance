"""Motor fault detection from temperature, vibration and current.

Generates a labelled data set for 3-phase induction motors where each fault
leaves a physical signature, trains a Random Forest, and reports metrics that
stay honest on imbalanced data (a plant has far more healthy readings than
faulty ones), next to a majority-class baseline.

    python motor_fault.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
    classification_report, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split

SEED = 42
N = 4000
FEATURES = ["temperature_C", "vibration_mm_s", "current_A", "load_pct"]


def generate_data(n: int = N, seed: int = SEED) -> pd.DataFrame:
    """Synthetic sensor readings with physically motivated fault signatures.

    Healthy motor: winding temperature and current rise with load; vibration
    RMS stays in the ISO 10816 'good / satisfactory' range (about 1 to 3 mm/s).
    Faults (15 % of readings in total):
      * bearing wear   -> vibration rises (3.5 to 7 mm/s), slight heating
      * overload       -> current and temperature rise together
      * cooling fault  -> temperature rises at normal current (blocked fan / dirty fins)
    Sensor noise makes the classes overlap, as on a real plant.
    """
    rng = np.random.default_rng(seed)
    load = rng.uniform(40, 100, n)                              # % of rated load
    temp = 45 + 0.35 * load + rng.normal(0, 4, n)               # deg C
    vib = rng.normal(1.8, 0.5, n).clip(0.6)                     # mm/s RMS
    cur = 0.18 * load + 2.0 + rng.normal(0, 0.8, n)             # A (rated ~20 A)

    condition = rng.choice(["healthy", "bearing", "overload", "cooling"], n,
                           p=[0.85, 0.05, 0.05, 0.05])
    b, o, c = condition == "bearing", condition == "overload", condition == "cooling"
    vib[b] += rng.uniform(1.2, 4.5, b.sum());  temp[b] += rng.uniform(0, 5, b.sum())
    cur[o] += rng.uniform(2.0, 6.0, o.sum());  temp[o] += rng.uniform(5, 15, o.sum())
    temp[c] += rng.uniform(8, 20, c.sum())

    return pd.DataFrame({"temperature_C": temp, "vibration_mm_s": vib, "current_A": cur,
                         "load_pct": load, "condition": condition,
                         "fault": (condition != "healthy").astype(int)})


def main():
    out = Path(__file__).resolve().parent / "figures"
    out.mkdir(exist_ok=True)

    data = generate_data()
    X, y = data[FEATURES], data["fault"]
    X_tr, X_te, y_tr, y_te, c_tr, c_te = train_test_split(
        X, y, data["condition"], test_size=0.25, stratify=y, random_state=SEED)

    model = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                   min_samples_leaf=3, random_state=SEED)
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)

    baseline = np.zeros_like(y_te)  # "always healthy"
    print(f"Test set: {len(y_te)} readings, {y_te.mean():.1%} faulty\n")
    print(f"{'Metric':22s}{'Always healthy':>16s}{'Random Forest':>15s}")
    rows = [("Accuracy", accuracy_score), ("Balanced accuracy", balanced_accuracy_score),
            ("Fault recall", recall_score), ("Fault precision", precision_score), ("Fault F1", f1_score)]
    for name, fn in rows:
        kw = {"zero_division": 0} if fn in (recall_score, precision_score, f1_score) else {}
        print(f"{name:22s}{fn(y_te, baseline, **kw):>16.3f}{fn(y_te, pred, **kw):>15.3f}")
    print(f"{'ROC-AUC':22s}{0.5:>16.3f}{roc_auc_score(y_te, proba):>15.3f}\n")

    print("Recall by fault type:")
    for cond in ["bearing", "overload", "cooling"]:
        m = (c_te == cond).to_numpy()
        print(f"  {cond:10s} {pred[m].mean():.1%}  ({m.sum()} readings)")
    print("\n" + classification_report(y_te, pred, target_names=["healthy", "fault"], digits=3))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ConfusionMatrixDisplay.from_predictions(y_te, pred, display_labels=["Healthy", "Fault"],
                                            cmap="Blues", colorbar=False, ax=ax[0])
    ax[0].set_title("Confusion matrix (test set)")
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    ax[1].barh(imp.index, imp.values, color="#c8a84b")
    ax[1].set_title("Feature importance"); ax[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "results.png", dpi=150)
    print(f"Saved {out / 'results.png'}")


if __name__ == "__main__":
    main()
