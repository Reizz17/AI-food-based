"""
rule_based_food.py
CPU5006 Assessment S1 - comparison of two rule-based AI algorithms for food
classification (Healthy / Moderate / Unhealthy) from nutritional characteristics.

Algorithm 1: ExpertRules      - hand-written IF-THEN rules (knowledge-driven),
                                based on UK front-of-pack traffic-light thresholds.
Algorithm 2: InducedRules     - an ordered decision list learned from data by
                                sequential covering (data-driven rule induction).

Run:  python generate_dataset.py   (once, creates food_dataset.csv)
      python rule_based_food.py    (runs the experiment, writes results files)

AI disclosure: this code was drafted with help from Claude (Anthropic), as
permitted by the module's AI-use policy. I (the student) must check and
understand every line before submitting.
"""
import json
import numpy as np
import pandas as pd

CLASSES = ["Healthy", "Moderate", "Unhealthy"]
FEATURES = ["calories_kcal", "protein_g", "fat_g", "saturated_fat_g",
            "carbohydrate_g", "sugar_g", "fibre_g", "sodium_mg"]


# --------------------------------------------------------------------------
# Algorithm 1: expert (hand-written) rule-based system
# --------------------------------------------------------------------------
def traffic_light(value, low, high):
    """UK FSA-style colour code per 100 g: green <= low, red > high, else amber."""
    if value <= low:
        return "green"
    if value > high:
        return "red"
    return "amber"


class ExpertRules:
    """Forward-chaining system: facts (colours) -> ordered rules, first match fires."""

    name = "Expert rules"

    def fit(self, X, y):          # nothing to learn: knowledge is hand-coded
        return self

    @staticmethod
    def facts(row):
        salt_g = row["sodium_mg"] * 2.5 / 1000          # salt = sodium x 2.5
        colours = {
            "fat": traffic_light(row["fat_g"], 3.0, 17.5),
            "sat": traffic_light(row["saturated_fat_g"], 1.5, 5.0),
            "sugar": traffic_light(row["sugar_g"], 5.0, 22.5),
            "salt": traffic_light(salt_g, 0.3, 1.5),
        }
        reds = sum(c == "red" for c in colours.values())
        greens = sum(c == "green" for c in colours.values())
        return reds, greens

    RULES = [
        ("R1", "IF reds >= 2 THEN Unhealthy",
         lambda r, g, row: r >= 2, "Unhealthy"),
        ("R2", "IF calories > 300 AND reds >= 1 THEN Unhealthy",
         lambda r, g, row: row["calories_kcal"] > 300 and r >= 1, "Unhealthy"),
        ("R3", "IF reds = 0 AND greens >= 3 THEN Healthy",
         lambda r, g, row: r == 0 and g >= 3, "Healthy"),
        ("R4", "IF reds = 0 AND fibre >= 3 AND calories < 200 THEN Healthy",
         lambda r, g, row: r == 0 and row["fibre_g"] >= 3 and row["calories_kcal"] < 200,
         "Healthy"),
    ]
    DEFAULT = ("R5", "ELSE Moderate", "Moderate")

    def predict_one(self, row):
        reds, greens = self.facts(row)
        for _, _, cond, label in self.RULES:
            if cond(reds, greens, row):
                return label
        return self.DEFAULT[2]

    def predict(self, X):
        return np.array([self.predict_one(r) for _, r in X.iterrows()])

    def describe(self):
        return [f"{rid}: {txt}" for rid, txt, _, _ in self.RULES] + \
               [f"{self.DEFAULT[0]}: {self.DEFAULT[1]}"]

    def n_rules(self):
        return len(self.RULES) + 1


# --------------------------------------------------------------------------
# Algorithm 2: rule induction by sequential covering (decision list)
# --------------------------------------------------------------------------
class InducedRules:
    """
    Learns an ordered list of IF (cond AND cond) THEN class rules.
    Repeatedly: find the rule with the best Laplace-corrected precision that
    covers enough training rows, add it, remove the rows it covers, repeat.
    Whatever is left falls to a default class (majority of the remainder).
    """

    name = "Induced rules"

    def __init__(self, max_conditions=2, min_coverage=8, max_rules=8,
                 min_precision=0.75, n_cuts=9):
        self.max_conditions = max_conditions
        self.min_coverage = min_coverage
        self.max_rules = max_rules
        self.min_precision = min_precision
        self.n_cuts = n_cuts
        self.rules = []          # list of (conditions, label)
        self.default = None

    # candidate conditions: feature <= t  or  feature > t, t at quantile cut points
    def _conditions(self, X):
        conds = []
        qs = np.linspace(0.1, 0.9, self.n_cuts)
        for f in FEATURES:
            for t in np.unique(np.round(X[f].quantile(qs).values, 2)):
                conds.append((f, "<=", t))
                conds.append((f, ">", t))
        return conds

    @staticmethod
    def _mask(X, cond):
        f, op, t = cond
        return (X[f] <= t).values if op == "<=" else (X[f] > t).values

    def _score(self, mask, y):
        n = mask.sum()
        if n < self.min_coverage:
            return None
        best = None
        for c in CLASSES:
            p = (y[mask] == c).sum()
            laplace = (p + 1) / (n + len(CLASSES))
            if best is None or laplace > best[0]:
                best = (laplace, c, n, p)
        return best

    def fit(self, X, y):
        X = X.reset_index(drop=True)
        y = np.asarray(y)
        remaining = np.ones(len(X), dtype=bool)
        all_conds = self._conditions(X)
        cond_masks = {c: self._mask(X, c) for c in all_conds}
        self.rules = []

        while remaining.sum() >= self.min_coverage and len(self.rules) < self.max_rules:
            Xr, yr = X[remaining], y[remaining]
            best_rule, best_score = None, 0
            # single-condition rules, then try adding a second condition
            for c1 in all_conds:
                m1 = cond_masks[c1] & remaining
                s1 = self._score(m1[remaining], yr) if m1.sum() else None
                if s1 and s1[0] > best_score:
                    best_rule, best_score = ([c1], s1[1], s1), s1[0]
                if self.max_conditions >= 2 and m1.sum() >= self.min_coverage:
                    for c2 in all_conds:
                        if c2[0] == c1[0]:
                            continue
                        m2 = m1 & cond_masks[c2]
                        s2 = self._score(m2[remaining], yr) if m2.sum() else None
                        if s2 and s2[0] > best_score:
                            best_rule, best_score = ([c1, c2], s2[1], s2), s2[0]
            if best_rule is None:
                break
            conds, label, stats = best_rule
            precision = stats[3] / stats[2]
            if precision < self.min_precision:
                break
            self.rules.append((conds, label))
            covered = np.ones(len(X), dtype=bool)
            for c in conds:
                covered &= cond_masks[c]
            remaining &= ~covered

        left = y[remaining] if remaining.sum() else y
        self.default = max(CLASSES, key=lambda c: (left == c).sum())
        return self

    def predict(self, X):
        X = X.reset_index(drop=True)
        pred = np.array([None] * len(X), dtype=object)
        undecided = np.ones(len(X), dtype=bool)
        for conds, label in self.rules:
            m = np.ones(len(X), dtype=bool)
            for c in conds:
                m &= self._mask(X, c)
            hit = m & undecided
            pred[hit] = label
            undecided &= ~hit
        pred[undecided] = self.default
        return pred.astype(str)

    def describe(self):
        out = []
        for i, (conds, label) in enumerate(self.rules, 1):
            txt = " AND ".join(f"{f} {op} {t}" for f, op, t in conds)
            out.append(f"R{i}: IF {txt} THEN {label}")
        out.append(f"R{len(self.rules) + 1}: ELSE {self.default}")
        return out

    def n_rules(self):
        return len(self.rules) + 1


# --------------------------------------------------------------------------
# Metrics (written by hand so every number can be explained)
# --------------------------------------------------------------------------
def confusion(y_true, y_pred):
    m = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_true, y_pred):
        m[CLASSES.index(t), CLASSES.index(p)] += 1
    return m


def metrics(y_true, y_pred):
    cm = confusion(y_true, y_pred)
    acc = np.trace(cm) / cm.sum()
    per = {}
    for i, c in enumerate(CLASSES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[c] = dict(precision=prec, recall=rec, f1=f1)
    macro_f1 = float(np.mean([per[c]["f1"] for c in CLASSES]))
    return dict(accuracy=float(acc), macro_f1=macro_f1, per_class=per, cm=cm)


def stratified_split(y, test_frac, rng):
    train_idx, test_idx = [], []
    for c in CLASSES:
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        k = int(round(len(idx) * test_frac))
        test_idx += list(idx[:k])
        train_idx += list(idx[k:])
    return np.array(train_idx), np.array(test_idx)


# --------------------------------------------------------------------------
# Experiment
# --------------------------------------------------------------------------
def main():
    df = pd.read_csv("food_dataset.csv")
    X, y = df[FEATURES], df["label"].values
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    log(f"Dataset: {len(df)} foods, class counts: "
        f"{dict(df['label'].value_counts())}")

    # ---- Experiment 1: 20 repeated stratified 70/30 splits ---------------
    results = {"Expert rules": [], "Induced rules": []}
    for seed in range(20):
        rng = np.random.default_rng(seed)
        tr, te = stratified_split(y, 0.30, rng)
        for model in (ExpertRules(), InducedRules()):
            model.fit(X.iloc[tr], y[tr])
            results[model.name].append(metrics(y[te], model.predict(X.iloc[te])))

    log("\n=== Experiment 1: 20 repeated 70/30 splits (test sets) ===")
    summary = {}
    for name, res in results.items():
        accs = np.array([r["accuracy"] for r in res])
        f1s = np.array([r["macro_f1"] for r in res])
        summary[name] = dict(acc_mean=accs.mean(), acc_sd=accs.std(ddof=1),
                             f1_mean=f1s.mean(), f1_sd=f1s.std(ddof=1))
        log(f"{name:14s} accuracy {accs.mean():.3f} +/- {accs.std(ddof=1):.3f} | "
            f"macro-F1 {f1s.mean():.3f} +/- {f1s.std(ddof=1):.3f}")
    diff = np.array([a["accuracy"] - b["accuracy"] for a, b in
                     zip(results["Induced rules"], results["Expert rules"])])
    wins = int((diff > 0).sum())
    log(f"Induced minus Expert accuracy: mean {diff.mean():+.3f}, "
        f"induced better on {wins}/20 splits, expert better on {int((diff < 0).sum())}/20")
    summary["paired_diff_mean"] = diff.mean()
    summary["induced_wins"] = wins

    # per-class results averaged over the 20 splits
    log("\nPer-class F1 (mean over 20 splits):")
    for name, res in results.items():
        s = " | ".join(f"{c}: {np.mean([r['per_class'][c]['f1'] for r in res]):.3f}"
                       for c in CLASSES)
        log(f"{name:14s} {s}")
    log("\nPer-class recall (mean over 20 splits):")
    for name, res in results.items():
        s = " | ".join(f"{c}: {np.mean([r['per_class'][c]['recall'] for r in res]):.3f}"
                       for c in CLASSES)
        log(f"{name:14s} {s}")

    # ---- Experiment 2: single split in detail (seed 0) -------------------
    rng = np.random.default_rng(0)
    tr, te = stratified_split(y, 0.30, rng)
    log(f"\n=== Experiment 2: detailed run, seed 0 (train {len(tr)}, test {len(te)}) ===")
    detail = {}
    for model in (ExpertRules(), InducedRules()):
        model.fit(X.iloc[tr], y[tr])
        m = metrics(y[te], model.predict(X.iloc[te]))
        detail[model.name] = m
        log(f"\n{model.name}: accuracy {m['accuracy']:.3f}, macro-F1 {m['macro_f1']:.3f}, "
            f"rules {model.n_rules()}")
        log("Rules:")
        for r in model.describe():
            log("  " + r)
        log("Confusion matrix (rows = actual, cols = predicted; "
            f"order {CLASSES}):")
        for i, c in enumerate(CLASSES):
            log(f"  {c:10s} {m['cm'][i].tolist()}")

    # ---- Experiment 3: how much training data does induction need? -------
    log("\n=== Experiment 3: induced rules vs training-set size (test = fixed 30%) ===")
    sizes = [0.10, 0.25, 0.50, 0.75, 1.00]
    learning = {}
    for frac in sizes:
        accs = []
        for seed in range(20):
            rng = np.random.default_rng(seed)
            tr, te = stratified_split(y, 0.30, rng)
            sub_rng = np.random.default_rng(1000 + seed)
            sub = sub_rng.choice(tr, size=max(10, int(len(tr) * frac)), replace=False)
            model = InducedRules().fit(X.iloc[sub], y[sub])
            accs.append(metrics(y[te], model.predict(X.iloc[te]))["accuracy"])
        learning[frac] = float(np.mean(accs))
        log(f"  {int(frac * 100):3d}% of training data ({max(10, int(len(tr) * frac))} foods): "
            f"mean accuracy {np.mean(accs):.3f}")
    exp_mean = summary["Expert rules"]["acc_mean"]
    log(f"  (Expert rules need no training data; mean accuracy {exp_mean:.3f})")

    # ---- Experiment 4: sensitivity of expert rules to thresholds ---------
    log("\n=== Experiment 4: expert rules, threshold sensitivity (all 320 foods) ===")
    base = ExpertRules().predict(X)
    base_acc = float((base == y).mean())
    log(f"  Original thresholds: accuracy {base_acc:.3f}")
    import types
    for label, scale in [("thresholds x0.8 (stricter)", 0.8),
                         ("thresholds x1.2 (looser)", 1.2)]:
        shifted = ExpertRules()

        def facts(row, scale=scale):
            salt_g = row["sodium_mg"] * 2.5 / 1000
            cols = [traffic_light(row["fat_g"], 3.0 * scale, 17.5 * scale),
                    traffic_light(row["saturated_fat_g"], 1.5 * scale, 5.0 * scale),
                    traffic_light(row["sugar_g"], 5.0 * scale, 22.5 * scale),
                    traffic_light(salt_g, 0.3 * scale, 1.5 * scale)]
            return sum(c == "red" for c in cols), sum(c == "green" for c in cols)

        shifted.facts = facts
        acc = float((shifted.predict(X) == y).mean())
        log(f"  {label}: accuracy {acc:.3f} ({acc - base_acc:+.3f})")

    # save everything
    with open("results.txt", "w") as f:
        f.write("\n".join(lines))
    out = dict(summary=summary, learning_curve=learning,
               seed0={k: dict(accuracy=v["accuracy"], macro_f1=v["macro_f1"],
                              cm=v["cm"].tolist()) for k, v in detail.items()})
    with open("results.json", "w") as f:
        json.dump(out, f, indent=2, default=float)

    # figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        names = list(results)
        means = [summary[n]["acc_mean"] for n in names]
        sds = [summary[n]["acc_sd"] for n in names]
        ax[0].bar(names, means, yerr=sds, capsize=6, color=["#4C78A8", "#F58518"])
        ax[0].set_ylim(0, 1)
        ax[0].set_ylabel("Test accuracy")
        ax[0].set_title("Accuracy over 20 splits (mean ± SD)")
        ax[1].plot([s * 100 for s in sizes], [learning[s] for s in sizes],
                   marker="o", label="Induced rules", color="#F58518")
        ax[1].axhline(exp_mean, linestyle="--", label="Expert rules", color="#4C78A8")
        ax[1].set_xlabel("% of training data used")
        ax[1].set_ylabel("Test accuracy")
        ax[1].set_ylim(0, 1)
        ax[1].set_title("Effect of training-set size")
        ax[1].legend()
        plt.tight_layout()
        plt.savefig("figure1_results.png", dpi=200)
    except Exception as e:
        print("Figure skipped:", e)


if __name__ == "__main__":
    main()
