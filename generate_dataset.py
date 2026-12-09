"""
generate_dataset.py
Creates a SYNTHETIC food nutrition dataset (food_dataset.csv) for the CPU5006
rule-based AI experiment.

IMPORTANT: this data is simulated, not measured. Each food is drawn from one of
three overlapping nutritional "profiles" (Healthy, Moderate, Unhealthy) with
values per 100 g. The profiles overlap on purpose so that the classification
task is realistic and not trivially perfect. State this clearly in your paper.

AI disclosure: this script was drafted with help from Claude (Anthropic),
as permitted by the module's AI-use policy.
"""
import numpy as np
import pandas as pd

SEED = 42
rng = np.random.default_rng(SEED)

FEATURES = ["calories_kcal", "protein_g", "fat_g", "saturated_fat_g",
            "carbohydrate_g", "sugar_g", "fibre_g", "sodium_mg"]

# (mean, standard deviation) per feature, per class, values per 100 g
PROFILES = {
    "Healthy": dict(n=120, p=[(90, 40), (6, 4), (3, 2.5), (0.7, 0.6),
                              (12, 8), (4, 3), (3.5, 2), (60, 60)]),
    "Moderate": dict(n=100, p=[(190, 50), (10, 5), (9, 4), (3, 1.8),
                               (22, 9), (7, 4), (2.2, 1.3), (350, 170)]),
    "Unhealthy": dict(n=100, p=[(400, 90), (6, 3.5), (22, 9), (8, 4),
                                (45, 16), (20, 11), (1.2, 1), (750, 330)]),
}

rows = []
for label, cfg in PROFILES.items():
    for _ in range(cfg["n"]):
        vals = [max(0.0, rng.normal(m, s)) for m, s in cfg["p"]]
        d = dict(zip(FEATURES, vals))
        # keep the data physically sensible
        d["saturated_fat_g"] = min(d["saturated_fat_g"], d["fat_g"])
        d["sugar_g"] = min(d["sugar_g"], d["carbohydrate_g"])
        d["label"] = label
        rows.append(d)

df = pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
df.insert(0, "food_id", [f"F{i + 1:03d}" for i in range(len(df))])
df[FEATURES] = df[FEATURES].round(1)
df.to_csv("food_dataset.csv", index=False)
print(df.shape)
print(df["label"].value_counts())
print(df.head())
