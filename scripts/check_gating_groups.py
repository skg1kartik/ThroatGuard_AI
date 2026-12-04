import pandas as pd
import numpy as np
from src.utils.config import load_config
from src.data.loaders import build_data_bundle
from src.data.splits import group_holdout

cfg = load_config("configs/laryngeal.yaml")
bundle = build_data_bundle(cfg, multitask=False, for_training=False)

df = bundle.dfs["val"]

print("Validation rows:", len(df))
print("Columns:", list(df.columns))

if "patient_id" not in df.columns:
    print("ERROR: patient_id column is missing")
else:
    ids = df["patient_id"].fillna("").astype(str).str.strip()
    print("\nPatient ID value counts:")
    print(ids.value_counts(dropna=False).head(20).to_string())
    print("\nUnique patient IDs:", ids.nunique())
    print("Blank IDs:", (ids == "").sum())

    groups = ids.tolist()
    tr, ho = group_holdout(groups, 0.2, 42)

    print("\nGroup holdout results:")
    print("Training samples:", len(tr))
    print("Holdout samples:", len(ho))
    print("Training groups:", ids.iloc[tr].nunique())
    print("Holdout groups:", ids.iloc[ho].nunique())
