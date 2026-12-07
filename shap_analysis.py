import json
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from config import PROC, FEATURES_FILE
from models import prepare, chronological_split, SETS


def run_shap(df, name, cols, test_idx):
    m = xgb.Booster()
    m.load_model(PROC / f"xgb_{name}.json")
    X = df[test_idx].select(cols).to_numpy().astype(np.float32)
    sv = shap.TreeExplainer(m).shap_values(X)
    imp = np.abs(sv).mean(axis=0)
    top = np.argsort(imp)[::-1][:12]
    print(f"\nSHAP, zestaw {name} ({SETS[name]}), test; średnie |SHAP| [s]:")
    for i in top:
        print(f"  {cols[i]:<24}{imp[i]:.3f}")
    plt.figure(figsize=(9, 6))
    shap.summary_plot(sv, X, feature_names=cols, show=False, max_display=15)
    plt.title(f"SHAP, zestaw {name} (cel: excess_s [s])")
    plt.tight_layout()
    plt.savefig(PROC / f"shap_{name}.png", dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    df, groups = prepare(pl.read_parquet(FEATURES_FILE))
    test_idx = chronological_split(groups)[-1][1]
    sets = json.load(open(PROC / "feature_sets.json"))
    for name in ("B", "C"):
        run_shap(df, name, sets[name], test_idx)
