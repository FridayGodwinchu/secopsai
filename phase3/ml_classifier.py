"""
SecOpsAI — Phase 3, Part 2
XGBoost binary classifier for network intrusion detection.

Tracks every experiment with MLflow:
  - Parameters, metrics, model artifact
  - Automatically loads baseline_metrics.json and checks 15% F1 improvement
  - Runs ablation study to show feature importance
  - Saves trained model for Phase 4 adversarial hardening

Run: python ml_classifier.py
"""

import json
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────

FEATURE_COLS = [
    "flow_duration_ms",
    "fwd_packet_length_mean",
    "bwd_packet_length_mean",
    "flow_bytes_per_second",
    "flow_packets_per_second",
    "flow_iat_std",
    "flow_iat_mean",
    "fwd_iat_std",
    "packet_length_variance",
    "down_up_ratio",
    "active_mean",
]

TARGET_COL   = "label_binary"
MODEL_OUTPUT = Path("models/xgboost_detector.json")
MLFLOW_DIR   = Path("mlruns")

# ── Data loading ──────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    features_path = Path("data/features.parquet")
    if features_path.exists():
        print(f"Loading features from {features_path}")
        return pd.read_parquet(features_path)

    # Fallback: realistic synthetic data
    print("Generating synthetic data (5000 rows)")
    np.random.seed(42)
    n = 5000
    # Make attack rows actually distinguishable for a fair demo
    benign_n  = int(n * 0.70)
    attack_n  = n - benign_n

    benign = pd.DataFrame({
        "flow_duration_ms":        np.random.exponential(30000, benign_n),
        "fwd_packet_length_mean":  np.random.normal(90, 30, benign_n).clip(0),
        "bwd_packet_length_mean":  np.random.normal(800, 200, benign_n).clip(0),
        "flow_bytes_per_second":   np.random.normal(8000, 3000, benign_n).clip(0),
        "flow_packets_per_second": np.random.normal(30, 15, benign_n).clip(0),
        "flow_iat_std":            np.random.normal(300000, 100000, benign_n).clip(0),
        "flow_iat_mean":           np.random.normal(400000, 150000, benign_n).clip(0),
        "fwd_iat_std":             np.random.normal(250000, 100000, benign_n).clip(0),
        "packet_length_variance":  np.random.normal(2000, 800, benign_n).clip(0),
        "down_up_ratio":           np.random.normal(8, 3, benign_n).clip(0),
        "active_mean":             np.random.normal(50000, 20000, benign_n).clip(0),
        "label_binary":            np.zeros(benign_n, dtype=int),
    })

    attack = pd.DataFrame({
        "flow_duration_ms":        np.random.exponential(200000, attack_n),
        "fwd_packet_length_mean":  np.random.normal(250, 80, attack_n).clip(0),
        "bwd_packet_length_mean":  np.random.normal(60, 20, attack_n).clip(0),
        "flow_bytes_per_second":   np.random.normal(400, 300, attack_n).clip(0),
        "flow_packets_per_second": np.random.normal(150, 60, attack_n).clip(0),
        "flow_iat_std":            np.random.normal(20000, 15000, attack_n).clip(0),
        "flow_iat_mean":           np.random.normal(60000, 30000, attack_n).clip(0),
        "fwd_iat_std":             np.random.normal(15000, 10000, attack_n).clip(0),
        "packet_length_variance":  np.random.normal(200, 100, attack_n).clip(0),
        "down_up_ratio":           np.random.normal(0.4, 0.2, attack_n).clip(0),
        "active_mean":             np.random.normal(8000, 4000, attack_n).clip(0),
        "label_binary":            np.ones(attack_n, dtype=int),
    })

    return pd.concat([benign, attack], ignore_index=True).sample(
        frac=1, random_state=42
    ).reset_index(drop=True)


# ── Train / evaluate ──────────────────────────────────────────────────────────

def train_and_evaluate(df: pd.DataFrame, baseline_f1: float):
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing   import StandardScaler
    from sklearn.pipeline        import Pipeline
    from sklearn.metrics import (
        f1_score, precision_score, recall_score,
        classification_report, confusion_matrix
    )
    import xgboost as xgb

    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values

    print(f"\nDataset: {len(df):,} rows | "
          f"Attack: {y.sum():,} ({y.mean()*100:.1f}%) | "
          f"Benign: {(y==0).sum():,}")

    # ── XGBoost params ────────────────────────────────────────────────────────
    scale_pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)  # handle imbalance

    params = {
        "n_estimators":     300,
        "max_depth":        6,
        "learning_rate":    0.05,
        "subsample":        0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": scale_pos_weight,
        "use_label_encoder": False,
        "eval_metric":      "logloss",
        "random_state":     42,
        "n_jobs":           -1,
    }

    model = xgb.XGBClassifier(**params)

    # ── 5-fold cross-validation ───────────────────────────────────────────────
    print("\nRunning 5-fold cross-validation...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred_cv = cross_val_predict(model, X, y, cv=cv, method="predict")

    f1        = f1_score(y, y_pred_cv, zero_division=0)
    precision = precision_score(y, y_pred_cv, zero_division=0)
    recall    = recall_score(y, y_pred_cv, zero_division=0)
    cm        = confusion_matrix(y, y_pred_cv)

    print("\n" + "=" * 55)
    print("XGBoost ML Classifier — CV Results")
    print("=" * 55)
    print(f"  F1 Score  : {f1:.4f}  ({f1*100:.2f}%)")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"\n  Confusion matrix (5-fold CV):")
    print(f"    TP={cm[1,1]}  FP={cm[0,1]}")
    print(f"    FN={cm[1,0]}  TN={cm[0,0]}")

    # ── 15% F1 improvement check ──────────────────────────────────────────────
    improvement = f1 - baseline_f1
    target      = baseline_f1 + 0.15
    passed      = f1 >= target

    print(f"\n  Baseline F1  : {baseline_f1*100:.2f}%")
    print(f"  ML F1        : {f1*100:.2f}%")
    print(f"  Improvement  : {improvement*100:.2f} percentage points")
    print(f"  Target (≥15%): {target*100:.2f}%")
    print(f"  REQUIREMENT  : {'✓ PASSED' if passed else '✗ FAILED — tune model'}")
    print("=" * 55)

    # ── Train final model on full dataset ─────────────────────────────────────
    print("\nTraining final model on full dataset...")
    model.fit(X, y)

    return model, {
        "f1": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "improvement": round(improvement, 4),
        "target_met": passed,
        "params": params,
    }


# ── Ablation study ────────────────────────────────────────────────────────────

def ablation_study(model, df: pd.DataFrame) -> pd.DataFrame:
    """
    Shows which features matter most by measuring F1 drop when each
    feature is removed (leave-one-out importance).
    Also returns XGBoost's built-in gain-based importance.
    """
    from sklearn.metrics import f1_score
    import xgboost as xgb

    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values

    full_f1   = f1_score(y, model.predict(X), zero_division=0)
    results   = []

    print("\n" + "=" * 55)
    print("Ablation Study — Feature Importance")
    print("=" * 55)
    print(f"  Full model F1: {full_f1:.4f}\n")

    # XGBoost gain importance
    gain = model.get_booster().get_score(importance_type="gain")

    for i, col in enumerate(FEATURE_COLS):
        X_ablated       = X.copy()
        X_ablated[:, i] = 0          # zero out the feature
        ablated_f1      = f1_score(y, model.predict(X_ablated), zero_division=0)
        drop            = full_f1 - ablated_f1
        xgb_gain        = gain.get(f"f{i}", 0)

        results.append({
            "feature":      col,
            "f1_drop":      round(drop, 4),
            "xgb_gain":     round(xgb_gain, 1),
        })
        print(f"  {col:<35} F1 drop={drop:+.4f}  gain={xgb_gain:.1f}")

    df_abl = pd.DataFrame(results).sort_values("f1_drop", ascending=False)
    print("\n  Top 3 most important features:")
    for _, row in df_abl.head(3).iterrows():
        print(f"    1. {row['feature']} (F1 drop = {row['f1_drop']:+.4f})")

    print("=" * 55)
    return df_abl


# ── MLflow logging ────────────────────────────────────────────────────────────

def log_to_mlflow(metrics: dict, model, ablation_df: pd.DataFrame):
    try:
        import mlflow
        import mlflow.xgboost

        mlflow.set_tracking_uri(str(MLFLOW_DIR))
        mlflow.set_experiment("SecOpsAI-Detection")

        with mlflow.start_run(run_name="xgboost-baseline"):
            # Log params
            for k, v in metrics["params"].items():
                mlflow.log_param(k, v)

            # Log metrics
            mlflow.log_metric("f1",          metrics["f1"])
            mlflow.log_metric("precision",   metrics["precision"])
            mlflow.log_metric("recall",      metrics["recall"])
            mlflow.log_metric("improvement", metrics["improvement"])
            mlflow.log_metric("target_met",  int(metrics["target_met"]))

            # Log model
            mlflow.xgboost.log_model(model, "xgboost_detector")

            # Log ablation as CSV artifact
            abl_path = Path("ablation_study.csv")
            ablation_df.to_csv(abl_path, index=False)
            mlflow.log_artifact(str(abl_path))

            run_id = mlflow.active_run().info.run_id
            print(f"\n[MLFLOW] Run logged: {run_id}")
            print(f"  View: mlflow ui --backend-store-uri {MLFLOW_DIR}")

    except ImportError:
        print("\n[MLFLOW] mlflow not installed — skipping. Run: pip install mlflow")
    except Exception as e:
        print(f"\n[MLFLOW] Logging failed: {e}")


# ── Save model artifact ───────────────────────────────────────────────────────

def save_model(model):
    MODEL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_OUTPUT))
    print(f"\n[MODEL] Saved to {MODEL_OUTPUT}")
    print(f"  Load with: xgb.XGBClassifier(); model.load_model('{MODEL_OUTPUT}')")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Load baseline F1 from Phase 3 Part 1
    baseline_path = Path("baseline_metrics.json")
    if baseline_path.exists():
        with open(baseline_path) as f:
            baseline_data = json.load(f)
        baseline_f1 = baseline_data["baseline_f1"]
        print(f"Loaded baseline F1: {baseline_f1:.4f}")
    else:
        baseline_f1 = 0.33
        print(f"No baseline_metrics.json found — using default baseline F1: {baseline_f1}")

    # Install xgboost if missing
    try:
        import xgboost
    except ImportError:
        import subprocess, sys
        print("Installing xgboost...")
        subprocess.check_call([sys.executable, "-m", "pip", "install",
                               "xgboost", "--break-system-packages", "-q"])

    df = load_data()

    model, metrics = train_and_evaluate(df, baseline_f1)

    ablation_df = ablation_study(model, df)

    log_to_mlflow(metrics, model, ablation_df)

    save_model(model)

    # Save combined results
    results = {
        "baseline":     {"f1": baseline_f1},
        "ml_model":     metrics,
        "top_features": ablation_df.head(5)[["feature", "f1_drop"]].to_dict(orient="records"),
    }
    with open("model_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[DONE] Full results saved to model_results.json")
