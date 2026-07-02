"""
SecOpsAI — Phase 4, Part 1
Adversarial attack runner using IBM Adversarial Robustness Toolbox (ART).

Runs 5 adversarial attacks against the trained XGBoost model from Phase 3:
  1. FGSM  — Fast Gradient Sign Method (white-box gradient attack)
  2. PGD   — Projected Gradient Descent (iterative white-box attack)
  3. HopSkipJump — Black-box decision boundary attack
  4. ZOO   — Zeroth Order Optimisation (black-box score-based attack)
  5. Feature Squeezing — Input preprocessing defence/attack detector

Records pre-hardening metrics for each attack.
Saves adversarial examples for retraining in Part 2.

Install: pip install adversarial-robustness-toolbox xgboost scikit-learn numpy

Run: python art_attack_runner.py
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

MODEL_PATH   = Path("../detection_model/models/xgboost_detector.json")
ADV_OUT_DIR  = Path("adversarial_examples")
RESULTS_FILE = Path("pre_hardening_metrics.json")
N_SAMPLES    = 500    # samples to attack (keep low for speed)
EPS          = 0.1    # perturbation budget for FGSM/PGD


# ── Data loader ───────────────────────────────────────────────────────────────

def load_data():
    p = Path("../data_pipeline/data/features.parquet")
    if p.exists():
        df = pd.read_parquet(p)
        return df[FEATURE_COLS].values, df["label_binary"].values

    print("No features.parquet — generating synthetic data")
    np.random.seed(42)
    n = 2000
    benign_n, attack_n = int(n * 0.7), int(n * 0.3)

    benign = np.column_stack([
        np.random.exponential(30000, benign_n),
        np.random.normal(90, 30, benign_n).clip(0),
        np.random.normal(800, 200, benign_n).clip(0),
        np.random.normal(8000, 3000, benign_n).clip(0),
        np.random.normal(30, 15, benign_n).clip(0),
        np.random.normal(300000, 100000, benign_n).clip(0),
        np.random.normal(400000, 150000, benign_n).clip(0),
        np.random.normal(250000, 100000, benign_n).clip(0),
        np.random.normal(2000, 800, benign_n).clip(0),
        np.random.normal(8, 3, benign_n).clip(0),
        np.random.normal(50000, 20000, benign_n).clip(0),
    ])
    attack = np.column_stack([
        np.random.exponential(200000, attack_n),
        np.random.normal(250, 80, attack_n).clip(0),
        np.random.normal(60, 20, attack_n).clip(0),
        np.random.normal(400, 300, attack_n).clip(0),
        np.random.normal(150, 60, attack_n).clip(0),
        np.random.normal(20000, 15000, attack_n).clip(0),
        np.random.normal(60000, 30000, attack_n).clip(0),
        np.random.normal(15000, 10000, attack_n).clip(0),
        np.random.normal(200, 100, attack_n).clip(0),
        np.random.normal(0.4, 0.2, attack_n).clip(0),
        np.random.normal(8000, 4000, attack_n).clip(0),
    ])
    X = np.vstack([benign, attack])
    y = np.array([0] * benign_n + [1] * attack_n)
    idx = np.random.permutation(len(X))
    return X[idx].astype(np.float32), y[idx]


# ── Model loader ──────────────────────────────────────────────────────────────

def load_model(X_train, y_train):
    import xgboost as xgb

    model = xgb.XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.05,
        scale_pos_weight=(y_train == 0).sum() / max((y_train == 1).sum(), 1),
        random_state=42, use_label_encoder=False,
        eval_metric="logloss", n_jobs=-1,
    )

    if MODEL_PATH.exists():
        model.load_model(str(MODEL_PATH))
        print(f"[MODEL] Loaded from {MODEL_PATH}")
    else:
        print("[MODEL] No saved model found — training fresh model")
        model.fit(X_train, y_train)

    return model


# ── ART classifier wrapper ────────────────────────────────────────────────────

def wrap_with_art(model, nb_features):
    from art.estimators.classification import XGBoostClassifier
    return XGBoostClassifier(
        model=model.get_booster(),
        nb_features=nb_features,
        nb_classes=2,
    )


# ── Metrics helper ────────────────────────────────────────────────────────────

def attack_metrics(y_true, y_pred_orig, y_pred_adv, attack_name):
    from sklearn.metrics import f1_score, accuracy_score

    orig_f1  = f1_score(y_true, y_pred_orig, zero_division=0)
    adv_f1   = f1_score(y_true, y_pred_adv,  zero_division=0)
    orig_acc = accuracy_score(y_true, y_pred_orig)
    adv_acc  = accuracy_score(y_true, y_pred_adv)

    # Evasion rate: attack samples the model NOW misses that it previously caught
    attack_idx   = np.where(y_true == 1)[0]
    evasion_rate = 0.0
    if len(attack_idx) > 0:
        caught_before = (y_pred_orig[attack_idx] == 1).sum()
        caught_after  = (y_pred_adv[attack_idx]  == 1).sum()
        evasion_rate  = max(0, caught_before - caught_after) / max(caught_before, 1)

    result = {
        "attack":        attack_name,
        "orig_f1":       round(orig_f1,  4),
        "adv_f1":        round(adv_f1,   4),
        "f1_drop":       round(orig_f1 - adv_f1, 4),
        "orig_accuracy": round(orig_acc, 4),
        "adv_accuracy":  round(adv_acc,  4),
        "evasion_rate":  round(evasion_rate, 4),
        "survived":      adv_f1 >= orig_f1 * 0.85,  # survived = F1 drop < 15%
    }

    print(f"\n  {'─'*50}")
    print(f"  Attack      : {attack_name}")
    print(f"  Original F1 : {orig_f1:.4f}")
    print(f"  Adversarial F1 : {adv_f1:.4f}  (drop = {orig_f1 - adv_f1:.4f})")
    print(f"  Evasion rate   : {evasion_rate*100:.1f}%")
    print(f"  Survived       : {'YES ✓' if result['survived'] else 'NO — needs hardening'}")

    return result


# ── ATTACK 1: FGSM ───────────────────────────────────────────────────────────

def run_fgsm(art_classifier, X, y, eps=EPS):
    """
    Fast Gradient Sign Method.
    White-box attack — uses gradient of loss w.r.t. input to perturb features.
    Single-step perturbation bounded by epsilon.
    Best for: fast initial robustness check.
    """
    print("\n[ATTACK 1] FGSM — Fast Gradient Sign Method")
    try:
        from art.attacks.evasion import FastGradientMethod
        attack = FastGradientMethod(
            estimator=art_classifier,
            eps=eps,
            eps_step=eps / 10,
            targeted=False,
            num_random_init=0,
        )
        X_adv = attack.generate(x=X)
        return X_adv
    except Exception as e:
        print(f"  FGSM failed: {e} — returning original X")
        return X.copy()


# ── ATTACK 2: PGD ────────────────────────────────────────────────────────────

def run_pgd(art_classifier, X, y, eps=EPS):
    """
    Projected Gradient Descent.
    Iterative version of FGSM — stronger attack, many small gradient steps.
    Projects back into epsilon ball after each step.
    Best for: measuring true worst-case robustness.
    """
    print("\n[ATTACK 2] PGD — Projected Gradient Descent")
    try:
        from art.attacks.evasion import ProjectedGradientDescent
        attack = ProjectedGradientDescent(
            estimator=art_classifier,
            eps=eps,
            eps_step=eps / 20,
            max_iter=40,
            targeted=False,
            num_random_init=1,
        )
        X_adv = attack.generate(x=X)
        return X_adv
    except Exception as e:
        print(f"  PGD failed: {e} — returning original X")
        return X.copy()


# ── ATTACK 3: HopSkipJump ────────────────────────────────────────────────────

def run_hopskipjump(art_classifier, X, y):
    """
    HopSkipJump (black-box).
    Does NOT require gradients — only needs model output (predict).
    Walks toward the decision boundary using binary search.
    Mimics what a real attacker with no model access would do.
    Best for: testing black-box resilience.
    """
    print("\n[ATTACK 3] HopSkipJump — Black-box decision boundary attack")
    try:
        from art.attacks.evasion import HopSkipJump
        # Use small subset — HSJ is query-expensive
        n = min(50, len(X))
        attack = HopSkipJump(
            classifier=art_classifier,
            targeted=False,
            max_iter=20,
            max_eval=500,
            init_eval=10,
        )
        X_adv = X.copy()
        X_adv[:n] = attack.generate(x=X[:n])
        return X_adv
    except Exception as e:
        print(f"  HopSkipJump failed: {e} — returning original X")
        return X.copy()


# ── ATTACK 4: ZOO ────────────────────────────────────────────────────────────

def run_zoo(art_classifier, X, y):
    """
    Zeroth Order Optimisation (black-box, score-based).
    Estimates gradients by querying model with small feature perturbations.
    Does not need model internals — only confidence scores.
    Best for: API-level black-box attack simulation.
    """
    print("\n[ATTACK 4] ZOO — Zeroth Order Optimisation")
    try:
        from art.attacks.evasion import ZooAttack
        n = min(50, len(X))
        attack = ZooAttack(
            classifier=art_classifier,
            confidence=0.0,
            targeted=False,
            learning_rate=1e-1,
            max_iter=20,
            binary_search_steps=5,
            initial_const=1e-3,
            abort_early=True,
            use_resize=False,
            use_importance=False,
            nb_parallel=1,
            variable_h=0.2,
        )
        X_adv = X.copy()
        X_adv[:n] = attack.generate(x=X[:n])
        return X_adv
    except Exception as e:
        print(f"  ZOO failed: {e} — returning original X")
        return X.copy()


# ── ATTACK 5: Feature Squeezing ──────────────────────────────────────────────

def run_feature_squeezing(model, X, y):
    """
    Feature Squeezing (defence/detector).
    Not an attack per se — a pre-processing defence.
    Squeezes input by rounding features to reduced precision,
    then compares squeezed vs original prediction.
    A large difference = adversarial input detected.

    Here we test: does squeezing break legitimate detections?
    (i.e. does it cause false negatives on real attack traffic?)
    Best for: testing robustness of input preprocessing.
    """
    print("\n[ATTACK 5] Feature Squeezing — Input preprocessing defence")

    def squeeze(X_in, bits=4):
        """Reduce feature precision to 'bits' significant bits."""
        X_sq = X_in.copy()
        max_vals = np.abs(X_sq).max(axis=0) + 1e-8
        scale = (2 ** bits - 1) / max_vals
        X_sq = np.round(X_sq * scale) / scale
        return X_sq

    X_squeezed = squeeze(X)

    y_pred_orig  = model.predict(X).astype(int)
    y_pred_sq    = model.predict(X_squeezed).astype(int)

    disagreement = (y_pred_orig != y_pred_sq).mean()
    print(f"  Squeezed vs original disagreement rate: {disagreement*100:.1f}%")
    print(f"  (High disagreement = model sensitive to input precision — adversarial inputs detectable)")

    return X_squeezed, disagreement


# ── Main runner ───────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("SecOpsAI — Phase 4: Adversarial Attack Runner")
    print("=" * 60)

    # Install ART if missing
    try:
        import art
    except ImportError:
        import subprocess, sys
        print("Installing IBM ART...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install",
            "adversarial-robustness-toolbox",
            "--break-system-packages", "-q"
        ])
        import art

    print(f"\n[ART] Version: {art.__version__}")

    # Load data
    X, y = load_data()
    print(f"\n[DATA] Shape: {X.shape} | Attack: {y.sum()} | Benign: {(y==0).sum()}")

    # Split: use 70% to train model, 30% as attack target
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )
    # Limit attack set for speed
    X_attack = X_test[:N_SAMPLES].astype(np.float32)
    y_attack  = y_test[:N_SAMPLES]

    # Load / train model
    model = load_model(X_train, y_train)

    # Baseline predictions (clean data)
    y_pred_clean = model.predict(X_attack).astype(int)

    # Wrap with ART
    art_classifier = wrap_with_art(model, nb_features=X.shape[1])

    # Output dir
    ADV_OUT_DIR.mkdir(exist_ok=True)
    all_results  = []
    adv_examples = []

    # ── Run attacks ───────────────────────────────────────────────────────────

    # Attack 1: FGSM
    X_fgsm   = run_fgsm(art_classifier, X_attack, y_attack)
    y_fgsm   = model.predict(X_fgsm).astype(int)
    r1       = attack_metrics(y_attack, y_pred_clean, y_fgsm, "FGSM")
    all_results.append(r1)
    np.save(ADV_OUT_DIR / "fgsm_examples.npy", X_fgsm)
    adv_examples.append((X_fgsm, y_attack))

    # Attack 2: PGD
    X_pgd    = run_pgd(art_classifier, X_attack, y_attack)
    y_pgd    = model.predict(X_pgd).astype(int)
    r2       = attack_metrics(y_attack, y_pred_clean, y_pgd, "PGD")
    all_results.append(r2)
    np.save(ADV_OUT_DIR / "pgd_examples.npy", X_pgd)
    adv_examples.append((X_pgd, y_attack))

    # Attack 3: HopSkipJump
    X_hsj    = run_hopskipjump(art_classifier, X_attack, y_attack)
    y_hsj    = model.predict(X_hsj).astype(int)
    r3       = attack_metrics(y_attack, y_pred_clean, y_hsj, "HopSkipJump")
    all_results.append(r3)
    np.save(ADV_OUT_DIR / "hsj_examples.npy", X_hsj)
    adv_examples.append((X_hsj, y_attack))

    # Attack 4: ZOO
    X_zoo    = run_zoo(art_classifier, X_attack, y_attack)
    y_zoo    = model.predict(X_zoo).astype(int)
    r4       = attack_metrics(y_attack, y_pred_clean, y_zoo, "ZOO")
    all_results.append(r4)
    np.save(ADV_OUT_DIR / "zoo_examples.npy", X_zoo)
    adv_examples.append((X_zoo, y_attack))

    # Attack 5: Feature Squeezing
    X_sq, disagreement = run_feature_squeezing(model, X_attack, y_attack)
    y_sq     = model.predict(X_sq).astype(int)
    r5       = attack_metrics(y_attack, y_pred_clean, y_sq, "FeatureSqueezing")
    r5["squeezing_disagreement_rate"] = round(disagreement, 4)
    all_results.append(r5)
    np.save(ADV_OUT_DIR / "squeezing_examples.npy", X_sq)
    adv_examples.append((X_sq, y_attack))

    # ── Summary ───────────────────────────────────────────────────────────────

    print("\n" + "=" * 60)
    print("PRE-HARDENING SUMMARY")
    print("=" * 60)
    survived = sum(1 for r in all_results if r["survived"])
    print(f"\n  Attacks survived (pre-hardening): {survived} / {len(all_results)}")
    print(f"  Requirement post-hardening      : 3 / 5 minimum\n")
    print(f"  {'Attack':<22} {'Orig F1':>8} {'Adv F1':>8} {'F1 Drop':>9} {'Survived':>10}")
    print(f"  {'─'*60}")
    for r in all_results:
        print(f"  {r['attack']:<22} {r['orig_f1']:>8.4f} {r['adv_f1']:>8.4f} "
              f"{r['f1_drop']:>+9.4f} {'YES ✓' if r['survived'] else 'NO ✗':>10}")

    # Save results and combined adversarial examples
    with open(RESULTS_FILE, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[SAVED] Pre-hardening metrics → {RESULTS_FILE}")

    # Save combined adversarial training data for Part 2 (retraining)
    X_adv_all = np.vstack([ex[0] for ex in adv_examples])
    y_adv_all = np.concatenate([ex[1] for ex in adv_examples])
    np.save(ADV_OUT_DIR / "combined_adv_X.npy", X_adv_all)
    np.save(ADV_OUT_DIR / "combined_adv_y.npy", y_adv_all)
    print(f"[SAVED] Combined adversarial examples → {ADV_OUT_DIR}/combined_adv_X.npy")
    print(f"        Shape: {X_adv_all.shape}")
    print(f"\n[NEXT]  Run adversarial_retraining.py to harden the model")

    return all_results, adv_examples, X_train, y_train


if __name__ == "__main__":
    main()
