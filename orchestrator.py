"""
Anomaly Detection Orchestrator
Supports two modes:
  - Rule-based: uses dataset statistics + weighted scoring to pick the best algorithm
  - LLM-based:  uses GROQ as an autonomous agent with tool use

Usage:
  python orchestrator.py          # runs both (default)
  python orchestrator.py rule     # rule-based only
  python orchestrator.py llm      # LLM-based only

Environment variables:
  GROQ_API_KEY  – required for llm / both mode (free key at console.groq.com)
"""

import sys
import json
import warnings

# Ensure Unicode output works on Windows terminals (cp1252 -> utf-8)
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.covariance import EllipticEnvelope
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

import os
import time
from groq import Groq

warnings.filterwarnings("ignore")

CONTAMINATION = 0.05
FEATURES = ["temperature", "humidity"]
DATASET_PATH = "dataset.csv"

# ─────────────────────────────────────────────────────────────────────────────
# Time-Series Feature Engineering & Pseudo-Label Evaluation
# ─────────────────────────────────────────────────────────────────────────────

_ROLLING_WINDOW = 10  # window size for rolling statistics

# Hardcoded "box opening" event intervals (0-based row indices) for dataset.csv.
# Identified by visual inspection: three sharp temperature drops of ~9-10°C over ~4 min,
# plus two post-event re-warming periods (box closed again).
MANUAL_PSEUDO_LABEL_INTERVALS: list[tuple[int, int]] = [
    (3650, 3800),   # Opening event 1: ~02:03-02:08, temp 33.8°C ->24.8°C
    (5900, 6060),   # Opening event 2: ~03:19-03:24, temp 33.8°C ->23.8°C
    (9115, 9260),   # Opening event 3: ~05:08-05:12, temp 33.9°C ->24.5°C
    (3800, 4050),   # Post-event 1: re-warming after box closed
    (6060, 6350),   # Post-event 2: re-warming after box closed
]


def add_timeseries_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Append time-series features (first/second-order diffs, rolling stats,
    rate-of-change, and rolling-baseline-subtracted detrended values) to a copy of df.
    Returns (new_df, list_of_added_feature_names).
    Only adds features when the required base column exists.
    Rolling-baseline subtraction acts as simple detrending, separating
    seasonal/trend patterns from sudden change events.
    """
    df = df.copy()
    new_cols: list[str] = []
    w = _ROLLING_WINDOW

    if "temperature" in df.columns:
        roll_mean = df["temperature"].rolling(w, min_periods=1).mean()
        roll_std = df["temperature"].rolling(w, min_periods=1).std()
        df["temperature_diff"] = df["temperature"].diff().fillna(0)
        df["temperature_diff2"] = df["temperature_diff"].diff().fillna(0)
        df["temp_rolling_mean"] = roll_mean
        df["temp_rolling_std"] = roll_std.fillna(0)
        df["temp_rate_of_change"] = df["temperature_diff"].abs()
        df["temp_detrended"] = (df["temperature"] - roll_mean).fillna(0)
        new_cols += [
            "temperature_diff", "temperature_diff2",
            "temp_rolling_mean", "temp_rolling_std",
            "temp_rate_of_change", "temp_detrended",
        ]

    if "humidity" in df.columns:
        roll_mean_h = df["humidity"].rolling(w, min_periods=1).mean()
        roll_std_h = df["humidity"].rolling(w, min_periods=1).std()
        df["humidity_diff"] = df["humidity"].diff().fillna(0)
        df["humidity_diff2"] = df["humidity_diff"].diff().fillna(0)
        df["hum_rolling_mean"] = roll_mean_h
        df["hum_rolling_std"] = roll_std_h.fillna(0)
        df["hum_rate_of_change"] = df["humidity_diff"].abs()
        df["hum_detrended"] = (df["humidity"] - roll_mean_h).fillna(0)
        new_cols += [
            "humidity_diff", "humidity_diff2",
            "hum_rolling_mean", "hum_rolling_std",
            "hum_rate_of_change", "hum_detrended",
        ]

    return df, new_cols


def compute_auto_pseudo_labels(
    df: pd.DataFrame,
    threshold_temp: float = 0.5,
    threshold_hum: float = 2.0,
    N: int = 5,
) -> np.ndarray:
    """
    Auto-detect 'box opening' events by thresholding the absolute rate of change.
    A window of ±N rows around each detected event is marked as anomaly (1), rest as 0.
    """
    labels = np.zeros(len(df), dtype=int)

    temp_roc = (
        df["temp_rate_of_change"].values
        if "temp_rate_of_change" in df.columns
        else np.abs(np.concatenate([[0.0], np.diff(df["temperature"].values)]))
    )
    hum_roc = (
        df["hum_rate_of_change"].values
        if "hum_rate_of_change" in df.columns
        else np.abs(np.concatenate([[0.0], np.diff(df["humidity"].values)]))
    )

    event_mask = (temp_roc > threshold_temp) | (hum_roc > threshold_hum)
    for idx in np.where(event_mask)[0]:
        labels[max(0, idx - N) : min(len(df), idx + N + 1)] = 1

    return labels


def compute_manual_pseudo_labels(
    n_rows: int,
    intervals: list[tuple[int, int]],
) -> np.ndarray:
    """Create binary pseudo-labels from hardcoded (start, end) row-index intervals."""
    labels = np.zeros(n_rows, dtype=int)
    for start, end in intervals:
        labels[max(0, start) : min(n_rows, end + 1)] = 1
    return labels


def precision_recall_f1(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute precision, recall, F1 for binary anomaly predictions (1 = anomaly)."""
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Shared components
# ─────────────────────────────────────────────────────────────────────────────

class DataProfiler:
    """Computes statistical characteristics of the dataset."""

    def profile(self, df: pd.DataFrame, features: list[str]) -> dict:
        X = df[features].values
        profile: dict = {
            "n_samples": int(len(df)),
            "n_features": int(len(features)),
            "features": {},
        }

        for feat in features:
            col = df[feat].dropna()
            profile["features"][feat] = {
                "mean": float(col.mean()),
                "std": float(col.std()),
                "min": float(col.min()),
                "max": float(col.max()),
                "skewness": float(scipy_stats.skew(col)),
                "kurtosis": float(scipy_stats.kurtosis(col)),
            }

        # IQR-based outlier percentage (rough prior estimate)
        iqr_outlier_mask = np.zeros(len(df), dtype=bool)
        for feat in features:
            col = df[feat].dropna()
            q1, q3 = col.quantile(0.25), col.quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            iqr_outlier_mask |= (df[feat] < lower) | (df[feat] > upper)
        profile["iqr_outlier_pct"] = float(iqr_outlier_mask.mean() * 100)

        # Feature correlation (only meaningful for ≥ 2 features)
        if len(features) >= 2:
            corr_matrix = df[features].corr()
            off_diag = corr_matrix.values[np.triu_indices(len(features), k=1)]
            profile["max_abs_correlation"] = float(np.max(np.abs(off_diag)))
        else:
            profile["max_abs_correlation"] = 0.0

        # Aggregate skewness (max across features for decision rules)
        profile["max_abs_skewness"] = float(
            max(abs(profile["features"][f]["skewness"]) for f in features)
        )

        return profile


class AlgorithmRunner:
    """Trains a single anomaly detection algorithm and returns predictions."""

    def run(
        self,
        algo_name: str,
        X_scaled: np.ndarray,
        contamination: float = CONTAMINATION,
    ) -> np.ndarray:
        """Returns array of -1 (anomaly) / 1 (normal)."""

        if algo_name == "Isolation Forest":
            model = IsolationForest(
                contamination=contamination, n_estimators=200, random_state=42
            )
            return model.fit_predict(X_scaled)

        elif algo_name == "Local Outlier Factor":
            model = LocalOutlierFactor(n_neighbors=20, contamination=contamination)
            return model.fit_predict(X_scaled)

        elif algo_name == "One-Class SVM":
            model = OneClassSVM(kernel="rbf", nu=contamination, gamma="scale")
            return model.fit_predict(X_scaled)

        elif algo_name == "Elliptic Envelope":
            model = EllipticEnvelope(
                contamination=contamination,
                random_state=42,
                support_fraction=0.9,
            )
            return model.fit_predict(X_scaled)

        elif algo_name == "DBSCAN":
            from sklearn.neighbors import NearestNeighbors

            k = max(5, 2 * X_scaled.shape[1])
            nbrs = NearestNeighbors(n_neighbors=k).fit(X_scaled)
            distances, _ = nbrs.kneighbors(X_scaled)
            k_dists = distances[:, -1]

            # DHT11 low resolution ->many duplicate points ->k_dists can be all 0.
            # Use only non-zero distances to estimate eps.
            nonzero = k_dists[k_dists > 0]
            if len(nonzero) == 0:
                centroid = X_scaled.mean(axis=0)
                dists = np.linalg.norm(X_scaled - centroid, axis=1)
                threshold = np.percentile(dists, (1 - contamination) * 100)
                return np.where(dists > threshold, -1, 1)

            eps = float(np.percentile(nonzero, 95))
            labels = DBSCAN(eps=eps, min_samples=k).fit_predict(X_scaled)
            preds = np.where(labels == -1, -1, 1)
            anomaly_pct = (preds == -1).mean()
            if anomaly_pct == 0 or anomaly_pct > 0.5:
                centroid = X_scaled.mean(axis=0)
                dists = np.linalg.norm(X_scaled - centroid, axis=1)
                threshold = np.percentile(dists, (1 - contamination) * 100)
                preds = np.where(dists > threshold, -1, 1)
            return preds

        else:
            raise ValueError(f"Unknown algorithm: {algo_name}")


class Evaluator:
    """Scores predictions with unsupervised (internal) quality metrics."""

    def evaluate(
        self,
        X_scaled: np.ndarray,
        predictions: np.ndarray,
        contamination: float = CONTAMINATION,
    ) -> dict:
        # Convert -1/1 to 0/1 labels for sklearn metrics
        labels = (predictions == -1).astype(int)

        n_anomalies = int((predictions == -1).sum())
        n_total = len(predictions)
        anomaly_pct = float(n_anomalies / n_total * 100)

        # Need at least 2 distinct labels and ≥ 2 samples per label for these metrics
        unique_labels = np.unique(labels)
        if len(unique_labels) < 2 or n_anomalies < 2 or (n_total - n_anomalies) < 2:
            return {
                "silhouette_score": -1.0,
                "davies_bouldin_score": float("inf"),
                "calinski_harabasz_score": 0.0,
                "contamination_deviation": abs(anomaly_pct / 100 - contamination),
                "n_anomalies": n_anomalies,
                "anomaly_pct": anomaly_pct,
                "valid": False,
            }

        sil = float(silhouette_score(X_scaled, labels))
        db = float(davies_bouldin_score(X_scaled, labels))
        ch = float(calinski_harabasz_score(X_scaled, labels))
        cont_dev = float(abs(anomaly_pct / 100 - contamination))

        return {
            "silhouette_score": sil,
            "davies_bouldin_score": db,
            "calinski_harabasz_score": ch,
            "contamination_deviation": cont_dev,
            "n_anomalies": n_anomalies,
            "anomaly_pct": anomaly_pct,
            "valid": True,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Rule-Based Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

class RuleBasedOrchestrator:
    """
    Selects the best anomaly detection algorithm using:
      1. Dataset-characteristic rules to filter candidates
      2. Weighted scoring of internal evaluation metrics
    """

    ALL_ALGORITHMS = [
        "Isolation Forest",
        "Local Outlier Factor",
        "One-Class SVM",
        "Elliptic Envelope",
        "DBSCAN",
    ]

    # Metric weights (must sum to 1.0)
    WEIGHTS = {
        "silhouette_score": 0.35,       # higher is better
        "davies_bouldin_score": 0.25,   # lower is better
        "calinski_harabasz_score": 0.25, # higher is better
        "contamination_deviation": 0.15, # lower is better
    }

    def __init__(self):
        self.profiler = DataProfiler()
        self.runner = AlgorithmRunner()
        self.evaluator = Evaluator()

    def _select_algorithms(self, profile: dict) -> tuple[list[str], list[str]]:
        """Returns (selected_algorithms, reasons_for_exclusions)."""
        candidates = list(self.ALL_ALGORITHMS)
        exclusion_reasons: list[str] = []

        n = profile["n_samples"]
        iqr_pct = profile["iqr_outlier_pct"]
        max_corr = profile["max_abs_correlation"]
        max_skew = profile["max_abs_skewness"]

        # One-Class SVM is O(n²): exclude for large datasets
        if n > 5000 and "One-Class SVM" in candidates:
            candidates.remove("One-Class SVM")
            exclusion_reasons.append(
                f"One-Class SVM excluded: n={n} > 5000 (quadratic complexity)"
            )

        # DBSCAN struggles when there are very few IQR outliers (too dense)
        if iqr_pct < 2.0 and "DBSCAN" in candidates:
            candidates.remove("DBSCAN")
            exclusion_reasons.append(
                f"DBSCAN excluded: IQR outlier % = {iqr_pct:.2f}% < 2% (too few local anomalies)"
            )

        # Highly correlated features ->Elliptic Envelope (Mahalanobis) preferred
        if max_corr > 0.7:
            exclusion_reasons.append(
                f"High feature correlation ({max_corr:.2f}) ->Elliptic Envelope preferred"
            )

        # High skewness ->Isolation Forest handles non-Gaussian distributions better
        if max_skew > 1.0:
            exclusion_reasons.append(
                f"High skewness ({max_skew:.2f}) ->Isolation Forest preferred"
            )

        return candidates, exclusion_reasons

    def _score_algorithms(self, all_metrics: dict[str, dict]) -> dict[str, float]:
        """Normalize metrics across algorithms and compute weighted score."""
        valid = {k: v for k, v in all_metrics.items() if v.get("valid", False)}
        if not valid:
            return {k: 0.0 for k in all_metrics}

        algos = list(valid.keys())
        scores: dict[str, float] = {}

        def normalize(values: list[float], higher_is_better: bool) -> list[float]:
            mn, mx = min(values), max(values)
            if mx == mn:
                return [1.0] * len(values)
            normed = [(v - mn) / (mx - mn) for v in values]
            if not higher_is_better:
                normed = [1.0 - v for v in normed]
            return normed

        sil_vals = [valid[a]["silhouette_score"] for a in algos]
        db_vals = [valid[a]["davies_bouldin_score"] for a in algos]
        ch_vals = [valid[a]["calinski_harabasz_score"] for a in algos]
        cd_vals = [valid[a]["contamination_deviation"] for a in algos]

        sil_n = normalize(sil_vals, higher_is_better=True)
        db_n = normalize(db_vals, higher_is_better=False)
        ch_n = normalize(ch_vals, higher_is_better=True)
        cd_n = normalize(cd_vals, higher_is_better=False)

        for i, algo in enumerate(algos):
            scores[algo] = (
                self.WEIGHTS["silhouette_score"] * sil_n[i]
                + self.WEIGHTS["davies_bouldin_score"] * db_n[i]
                + self.WEIGHTS["calinski_harabasz_score"] * ch_n[i]
                + self.WEIGHTS["contamination_deviation"] * cd_n[i]
            )

        # Algorithms that were invalid get score 0
        for algo in all_metrics:
            if algo not in scores:
                scores[algo] = 0.0

        return scores

    def run(self, df: pd.DataFrame, features: list[str], contamination: float = CONTAMINATION) -> dict:
        print("\n" + "=" * 60)
        print("RULE-BASED ORCHESTRATOR")
        print("=" * 60)

        # Step 1: Engineer time-series features
        print("\n[1/5] Engineering time-series features...")
        df_ts, ts_features = add_timeseries_features(df)
        all_features = features + ts_features
        print(f"      Base features: {features}")
        print(f"      Added {len(ts_features)} time-series features (diffs, rolling stats, detrended)")
        print(f"      Total feature count: {len(all_features)}")

        # Step 2: Profile
        print("\n[2/5] Profiling dataset...")
        profile = self.profiler.profile(df_ts, all_features)
        print(f"      Samples: {profile['n_samples']}, Features: {profile['n_features']}")
        print(f"      IQR outlier %: {profile['iqr_outlier_pct']:.2f}%")
        print(f"      Max |correlation|: {profile['max_abs_correlation']:.3f}")
        print(f"      Max |skewness|: {profile['max_abs_skewness']:.3f}")

        # Step 3: Select candidate algorithms
        print("\n[3/5] Selecting candidate algorithms...")
        candidates, reasons = self._select_algorithms(profile)
        for r in reasons:
            print(f"      • {r}")
        print(f"      Candidates: {candidates}")

        # Step 4: Train & evaluate all candidates
        print("\n[4/5] Training and evaluating algorithms...")
        print("      -- Clustering metrics note ------------------------------------------")
        print("      Silhouette, Davies-Bouldin, and Calinski-Harabasz measure how well")
        print("      two groups are separated in feature space. They do NOT confirm")
        print("      whether detected anomalies correspond to real events.")
        print("      Use pseudo-label metrics (step 5) as the primary signal.")
        print("      ---------------------------------------------------------------------")

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(df_ts[all_features].values)

        # Compute pseudo-labels once (used for all algorithms)
        auto_pl = compute_auto_pseudo_labels(df_ts)
        manual_pl = compute_manual_pseudo_labels(len(df_ts), MANUAL_PSEUDO_LABEL_INTERVALS)
        n_auto = int(auto_pl.sum())
        n_manual = int(manual_pl.sum())
        print(f"\n      Pseudo-labels: auto={n_auto} rows flagged, manual={n_manual} rows flagged")
        print("      (heuristic estimates — NOT ground truth)\n")

        all_metrics: dict[str, dict] = {}
        all_preds: dict[str, np.ndarray] = {}
        for algo in candidates:
            print(f"      Running {algo}...", end=" ")
            try:
                preds = self.runner.run(algo, X_scaled, contamination)
                all_preds[algo] = preds
                metrics = self.evaluator.evaluate(X_scaled, preds, contamination)
                pred_binary = (preds == -1).astype(int)
                metrics["pseudo_label_auto"] = precision_recall_f1(auto_pl, pred_binary)
                metrics["pseudo_label_manual"] = precision_recall_f1(manual_pl, pred_binary)
                all_metrics[algo] = metrics
                print(
                    f"silhouette={metrics['silhouette_score']:.4f}, "
                    f"DB={metrics['davies_bouldin_score']:.4f}, "
                    f"CH={metrics['calinski_harabasz_score']:.1f}, "
                    f"anomalies={metrics['n_anomalies']} ({metrics['anomaly_pct']:.2f}%)"
                )
            except Exception as e:
                print(f"FAILED ({e})")
                all_metrics[algo] = {"valid": False}

        # Step 5: Score, rank, and report pseudo-label metrics
        print("\n[5/5] Scoring and final evaluation...")

        scores = self._score_algorithms(all_metrics)
        sorted_algos = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        print("\n  Clustering-score ranking (algorithm selection criterion):")
        for rank, (algo, score) in enumerate(sorted_algos, 1):
            marker = " ← BEST" if rank == 1 else ""
            print(f"    {rank}. {algo:25s}  score={score:.4f}{marker}")

        best_algo = sorted_algos[0][0]
        best_score = sorted_algos[0][1]
        best_metrics = all_metrics.get(best_algo, {})

        print("\n  Pseudo-label evaluation — auto-detected events")
        print("  (|temp_diff| > 0.5°C  OR  |hum_diff| > 2.0%,  ±5-row window):")
        for algo, _ in sorted_algos:
            m = all_metrics.get(algo, {})
            if m.get("valid", False):
                pl = m.get("pseudo_label_auto", {})
                print(
                    f"    {algo:25s}  "
                    f"precision={pl.get('precision', 0):.3f}  "
                    f"recall={pl.get('recall', 0):.3f}  "
                    f"F1={pl.get('f1', 0):.3f}"
                )

        print("\n  Pseudo-label evaluation — manual intervals (5 hardcoded ranges):")
        for algo, _ in sorted_algos:
            m = all_metrics.get(algo, {})
            if m.get("valid", False):
                pl = m.get("pseudo_label_manual", {})
                print(
                    f"    {algo:25s}  "
                    f"precision={pl.get('precision', 0):.3f}  "
                    f"recall={pl.get('recall', 0):.3f}  "
                    f"F1={pl.get('f1', 0):.3f}"
                )
        print("  (NOTE: All pseudo-labels are heuristic estimates, not ground truth.)")

        print(f"\n  Best algorithm: {best_algo} (clustering score={best_score:.4f})")

        return {
            "orchestrator": "rule-based",
            "best_algorithm": best_algo,
            "best_score": best_score,
            "all_scores": scores,
            "all_metrics": all_metrics,
            "profile": profile,
            "candidates": candidates,
            "exclusion_reasons": reasons,
            "best_metrics": best_metrics,
            "all_predictions": {algo: preds.tolist() for algo, preds in all_preds.items()},
            "ts_features_added": ts_features,
            "pseudo_label_info": {
                "auto_n_flagged": n_auto,
                "manual_n_flagged": n_manual,
                "manual_intervals": MANUAL_PSEUDO_LABEL_INTERVALS,
            },
        }


# ─────────────────────────────────────────────────────────────────────────────
# LLM-Based Orchestrator (Groq — free tier)
# ─────────────────────────────────────────────────────────────────────────────

class LLMOrchestrator:
    """
    Uses Groq (llama-3.3-70b-versatile) as an autonomous agent — free tier.
    Register at https://console.groq.com and create an API key.
    Then set: export GROQ_API_KEY='your-key-here'
    """

    MODEL = "llama-3.3-70b-versatile"
    MAX_ITERATIONS = 20
    RETRY_DELAY = 65  # seconds to wait on 429

    SYSTEM_PROMPT = """You are an expert data scientist specializing in anomaly detection for IoT time-series data.

Your task is to autonomously select the best anomaly detection algorithm for a given dataset.

You have access to three tools:
1. get_dataset_profile – returns statistical characteristics of the dataset
2. run_algorithm – trains and evaluates a single anomaly detection algorithm
3. select_best_algorithm – finalizes your decision (call this exactly once, at the end)

Available algorithms: "Isolation Forest", "Local Outlier Factor", "One-Class SVM", "Elliptic Envelope", "DBSCAN"

Evaluation metrics returned by run_algorithm (all unsupervised / internal):
- silhouette_score: measures cluster separation [-1, 1], HIGHER is better
- davies_bouldin_score: measures intra/inter-cluster ratio, LOWER is better
- calinski_harabasz_score: ratio of between-cluster to within-cluster variance, HIGHER is better
- contamination_deviation: |actual_anomaly_rate - expected_rate|, LOWER is better

Suggested workflow:
1. Call get_dataset_profile to understand the data
2. Based on the profile, decide which algorithms to evaluate (skip One-Class SVM for n>5000)
3. Call run_algorithm for each chosen algorithm
4. Reason about the metrics holistically — no single metric is definitive
5. Call select_best_algorithm with your final choice and reasoning

Be concise. The goal is to find the algorithm that best separates anomalies from normal data for THIS specific dataset."""

    def __init__(self, df: pd.DataFrame, features: list[str], contamination: float = CONTAMINATION):
        api_key = os.environ.get("GROQ_API_KEY", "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")
        self._client = Groq(api_key=api_key)
        # Add time-series features before scaling
        df_ts, ts_features = add_timeseries_features(df)
        self._df = df_ts
        self._features = features + ts_features
        self._contamination = contamination
        self._scaler = StandardScaler()
        self._X_scaled = self._scaler.fit_transform(self._df[self._features].values)
        self._profiler = DataProfiler()
        self._runner = AlgorithmRunner()
        self._evaluator = Evaluator()
        self._final_selection: dict | None = None

    # ── Tool definitions (OpenAI-compatible format) ───────────────────────────

    def _get_tools(self) -> list[dict]:
        algo_enum = [
            "Isolation Forest",
            "Local Outlier Factor",
            "One-Class SVM",
            "Elliptic Envelope",
            "DBSCAN",
        ]
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_dataset_profile",
                    "description": (
                        "Returns statistical characteristics of the dataset: sample count, "
                        "per-feature mean/std/skewness/kurtosis, IQR outlier percentage, "
                        "and max absolute feature correlation. Call this first."
                    ),
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_algorithm",
                    "description": (
                        "Trains a single anomaly detection algorithm on the dataset and "
                        "returns unsupervised evaluation metrics: silhouette_score, "
                        "davies_bouldin_score, calinski_harabasz_score, contamination_deviation, "
                        "n_anomalies, and anomaly_pct."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "algorithm_name": {
                                "type": "string",
                                "enum": algo_enum,
                                "description": "Name of the algorithm to run.",
                            }
                        },
                        "required": ["algorithm_name"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "select_best_algorithm",
                    "description": (
                        "Finalizes the orchestrator decision. Call this exactly once after "
                        "evaluating the algorithms."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "algorithm_name": {
                                "type": "string",
                                "enum": algo_enum,
                                "description": "The chosen best algorithm.",
                            },
                            "reasoning": {
                                "type": "string",
                                "description": "Brief explanation of why this algorithm was chosen.",
                            },
                        },
                        "required": ["algorithm_name", "reasoning"],
                    },
                },
            },
        ]

    # ── Tool dispatcher ───────────────────────────────────────────────────────

    def _process_tool_call(self, tool_name: str, tool_input: dict) -> str:
        if tool_name == "get_dataset_profile":
            result = self._profiler.profile(self._df, self._features)
        elif tool_name == "run_algorithm":
            algo = tool_input["algorithm_name"]
            try:
                preds = self._runner.run(algo, self._X_scaled, self._contamination)
                result = self._evaluator.evaluate(self._X_scaled, preds, self._contamination)
            except Exception as e:
                result = {"error": str(e), "valid": False}
        elif tool_name == "select_best_algorithm":
            self._final_selection = tool_input
            result = {"status": "selection_recorded", "chosen": tool_input.get("algorithm_name")}
        else:
            result = {"error": f"Unknown tool: {tool_name}"}
        return json.dumps(result)

    # ── Single API call with 429 retry ────────────────────────────────────────

    def _chat(self, messages: list[dict]) -> object:
        for attempt in range(3):
            try:
                return self._client.chat.completions.create(
                    model=self.MODEL,
                    messages=messages,
                    tools=self._get_tools(),
                    tool_choice="auto",
                )
            except Exception as e:
                status = getattr(e, "status_code", None)
                if status == 429 and attempt < 2:
                    wait = self.RETRY_DELAY * (attempt + 1)
                    print(f"\n  Rate limited (429). Waiting {wait}s before retry...")
                    time.sleep(wait)
                else:
                    raise

    # ── Agentic loop ──────────────────────────────────────────────────────────

    def run(self) -> dict:
        print("\n" + "=" * 60)
        print(f"LLM-BASED ORCHESTRATOR  ({self.MODEL} via Groq)")
        print("=" * 60)

        messages: list[dict] = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Please analyze the dataset and select the best anomaly detection algorithm. "
                    "Start by profiling the dataset, then evaluate the most appropriate algorithms, "
                    "and finish by calling select_best_algorithm with your recommendation."
                ),
            },
        ]

        print("\n  Starting agentic loop...")

        for iteration in range(1, self.MAX_ITERATIONS + 1):
            response = self._chat(messages)
            msg = response.choices[0].message
            finish = response.choices[0].finish_reason

            if msg.content:
                print(f"\n  [LLM]: {msg.content.strip()[:300]}")

            if finish == "stop" or not msg.tool_calls:
                print(f"\n  Agentic loop finished after {iteration} iteration(s).")
                break

            # Append assistant message (with tool_calls) to history
            messages.append(msg)

            # Execute every tool call and append results
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments)
                print(f"\n  [Tool call]: {tc.function.name}({tc.function.arguments[:80]})")
                result_str = self._process_tool_call(tc.function.name, args)
                print(f"  [Tool result]: {result_str[:200].replace(chr(10), ' ')}...")
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_str,
                })
        else:
            print(f"\n  Warning: reached MAX_ITERATIONS ({self.MAX_ITERATIONS}).")

        if self._final_selection is None:
            print("\n  Warning: model did not call select_best_algorithm. Defaulting to Isolation Forest.")
            self._final_selection = {
                "algorithm_name": "Isolation Forest",
                "reasoning": "Default fallback — model did not finalize a selection.",
            }

        best_algo = self._final_selection["algorithm_name"]
        reasoning = self._final_selection.get("reasoning", "")

        print(f"\n  Best algorithm: {best_algo}")
        print(f"  Reasoning: {reasoning}")

        return {
            "orchestrator": "llm",
            "best_algorithm": best_algo,
            "reasoning": reasoning,
            "iterations": iteration,
            "final_selection": self._final_selection,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────────────────────────

def load_dataset(path: str, features: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    df = df.dropna(subset=features).reset_index(drop=True)
    print(f"Loaded dataset: {len(df)} rows, columns: {list(df.columns)}")
    return df


def print_comparison(rule_result: dict, llm_result: dict) -> None:
    print("\n" + "=" * 60)
    print("COMPARISON: Rule-Based vs LLM Orchestrator")
    print("=" * 60)
    rule_best = rule_result["best_algorithm"]
    llm_best = llm_result["best_algorithm"]
    agree = rule_best == llm_best
    print(f"  Rule-based choice : {rule_best}")
    print(f"  LLM choice        : {llm_best}")
    print(f"  Agreement         : {'YES ✓' if agree else 'NO — different recommendations'}")
    if not agree:
        print("\n  Rule-based top scores:")
        for algo, score in sorted(rule_result["all_scores"].items(), key=lambda x: -x[1]):
            print(f"    {algo:25s}  {score:.4f}")
        print(f"\n  LLM reasoning: {llm_result['reasoning']}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Anomaly Detection Orchestrator")
    parser.add_argument("mode", nargs="?", default="both", choices=["rule", "llm", "both"],
                        help="Orchestrator mode (default: both)")
    parser.add_argument("--dataset", default=DATASET_PATH,
                        help=f"Path to CSV dataset (default: {DATASET_PATH})")
    parser.add_argument("--features", nargs="+", default=FEATURES,
                        help=f"Feature column names (default: {FEATURES})")
    parser.add_argument("--contamination", type=float, default=CONTAMINATION,
                        help=f"Expected anomaly rate 0-0.5 (default: {CONTAMINATION})")
    args = parser.parse_args()

    mode = args.mode
    dataset_path = args.dataset
    features = args.features
    contamination = args.contamination

    df = load_dataset(dataset_path, features)

    rule_result = None
    llm_result = None

    if mode in ("rule", "both"):
        orchestrator = RuleBasedOrchestrator()
        rule_result = orchestrator.run(df, features, contamination)

    if mode in ("llm", "both"):
        orchestrator = LLMOrchestrator(df, features, contamination)
        llm_result = orchestrator.run()

    if mode == "both" and rule_result and llm_result:
        print_comparison(rule_result, llm_result)

    final = llm_result if mode == "llm" else rule_result
    print(f"\nFinal recommendation: {final['best_algorithm']}\n")


if __name__ == "__main__":
    main()
