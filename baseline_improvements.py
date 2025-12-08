#!/usr/bin/env python
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Tuple, Any

import numpy as np
import pandas as pd
import torch
from sklearn.datasets import fetch_openml
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from fcapy.context import FormalContext
from fcapy.lattice import ConceptLattice

PROJECT_ROOT = Path(__file__).resolve().parent.parent
import sys

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import neural_lib62 as nl
import neural_lib_upgrade as nlu
import neural_lib_upgrade as nlu

BASE_NUMERIC_COLS = ["age", "fare", "sibsp", "parch"]
BASE_CATEGORICAL_COLS = ["pclass", "sex", "embarked"]
ENGINEERED_NUMERIC_COLS = BASE_NUMERIC_COLS + ["family_size", "fare_per_person"]
ENGINEERED_CATEGORICAL_COLS = BASE_CATEGORICAL_COLS + ["is_alone", "is_child"]

FEATURE_CONFIGS = {
    "basic": {
        "numeric": BASE_NUMERIC_COLS,
        "categorical": BASE_CATEGORICAL_COLS,
    },
    "engineered": {
        "numeric": ENGINEERED_NUMERIC_COLS,
        "categorical": ENGINEERED_CATEGORICAL_COLS,
    },
}
TARGET_COL = "survived"
SEED = 42


def set_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_titanic() -> Tuple[pd.DataFrame, ...]:
    titanic = fetch_openml("titanic", version=1, as_frame=True)
    df = titanic.frame[
        [*BASE_CATEGORICAL_COLS, *BASE_NUMERIC_COLS, TARGET_COL]
    ].copy()
    df = df.dropna(subset=[TARGET_COL])
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    X = df.drop(TARGET_COL, axis=1)
    y = df[TARGET_COL]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=SEED, stratify=y_temp
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def _format_threshold(value: float) -> str:
    txt = f"{value:.2f}"
    return txt.rstrip("0").rstrip(".")


def _fill_splits(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_num_fill = X_train[numeric_cols].median()
    train_cat_fill = X_train[categorical_cols].mode().iloc[0]

    def _fill(df: pd.DataFrame) -> pd.DataFrame:
        filled = df.copy()
        filled[numeric_cols] = filled[numeric_cols].fillna(train_num_fill)
        for col in categorical_cols:
            filled[col] = filled[col].fillna(train_cat_fill[col])
        return filled

    return _fill(X_train), _fill(X_val), _fill(X_test)


def _binarize_numeric_median(df: pd.DataFrame, thresholds: Dict[str, float]) -> pd.DataFrame:
    data = {}
    for col, thr in thresholds.items():
        label = _format_threshold(thr)
        data[f"{col}_ge_{label}"] = df[col] >= thr
        data[f"{col}_lt_{label}"] = df[col] < thr
    return pd.DataFrame(data, index=df.index)


def _binarize_numeric_quantile(
    df: pd.DataFrame, quantiles: Dict[str, Tuple[float, float]]
) -> pd.DataFrame:
    data = {}
    labels = ["low", "mid", "high"]
    for col, (q1, q2) in quantiles.items():
        if np.isclose(q1, q2):
            # Fallback to median split when quantiles collapse
            median = q1
            col_data = _binarize_numeric_median(df[[col]], {col: median})
            for feature in col_data.columns:
                data[feature] = col_data[feature]
            continue
        bins = [-np.inf, q1, q2, np.inf]
        binned = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True)
        for label in labels:
            data[f"{col}_{label}"] = (binned == label)
    return pd.DataFrame(data, index=df.index)


def _binarize_numeric_kbins(
    df: pd.DataFrame, kbins_edges: Dict[str, Tuple[float, float, float]]
) -> pd.DataFrame:
    labels = ["bin0", "bin1", "bin2", "bin3"]
    data = {}
    for col, edges in kbins_edges.items():
        if edges is None:
            median = df[col].median()
            label = _format_threshold(median)
            data[f"{col}_ge_{label}"] = df[col] >= median
            data[f"{col}_lt_{label}"] = df[col] < median
            continue
        q1, q2, q3 = edges
        bins = [-np.inf, q1, q2, q3, np.inf]
        binned = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True)
        for label in labels:
            data[f"{col}_{label}"] = (binned == label)
    return pd.DataFrame(data, index=df.index)


def _binarize_categorical(df: pd.DataFrame, unique_values: Dict[str, Iterable]) -> pd.DataFrame:
    data = {}
    for col, values in unique_values.items():
        for val in values:
            data[f"{col}_is_{val}"] = (df[col] == val)
    return pd.DataFrame(data, index=df.index)


def _add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    engineered = df.copy()
    engineered["family_size"] = engineered["sibsp"] + engineered["parch"] + 1
    engineered["is_alone"] = (engineered["family_size"] == 1).astype(int)
    engineered["is_child"] = (engineered["age"] < 16).astype(int)
    # Avoid division by zero
    denom = engineered["family_size"].replace(0, 1)
    engineered["fare_per_person"] = engineered["fare"] / denom
    return engineered


def build_boolean_tables(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    scaling: str = "median",
    feature_strategy: str = "basic",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if feature_strategy not in FEATURE_CONFIGS:
        raise ValueError(f"Unknown feature strategy: {feature_strategy}")

    numeric_base = BASE_NUMERIC_COLS
    categorical_base = BASE_CATEGORICAL_COLS

    X_train_filled, X_val_filled, X_test_filled = _fill_splits(
        X_train, X_val, X_test, numeric_base, categorical_base
    )

    if feature_strategy == "engineered":
        X_train_filled = _add_engineered_features(X_train_filled)
        X_val_filled = _add_engineered_features(X_val_filled)
        X_test_filled = _add_engineered_features(X_test_filled)

    numeric_cols = FEATURE_CONFIGS[feature_strategy]["numeric"]
    categorical_cols = FEATURE_CONFIGS[feature_strategy]["categorical"]

    if scaling == "median":
        numeric_thresholds = {
            col: X_train_filled[col].median() for col in numeric_cols
        }
        train_numeric = _binarize_numeric_median(
            X_train_filled[numeric_cols], numeric_thresholds
        )
        val_numeric = _binarize_numeric_median(
            X_val_filled[numeric_cols], numeric_thresholds
        )
        test_numeric = _binarize_numeric_median(
            X_test_filled[numeric_cols], numeric_thresholds
        )
    elif scaling == "quantile":
        numeric_quantiles = {
            col: tuple(X_train_filled[col].quantile([0.33, 0.66]).values)
            for col in numeric_cols
        }
        train_numeric = _binarize_numeric_quantile(
            X_train_filled[numeric_cols], numeric_quantiles
        )
        val_numeric = _binarize_numeric_quantile(
            X_val_filled[numeric_cols], numeric_quantiles
        )
        test_numeric = _binarize_numeric_quantile(
            X_test_filled[numeric_cols], numeric_quantiles
        )
    elif scaling == "kbins":
        kbins_edges = {}
        for col in numeric_cols:
            q_values = X_train_filled[col].quantile([0.25, 0.5, 0.75]).values
            q_unique = np.unique(q_values)
            if len(q_unique) < 3:
                kbins_edges[col] = None
            else:
                kbins_edges[col] = (q_values[0], q_values[1], q_values[2])
        train_numeric = _binarize_numeric_kbins(
            X_train_filled[numeric_cols], kbins_edges
        )
        val_numeric = _binarize_numeric_kbins(X_val_filled[numeric_cols], kbins_edges)
        test_numeric = _binarize_numeric_kbins(
            X_test_filled[numeric_cols], kbins_edges
        )
    else:
        raise ValueError(f"Unknown scaling strategy: {scaling}")

    categorical_values = {
        col: sorted(X_train_filled[col].unique()) for col in categorical_cols
    }
    train_categorical = _binarize_categorical(
        X_train_filled[categorical_cols], categorical_values
    )
    val_categorical = _binarize_categorical(
        X_val_filled[categorical_cols], categorical_values
    )
    test_categorical = _binarize_categorical(
        X_test_filled[categorical_cols], categorical_values
    )

    X_train_ctx = pd.concat([train_numeric, train_categorical], axis=1).astype(bool)
    X_val_ctx = pd.concat([val_numeric, val_categorical], axis=1).astype(bool)
    X_test_ctx = pd.concat([test_numeric, test_categorical], axis=1).astype(bool)

    for df in [X_train_ctx, X_val_ctx, X_test_ctx]:
        df.index = df.index.astype(str)

    return X_train_ctx, X_val_ctx, X_test_ctx


def prepare_targets(
    y_train: pd.Series,
    y_val: pd.Series,
    y_test: pd.Series,
) -> Tuple[pd.Series, pd.Series, pd.Series]:
    def _prep(series: pd.Series) -> pd.Series:
        prepared = series.astype(bool)
        prepared.index = prepared.index.astype(str)
        return prepared

    return _prep(y_train), _prep(y_val), _prep(y_test)


def make_formal_context(
    X_ctx: pd.DataFrame,
    y_ctx: pd.Series | None = None,
) -> FormalContext:
    if y_ctx is None:
        return FormalContext.from_pandas(X_ctx)

    y_ordered = y_ctx.loc[X_ctx.index].astype(int)
    return FormalContext(
        data=X_ctx.values.tolist(),
        object_names=list(X_ctx.index),
        attribute_names=list(X_ctx.columns),
        target=y_ordered.tolist(),
    )


def evaluate_network(
    network: nl.ConceptNetwork,
    splits: Dict[str, Tuple[pd.DataFrame, pd.Series]],
) -> Dict[str, Dict[str, float]]:
    metrics = {}
    for split_name, (X_split, y_split) in splits.items():
        probs = network.predict_proba(X_split).detach().numpy()
        preds = probs.argmax(axis=1)
        y_true = y_split.astype(int).values
        acc = accuracy_score(y_true, preds)
        f1 = f1_score(y_true, preds)
        pos_probs = probs[:, 1] if probs.shape[1] > 1 else probs[:, 0]
        try:
            roc = roc_auc_score(y_true, pos_probs)
        except ValueError:
            roc = float("nan")
        metrics[split_name] = {"accuracy": acc, "f1": f1, "roc_auc": roc}
    return metrics


def score_concepts(lattice: ConceptLattice, y_vector: np.ndarray) -> None:
    from sklearn.metrics import f1_score as skl_f1_score

    n_objects = len(y_vector)
    for concept in lattice:
        y_preds = np.zeros(n_objects)
        y_preds[list(concept.extent_i)] = 1
        concept.measures["f1_score"] = skl_f1_score(y_vector, y_preds)
        concept.measures["support"] = len(concept.extent_i) / n_objects
        concept.measures["intent_size"] = len(concept.intent)


def select_best_concepts(
    lattice: ConceptLattice,
    max_concepts: int,
    method: str,
    alpha: float,
    n_objects: int,
    beta: float = 0.3,
    gamma: float = 0.05,
) -> List[int]:
    scores = lattice.measures["f1_score"]
    sorted_indices = [int(i) for i in np.argsort(scores)[::-1]]
    intent_sizes = {idx: len(lattice[idx].intent) for idx in range(len(lattice))}
    all_objects = set(range(n_objects))

    def coverage_greedy(weight_fn):
        covered = set()
        best = []
        for concept_idx in sorted(sorted_indices, key=weight_fn, reverse=True):
            concept = lattice[concept_idx]
            new_objects = set(concept.extent_i) - covered
            if not new_objects:
                continue
            best.append(concept_idx)
            covered |= new_objects
            if covered == all_objects or len(best) >= max_concepts:
                break
        return best

    if method == "greedy_f1":
        return coverage_greedy(lambda idx: lattice[idx].measures["f1_score"])
    if method == "f1_support_mix":
        return coverage_greedy(
            lambda idx: alpha * lattice[idx].measures["f1_score"]
            + (1 - alpha) * lattice[idx].measures["support"]
        )
    if method == "penalized_mix":
        return coverage_greedy(
            lambda idx: alpha * lattice[idx].measures["f1_score"]
            + beta * lattice[idx].measures["support"]
            - gamma * lattice[idx].measures["intent_size"]
        )
    if method == "top_f1":
        return sorted_indices[:max_concepts]
    if method == "top_support":
        return sorted(
            range(len(lattice)),
            key=lambda idx: lattice[idx].measures["support"],
            reverse=True,
        )[:max_concepts]
    if method == "size_stratified":
        def bucket(size: int) -> int:
            if size <= 2:
                return 0
            if size <= 5:
                return 1
            if size <= 9:
                return 2
            return 3

        quotas = [
            max(1, int(max_concepts * 0.25)),
            max(1, int(max_concepts * 0.25)),
            max(1, int(max_concepts * 0.25)),
            max(1, max_concepts - 3 * max(1, int(max_concepts * 0.25))),
        ]
        bucket_counts = {i: 0 for i in range(4)}
        covered = set()
        best = []

        def try_add(idx: int) -> bool:
            nonlocal covered
            concept = lattice[idx]
            new_objects = set(concept.extent_i) - covered
            if not new_objects:
                return False
            best.append(idx)
            covered |= new_objects
            return True

        for concept_idx in sorted_indices:
            bucket_id = bucket(intent_sizes[concept_idx])
            if bucket_counts[bucket_id] >= quotas[bucket_id]:
                continue
            if try_add(concept_idx):
                bucket_counts[bucket_id] += 1
            if covered == all_objects or len(best) >= max_concepts:
                break

        if covered != all_objects or len(best) < max_concepts:
            for concept_idx in sorted_indices:
                if concept_idx in best:
                    continue
                if try_add(concept_idx):
                    if covered == all_objects or len(best) >= max_concepts:
                        break

        if covered != all_objects:
            raise AssertionError(
                f"Selected concepts (n={len(best)}) do not cover all train objects"
            )
        return best
    if method == "top_f1":
        return sorted_indices[:max_concepts]
    raise ValueError(f"Unknown concept selection method: {method}")


@dataclass
class ExperimentConfig:
    name: str
    algo: str = "CbO"
    scaling: str = "median"
    feature_strategy: str = "basic"
    selection: str = "greedy_f1"
    alpha: float = 0.7
    beta: float = 0.3
    gamma: float = 0.05
    max_concepts: int = 30
    nonlinearity: str = "sigmoid"
    n_epochs: int = 2000
    nn_variant: str = "baseline"
    dropout_p: float = 0.0
    add_dense_head: bool = False
    arch_config: Dict[str, Any] = field(default_factory=dict)


def run_experiment(
    cfg: ExperimentConfig,
    base_data: Tuple[pd.DataFrame, ...],
) -> Dict[str, Dict[str, float]]:
    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = [data.copy() for data in base_data]

    X_train_ctx, X_val_ctx, X_test_ctx = build_boolean_tables(
        X_train, X_val, X_test, scaling=cfg.scaling, feature_strategy=cfg.feature_strategy
    )
    y_train_ctx, y_val_ctx, y_test_ctx = prepare_targets(
        y_train, y_val, y_test
    )

    y_train_vector = y_train_ctx.loc[X_train_ctx.index].astype(int).values
    include_target = cfg.algo == "RandomForest"
    K_train = make_formal_context(X_train_ctx, y_train_ctx if include_target else None)
    lattice = ConceptLattice.from_context(
        K_train, algo=cfg.algo, is_monotone=True
    )
    score_concepts(lattice, y_train_vector)
    best_concepts = select_best_concepts(
        lattice,
        max_concepts=cfg.max_concepts,
        method=cfg.selection,
        alpha=cfg.alpha,
        n_objects=len(y_train_vector),
        beta=getattr(cfg, "beta", 0.3),
        gamma=getattr(cfg, "gamma", 0.05),
    )
    if not best_concepts:
        raise RuntimeError("Concept selection returned an empty set.")

    nonlinearity = torch.nn.Sigmoid if cfg.nonlinearity == "sigmoid" else torch.nn.ReLU
    concept_kwargs = {}
    ConceptNetCls = nl.ConceptNetwork
    if cfg.nn_variant == "upgrade":
        ConceptNetCls = nlu.ConceptNetwork
        arch_cfg = dict(cfg.arch_config)
        if cfg.dropout_p > 0:
            arch_cfg.setdefault("dropout", cfg.dropout_p)
        if cfg.add_dense_head:
            arch_cfg.setdefault("dense_head", True)
        concept_kwargs["arch_config"] = arch_cfg
    cn = ConceptNetCls.from_lattice(
        lattice,
        best_concepts,
        tuple(sorted(set(y_train_ctx))),
        **concept_kwargs,
    )
    cn.fit(
        X_train_ctx,
        y_train_ctx,
        n_epochs=cfg.n_epochs,
        nonlinearity=nonlinearity,
    )
    splits = {
        "Train": (X_train_ctx, y_train_ctx),
        "Val": (X_val_ctx, y_val_ctx),
        "Test": (X_test_ctx, y_test_ctx),
    }
    return evaluate_network(cn, splits)


def main(selected: List[str] | None = None) -> None:
    set_seeds(SEED)
    base_data = load_titanic()

    experiments = [
        ExperimentConfig(name="baseline_cbo_median"),
        ExperimentConfig(name="algo_sofia", algo="Sofia"),
        ExperimentConfig(name="algo_randomforest", algo="RandomForest"),
        ExperimentConfig(name="scaling_quantile_sofia", algo="Sofia", scaling="quantile"),
        ExperimentConfig(
            name="selection_mix_quantile",
            algo="Sofia",
            scaling="quantile",
            selection="f1_support_mix",
            alpha=0.6,
        ),
        ExperimentConfig(
            name="selection_penalized",
            algo="Sofia",
            scaling="quantile",
            selection="penalized_mix",
            alpha=0.6,
            beta=0.25,
            gamma=0.08,
            max_concepts=35,
        ),
        ExperimentConfig(
            name="selection_topf1",
            algo="Sofia",
            scaling="quantile",
            selection="top_f1",
            max_concepts=35,
        ),
        ExperimentConfig(
            name="selection_topsupport",
            algo="Sofia",
            scaling="quantile",
            selection="top_support",
            max_concepts=35,
        ),
        ExperimentConfig(
            name="selection_size_stratified",
            algo="Sofia",
            scaling="quantile",
            selection="size_stratified",
            max_concepts=40,
        ),
        ExperimentConfig(
            name="relu_architecture",
            algo="Sofia",
            scaling="quantile",
            selection="f1_support_mix",
            alpha=0.6,
            nonlinearity="relu",
        ),
        ExperimentConfig(
            name="feature_engineered",
            algo="Sofia",
            scaling="quantile",
            feature_strategy="engineered",
            selection="f1_support_mix",
            alpha=0.6,
            max_concepts=40,
        ),
        ExperimentConfig(
            name="kbins_maxconcepts",
            algo="Sofia",
            scaling="kbins",
            feature_strategy="engineered",
            selection="f1_support_mix",
            alpha=0.55,
            max_concepts=60,
            n_epochs=4000,
            nonlinearity="relu",
        ),
        ExperimentConfig(
            name="upgrade_dropout",
            algo="Sofia",
            scaling="quantile",
            feature_strategy="engineered",
            selection="f1_support_mix",
            alpha=0.6,
            max_concepts=40,
            nn_variant="upgrade",
            arch_config={"layernorm": True, "dropout": 0.2},
        ),
        ExperimentConfig(
            name="upgrade_dense_head",
            algo="Sofia",
            scaling="quantile",
            feature_strategy="engineered",
            selection="f1_support_mix",
            alpha=0.6,
            max_concepts=40,
            nn_variant="upgrade",
            arch_config={
                "layernorm": True,
                "dropout": 0.1,
                "dense_head": {"hidden_dim": 16, "activation": "relu", "dropout": 0.1},
            },
        ),
        ExperimentConfig(
            name="upgrade_layernorm",
            algo="Sofia",
            scaling="quantile",
            feature_strategy="engineered",
            selection="f1_support_mix",
            alpha=0.6,
            max_concepts=40,
            nn_variant="upgrade",
            arch_config={"layernorm": True},
        ),
        ExperimentConfig(
            name="upgrade_dense_small",
            algo="Sofia",
            scaling="quantile",
            feature_strategy="engineered",
            selection="f1_support_mix",
            alpha=0.6,
            max_concepts=40,
            nn_variant="upgrade",
            arch_config={"dense_head": {"hidden_dim": 8, "activation": "relu"}},
        ),
    ]

    results_records = []
    for cfg in experiments:
        if selected and cfg.name not in selected:
            continue
        print(f"\n=== Running experiment: {cfg.name} ===")
        metrics = run_experiment(cfg, base_data)
        for split_name, split_metrics in metrics.items():
            acc = split_metrics["accuracy"]
            f1 = split_metrics["f1"]
            roc = split_metrics["roc_auc"]
            roc_str = f"{roc:.3f}" if not np.isnan(roc) else "nan"
            print(
                f"{split_name:<5} | accuracy={acc:.3f} "
                f"f1={f1:.3f} roc_auc={roc_str}"
            )
            results_records.append(
                {
                    "experiment": cfg.name,
                    "split": split_name,
                    **split_metrics,
                }
            )

    results_df = pd.DataFrame(results_records)
    if not results_df.empty:
        print("\nSummary (Test split):")
        summary = (
            results_df[results_df["split"] == "Test"]
            .drop(columns=["split"])
            .round(4)
            .reset_index(drop=True)
        )
        print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Neural FCA baseline improvement experiments."
    )
    parser.add_argument(
        "--only",
        nargs="*",
        help="Optional list of experiment names to run (default: all)",
    )
    args = parser.parse_args()
    main(selected=args.only)

