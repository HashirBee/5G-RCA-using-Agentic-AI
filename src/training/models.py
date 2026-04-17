from __future__ import annotations

from dataclasses import dataclass

from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


@dataclass(slots=True)
class ModelSpec:
    name: str
    estimator: Pipeline
    use_balanced_sample_weight: bool = False
    supports_feature_importance: bool = False
    tuning_distributions: dict[str, list[object]] | None = None


def build_model_specs(random_state: int) -> list[ModelSpec]:
    return [
        ModelSpec(
            name="random_forest",
            estimator=Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=400,
                            max_depth=None,
                            min_samples_leaf=1,
                            class_weight="balanced_subsample",
                            n_jobs=-1,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            supports_feature_importance=True,
            tuning_distributions={
                "model__n_estimators": [200, 400, 600, 800],
                "model__max_depth": [None, 8, 12, 20, 30],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4, 8],
                "model__max_features": ["sqrt", "log2", 0.5, 0.8],
            },
        ),
        ModelSpec(
            name="extra_trees",
            estimator=Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        ExtraTreesClassifier(
                            n_estimators=500,
                            max_depth=None,
                            min_samples_leaf=1,
                            class_weight="balanced",
                            n_jobs=-1,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            supports_feature_importance=True,
            tuning_distributions={
                "model__n_estimators": [300, 500, 700, 900],
                "model__max_depth": [None, 8, 12, 20, 30],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4, 8],
                "model__max_features": ["sqrt", "log2", 0.5, 0.8],
            },
        ),
        ModelSpec(
            name="hist_gradient_boosting",
            estimator=Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        HistGradientBoostingClassifier(
                            learning_rate=0.05,
                            max_depth=8,
                            max_iter=300,
                            min_samples_leaf=20,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            use_balanced_sample_weight=True,
            tuning_distributions={
                "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
                "model__max_iter": [200, 300, 500],
                "model__max_depth": [None, 6, 8, 12],
                "model__min_samples_leaf": [10, 20, 40],
                "model__l2_regularization": [0.0, 0.01, 0.1, 1.0],
                "model__max_leaf_nodes": [15, 31, 63],
            },
        ),
        ModelSpec(
            name="rbf_svc",
            estimator=Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "model",
                        SVC(
                            kernel="rbf",
                            C=3.0,
                            gamma="scale",
                            class_weight="balanced",
                            probability=True,
                            random_state=random_state,
                        ),
                    ),
                ]
            ),
            tuning_distributions={
                "model__C": [0.5, 1.0, 3.0, 10.0, 30.0],
                "model__gamma": ["scale", 0.01, 0.03, 0.1, 0.3, 1.0],
            },
        ),
    ]
