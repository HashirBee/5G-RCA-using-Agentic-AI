from __future__ import annotations

import pandas as pd

from training.models import build_model_specs
from training.pipeline import _build_fit_kwargs, _select_top_model_specs


def test_select_top_model_specs_uses_eval_order() -> None:
    specs = {spec.name: spec for spec in build_model_specs(random_state=42)}
    baseline_frame = pd.DataFrame(
        [
            {"model_name": "hist_gradient_boosting", "eval_macro_f1": 0.95},
            {"model_name": "random_forest", "eval_macro_f1": 0.94},
            {"model_name": "extra_trees", "eval_macro_f1": 0.90},
        ]
    )

    selected = _select_top_model_specs(
        baseline_frame=baseline_frame,
        model_specs=specs,
        top_n=2,
    )

    assert [spec.name for spec in selected] == ["hist_gradient_boosting", "random_forest"]


def test_build_fit_kwargs_adds_balanced_sample_weights_only_when_required() -> None:
    specs = {spec.name: spec for spec in build_model_specs(random_state=42)}
    y_train = pd.Series(["a", "a", "b", "c", "c", "c"])

    weighted_fit_kwargs = _build_fit_kwargs(model_spec=specs["hist_gradient_boosting"], y_train=y_train)
    unweighted_fit_kwargs = _build_fit_kwargs(model_spec=specs["random_forest"], y_train=y_train)

    assert "model__sample_weight" in weighted_fit_kwargs
    assert len(weighted_fit_kwargs["model__sample_weight"]) == len(y_train)
    assert unweighted_fit_kwargs == {}
