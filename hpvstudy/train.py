"""Train transparent response surfaces and neural challengers on fixed splits."""

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neural_network import MLPRegressor

from .data import FIELDS, compare_extremes, load_endpoints
from .inference import CONFIG, RESULTS, build_features, check_output, normalize_inputs


def score(actual: np.ndarray, estimate: np.ndarray) -> dict[str, float]:
    """Report average, quadratic and worst error in simulation units."""
    check_output(estimate)
    return {
        "mae": float(mean_absolute_error(actual, estimate)),
        "mse": float(mean_squared_error(actual, estimate)),
        "worst": float(abs(actual - estimate).max()),
    }


def tune_network(train: pd.DataFrame, valid: pd.DataFrame) -> pd.DataFrame:
    """Vary learning rate first and then width, using three matched seeds."""
    features = normalize_inputs(train[FIELDS].to_numpy())
    target = train.cancer.to_numpy()
    validation = normalize_inputs(valid[FIELDS].to_numpy())
    rows = []
    rate = CONFIG["learning_rates"][0]
    for stage in ("learning_rates", "widths"):
        for candidate in CONFIG[stage]:
            width = 8 if stage == "learning_rates" else candidate
            step = candidate if stage == "learning_rates" else rate
            for seed in range(CONFIG["seed"], CONFIG["seed"] + 3):
                model = MLPRegressor(
                    hidden_layer_sizes=(width,),
                    activation="tanh",
                    learning_rate_init=step,
                    random_state=seed,
                    max_iter=CONFIG["epochs"],
                    batch_size=len(train),
                )
                model.fit(features, (target - target.mean()) / target.std())
                prediction = model.predict(validation) * target.std() + target.mean()
                contrast = compare_extremes(valid.assign(prediction=prediction), "prediction")
                rows.append(
                    dict(
                        stage=stage,
                        width=width,
                        learning_rate=step,
                        seed=seed,
                        epochs=model.n_iter_,
                        loss=model.loss_,
                        mean_contrast=contrast.delta.mean(),
                        **score(valid.cancer.to_numpy(), prediction),
                    )
                )
        if stage == "learning_rates":
            rate = pd.DataFrame(rows).groupby("learning_rate").mae.mean().idxmin()
    return pd.DataFrame(rows)


def train() -> None:
    """Select the simplest near-best polynomial on validation, then freeze it."""
    frame = load_endpoints()
    train_rows = frame.loc[frame.split == "train"]
    valid = frame.loc[frame.split == "validation"]
    target = train_rows.cancer.to_numpy()
    validation = valid.cancer.to_numpy()
    trials: list[dict[str, Any]] = []
    fits = {}
    for degree in range(1, 5):
        features = build_features(train_rows[FIELDS].to_numpy(), degree)
        model = LinearRegression().fit(features, target)
        estimate = model.predict(build_features(valid[FIELDS].to_numpy(), degree))
        contrasts = compare_extremes(valid.assign(prediction=estimate), "prediction")
        trials.append(
            dict(
                degree=degree,
                train_mse=mean_squared_error(target, model.predict(features)),
                min_delta=contrasts.delta.min(),
                max_delta=contrasts.delta.max(),
                **score(validation, estimate),
            )
        )
        fits[degree] = model
    table = pd.DataFrame(trials)
    table.to_csv(RESULTS / "surfaces.csv", index=False)
    tune_network(train_rows, valid).to_csv(RESULTS / "neural.csv", index=False)
    selected = int(table.loc[table.mae <= table.mae.min() + 0.00001, "degree"].min())
    chosen = fits[selected]
    fit = {
        "degree": selected,
        "coefficients": chosen.coef_.tolist(),
        "intercept": float(chosen.intercept_),
        "constant": float(target.mean()),
    }
    (RESULTS / "fit.json").write_text(json.dumps(fit, indent=2))


if __name__ == "__main__":
    train()
