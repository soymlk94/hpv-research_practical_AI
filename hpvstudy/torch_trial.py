"""Reproduce a CPU PyTorch challenger without consuming the test set."""

import json
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .data import FIELDS, compare_extremes, load_endpoints
from .inference import CONFIG, RESULTS, normalize_inputs
from .train import score


class ScenarioDataset(Dataset):
    """Load archived PDE endpoints into pairs of model inputs and targets."""

    def __init__(self, split: str) -> None:
        archive = load_endpoints()
        self.frame = archive.loc[archive.split == split]
        features = normalize_inputs(self.frame[FIELDS].to_numpy())
        self.inputs = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(self.frame.cancer.to_numpy(), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.inputs[index], self.targets[index]


class OnsetNet(nn.Module):
    """Fit a smooth two-input response surface in normalized coordinates."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(2, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return onset in units of initial population."""
        return 0.39 + 0.01 * self.layers(inputs).flatten()


def fit_trial(
    training: ScenarioDataset, validation: ScenarioDataset, width: int, rate: float, seed: int
) -> tuple[OnsetNet, dict[str, Any]]:
    """Fit full batches with Adam and measure the matched validation contrast."""
    torch.manual_seed(seed)
    model = OnsetNet(width)
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    batches = DataLoader(training, batch_size=len(training), shuffle=True)
    for _ in range(CONFIG["epochs"]):
        for inputs, targets in batches:
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(inputs), targets)
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        prediction = model.eval()(validation.inputs).numpy()
    contrasts = compare_extremes(validation.frame.assign(estimate=prediction), "estimate")
    return model, dict(
        width=width,
        learning_rate=rate,
        seed=seed,
        loss=loss.item(),
        mean_contrast=contrasts.delta.mean(),
        **score(validation.targets.numpy(), prediction),
    )


def main() -> None:
    """Tune one parameter at a time and verify ONNX parity on validation."""
    import onnxruntime as runtime

    training = ScenarioDataset("train")
    validation = ScenarioDataset("validation")
    records: list[dict[str, Any]] = []
    best_rate = 0.005
    models: dict[tuple[int, float, int], OnsetNet] = {}
    for stage in ("learning_rates", "widths"):
        for candidate in CONFIG[stage]:
            rate = candidate if stage == "learning_rates" else best_rate
            width = 8 if stage == "learning_rates" else candidate
            for seed in range(CONFIG["seed"], CONFIG["seed"] + 3):
                model, metrics = fit_trial(training, validation, width, rate, seed)
                records.append(dict(stage=stage, **metrics))
                models[width, rate, seed] = model
        trials = pd.DataFrame(records)
        if stage == "learning_rates":
            best_rate = float(trials.groupby("learning_rate").mae.mean().idxmin())
    trials.to_csv(RESULTS / "torch_trials.csv", index=False)
    width = int(trials.loc[trials.stage == "widths"].groupby("width").mae.mean().idxmin())
    chosen = models[width, best_rate, CONFIG["seed"]]
    filename = str(RESULTS / "challenger.onnx")
    torch.onnx.export(
        chosen,
        (validation.inputs,),
        filename,
        input_names=["scaled"],
        opset_version=17,
        dynamic_axes={"scaled": {0: "batch"}},
    )
    session = runtime.InferenceSession(filename, providers=["CPUExecutionProvider"])
    estimate = session.run(None, {"scaled": validation.inputs.numpy()})[0]
    reference = chosen(validation.inputs).detach().numpy()
    np.testing.assert_allclose(estimate, reference, atol=1e-6, rtol=0)
    record = {"maximum_difference": float(abs(estimate - reference).max())}
    (RESULTS / "challenger_check.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
