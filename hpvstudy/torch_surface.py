"""Reproduce the frozen polynomial fit with an independent PyTorch solver."""

import json

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import FIELDS, load_endpoints
from .inference import RESULTS, build_features
from .torch_trial import ScenarioDataset


class PolynomialOnset(nn.Module):
    """Predict cumulative onset from the same monomials used in the ONNX graph."""

    def __init__(self, count: int) -> None:
        super().__init__()
        self.head = nn.Linear(count, 1, dtype=torch.float64)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Map a batch of engineered features to cumulative onset."""
        return self.head(features).flatten()


class PolynomialDataset(ScenarioDataset):
    """Use double precision for the independent least-squares conformance test."""

    def __init__(self, degree: int) -> None:
        super().__init__("train")
        self.inputs = torch.from_numpy(build_features(self.frame[FIELDS].to_numpy(), degree))
        self.targets = torch.from_numpy(self.frame.cancer.to_numpy())


def verify_surface() -> None:
    """Fit on training data alone, then compare all outputs with the frozen fit."""
    fit = json.loads((RESULTS / "fit.json").read_text())
    dataset = PolynomialDataset(fit["degree"])
    features, target = next(iter(DataLoader(dataset, batch_size=len(dataset), shuffle=False)))
    design = torch.cat((features, torch.ones_like(features[:, :1])), dim=1)
    solution = torch.linalg.lstsq(design, target, driver="gelsd").solution
    model = PolynomialOnset(features.shape[1])
    with torch.no_grad():
        model.head.weight.copy_(solution[:-1].unsqueeze(0))
        model.head.bias.copy_(solution[-1:])
        inputs = load_endpoints()[FIELDS].to_numpy()
        expanded = build_features(inputs, fit["degree"])
        estimate = model(torch.from_numpy(expanded)).numpy()
    reference = expanded @ fit["coefficients"] + fit["intercept"]
    np.testing.assert_allclose(estimate, reference, atol=1e-10, rtol=0)
    record = {"rows": len(estimate), "maximum_difference": float(abs(estimate - reference).max())}
    (RESULTS / "torch_surface.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    verify_surface()
