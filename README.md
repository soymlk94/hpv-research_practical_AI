# One HPV Dose Earlier or Two Later?
## Machine Learning Surrogate Modeling of HPV Dynamics and Long-Term Cancer Progression

**Author:** Zion Harris  
**GitHub:** [@soymlk94](https://github.com/soymlk94)  
**Institution:** Rutgers University–Camden  
**Program:** Computational and Integrative Biology  
**Course:** Practical AI, Fall 2026  
**Project:** Option 2 — Individual Research

## 1. Purpose

This project investigates the relationship between human papillomavirus (HPV) vaccination timing, vaccine dosage and long-term disease progression through the integration of mathematical modeling and machine learning.

The research builds upon my master's thesis in Computational and Integrative Biology at Rutgers University–Camden, which developed a mathematical framework for investigating HPV transmission, disease progression and vaccination strategies.

The primary research question is whether receiving one HPV vaccine dose at an earlier age could result in fewer modeled cancer onsets over a 40-year period than receiving two doses at a later age.

A secondary objective is to evaluate whether machine learning surrogate models can accurately approximate selected outputs of an age-structured partial differential equation (PDE) model while preserving relationships between vaccination strategies and biological parameters.

The project combines mechanistic mathematical modeling, supervised machine learning, sensitivity analysis, model explainability and computational validation.

### Research Objectives

- Investigate the relationship between vaccination age, dosage and cumulative cancer onset.
- Evaluate the sensitivity of modeled outcomes to biological clearance and disease progression parameters.
- Develop machine learning surrogate models capable of approximating mathematical simulation outputs.
- Evaluate whether surrogate models preserve vaccination strategy rankings under previously unseen clearance assumptions.
- Assess predictive accuracy, model complexity, robustness and interpretability.

### Mathematical Modeling Framework

The mathematical model incorporates six vaccination cohorts.

| Cohort | Vaccination history |
|---|---|
| 1 | One dose before age 12 |
| 2 | One dose at age 12 or older |
| 3 | Two doses before age 12 |
| 4 | Two doses between ages 12 and 17 |
| 5 | Two doses between ages 18 and 26 |
| 6 | Unvaccinated |

The framework represents disease progression along a continuous severity coordinate and incorporates age-dependent infection pressure, viral clearance, vaccination transfers, demographic turnover, natural mortality and Weibull-based disease redistribution.

The underlying numerical solver is available through the [PLabCOVIDModeling research repository](https://github.com/RyanJ119/PLabCOVIDModeling/tree/dc1cee58f8949485f663a231f11daade9c101b49/HPV/model_comparison).

### Experimental Design

The project contains two complementary computational investigations.

#### Vaccination Timing and Disease Progression

Ten 40-year simulations were conducted to compare four vaccination strategies and a reference scenario under two biological parameter configurations.

- One dose at ages 9–11.
- Two doses at ages 9–11.
- Two doses at ages 12–17.
- Two doses at ages 18–26.
- No new vaccination enrollment.

The comparison maintains equal annual enrollment across active vaccination strategies. Additional simulations use matched clearance coefficients and Weibull shape parameters to investigate the sensitivity of the findings to biological assumptions.

#### Machine Learning Surrogate Modeling

A separate simulation dataset was generated to investigate early vaccination pathways under varying clearance coefficients and vaccination transfer rates.

| Dataset partition | Simulation scenarios |
|---|---:|
| Training | 40 |
| Validation | 10 |
| Testing | 15 |
| Total | 65 |

Each simulation contains 41 annual observations, including the initial state, producing 2,665 annual observations.

The machine learning models use the 65 year-40 endpoints. Entire clearance settings are assigned to separate partitions to prevent data leakage.

Four additional simulations were conducted for targeted robustness testing, and two simulations were conducted for mathematical symmetry testing.

### Machine Learning Methods

The following approaches were evaluated.

- Constant prediction baseline
- Linear interpolation
- Linear regression
- Polynomial regression of degrees two through four
- Scikit-learn multilayer perceptron regression
- PyTorch feedforward neural networks

Neural network hyperparameters were evaluated using three learning rates, three hidden-layer widths and three random seeds. Learning rates were tuned before model capacity.

Model selection was based on validation performance, with mean absolute error (MAE) serving as the primary selection metric.

### Research Results

#### Mathematical Simulation Results

The following results represent cumulative modeled cancer onset after 40 years using the original biological parameter configuration.

| Vaccination strategy | Cumulative cancer onset |
|---|---:|
| One dose at ages 9–11 | 0.559493 |
| Two doses at ages 9–11 | 0.567119 |
| Two doses at ages 12–17 | 0.575853 |
| Two doses at ages 18–26 | 0.600369 |
| No new vaccination enrollment | 0.611352 |

Values are expressed in initial-population units.

Under the original parameterization, earlier one-dose vaccination produced the lowest cumulative cancer onset. Matching biological parameters across vaccinated cohorts substantially reduced the differences between strategies.

These results demonstrate the importance of investigating biological parameter assumptions and evaluating multiple time horizons when interpreting mathematical simulations.

#### Machine Learning Validation Results

| Model | Validation MAE |
|---|---:|
| Fourth-degree polynomial regression | 0.00003938 |
| PyTorch neural network | 0.00007275 |
| Linear interpolation | 0.00008627 |
| Scikit-learn neural network | 0.00016584 |

The neural network results represent mean validation MAE across three random seeds for the selected configurations.

The best-performing PyTorch configuration used eight hidden neurons, a learning rate of 0.015, a hyperbolic tangent activation function and the Adam optimizer.

#### Final Test Results

| Model | Test MAE | Maximum absolute error | Correct paired comparisons |
|---|---:|---:|---:|
| Constant baseline | 0.00160992 | 0.00558599 | 0/3 |
| Linear interpolation | 0.00008910 | 0.00012407 | 3/3 |
| Fourth-degree polynomial regression | 0.00007895 | 0.00012997 | 3/3 |

The fourth-degree polynomial surrogate achieved the lowest test MAE, reducing average absolute prediction error by approximately 11.4% relative to linear interpolation.

All three held-out comparisons shared the same direction. Additional robustness experiments evaluated a reversal and a near-tie scenario separately.

### Project Verification

The complete project verification suite passed on December 21, 2026.

| Verification component | Result |
|---|---|
| Ruff code quality | Passed |
| mypy static type checking | Passed |
| PyTorch polynomial replication | Passed |
| PyTorch neural network training | Passed |
| Neural network ONNX verification | Passed |
| Unit testing | 15 of 15 passed |
| Jupyter notebook execution | Passed |

The independent PyTorch polynomial implementation reproduced all 65 original predictions with a maximum absolute difference of approximately 6.66 × 10⁻¹⁶.

The exported neural network produced a maximum absolute difference of 0.0 compared with its PyTorch implementation on the validation dataset.

## 2. Usage Instructions

### Repository Structure

```text
HPV-Research/
├── .github/
│   └── workflows/
├── data/
│   └── annual.csv
├── hpvstudy/
│   ├── __init__.py
│   ├── control.py
│   ├── data.py
│   ├── evaluate.py
│   ├── export.py
│   ├── generate.py
│   ├── inference.py
│   ├── plots.py
│   ├── report.py
│   ├── stress.py
│   ├── timing.py
│   ├── timing_report.py
│   ├── torch_surface.py
│   ├── torch_trial.py
│   └── train.py
├── notebooks/
│   └── HPV.ipynb
├── results/
├── tests/
├── .gitignore
├── AUTHOR_REVIEW.md
├── check_local.sh
├── config.json
├── DATA_CARD.md
├── LICENSE
├── MODEL_CARD.md
├── pyproject.toml
├── README.md
├── upstream.json
├── uv.lock
└── verify_project.py
```

### Clone the Repository

Copy the repository's HTTPS clone URL from GitHub and assign it to the repository URL variable.

```bash
REPO_URL="https://github.com/soymlk94/hpv-research_practical_AI.git"
git clone "$REPO_URL" HPV-Research
cd HPV-Research
```

### Software Requirements

The project was developed and verified using the following environment.

| Software | Version |
|---|---|
| Python | 3.12.16 |
| NumPy | 1.26.4 |
| Pandas | 2.2.3 |
| SciPy | 1.17.0 |
| Scikit-learn | 1.8.0 |
| Matplotlib | 3.10.8 |
| PyTorch | 2.2.2 |
| ONNX | 1.17.0 |
| ONNX Runtime | 1.21.0 |
| Ruff | 0.17.8 |
| mypy | 2.5.0 |

The development environment used macOS Ventura 13.7.8 on an Intel Core i5 processor.

### Install Dependencies

The recommended installation method uses uv.

```bash
uv sync --locked --extra dev
```

Activate the virtual environment.

```bash
source .venv/bin/activate
```

Alternatively, install the project using Python 3.12 and pip.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

### View the Research Notebook

The primary project report is available in the following notebook.

[HPV Research Notebook](notebooks/HPV.ipynb)

The notebook contains saved execution outputs, numerical results and visualizations. Reviewing the results does not require regenerating the simulation dataset or retraining the models.

To launch the notebook locally:

```bash
jupyter lab notebooks/HPV.ipynb
```

### Run the Complete Verification Suite

```bash
python verify_project.py
```

This command performs code quality checks, static type checking, PyTorch model verification, neural network training, ONNX validation, unit testing and notebook execution.

The verification script generates the following files.

- `results/checks.txt`
- `results/HPV_checked.ipynb`
- `results/torch_surface.json`
- `results/torch_trials.csv`
- `results/challenger.onnx`
- `results/challenger_check.json`

### Train and Evaluate Models

```bash
python -m hpvstudy.train
python -m hpvstudy.export
python -m hpvstudy.evaluate
```

Run the PyTorch experiments separately.

```bash
python -m hpvstudy.torch_surface
python -m hpvstudy.torch_trial
```

### Run Model Inference

```python
import numpy as np
from hpvstudy.inference import predict

scenarios = np.array([
    [0.05, 0.02],
    [0.05, 0.08]
])

predictions = predict(scenarios)

print(predictions)
```

The first input represents the early vaccination clearance coefficient difference per year. The second input represents the annual early one-dose vaccination transfer rate.

### Run Unit Tests

```bash
python -m unittest discover -s tests -v
```

### Run Code Quality Checks

```bash
ruff check hpvstudy tests notebooks verify_project.py
mypy hpvstudy tests verify_project.py
```

### Regenerate Mathematical Simulations

The archived numerical results are included in this repository. Regeneration requires access to the original mathematical modeling implementation.

```bash
git clone https://github.com/RyanJ119/PLabCOVIDModeling.git ../lab-model

git -C ../lab-model checkout dc1cee58f8949485f663a231f11daade9c101b49

python -m hpvstudy.generate ../lab-model/HPV/model_comparison --workers 2

python -m hpvstudy.control ../lab-model/HPV/model_comparison

python -m hpvstudy.stress ../lab-model/HPV/model_comparison

python -m hpvstudy.timing ../lab-model/HPV/model_comparison --workers 2

python -m hpvstudy.timing_report
```

Use an empty `data/runs` directory when changing simulation parameters to prevent reuse of previously generated scenarios.

## 3. Known Issues

The mathematical model currently uses illustrative biological parameters and requires empirical calibration before clinical or public health applications.

The machine learning surrogate is limited to early vaccination pathways and the parameter ranges represented within the training dataset.

Additional limitations include:

- Limited training dataset size.
- Three independent held-out clearance settings.
- Simplified representation of vaccine-induced protection.
- Potential sensitivity to numerical grid resolution.
- Limited demographic and geographic stratification.
- Absence of independently collected clinical validation data.
- Dependence on the external mathematical modeling repository for simulation regeneration.

Predictions outside the established parameter domain should be evaluated using the original mathematical solver.

## 4. Feature Roadmap

Future research and development will focus on:

- Empirical calibration using vaccination and cancer incidence data.
- Integration of New Jersey county-level demographic information.
- Sensitivity analysis of biological model parameters.
- Numerical convergence studies.
- Expansion of vaccination age and dosage strategies.
- Gaussian process regression and ensemble learning.
- Uncertainty quantification.
- Computational performance benchmarking.
- Investigation of geographic health disparities.
- Development of an age-aware machine learning surrogate.

## 5. Contributing

Researchers interested in mathematical epidemiology, computational biology and machine learning may propose improvements through GitHub issues.

Contributions should include:

- A clear description of the proposed modification.
- Documentation of the mathematical or computational justification.
- Relevant unit tests.
- Updated model and dataset documentation.
- Successful completion of all code quality and verification checks.

Changes to the underlying mathematical solver should be developed separately from modifications to the machine learning framework.

Contributions must comply with applicable academic integrity and research collaboration requirements.

## 6. License

The original Practical AI course repository includes the
[MIT License](LICENSE), copyright 2026 Practical AI Fall 2026.

The original license has been retained as provided in the course
repository.

The underlying HPV mathematical modeling implementation and
associated third-party research materials remain subject to their
respective ownership and licensing requirements.

Additional information regarding the research framework,
attribution and limitations is available in the
[Research Notice](RESEARCH_NOTICE.md).

## 7. Contact

**Zion Harris**  
PhD Student in Computational and Integrative Biology  
Rutgers University–Camden

**Email:** [zwh2@scarletmail.rutgers.edu](mailto:zwh2@scarletmail.rutgers.edu)

**GitHub:** [soymlk94](https://github.com/soymlk94)

## Additional Documentation

- [Model Card](MODEL_CARD.md)
- [Data Card](DATA_CARD.md)
- [Research Contributions and AI Attribution](AUTHOR_REVIEW.md)

## Acknowledgments

This project builds upon my graduate research in mathematical epidemiology and computational and integrative biology under the direction of Dr. Benedetto Piccoli.

The mathematical modeling implementation was obtained from the PLabCOVIDModeling research repository. OpenAI ChatGPT (Codex) assisted with experimental design, software development, computational analysis, visualization, interpretation and technical documentation. Additional details are provided in the research attribution documentation.
