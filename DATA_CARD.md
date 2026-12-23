# Data Card

## HPV Mathematical Simulation Dataset

| Dataset Information | Description |
|---|---|
| Dataset name | HPV Vaccination and Disease Progression Simulation Dataset |
| Student researcher | Zion Harris |
| Institution | Rutgers University–Camden |
| Program | Computational and Integrative Biology |
| Course | Practical AI, Fall 2026 |
| Dataset version | 1.0 |
| Dataset type | Synthetic mathematical simulation data |
| Development date | December 2026 |
| Primary file format | CSV |
| Learning paradigm | Supervised regression |
| Simulation duration | 40 years |
| Primary prediction target | Cumulative modeled cancer onset at year 40 |

## 1. Dataset Overview

This dataset was developed to investigate the relationship between human papillomavirus (HPV) vaccination timing, dose distribution, biological clearance and long-term disease progression.

The dataset originates from an age-structured partial differential equation (PDE) model that represents disease progression along a continuous severity coordinate. The mathematical framework incorporates vaccination history, demographic turnover, age-dependent clearance, natural mortality and movement toward or away from cancer onset.

The simulation outputs were generated to support the development and evaluation of machine learning surrogate models capable of approximating selected mathematical model predictions.

The dataset consists of mathematically generated observations and aggregate demographic inputs. It contains no individual patient records or personally identifiable health information.

## 2. Dataset Purpose

The primary purpose of the dataset is to support computational investigations of HPV-associated disease dynamics and evaluate the ability of machine learning models to approximate mechanistic mathematical simulations.

The dataset was developed to address the following research objectives.

- Investigate how vaccination age and dosage influence modeled disease progression.
- Evaluate the sensitivity of cumulative cancer onset to biological clearance assumptions.
- Investigate interactions between vaccination transfer rates and clearance coefficients.
- Train supervised machine learning models to approximate mathematical simulation outputs.
- Evaluate model generalization across previously unseen clearance settings.
- Investigate whether surrogate models preserve the relative ordering of vaccination strategies.
- Support future research involving mathematical epidemiology and computational biology.

## 3. Dataset Sources

### 3.1 Original Mathematical Research

The mathematical foundation of this dataset originates from my graduate research in Computational and Integrative Biology at Rutgers University–Camden.

My master's thesis developed a mathematical framework for investigating HPV transmission, vaccination strategies, disease progression and geographic disparities in HPV-associated cancer burden.

The vaccination cohorts, continuous disease-progression framework and biological assumptions concerning clearance provide the foundation for the computational experiments conducted in this project.

Harris, Z. (2026). *Systematically addressing HPV-induced cancers in high-risk populations through integrated epidemiological modeling in the state of New Jersey*. Master's thesis manuscript, Graduate Program in Computational and Integrative Biology, Rutgers University–Camden.

### 3.2 Mathematical Modeling Implementation

The numerical simulation data were generated using the time-scaled LAS implementation available through the PLabCOVIDModeling research repository.

[HPV Mathematical Modeling Repository](https://github.com/RyanJ119/PLabCOVIDModeling/tree/dc1cee58f8949485f663a231f11daade9c101b49/HPV/model_comparison)

The mathematical implementation includes:

- Age-structured population dynamics.
- Continuous disease progression.
- Vaccination cohort transitions.
- Age-dependent infection pressure.
- Cohort-specific clearance coefficients.
- Natural mortality and demographic turnover.
- Time-scaled Weibull redistribution.
- Cumulative cancer onset tracking.

The specific repository revision used to generate the simulation data was:

```text
dc1cee58f8949485f663a231f11daade9c101b49
```

Additional source file identifiers are documented in [upstream.json](upstream.json).

### 3.3 United States Census Bureau

The mathematical simulation framework incorporates United States Census Bureau population estimates to initialize the modeled population and represent demographic turnover.

The following demographic inputs were incorporated through the upstream mathematical implementation.

| Demographic Characteristic | Value |
|---|---|
| Population estimate vintage | 2025 |
| Population reference date | July 1, 2025 |
| Geographic coverage | United States |
| Population age range | 0–99 years |
| Sex representation | Both sexes |
| Represented population | 341,665,675 |
| Annual births | 3,620,461 |
| Initial normalized population | 1.0 |

Source datasets:

- U.S. Census Bureau. Vintage 2025.
  [Annual Estimates of the Resident Population by Single Year of Age and Sex](https://www2.census.gov/programs-surveys/popest/datasets/2020-2025/national/asrh/nc-est2025-agesex-res.csv).

- U.S. Census Bureau. Vintage 2025.
  [National Population Estimates and Components of Change](https://www2.census.gov/programs-surveys/popest/tables/2020-2025/national/asrh/nc-est2025-compn.xlsx).

The demographic preprocessing information was obtained from the upstream [Census source documentation](https://github.com/RyanJ119/PLabCOVIDModeling/blob/dc1cee58f8949485f663a231f11daade9c101b49/HPV/model_comparison/shared/census_data/sources.json).

The Census inputs provide demographic structure for the mathematical simulations. The biological parameters remain illustrative and require independent empirical calibration.

## 4. Dataset Authorship

Zion Harris developed the underlying graduate research framework and identified the primary research question concerning vaccination age, dosage and long-term HPV-associated disease progression.

The numerical implementation used to generate the mathematical simulation outputs was developed through the PLabCOVIDModeling research repository.

OpenAI ChatGPT (Codex) assisted with experimental design, simulation automation, dataset generation, data processing, software development, statistical analysis and technical documentation.

The resulting dataset was prepared specifically for the Fall 2026 Practical AI individual research project.

Additional information regarding research contributions and artificial intelligence assistance is available in [AUTHOR_REVIEW.md](AUTHOR_REVIEW.md).

## 5. Dataset Ownership and Licensing

The mathematical simulation dataset was generated as part of an academic research project associated with Rutgers University–Camden.

The underlying mathematical modeling implementation remains subject to the ownership and intellectual property requirements of its respective contributors and affiliated institutions.

The United States Census Bureau demographic inputs are publicly available government data sources.

No explicit open-source redistribution license was identified for the upstream mathematical modeling repository at the time of project development.

Ownership and redistribution permissions for derived simulation data should be confirmed with the appropriate research contributors and institutional representatives before public redistribution.

No additional redistribution rights are asserted through this project.

See the [LICENSE](LICENSE) file for additional information.

## 6. Dataset Composition

The project contains four complementary simulation experiments.

| Experiment | Number of Simulations | Purpose |
|---|---:|---|
| Primary machine learning dataset | 65 | Training, validation and testing |
| Targeted robustness experiments | 4 | Evaluation of ranking reversals and near-equivalent outcomes |
| Mathematical symmetry controls | 2 | Evaluation of matched biological assumptions |
| Vaccination timing experiments | 10 | Comparison of vaccination age and dosage strategies |
| **Total** | **81** | Combined computational investigation |

Each simulation represents a 40-year mathematical modeling experiment.

Only the 65 primary machine learning scenarios were used for model development and standard performance evaluation.

The additional 16 simulations were reserved for mathematical interpretation, sensitivity analysis and supplementary evaluation.

### Dataset Files

| File | Description |
|---|---|
| [annual.csv](data/annual.csv) | Annual observations from the primary 65 simulation scenarios |
| [predictions.csv](results/predictions.csv) | Actual and predicted year-40 simulation outcomes |
| [contrasts.csv](results/contrasts.csv) | Paired vaccination scenario comparisons |
| [timing.csv](results/timing.csv) | Vaccination age and dosage experiments |
| [stress.csv](results/stress.csv) | Targeted robustness evaluation |
| [control.csv](results/control.csv) | Mathematical symmetry control outcomes |
| [metrics.csv](results/metrics.csv) | Model evaluation metrics |
| [surfaces.csv](results/surfaces.csv) | Polynomial regression experiments |
| [neural.csv](results/neural.csv) | Scikit-learn neural network experiments |
| [torch_trials.csv](results/torch_trials.csv) | PyTorch hyperparameter experiments |

## 7. Mathematical Simulation Design

### 7.1 Vaccination Cohorts

The mathematical framework represents six vaccination cohorts.

| Group | Vaccination History |
|---|---|
| 1 | One dose before age 12 |
| 2 | One dose at age 12 or older |
| 3 | Two doses before age 12 |
| 4 | Two doses between ages 12 and 17 |
| 5 | Two doses between ages 18 and 26 |
| 6 | Unvaccinated |

Each vaccination cohort has associated biological clearance and disease redistribution parameters.

Vaccination transfers occur directly from the unvaccinated population into an eligible vaccination cohort. The current implementation does not explicitly represent the time between individual vaccine doses.

### 7.2 Simulation Configuration

| Parameter | Value |
|---|---:|
| Simulation duration | 40 years |
| Observation interval | 1 year |
| Maximum modeled age | 100 years |
| Age grid cells | 100 |
| Disease progression grid cells | 100 |
| Initial population | 1.0 |
| Initial unvaccinated proportion | 0.90 |
| Initial proportion per vaccinated cohort | 0.02 |
| Peak infection coefficient | 0.22 |
| Age of peak infection pressure | 27 years |
| Infection profile width | 20 years |
| Clearance age scale | 80 years |
| Treatment effort | 0.0 |
| Numerical safety factor | 0.8 |

The biological parameters and numerical settings are inherited from the mathematical modeling framework unless explicitly modified by the experimental design.

### 7.3 Disease Progression Coordinate

Disease progression is represented using a continuous variable

$$
x \in [0,1]
$$

where:

- $x = 0$ represents the healthy boundary.
- $0 < x < 1$ represents intermediate disease severity.
- $x = 1$ represents the cancer onset boundary.

The severity-weighted disease burden is represented by

$$
I(t) =
\sum_{k}
\int_0^A
\int_0^1
x u_k(a,x,t)
\,dx\,da.
$$

Here, $u_k(a,x,t)$ represents the population density associated with vaccination cohort $k$, age $a$, disease severity $x$ and time $t$.

Individuals reaching the cancer onset boundary leave the tracked population and contribute to cumulative cancer onset.

Consequently, the remaining disease burden and cumulative cancer onset represent distinct mathematical outcomes.

## 8. Primary Machine Learning Dataset

The primary machine learning dataset was generated by systematically varying early vaccination transfer hazards and clearance coefficient differences.

### 8.1 Experimental Parameters

| Parameter | Description |
|---|---|
| Clearance coefficient difference | 13 distinct experimental settings |
| Early one-dose transfer hazard | 5 distinct experimental settings |
| Combined early vaccination transfer hazard | 0.10 per year |
| Mean early clearance coefficient | 0.125 per year |
| Simulation scenarios | 65 |
| Annual observations per scenario | 41 |
| Total annual observations | 2,665 |

The experimental design produces a structured parameter grid containing

$$
13 \times 5 = 65
$$

distinct simulation scenarios.

### 8.2 Clearance Coefficient Variation

The clearance coefficient difference is represented by $g$.

The clearance coefficients for individuals receiving one or two doses before age 12 are defined as

$$
c_1 = 0.125 + \frac{g}{2}
$$

and

$$
c_3 = 0.125 - \frac{g}{2}.
$$

The mean clearance coefficient is held constant while the difference between the two vaccination groups varies.

The clearance difference ranges from -0.05 to 0.05 per year.

### 8.3 Vaccination Transfer Variation

The early one-dose vaccination transfer hazard takes the following values.

$$
h \in \{0.020, 0.035, 0.050, 0.065, 0.080\}
$$

The corresponding early two-dose vaccination transfer hazard is calculated as

$$
h_3 = 0.10-h.
$$

These quantities represent annual transfer hazards. They should not be interpreted as observed vaccination coverage percentages.

Maintaining a constant combined transfer hazard allows the investigation of how reallocating vaccination pathways influences modeled outcomes.

## 9. Data Dictionary

### Primary Dataset — `data/annual.csv`

| Variable | Data Type | Description | Units |
|---|---|---|---|
| `split` | String | Dataset partition | Categorical |
| `gap_per_year` | Float | Difference between early clearance coefficients | Per year |
| `rate_per_year` | Float | Early one-dose vaccination transfer hazard | Per year |
| `year` | Numeric | Elapsed simulation time | Years |
| `burden` | Float | Severity-weighted remaining disease burden | Initial-population units |
| `cancer` | Float | Cumulative population reaching cancer onset | Initial-population units |
| `mass_error` | Float | Absolute population accounting discrepancy | Initial-population units |
| `runtime_seconds` | Float | Computational runtime per simulation | Seconds |

### Machine Learning Input Features

Two input features were selected for supervised regression.

- `gap_per_year`
- `rate_per_year`

### Machine Learning Target

The prediction target is the value of `cancer` at simulation year 40.

### Excluded Features

The following variables were excluded from the machine learning input features.

- Simulation year
- Remaining disease burden
- Population accounting error
- Computational runtime
- Dataset partition
- Cumulative cancer onset at earlier time points

These exclusions prevent the model from relying on information unavailable before mathematical simulation or on variables directly associated with the prediction target.

## 10. Data Preprocessing

### 10.1 Demographic Preprocessing

The mathematical implementation initializes the modeled population using United States Census Bureau age counts.

The preprocessing procedure includes:

- Exclusion of aggregate population total rows.
- Exclusion of the open-ended age category containing individuals aged 100 years and older.
- Mapping population counts onto the mathematical age grid.
- Normalization of population densities.
- Calculation of demographic birth inflow.

The initial modeled population is normalized to 1.0, allowing simulation outputs to be interpreted relative to the initial population.

### 10.2 Simulation Output Processing

The mathematical solver generates annual observations across the 40-year simulation period.

The initial state is recorded at year zero, followed by annual observations through year 40.

The primary dataset therefore contains

$$
65 \times 41 = 2,665
$$

annual observations.

The year-40 observations were extracted for supervised regression, producing 65 machine learning observations.

### 10.3 Feature Normalization

The machine learning input features were normalized using fixed experimental design boundaries.

The normalized clearance difference is calculated as

$$
z_g = \frac{g}{0.05}.
$$

The normalized vaccination transfer hazard is calculated as

$$
z_h = \frac{h-0.05}{0.03}.
$$

Both normalized input features fall within the interval $[-1,1]$.

Using fixed experimental boundaries avoids estimating normalization parameters from validation or test data.

### 10.4 Polynomial Feature Engineering

Polynomial feature expansion was applied to the two normalized input features.

The fourth-degree polynomial transformation generates 14 nonconstant features, including nonlinear and interaction terms.

These additional features allow the regression model to capture relationships that cannot be represented through an additive linear model.

## 11. Training, Validation and Testing

The dataset was partitioned according to clearance coefficient differences.

| Partition | Clearance Settings | Scenarios | Percentage |
|---|---:|---:|---:|
| Training | 8 | 40 | 61.54% |
| Validation | 2 | 10 | 15.38% |
| Testing | 3 | 15 | 23.08% |
| Total | 13 | 65 | 100% |

### Training Clearance Differences

```text
-0.050, -0.030, -0.020, 0.000,
 0.010,  0.030,  0.040, 0.050
```

### Validation Clearance Differences

```text
-0.040, 0.020
```

### Testing Clearance Differences

```text
-0.010, 0.005, 0.045
```

Each clearance difference is expressed per year.

All five vaccination transfer rates associated with a particular clearance setting remain within the same dataset partition.

This strategy prevents leakage across clearance groups and evaluates interpolation performance at previously unseen clearance settings.

The test dataset was excluded from model fitting and hyperparameter selection.

The partitioning configuration is documented in [config.json](config.json).

## 12. Data Quality and Validation

Several mathematical and computational validation procedures were implemented to ensure dataset consistency.

### Mathematical Validation

- Verification of nonnegative population densities.
- Verification of finite numerical values.
- Verification of cumulative cancer onset monotonicity.
- Verification of annual observation intervals.
- Verification of population mass conservation.

Population accounting is evaluated through the following relationship.

$$
N(t)+C(t)+A_{\mathrm{out}}(t)+D(t)
=
N(0)+B(t)
$$

where:

- $N(t)$ represents the remaining modeled population.
- $C(t)$ represents cumulative cancer onset.
- $A_{\mathrm{out}}(t)$ represents cumulative age-related population exits.
- $D(t)$ represents cumulative natural deaths.
- $B(t)$ represents cumulative births.

The maximum observed population accounting discrepancy across the primary dataset was approximately

$$
1.94 \times 10^{-15}.
$$

This value is below the established numerical tolerance of $10^{-9}$.

### Computational Validation

- Detection of missing observations.
- Detection of duplicated time points.
- Verification of expected experimental parameter combinations.
- Verification of dataset partition separation.
- Identification of nonfinite numerical values.
- Detection of inconsistent or physically invalid simulation outputs.

Invalid simulation outputs trigger an error and must be investigated before model training proceeds.

No statistical imputation was required for the primary dataset.

### Data Balance

The primary dataset contains an equal number of vaccination transfer rates for each clearance setting.

The prediction target is continuous. Classification-based oversampling and undersampling procedures were therefore unnecessary.

The distribution of directional comparison outcomes was examined separately because agreement across a limited number of similar comparisons may overstate generalization performance.

## 13. Additional Experimental Datasets

### 13.1 Vaccination Timing Experiments

Ten additional simulations were conducted to investigate vaccination age and dosage distribution directly.

Five scenarios were evaluated under two biological parameter configurations.

| Vaccination Strategy | Age Range |
|---|---|
| Early one-dose vaccination | 9–11 years |
| Early two-dose vaccination | 9–11 years |
| Adolescent two-dose vaccination | 12–17 years |
| Adult two-dose vaccination | 18–26 years |
| No new vaccination enrollment | Reference scenario |

Each active scenario transfers 0.002 initial-population units from the eligible unvaccinated population into the assigned vaccination cohort at the beginning of each simulation year.

The annual enrollment amount remains constant across active strategies. The total number of vaccine doses differs across strategies.

The first biological configuration uses the original mathematical modeling parameters.

The second configuration assigns a common clearance coefficient of 0.10 per year and a common Weibull shape parameter of 1.6 to all vaccinated cohorts.

The ten simulations produce 400 annual observations across years 1 through 40.

Results are stored in [timing.csv](results/timing.csv).

These experiments use a different intervention design from the primary machine learning dataset and were excluded from surrogate model training.

### 13.2 Targeted Robustness Dataset

Four additional simulation scenarios were generated to investigate the surrogate model's behavior under a vaccination strategy reversal and a near-equivalent outcome.

The clearance coefficient differences were:

- −0.045 per year.
- −0.025 per year.

Each clearance difference was evaluated using early one-dose transfer hazards of 0.02 and 0.08 per year.

These scenarios were selected following the original test evaluation and are reported separately.

Results are stored in [stress.csv](results/stress.csv).

### 13.3 Mathematical Symmetry Controls

Two additional simulations were generated to examine the effects of matching biological assumptions across early vaccination cohorts.

The clearance coefficients and Weibull shape parameters were held equal across the two early vaccination cohorts.

The resulting cumulative cancer onset difference was zero at recorded numerical precision.

Results are stored in [control.csv](results/control.csv).

## 14. Dataset Limitations

The dataset has several limitations that should be considered when interpreting the experimental findings.

- The primary machine learning dataset contains only 65 simulation scenarios.
- The biological parameters are illustrative and require empirical calibration.
- The observations are generated through a deterministic mathematical framework.
- The dataset does not capture the full range of biological variability observed in human populations.
- Vaccination pathways do not explicitly model the timing between individual doses.
- The mathematical implementation does not explicitly incorporate HPV genotype-specific dynamics.
- National demographic information may obscure geographic disparities.
- Numerical discretization may influence simulated disease progression.
- The primary dataset does not include county-specific vaccination coverage or cancer incidence.
- Simulation outputs cannot independently establish clinical vaccine effectiveness.

The dataset is intended for computational research and mathematical model evaluation.

## 15. Ethical Considerations

The dataset contains synthetic mathematical simulation outputs and aggregate demographic information.

No individual-level medical records, identifying information or confidential patient information were used.

Potential ethical concerns include inappropriate interpretation of modeled outcomes, overgeneralization of simulation predictions and failure to account for disparities in healthcare access or vaccination availability.

The results should be interpreted within the assumptions and limitations of the mathematical framework.

Future clinical or public health applications would require empirical validation, appropriate stakeholder involvement and institutional review where applicable.

## 16. Dataset Maintenance and Future Development

Future dataset development will focus on:

- Incorporating empirically estimated biological parameters.
- Expanding vaccination age and dosage combinations.
- Incorporating New Jersey county-level demographic information.
- Integrating vaccination coverage and screening participation data.
- Incorporating observed HPV-associated cancer incidence.
- Increasing the number of simulated parameter combinations.
- Evaluating numerical convergence across multiple grid resolutions.
- Quantifying uncertainty associated with biological parameter estimates.

Changes in demographic inputs, mathematical assumptions or numerical solver configurations should trigger dataset regeneration and subsequent model validation.

Previous dataset versions should be retained separately to support reproducibility and documentation of changes.

## 17. Reproducibility

The dataset generation and validation procedures are implemented in the following modules.

| Module | Purpose |
|---|---|
| [generate.py](hpvstudy/generate.py) | Primary simulation dataset generation |
| [data.py](hpvstudy/data.py) | Data validation and endpoint extraction |
| [timing.py](hpvstudy/timing.py) | Vaccination timing experiments |
| [stress.py](hpvstudy/stress.py) | Targeted robustness experiments |
| [control.py](hpvstudy/control.py) | Mathematical symmetry controls |
| [inference.py](hpvstudy/inference.py) | Input validation and feature normalization |

Experimental settings are documented in the following files.

- [config.json](config.json)
- [upstream.json](upstream.json)
- [pyproject.toml](pyproject.toml)
- [uv.lock](uv.lock)

Additional instructions for regenerating the simulation datasets are provided in [README.md](README.md).