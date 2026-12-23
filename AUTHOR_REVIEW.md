# Research Contributions and Artificial Intelligence Disclosure

## Project Information

**Project Title:** One HPV Dose Earlier or Two Later? Modeling Cancer Onset Over 40 Years

**Author:** Zion Harris  
**GitHub:** [@soymlk94](https://github.com/soymlk94)  
**Institution:** Rutgers University–Camden  
**Program:** Computational and Integrative Biology  
**Course:** Practical AI, Fall 2026  
**Project Selection:** Option 2 — Individual Research

## 1. Original Research Contributions

This project builds upon my graduate research in Computational and Integrative Biology at Rutgers University–Camden. My research focuses on the mathematical modeling of human papillomavirus (HPV) transmission, vaccination strategies and long-term disease progression.

The mathematical foundation of this project originated from my master's thesis, which investigated the development of an integrated epidemiological modeling framework for HPV-associated cancer prevention.

My original research interests include:

- Mathematical modeling of HPV transmission and disease progression.
- Age-structured partial differential equation modeling.
- Investigation of vaccination timing and dosage distribution.
- Representation of disease progression using a continuous severity coordinate.
- Investigation of cohort-specific biological clearance assumptions.
- Geographic disparities in HPV-associated cancer burden.
- Integration of demographic and epidemiological information into mathematical models.

The Practical AI final project provides an opportunity to extend this research through machine learning, surrogate modeling and computational sensitivity analysis.

### Original Research Motivation

The primary motivation for this project was my interest in understanding whether receiving one HPV vaccine dose at an earlier age could result in fewer cumulative cancer onsets than receiving two doses later in life.

I was particularly interested in investigating the relationship between vaccination timing, dosage and long-term cancer progression. Understanding how these factors interact within a mathematical framework is relevant to my broader research objectives in mathematical epidemiology and computational biology.

The project also investigates whether machine learning techniques can approximate mathematical simulation outputs while preserving relationships between vaccination strategies and biological parameters.

### Master's Thesis Reference

Harris, Z. (2026). *Systematically addressing HPV-induced cancers in high-risk populations through integrated epidemiological modeling in the state of New Jersey*. Master's thesis manuscript, Graduate Program in Computational and Integrative Biology, Rutgers University–Camden.

Thesis Director: Dr. Benedetto Piccoli.

## 2. Mathematical Modeling Contributions

The mathematical framework incorporates vaccination cohorts, age-dependent disease dynamics, biological clearance and continuous disease progression.

The numerical implementation used in this project was obtained from the PLabCOVIDModeling research repository.

[HPV Mathematical Modeling Implementation](https://github.com/RyanJ119/PLabCOVIDModeling/tree/dc1cee58f8949485f663a231f11daade9c101b49/HPV/model_comparison)

The mathematical modeling repository provides the underlying numerical solver, including:

- Age-structured population dynamics.
- Vaccination cohort transitions.
- Disease progression and clearance.
- Demographic initialization.
- Natural mortality and birth inflow.
- Time-scaled Weibull redistribution.
- Cumulative cancer onset calculations.

The numerical implementation represents the work of the contributing researchers and developers associated with the repository. Authorship of the shared implementation remains with its respective contributors.

The existing mathematical solver was maintained separately from the machine learning project.

## 3. Practical AI Project Development

The computational investigation extends the existing mathematical research through the development of a simulation-based machine learning framework.

The project integrates the following components:

- Mathematical simulation dataset generation.
- Supervised regression.
- Polynomial feature engineering.
- Neural network development.
- Sequential hyperparameter optimization.
- Model explainability.
- Sensitivity and robustness analysis.
- Model serialization.
- Numerical conformance testing.
- Software quality assurance.

The project investigates the extent to which machine learning models reproduce the behavior of the mathematical framework and identifies limitations associated with interpreting surrogate model predictions.

## 4. Artificial Intelligence Disclosure

### Artificial Intelligence Tool

OpenAI ChatGPT (Codex) was used as an AI-assisted research and software development tool during this project.

The tool supported the translation of the existing research framework into computational experiments aligned with the Practical AI course objectives.

### Scope of AI Assistance

Artificial intelligence assistance was used in the following areas.

#### Research and Experimental Design

- Reviewing the course project requirements and grading rubric.
- Reviewing the supplied master's thesis and mathematical model documentation.
- Examining the existing mathematical modeling repository.
- Identifying machine learning applications relevant to the research question.
- Proposing experimental parameter combinations.
- Developing vaccination timing comparisons and mathematical controls.
- Identifying potential model evaluation and sensitivity analysis techniques.

#### Software Development

- Developing Python modules for simulation automation.
- Implementing data processing and validation procedures.
- Developing polynomial regression and neural network implementations.
- Implementing PyTorch Dataset, DataLoader and neural network classes.
- Developing model inference and ONNX serialization procedures.
- Developing unit tests and automated verification scripts.
- Assisting with software debugging and dependency compatibility.

#### Computational Analysis

- Executing mathematical simulation experiments.
- Generating and organizing simulation datasets.
- Comparing candidate machine learning models.
- Calculating model evaluation metrics.
- Developing mathematical symmetry controls and robustness experiments.
- Generating scientific visualizations.
- Assisting with the interpretation of computational findings.

#### Technical Communication

- Organizing the Jupyter notebook.
- Assisting with technical explanations and mathematical notation.
- Drafting and revising project documentation.
- Organizing experimental results and research findings.
- Reviewing documentation against course requirements.

AI assistance contributed substantially to the software implementation and preparation of the project materials. The underlying graduate research, mathematical research motivation and central vaccination timing question originated from my academic work.

## 5. Student Implementation and Verification

I performed the local software configuration and verification using my Intel-based macOS development environment.

The development and verification process included:

- Creating and activating a Python virtual environment.
- Configuring project dependencies for Intel macOS compatibility.
- Updating the PyTorch ONNX export implementation.
- Resolving code quality findings identified by Ruff.
- Performing static type checking using mypy.
- Executing the independent PyTorch polynomial regression implementation.
- Training the PyTorch neural network across multiple hyperparameter configurations.
- Examining validation performance across multiple random seeds.
- Verifying numerical consistency between PyTorch and ONNX.
- Running the complete unit testing suite.
- Executing the Jupyter notebook through the automated verification pipeline.
- Reviewing and revising the project documentation.

### Verified Development Environment

| Component | Version |
|---|---|
| Operating System | macOS Ventura 13.7.8 |
| Processor | Intel Core i5-7600K |
| Python | 3.12.16 |
| PyTorch | 2.2.2 |
| Ruff | 0.17.8 |
| mypy | 2.5.0 |

### Automated Verification Results

The complete verification pipeline was executed on December 21, 2026.

| Verification Component | Result |
|---|---|
| Ruff code quality | Passed |
| mypy static type checking | Passed |
| PyTorch polynomial replication | Passed |
| PyTorch neural network training | Passed |
| Neural network ONNX verification | Passed |
| Unit testing | 15/15 passed |
| Jupyter notebook execution | Passed |

The independent PyTorch polynomial implementation reproduced the original predictions across all 65 mathematical simulation scenarios with a maximum absolute difference of approximately 6.66 × 10⁻¹⁶.

The neural network ONNX export produced a maximum absolute difference of 0.0 when compared with the original PyTorch implementation on the validation dataset.

These verification procedures establish computational consistency across the evaluated implementations.

## 6. Research Interpretation and Scientific Responsibility

The mathematical framework incorporates assumptions about biological clearance, vaccination-induced protection and disease progression. These assumptions influence the resulting simulation outcomes and must be considered when interpreting the findings.

The original parameter configuration produced lower cumulative cancer onset under earlier one-dose vaccination compared with later two-dose vaccination at the 40-year endpoint. The magnitude of this difference decreased when biological parameters were matched across vaccinated cohorts.

This observation demonstrates the importance of investigating how mathematical assumptions influence comparisons between vaccination strategies.

The simulation results describe the behavior of the mathematical framework under the selected experimental conditions. Clinical vaccine effectiveness and public health recommendations require additional empirical evidence, parameter calibration and independent validation.

The machine learning surrogate similarly represents an approximation of the mathematical simulation outputs within a restricted parameter domain.

The author is responsible for reviewing the computational methods, interpreting the results, evaluating limitations and ensuring that the submitted work accurately represents the research and contributions described in this document.

## 7. Limitations of Artificial Intelligence Assistance

Generative artificial intelligence tools can produce inaccurate explanations, incorrect software implementations, unsupported assumptions and misleading interpretations.

The following procedures were incorporated to evaluate AI-assisted computational work:

- Comparison against the original mathematical solver.
- Numerical population accounting checks.
- Independent model implementation comparisons.
- Training, validation and testing separation.
- Evaluation against reference baselines.
- Mathematical symmetry testing.
- Targeted robustness experiments.
- Automated unit testing.
- Static type checking.
- Model serialization and numerical conformance testing.

Successful software verification establishes that the tested computational procedures operate as expected under the evaluated conditions. Biological validity, scientific originality and broader generalizability require additional research and scholarly evaluation.

## 8. References and Attribution

### Original Graduate Research

Harris, Z. (2026). *Systematically addressing HPV-induced cancers in high-risk populations through integrated epidemiological modeling in the state of New Jersey*. Master's thesis manuscript, Rutgers University–Camden.

### Mathematical Modeling Software

PLabCOVIDModeling contributors. (2026). *HPV mathematical modeling and numerical implementation* [Computer software].

https://github.com/RyanJ119/PLabCOVIDModeling

### Artificial Intelligence Assistance

OpenAI. (2026). *ChatGPT (Codex)* [Large language model and AI-assisted software development tool].

Accessed December 17–21, 2026.

https://chatgpt.com/

## 9. Supporting Documentation

Additional information regarding the mathematical framework, experimental design, model development and evaluation procedures is available in the following files.

- [Project README](README.md)
- [Research Notebook](notebooks/HPV.ipynb)
- [Model Card](MODEL_CARD.md)
- [Data Card](DATA_CARD.md)
- [Verification Results](results/verification.txt)