# MINT Reproducibility Package

This repository provides the source-core code for the MINT experiments, including the College Experience Study (CES) main comparison, the PhysioNet-2012 supplementary comparison, the StudentLife validation, and the MINT ablation studies.

## Repository Structure

```text
experiment/                         CES experimental pipeline and model adapters
P12/                                PhysioNet-2012 data loading and experiments
StudentLife/                        StudentLife data loading and experiments
ablation_study/                     MINT ablation experiments
data_provider/                      CES data interface
models/                             MINT model components
neural_cde_core/                    MINT continuous-time components
utils/                              Shared utilities and evaluation metrics
dataset/                            Local datasets
external_baselines/                 External baseline implementations
```

## Environment Setup

The experimental code targets Python 3.10/3.11 and PyTorch 2.5.0 (CUDA 12.1.0), with CUDA acceleration where available.

Install the dependencies specified in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

## Reproducing Manuscript Results

All commands below should be executed from the repository root. Hyperparameter configurations, training settings, and random seeds are defined in the corresponding runner scripts and configuration files listed below.


| Experiment / Manuscript Table                                                  | Execution Command(s)                                                                    | Configurations & Scripts                                                                     |
| :----------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------- |
| CES Main Comparison (Revised Table 7, originally Table 5)                      | `python experiment/run_experiment.py` and `python experiment/run_external_baselines.py` | `experiment/run_experiment.py`, `experiment/run_external_baselines.py`, `experiment/models/` |
| PhysioNet-2012 Supplementary Comparison (Revised Table 10, originally Table 6) | `python -m P12.experiments.run_p12_experiments`                                         | `P12/experiments/run_p12_experiments.py`                                                     |
| MINT Ablation Studies (Revised Table 12, originally Table 8)                   | `python ablation_study/run_ablation.py`                                                 | `ablation_study/models/ablation_models.py`, `ablation_study/run_ablation.py`                 |
| StudentLife Validation                                                         | `python -m StudentLife.experiments.run_studentlife_experiments`                         | `StudentLife/experiments/run_studentlife_experiments.py`                                     |

## Baseline Implementations

To respect third-party licenses, this repository provides the complete MINT / MINT-CORE implementations, preprocessing pipelines, evaluation utilities, and baseline adapters, without redistributing third-party baseline source code. Users should obtain the official implementations of the comparison baselines cited in the manuscript and place them in the directories below.

### Primary Comparison Baselines (`experiment/models/`)

Place the official implementations of the primary comparison baselines (e.g., DLinear, iTransformer, GRU-D, Neural CDE, Raindrop, GraFITi, HyperIMTS, Time-LLM, TimeCMA, and SE-LLM) under `experiment/models/` according to the import paths expected by the adapters in `experiment/models/` and `experiment/run_experiment.py`.

### Additional Irregular-Time and Imputation Baselines (`external_baselines/`)

mTAN, BRITS, and DMM-MNAR are integrated through the adapters in `experiment/models/external_baselines.py`. Obtain their official implementations and place them in the following directories:

```text
external_baselines/
├── mTAN-main/
├── BRITS-master/
└── DMM-main/
```

The adapters expect the following source files:

```text
external_baselines/mTAN-main/src/models.py
external_baselines/BRITS-master/models/brits.py
external_baselines/BRITS-master/models/rits.py
external_baselines/DMM-main/models/DMM.py
```

The external baseline runner is:

```bash
python experiment/run_external_baselines.py 
```

## Datasets and Experiments

Obtain each dataset from its official or author-approved source and organize the local files under dataset/:

```text
dataset/
├── ces/          CES dataset files obtained from the official Kaggle source
├── P12/          PhysioNet-2012 files
└── studentlife/  StudentLife sensing and survey files
```

### College Experience Study (CES)

The CES experiment evaluates MINT and the comparison methods on the primary digital phenotyping task.
Official dataset page: [https://www.kaggle.com/datasets/subigyanepal/college-experience-dataset](https://www.kaggle.com/datasets/subigyanepal/college-experience-dataset)
Original study: Subigya Nepal, Wenjun Liu, Arvind Pillai, Weichen Wang, Vlado Vojdanovski, Jeremy F. Huckins, Courtney Rogers, Meghan L. Meyer, and Andrew T. Campbell. 2024. Capturing the College Experience: A Four-Year Mobile Sensing Study of Mental Health, Resilience and Behavior of College Students during the Pandemic. Proc. ACM Interact. Mob. Wearable Ubiquitous Technol. 8, 1, Article 38 (March 2024), 37 pages. https://doi.org/10.1145/3643501

Run the CES main comparison:

```bash
python experiment/run_experiment.py
```

The CES preprocessing, feature construction, participant-wise splitting, causal lookback windowing (excluding the target assessment day), historical baseline computation prior to window onset, and data-loading pipelines are implemented in `experiment/data/` and `data_provider/` (including `data_provider/ces_loader.py`).

### PhysioNet-2012 (P12)

The P12 experiment evaluates performance on the supplementary SOFA regression task.

Official dataset page:

[https://physionet.org/content/challenge-2012/1.0.0/](https://physionet.org/content/challenge-2012/1.0.0/)

Run the P12 comparison:

```bash
python -m P12.experiments.run_p12_experiments 
```

### StudentLife

The StudentLife experiment provides an additional validation of MINT using the project implementation and external baseline adapters.

Official dataset page:

[https://studentlife.cs.dartmouth.edu/dataset.html](https://studentlife.cs.dartmouth.edu/dataset.html)

Run the StudentLife validation with the project-owned and external adapters:

```bash
python -m StudentLife.experiments.run_studentlife_experiments
```

### MINT Ablation Studies

The ablation studies evaluate the contributions of individual architectural components and training objectives within MINT.

Run the ablation experiments:

```bash
python ablation_study/run_ablation.py
```

The model variants and experiment configurations are defined in:
`ablation_study/models/ablation_models.py` and `ablation_study/run_ablation.py`.
