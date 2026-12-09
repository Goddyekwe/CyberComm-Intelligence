# CyberComm Intelligence
### An AI-Driven Framework for Threat Detection and Analytics in Digital Communication Networks

[![Python](https://img.shields.io/badge/Python-3.12%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Interface-Streamlit-FF4B4B)](https://streamlit.io/)
[![Machine Learning](https://img.shields.io/badge/ML-Random%20Forest-2E8B57)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Dataset-CIC--IDS2017-orange)](https://www.unb.ca/cic/datasets/ids-2017.html)
[![Status](https://img.shields.io/badge/Status-Deployed-success)](#live-demo)

**CyberComm Intelligence** is a machine-learning-based network traffic analysis application designed to classify network-flow records as benign or potentially malicious and present the results through an interactive security analytics dashboard.

The project combines network-flow data preparation, supervised machine learning, batch inference, performance evaluation and interactive visual analytics. It is built as a research and portfolio prototype using the CIC-IDS2017 dataset.

> **Live application:** [Add your public Streamlit URL here]  
> **Source code:** [Add your GitHub repository URL here]

---

## Contents

- [Project overview](#project-overview)
- [Problem statement](#problem-statement)
- [Objectives](#objectives)
- [System capabilities](#system-capabilities)
- [System architecture](#system-architecture)
- [Dataset](#dataset)
- [Data preparation](#data-preparation)
- [Machine-learning model](#machine-learning-model)
- [Model evaluation](#model-evaluation)
- [Using the public application](#using-the-public-application)
- [Running locally](#running-locally)
- [Project structure](#project-structure)
- [Technology stack](#technology-stack)
- [Important interpretation and limitations](#important-interpretation-and-limitations)
- [Future work](#future-work)
- [Reproducibility and research integrity](#reproducibility-and-research-integrity)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Project overview

Modern communication networks generate large volumes of traffic records. Reviewing those records manually can be difficult, particularly when analysts need to identify patterns that may indicate malicious activity.

CyberComm Intelligence explores the use of supervised machine learning to analyse network-flow records and distinguish benign traffic from traffic associated with attacks in a labelled benchmark dataset.

The application loads a previously trained Random Forest classifier and applies it to selected test records. Results are presented through an interactive dashboard with traffic summaries, predicted classes, visual analytics and downloadable analysis outputs.

The current implementation is an **offline network-flow analysis prototype**. It processes prepared datasets or user-supplied CSV files; it does not capture packets from a live network or automatically respond to incidents.

## Problem statement

Network intrusion detection requires methods that can examine traffic characteristics at scale and help identify records that warrant further investigation. Traditional rule- or signature-oriented approaches can be limited when traffic patterns change or when an activity does not match a known signature.

This project investigates whether a supervised learning model trained on labelled network-flow features can provide useful binary classification of benign and attack traffic, and whether those predictions can be made accessible through an interactive interface for experimentation and review.

The project should be understood as an experimental classifier and analytics tool, not as a replacement for a production network intrusion detection system or a security operations team.

## Objectives

1. Prepare and inspect CIC-IDS2017 network-flow records for model development.
2. Convert the original multi-class traffic labels into a binary target: benign versus attack.
3. Train a Random Forest classifier using selected network-flow features.
4. Evaluate the model using a group-aware train/test partition and standard classification metrics.
5. Build an interactive Streamlit dashboard for batch prediction and traffic analytics.
6. Provide prepared reviewer datasets at multiple sizes so visitors can test the public application without downloading the source dataset themselves.
7. Document the system's assumptions, evaluation boundaries and opportunities for further research.

## System capabilities

- **Binary traffic classification:** predicts `BENIGN` or `ATTACK` for each supported flow record.
- **Prepared reviewer datasets:** Quick Test (10,000 records), Standard Test (50,000), Extended Test (100,000) and Full Test (200,000).
- **CSV upload:** allows a visitor to test a compatible dataset, subject to the application's required feature schema and upload limits.
- **Batch inference:** processes records in batches to reduce the memory pressure of large inputs.
- **Traffic analytics:** presents summaries and visual exploration of the analysed records.
- **Evaluation where labels are available:** compares predictions with ground-truth labels and reports applicable classification metrics.
- **Exportable results:** allows analysis outputs to be downloaded from the dashboard.

The prepared reviewer datasets are hosted separately from the application code. The dashboard retrieves them from shared Google Drive folders; visitors do not need to navigate to Drive or manually download the datasets.

## System architecture

```text
              Reviewer / Analyst
                      |
                      v
          Public Streamlit Dashboard
                      |
          +-----------+------------+
          |                        |
          v                        v
   Dataset selection           CSV upload
          |
          v
   Google Drive-hosted
   prepared Parquet data
          |
          +-----------+
                      |
                      v
           Data validation and
           feature alignment
                      |
                      v
          Saved Random Forest model
                      |
                      v
             Batch inference
                      |
          +-----------+------------+
          |                        |
          v                        v
   Predicted labels          Class probabilities
          |                        |
          +-----------+------------+
                      |
                      v
        Analytics, evaluation, charts
              and downloadable reports
```

### Main components

| Component | Responsibility |
|---|---|
| `dashboard/app.py` | Streamlit interface, dataset selection, data retrieval, validation, inference and reporting |
| `models/random_forest_ids.pkl` | Saved trained Random Forest model |
| `models/model_features.pkl` | Ordered list of the 78 model input features |
| `scripts/prepare_datasets.py` | Generates the prepared reviewer datasets from the cleaned data and reproduces the group-aware split |
| `data/processed/` | Local processed dataset area; not intended for GitHub publication |
| `data/public_test/` | Locally generated reviewer dataset chunks; hosted separately for public app retrieval |
| `.streamlit/config.toml` | Streamlit server configuration |
| `requirements.txt` | Python package dependencies |

The exact repository may contain additional notebooks or source files. This table describes the principal files used by the current application.

## Dataset

The project uses the **CIC-IDS2017** dataset published by the Canadian Institute for Cybersecurity at the University of New Brunswick.

Official dataset page: https://www.unb.ca/cic/datasets/ids-2017.html

CIC-IDS2017 contains labelled network traffic and flow-based features intended for intrusion-detection research. The project uses the dataset's flow-feature representation rather than raw packet payloads.

### Dataset used in this project

The local cleaned dataset contains:

- **2,520,798 records**
- **79 columns:** 78 model input features and the original `Label` column
- **15 original traffic labels** before binary mapping
- A derived `Binary_Label` target used for binary classification

The binary mapping is:

| Original traffic category | Binary target |
|---|---:|
| `BENIGN` | 0 |
| Every other non-empty original label | 1 |

The original `Label` values are retained. `Binary_Label` is an additional target column; it does not replace the source label.

The prepared reviewer sets are subsets of a held-out partition and are nested by size:

| Reviewer option | Number of records | Parquet chunks |
|---|---:|---:|
| Quick Test | 10,000 | 1 |
| Standard Test | 50,000 | 2 |
| Extended Test | 100,000 | 4 |
| Full Test | 200,000 | 8 |

The chunks are stored in Parquet format and compressed. The public application retrieves the selected files at runtime.

## Data preparation

The data preparation workflow included:

1. Inspecting the original CSV files and their columns.
2. Converting relevant flow-feature columns to numeric values.
3. Investigating missing values, infinite values and duplicate records.
4. Handling invalid numeric values in the cleaned dataset.
5. Preserving the original `Label` values.
6. Creating the additional binary target `Binary_Label`.
7. Preparing a group-aware training/test partition to reduce the risk of identical feature records appearing on both sides of the split.
8. Exporting reviewer subsets from the held-out partition into compressed Parquet chunks.

The cleaning investigation identified missing and infinite values, particularly in flow-rate columns, and exact duplicates. The final cleaned dataset used for model development contains no missing values, exact duplicate rows or infinite values.

Identical feature vectors associated with different source labels were investigated. The original labels were retained rather than silently rewriting those records. This is important because label ambiguity in the source data can affect model interpretation and evaluation.

## Machine-learning model

The application uses a **Random Forest classifier** from scikit-learn.

The model was trained on a sampled subset of the training partition and evaluated on a sampled subset of the held-out partition. The training configuration was:

```python
RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    n_jobs=-1,
    random_state=42
)
```

### Input features

The classifier uses 78 numeric network-flow features in the exact order stored in `models/model_features.pkl`. The original text label and derived binary target are not model inputs.

The dashboard aligns incoming records to the saved feature list before inference. A compatible input file must contain the model's required feature columns.

### Target classes

- `0` — BENIGN
- `1` — ATTACK

The application uses the trained model's predicted class and, where available, the model's probability estimate for the attack class.

## Model evaluation

The reported training experiment produced the following results on its sampled held-out evaluation set:

| Metric | Result |
|---|---:|
| Accuracy | 0.99858 |
| ROC-AUC | 0.999895 |
| BENIGN precision | 0.9992 |
| BENIGN recall | 0.9991 |
| BENIGN F1-score | 0.9991 |
| ATTACK precision | 0.9953 |
| ATTACK recall | 0.9963 |
| ATTACK F1-score | 0.9958 |

Confusion matrix, with rows representing actual classes and columns representing predicted classes:

| Actual \ Predicted | BENIGN | ATTACK |
|---|---:|---:|
| BENIGN | 83,082 | 79 |
| ATTACK | 63 | 16,776 |

These figures describe the specific sampled evaluation experiment, not a guarantee of performance on other datasets or live networks.

### Dashboard predictions versus evaluation metrics

The dashboard's traffic totals and attack percentage describe the model's predictions on the dataset being analysed. They are not, by themselves, measures of model accuracy and do not establish that every predicted attack is a confirmed security incident.

When ground-truth labels are present and usable, the dashboard can compare predictions with those labels and calculate applicable evaluation metrics. When ground truth is absent, classification performance cannot be established from predictions alone.

## Using the public application

1. Open the live application: **[Add public Streamlit URL]**.
2. Choose one of the reviewer dataset sizes:
   - Quick Test — 10,000 records
   - Standard Test — 50,000 records
   - Extended Test — 100,000 records
   - Full Test — 200,000 records
3. Start the test using the dashboard's Run Test control.
4. Allow the application to retrieve the selected dataset and complete batch inference.
5. Review the traffic summary, predicted classes, visualisations and available evaluation metrics.
6. Explore the traffic records and download available outputs if required.

The Quick Test is the fastest way to become familiar with the dashboard. The Full Test processes the largest prepared reviewer dataset and may take longer.

## Running locally

### Requirements

- Python (use the version supported by the installed dependencies; Python 3.12 is the recommended deployment baseline for this project)
- Git
- The project files, including the saved model and feature list

### Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/CyberComm-Intelligence.git
cd CyberComm-Intelligence
```

Create and activate a virtual environment.

Windows Command Prompt:

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the dashboard from the project root:

```bash
python -m streamlit run dashboard/app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

### Required model files

Ensure these files are present:

```text
models/random_forest_ids.pkl
models/model_features.pkl
```

The application also needs access to the shared Google Drive reviewer dataset folders for the prepared test options. If you use the CSV upload option, the uploaded file must contain all required model feature columns.

## Project structure

```text
CyberComm-Intelligence/
├── dashboard/
│   └── app.py
├── models/
│   ├── random_forest_ids.pkl
│   └── model_features.pkl
├── scripts/
│   └── prepare_datasets.py
├── src/
├── data/
│   ├── processed/       # Local data; excluded from Git
│   └── public_test/     # Local Parquet chunks; excluded from Git
├── .streamlit/
│   └── config.toml
├── requirements.txt
├── .gitignore
└── README.md
```

The exact repository may include additional notebooks and supporting files. Large datasets should remain outside the Git repository and be stored in an appropriate data-hosting location.

## Technology stack

| Technology | Use |
|---|---|
| Python | Application and data-processing language |
| pandas | Tabular data handling |
| NumPy | Numerical operations |
| scikit-learn | Random Forest training and evaluation |
| joblib | Saving and loading model artifacts |
| Streamlit | Interactive web dashboard |
| PyArrow / Parquet | Columnar dataset storage and retrieval |
| gdown | Retrieving prepared reviewer data from shared Google Drive folders |
| Matplotlib / Seaborn | Data visualisation |

## Important interpretation and limitations

CyberComm Intelligence is a research and portfolio prototype. Its current scope and results should be interpreted within the following boundaries:

1. **Offline analysis:** The application analyses stored flow records or uploaded CSV files. It does not currently capture live network traffic.
2. **Benchmark dependence:** The model was developed using CIC-IDS2017. Performance on this benchmark does not establish performance on a different organisation's network.
3. **Generalisation:** Traffic distributions, applications, devices and attacker behaviour vary across environments. Independent external validation is required before operational use.
4. **Label quality:** Benchmark labels may contain ambiguity or inconsistencies. Conflicting labels for identical feature representations were identified during data investigation and retained rather than silently changed.
5. **Sampled evaluation:** The reported model metrics come from a sampled held-out evaluation set. They should not be described as proof of near-perfect real-world detection.
6. **Predictions are not confirmed incidents:** A predicted attack is a record classified by the model, not a verified compromise. Security analysts would need additional evidence and investigation.
7. **No automated mitigation:** The current application does not block traffic, quarantine devices, change firewall rules or take other response actions.
8. **Input compatibility:** CSV uploads must provide the required 78 model features in compatible numeric form. Missing or differently named features may prevent analysis.
9. **Hosting constraints:** The public demo depends on the availability of the hosting platform and the externally hosted reviewer datasets. Free hosting may impose limits on memory, execution time, concurrency and availability.
10. **Model security and versioning:** The saved model and its feature list must remain consistent. The model file should only be loaded from a trusted project source.

## Future work

Potential extensions include:

- Validate the model on independent datasets and more recent traffic captures.
- Investigate temporal and cross-environment generalisation.
- Compare Random Forest with gradient-boosting, linear and deep-learning baselines.
- Study class-specific errors, calibration and threshold selection.
- Add explainability methods to help analysts understand influential features and individual predictions.
- Develop a controlled live-flow ingestion pipeline for a test environment.
- Add monitoring, alert triage and analyst feedback workflows.
- Evaluate drift detection and retraining strategies.
- Conduct security, performance and usability testing before any operational deployment.

These are proposed future directions; they are not features claimed to exist in the current release.

## Reproducibility and research integrity

The project preserves the original CIC-IDS2017 `Label` values and adds a separate binary target. A group-aware split was used to reduce leakage from identical feature vectors across the training and test partitions. The trained model and ordered feature list are stored as separate artifacts so that inference uses the same feature schema as training.

For reproducibility, future releases should record exact package versions, data file checksums, model artifact hashes, training scripts, random seeds and the precise sampling procedure used for evaluation.

## Acknowledgements

The project uses the CIC-IDS2017 dataset from the Canadian Institute for Cybersecurity, University of New Brunswick.

- Dataset: https://www.unb.ca/cic/datasets/ids-2017.html
- scikit-learn: https://scikit-learn.org/
- Streamlit: https://streamlit.io/

## License

Choose and add a licence before presenting the repository as open source. If you have not yet selected a licence, do not imply that reuse is automatically permitted. Also review the dataset's own terms and citation requirements separately from the licence for your code.
