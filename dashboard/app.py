from pathlib import Path
import shutil
import tempfile
import sys

import gdown
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CyberComm Intelligence",
    page_icon="assets/cybercomm-icon.png",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.logo(
    "assets/cybercomm-icon.png",
    size=72
)
st.markdown(
    """
    <style>
    /* Center the logo in the sidebar header */
    [data-testid="stSidebarHeader"] {
        position: relative !important;
        min-height: 105px !important;
        height: 105px !important;
        display: flex !important;
        justify-content: flex-end !important;
        align-items: center !important;
    }

    /* Position logo at the horizontal center */
    [data-testid="stSidebarHeader"] img[data-testid="stLogo"] {
        position: absolute !important;
        left: 50% !important;
        top: 50% !important;
        transform: translate(-50%, -50%) !important;
        height: 72px !important;
        max-height: 72px !important;
        width: auto !important;
        max-width: calc(100% - 55px) !important;
        object-fit: contain !important;
        object-position: center !important;
    }

    /* Keep sidebar collapse button accessible on the right */
    [data-testid="stSidebarCollapseButton"] {
        margin-left: auto !important;
        z-index: 10 !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "random_forest_ids.pkl"
FEATURE_PATH = BASE_DIR / "models" / "model_features.pkl"

BATCH_SIZE = 25_000
CACHE_ROOT = Path(tempfile.gettempdir()) / "cybercomm_intelligence"

# Google Drive folder IDs supplied for the four prepared test datasets.
DATASETS = {
    "Quick Test": {
        "id": "1sb11jDTPzlfnK-0LTtJpnIU1TF1bf_6q",
        "records": 10_000,
        "chunks": 1,
        "description": "A quick demonstration using 10,000 traffic flows.",
    },
    "Standard Test": {
        "id": "1pPfHBwm77jpmZLVEolEb0_NSPQoxO1Ci",
        "records": 50_000,
        "chunks": 2,
        "description": "A balanced test using 50,000 traffic flows.",
    },
    "Extended Test": {
        "id": "1IF91pFbpsD0qQajogWlomLJiT8Axr5Ia",
        "records": 100_000,
        "chunks": 4,
        "description": "A larger test using 100,000 traffic flows.",
    },
    "Full Test": {
        "id": "1_4UHBQb-SdZRDNU7qyC4qbxxwwoFC2YW",
        "records": 200_000,
        "chunks": 8,
        "description": "The full prepared evaluation set using 200,000 traffic flows.",
    },
}


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background: #080F1D;
        color: #E5EAF3;
    }

    [data-testid="stHeader"] {
        background: rgba(8, 15, 29, 0.95);
    }

    [data-testid="stSidebar"] {
        background: #0D1728;
        border-right: 1px solid #1C2A40;
    }

    [data-testid="stSidebar"] * {
        color: #DCE6F5;
    }

    .main-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2.25rem;
        font-weight: 700;
        color: #F1F5FB;
        letter-spacing: -1.2px;
        margin-bottom: 3px;
    }

    .main-subtitle {
        color: #8FA3BE;
        font-size: 0.96rem;
        margin-bottom: 25px;
    }

    .section-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.25rem;
        font-weight: 600;
        color: #EAF1FC;
        margin-top: 15px;
        margin-bottom: 12px;
    }

    .metric-card {
        background: linear-gradient(145deg, #14243A, #101C2E);
        border: 1px solid #253A55;
        border-radius: 13px;
        padding: 19px 20px;
        min-height: 115px;
    }

    .metric-label {
        color: #93A8C2;
        font-size: 0.83rem;
        font-weight: 500;
        margin-bottom: 9px;
    }

    .metric-value {
        color: #F3F7FD;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.85rem;
        font-weight: 700;
    }

    .metric-note {
        color: #7890AD;
        font-size: 0.76rem;
        margin-top: 5px;
    }

    .panel {
        background: #101C2E;
        border: 1px solid #233750;
        border-radius: 13px;
        padding: 18px;
    }

    .status-online {
        display: inline-block;
        color: #55D6A0;
        background: rgba(45, 190, 130, 0.12);
        border: 1px solid rgba(45, 190, 130, 0.28);
        padding: 5px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
    }

    .brand {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.35rem;
        font-weight: 700;
        color: #F3F7FD;
        letter-spacing: -0.5px;
    }

    .brand-accent {
        color: #43B8F5;
    }

    .sidebar-caption {
        color: #8196B1;
        font-size: 0.75rem;
        line-height: 1.5;
    }

    hr {
        border-color: #233750;
    }

    div[data-testid="stMetric"] {
        background: #101C2E;
        border: 1px solid #253A55;
        padding: 15px;
        border-radius: 12px;
    }

    div[data-testid="stMetric"] label {
        color: #9CB0C8;
    }

    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        color: #F3F7FD;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #253A55;
    }

    .stTabs [data-baseweb="tab"] {
        color: #9CB0C8;
        padding: 10px 16px;
    }

    .stTabs [aria-selected="true"] {
        color: #43B8F5 !important;
    }

    .stButton button, .stDownloadButton button {
        border-radius: 8px;
        font-weight: 600;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #253A55;
        border-radius: 10px;
    }

    .footer {
        text-align: center;
        color: #647A96;
        font-size: 0.75rem;
        padding: 25px 0 10px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# MODEL AND DATASET LOADING
# ============================================================

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURE_PATH)
    return model, features


@st.cache_data(ttl=86400, max_entries=4, show_spinner=False)
def load_drive_dataset(dataset_name):
    """
    Download a prepared dataset folder from Google Drive, read its
    Parquet chunks, validate the expected chunk and record counts,
    and cache the resulting DataFrame for 24 hours.
    """
    if dataset_name not in DATASETS:
        raise ValueError("Unknown prepared dataset selection.")

    config = DATASETS[dataset_name]
    folder_id = config["id"]
    expected_records = config["records"]
    expected_chunks = config["chunks"]

    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    folder_name = dataset_name.lower().replace(" ", "_")
    dataset_folder = CACHE_ROOT / folder_name

    parquet_files = (
        sorted(dataset_folder.rglob("part_*.parquet"))
        if dataset_folder.exists()
        else []
    )

    # Download again if the local cache is incomplete.
    if len(parquet_files) != expected_chunks:
        if dataset_folder.exists():
            shutil.rmtree(dataset_folder, ignore_errors=True)

        dataset_folder.mkdir(parents=True, exist_ok=True)
        drive_url = f"https://drive.google.com/drive/folders/{folder_id}"

        try:
            downloaded_files = gdown.download_folder(
                url=drive_url,
                output=str(dataset_folder),
                quiet=True,
                use_cookies=False,
            )
        except Exception as error:
            raise RuntimeError(
                "The prepared dataset could not be retrieved from Google Drive. "
                "Please check the folder's sharing permission and try again. "
                f"Details: {error}"
            ) from error

        parquet_files = sorted(dataset_folder.rglob("part_*.parquet"))

        if not downloaded_files or len(parquet_files) != expected_chunks:
            raise RuntimeError(
                f"{dataset_name} download was incomplete. "
                f"Expected {expected_chunks} Parquet chunk(s), "
                f"but found {len(parquet_files)}. "
                "Confirm that the Google Drive folder is shared as "
                "'Anyone with the link – Viewer'."
            )

    frames = []
    for parquet_file in parquet_files:
        frames.append(pd.read_parquet(parquet_file))

    dataset = pd.concat(frames, ignore_index=True)

    if len(dataset) != expected_records:
        raise RuntimeError(
            f"{dataset_name} contains {len(dataset):,} records, "
            f"but {expected_records:,} were expected. "
            "The cached download may be incomplete."
        )

    return dataset


# ============================================================
# DATA PROCESSING AND PREDICTION
# ============================================================

def extract_ground_truth(df):
    """
    Return binary ground-truth labels when the source contains them.
    BENIGN = 0; ATTACK = 1. Missing or invalid labels remain NaN.
    """
    if "Binary_Label" in df.columns:
        labels = pd.to_numeric(df["Binary_Label"], errors="coerce")
        labels = labels.where(labels.isin([0, 1]))
        return labels.astype("float64")

    if "Label" in df.columns:
        raw_labels = df["Label"].astype("string").str.strip()
        valid = raw_labels.notna() & (raw_labels != "")
        labels = pd.Series(np.nan, index=df.index, dtype="float64")
        labels.loc[valid] = (
            raw_labels.loc[valid].str.upper() != "BENIGN"
        ).astype(int)
        return labels

    return None


def analyse_traffic(dataframe, model, features):
    """
    Analyse an in-memory DataFrame. This supports both prepared
    Parquet datasets and user-uploaded CSV files.
    """
    df = dataframe.copy()
    df.columns = df.columns.astype(str).str.strip()

    original_rows = len(df)
    ground_truth = extract_ground_truth(df)

    missing_features = [feature for feature in features if feature not in df.columns]
    if missing_features:
        raise ValueError(
            f"The dataset is missing {len(missing_features)} required model "
            f"features. Examples: {missing_features[:8]}"
        )

    X = df.loc[:, features].copy()

    for column in features:
        X[column] = pd.to_numeric(X[column], errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan)
    valid_mask = X.notna().all(axis=1)

    X_valid = X.loc[valid_mask].copy()
    valid_records = df.loc[valid_mask].copy()

    if X_valid.empty:
        raise ValueError(
            "No valid traffic records could be analysed. "
            "Check that the dataset contains numeric values for the required features."
        )

    if ground_truth is not None:
        valid_ground_truth = ground_truth.loc[valid_mask]
    else:
        valid_ground_truth = None

    predictions = []
    probabilities = []

    total_batches = int(np.ceil(len(X_valid) / BATCH_SIZE))
    progress = st.progress(0)
    status = st.empty()

    # Find the probability column corresponding to class 1 (ATTACK).
    classes = list(getattr(model, "classes_", [0, 1]))
    if 1 not in classes:
        raise ValueError("The saved model does not contain the ATTACK class (1).")
    attack_class_index = classes.index(1)

    for batch_number, start in enumerate(
        range(0, len(X_valid), BATCH_SIZE), start=1
    ):
        end = min(start + BATCH_SIZE, len(X_valid))
        batch = X_valid.iloc[start:end]

        batch_predictions = model.predict(batch)
        batch_probabilities = model.predict_proba(batch)[:, attack_class_index]

        predictions.extend(batch_predictions)
        probabilities.extend(batch_probabilities)

        progress.progress(batch_number / total_batches)
        status.caption(
            f"Analysing traffic batch {batch_number} of {total_batches}..."
        )

    progress.empty()
    status.empty()

    results = valid_records.copy()
    predictions = np.asarray(predictions)
    probabilities = np.asarray(probabilities)

    results["Predicted_Status"] = np.where(
        predictions == 1, "ATTACK", "BENIGN"
    )
    results["Attack_Probability"] = (probabilities * 100).round(2)
    results["Risk_Level"] = pd.cut(
        results["Attack_Probability"],
        bins=[-0.001, 30, 70, 100.001],
        labels=["Low", "Medium", "High"],
    ).astype(str)

    if valid_ground_truth is not None:
        results["Ground_Truth"] = valid_ground_truth

    return results, original_rows, len(X_valid)


# ============================================================
# DISPLAY HELPERS
# ============================================================

def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(title, description=None):
    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True,
    )
    if description:
        st.caption(description)


def format_number(number):
    return f"{int(number):,}"


# ============================================================
# LOAD THE MODEL
# ============================================================

if not MODEL_PATH.exists():
    st.error(f"Model file not found: {MODEL_PATH}")
    st.stop()

if not FEATURE_PATH.exists():
    st.error(f"Model feature file not found: {FEATURE_PATH}")
    st.stop()

try:
    rf_model, model_features = load_model()
except Exception as error:
    st.error(f"Unable to load the detection model: {error}")
    st.stop()


# ============================================================
# SIDEBAR
# ============================================================


with st.sidebar:
    st.markdown(
        """
        <div style="text-align: center; margin-bottom: 15px;">
            <img
                src="assets/cybercomm-icon.png"
                style="
                    width: 180px;
                    height: 180px;
                    object-fit: contain;
                    display: block;
                    margin: 0 auto;
                "
            />
        </div>

        <div class="brand" style="text-align: center;">
            CyberComm <span class="brand-accent">Intelligence</span>
        </div>

        <div class="sidebar-caption" style="text-align: center;">
            AI-DRIVEN NETWORK THREAT DETECTION & ANALYTICS
        </div>
        """,
        unsafe_allow_html=True,
    )


    st.divider()

    st.markdown("### System Status")
    st.markdown(
        '<span class="status-online">● MODEL READY</span>',
        unsafe_allow_html=True,
    )

    st.markdown("")
    st.markdown("**Detection Engine**")
    st.caption("Random Forest Classifier")

    st.markdown("**Classification Mode**")
    st.caption("Binary: BENIGN / ATTACK")

    st.markdown("**Input Features**")
    st.caption(f"{len(model_features)} network traffic features")

    st.divider()

    st.markdown("### Select Testing Dataset")

    dataset_mode = st.radio(
        "Choose your data source",
        ["Prepared Datasets", "Upload My Own Dataset"],
        key="dataset_mode",
    )

    selected_dataset = None
    uploaded_file = None

    if dataset_mode == "Prepared Datasets":
        selected_dataset = st.selectbox(
            "Available datasets",
            list(DATASETS.keys()),
            format_func=lambda name: (
                f"{name} — {DATASETS[name]['records']:,} records"
            ),
        )
        st.caption(DATASETS[selected_dataset]["description"])
        st.caption(
            "The selected dataset is retrieved automatically. "
            "You do not need to download it yourself."
        )
    else:
        uploaded_file = st.file_uploader(
            "Upload a network traffic CSV",
            type=["csv"],
            help="Upload a CIC-IDS2017-compatible CSV containing the model's 78 features.",
        )
        st.caption(
            "Your CSV must contain all model input features. "
            "Ground-truth metrics are shown only if labels are included."
        )

    st.divider()

    st.markdown("### About")
    st.caption(
        "CyberComm Intelligence applies machine learning to network "
        "traffic analysis, threat detection and security analytics."
    )


# ============================================================
# MAIN HEADER
# ============================================================

st.markdown(
    """
    <div class="main-title">CyberComm Intelligence</div>
    <div class="main-subtitle">
        An AI-Driven Framework for Threat Detection and Analytics
        in Digital Communication Networks.
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# RUN TEST AND RETAIN RESULTS BETWEEN STREAMLIT RERUNS
# ============================================================

if "analysis_results" not in st.session_state:
    st.session_state.analysis_results = None
if "analysis_metadata" not in st.session_state:
    st.session_state.analysis_metadata = None

run_col, info_col = st.columns([1, 3])

with run_col:
    run_test = st.button(
        "▶ Run Test",
        type="primary",
        use_container_width=True,
    )

with info_col:
    if dataset_mode == "Prepared Datasets":
        st.caption(
            f"Selected: **{selected_dataset}** · "
            f"{DATASETS[selected_dataset]['records']:,} records"
        )
    else:
        st.caption(
            "Select a compatible CSV in the sidebar, then run the analysis."
        )

if run_test:
    try:
        if dataset_mode == "Prepared Datasets":
            with st.spinner(
                f"Retrieving {selected_dataset} from the dataset repository..."
            ):
                source_data = load_drive_dataset(selected_dataset)
            source_name = selected_dataset
        else:
            if uploaded_file is None:
                st.warning("Please upload a CSV file before running the test.")
                st.stop()

            with st.spinner("Reading the uploaded CSV file..."):
                source_data = pd.read_csv(uploaded_file, low_memory=False)
            source_name = uploaded_file.name

        with st.spinner("Preparing network traffic and running predictions..."):
            results, total_rows, valid_rows = analyse_traffic(
                source_data,
                rf_model,
                model_features,
            )

        st.session_state.analysis_results = results
        st.session_state.analysis_metadata = {
            "source_name": source_name,
            "total_rows": total_rows,
            "valid_rows": valid_rows,
        }

        st.success(f"Analysis completed successfully: {source_name}")

    except Exception as error:
        st.session_state.analysis_results = None
        st.session_state.analysis_metadata = None
        st.error(f"Traffic analysis failed: {error}")
        st.stop()


# ============================================================
# EMPTY STATE
# ============================================================

if st.session_state.analysis_results is None:
    st.markdown(
        """
        <div class="panel">
            <h3 style="color:#EAF1FC;">Welcome to CyberComm Intelligence</h3>
            <p style="color:#9CB0C8;">
                Your network traffic analysis and threat detection workspace is ready.
            </p>
            <p style="color:#9CB0C8;">
                Select one of the prepared testing datasets or upload your own
                compatible CSV file, then click <b>Run Test</b> to begin.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("")
    st.markdown("### Detection Capabilities")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            """
            <div class="panel">
                <h3 style="color:#43B8F5;">01</h3>
                <b>Traffic Classification</b>
                <p style="color:#91A6C0;">
                    Classify network flows as benign or potentially malicious.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="panel">
                <h3 style="color:#43B8F5;">02</h3>
                <b>Threat Intelligence</b>
                <p style="color:#91A6C0;">
                    Examine predicted attacks and their model-assigned risk scores.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
            <div class="panel">
                <h3 style="color:#43B8F5;">03</h3>
                <b>Security Analytics</b>
                <p style="color:#91A6C0;">
                    Explore traffic patterns and export analytical reports.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="footer">
            CYBERCOMM INTELLIGENCE · MACHINE LEARNING NETWORK SECURITY
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()


# ============================================================
# RESTORE THE CURRENT ANALYSIS
# ============================================================

results = st.session_state.analysis_results
metadata = st.session_state.analysis_metadata

total_rows = metadata["total_rows"]
valid_rows = metadata["valid_rows"]
source_name = metadata["source_name"]

total_flows = len(results)
attack_count = int((results["Predicted_Status"] == "ATTACK").sum())
benign_count = int((results["Predicted_Status"] == "BENIGN").sum())

attack_percentage = (
    attack_count / total_flows * 100 if total_flows else 0
)

high_risk_count = int((results["Risk_Level"] == "High").sum())
medium_risk_count = int((results["Risk_Level"] == "Medium").sum())
low_risk_count = int((results["Risk_Level"] == "Low").sum())

attack_results = results[results["Predicted_Status"] == "ATTACK"].copy()
benign_results = results[results["Predicted_Status"] == "BENIGN"].copy()

has_ground_truth = (
    "Ground_Truth" in results.columns
    and results["Ground_Truth"].notna().any()
)

if has_ground_truth:
    evaluation_data = results.dropna(subset=["Ground_Truth"]).copy()
    y_true = evaluation_data["Ground_Truth"].astype(int)
    y_pred = evaluation_data["Predicted_Status"].eq("ATTACK").astype(int)
    y_prob = evaluation_data["Attack_Probability"] / 100

    evaluation_count = len(evaluation_data)
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    roc_auc = (
        roc_auc_score(y_true, y_prob)
        if y_true.nunique() == 2
        else None
    )
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
else:
    evaluation_count = 0
    accuracy = precision = recall = f1 = roc_auc = None
    matrix = None


# ============================================================
# ANALYSIS CONTEXT
# ============================================================

st.markdown(
    f"""
    <div class="panel">
        <span style="color:#43B8F5;"><b>ANALYSIS SOURCE</b></span>
        <span style="color:#E5EAF3;">&nbsp; {source_name}</span>
        <br>
        <span style="color:#8FA3BE;font-size:0.82rem;">
            {total_rows:,} source records · {valid_rows:,} valid records analysed
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown("")


# ============================================================
# DASHBOARD NAVIGATION
# ============================================================

overview_tab, threat_tab, explorer_tab, reports_tab = st.tabs(
    [
        "◈ Overview",
        "⚠ Threat Intelligence",
        "⌕ Traffic Explorer",
        "▤ Reports",
    ]
)


# ============================================================
# OVERVIEW
# ============================================================

with overview_tab:
    st.markdown("### Network Security Overview")
    st.caption(
        "A summary of the traffic records processed by the machine-learning detection engine."
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card(
            "TOTAL FLOWS ANALYSED",
            format_number(total_flows),
            "Valid traffic records",
        )

    with c2:
        metric_card(
            "PREDICTED BENIGN",
            format_number(benign_count),
            "Classified as normal traffic",
        )

    with c3:
        metric_card(
            "PREDICTED ATTACKS",
            format_number(attack_count),
            "Classified as potentially malicious",
        )

    with c4:
        metric_card(
            "ATTACK RATE",
            f"{attack_percentage:.2f}%",
            "Share of analysed traffic",
        )

    st.markdown("")
    left, right = st.columns([1.05, 1])

    with left:
        section_heading(
            "Traffic Classification",
            "Distribution of model predictions.",
        )

        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_facecolor("#101C2E")
        ax.set_facecolor("#101C2E")

        values = [benign_count, attack_count]
        labels = ["Benign", "Attack"]

        if sum(values) > 0:
            ax.pie(
                values,
                labels=labels,
                autopct="%1.1f%%",
                startangle=90,
                colors=["#2CBF91", "#F05D6D"],
                wedgeprops={"width": 0.38, "edgecolor": "#101C2E"},
                textprops={"color": "#E5EAF3", "fontsize": 10},
            )
            ax.text(
                0,
                0,
                f"{total_flows:,}\nFlows",
                ha="center",
                va="center",
                color="white",
                fontsize=13,
                fontweight="bold",
            )
            ax.axis("equal")

        st.pyplot(fig)
        plt.close(fig)

    with right:
        section_heading(
            "Risk Distribution",
            "Model-assigned risk levels across all valid records.",
        )

        risk_data = pd.DataFrame(
            {
                "Risk Level": ["High", "Medium", "Low"],
                "Records": [
                    high_risk_count,
                    medium_risk_count,
                    low_risk_count,
                ],
            }
        ).set_index("Risk Level")

        st.bar_chart(risk_data, height=280)

        st.markdown(
            f"""
            <div class="panel">
                <span style="color:#F05D6D;">● High risk: {high_risk_count:,}</span>
                &nbsp;&nbsp;
                <span style="color:#E9B65B;">● Medium: {medium_risk_count:,}</span>
                &nbsp;&nbsp;
                <span style="color:#2CBF91;">● Low: {low_risk_count:,}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("")
    section_heading("Detection Summary")

    s1, s2, s3 = st.columns(3)

    with s1:
        st.metric("Source records", format_number(total_rows))

    with s2:
        st.metric("Valid records analysed", format_number(valid_rows))

    with s3:
        st.metric("Records excluded", format_number(total_rows - valid_rows))

    st.info(
        "Predicted attacks are model classifications, not confirmed security incidents. "
        "The attack rate is not a measure of model accuracy."
    )

    st.markdown("")
    section_heading(
        "Model Evaluation",
        "Performance measured against the dataset's supplied ground-truth labels.",
    )

    if has_ground_truth:
        m1, m2, m3, m4, m5 = st.columns(5)

        m1.metric("Accuracy", f"{accuracy * 100:.2f}%")
        m2.metric("Precision", f"{precision * 100:.2f}%")
        m3.metric("Recall", f"{recall * 100:.2f}%")
        m4.metric("F1-score", f"{f1 * 100:.2f}%")
        m5.metric(
            "ROC-AUC",
            f"{roc_auc:.5f}" if roc_auc is not None else "N/A",
        )

        st.caption(
            f"Evaluation based on {evaluation_count:,} records with usable ground-truth labels."
        )

        cm_col1, cm_col2 = st.columns([1, 1.2])

        with cm_col1:
            section_heading("Confusion Matrix")
            matrix_df = pd.DataFrame(
                matrix,
                index=["Actual BENIGN", "Actual ATTACK"],
                columns=["Predicted BENIGN", "Predicted ATTACK"],
            )
            st.dataframe(matrix_df, use_container_width=True)

        with cm_col2:
            section_heading("Classification Metrics")
            metrics_df = pd.DataFrame(
                {
                    "Metric": ["Accuracy", "Precision", "Recall", "F1-score"],
                    "Score": [accuracy, precision, recall, f1],
                }
            )
            st.dataframe(
                metrics_df.style.format({"Score": "{:.5f}"}),
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.warning(
            "Ground-truth labels were not found in this dataset. "
            "Accuracy, precision, recall, F1-score and ROC-AUC cannot be calculated. "
            "The dashboard is displaying model predictions only."
        )


# ============================================================
# THREAT INTELLIGENCE
# ============================================================

with threat_tab:
    st.markdown("### Threat Intelligence")
    st.caption(
        "Investigate traffic records classified as potentially malicious."
    )

    a, b, c = st.columns(3)

    with a:
        st.metric("Predicted attacks", format_number(attack_count))

    with b:
        st.metric("High-risk records", format_number(high_risk_count))

    with c:
        st.metric(
            "Average attack probability",
            f"{attack_results['Attack_Probability'].mean():.2f}%"
            if not attack_results.empty
            else "0.00%",
        )

    st.markdown("")
    section_heading(
        "Highest-Risk Traffic Records",
        "Records with the highest model-assigned probability of belonging to the ATTACK class.",
    )

    if attack_results.empty:
        st.success("No records were classified as attacks.")
    else:
        high_risk = attack_results.sort_values(
            "Attack_Probability",
            ascending=False,
        )

        display_limit = st.selectbox(
            "Number of records to display",
            [25, 50, 100, 250],
            index=2,
            key="threat_limit",
        )

        display_columns = [
            column
            for column in [
                "Destination Port",
                "Protocol",
                "Flow Duration",
                "Total Fwd Packets",
                "Total Backward Packets",
                "Flow Bytes/s",
                "Flow Packets/s",
                "Predicted_Status",
                "Attack_Probability",
                "Risk_Level",
            ]
            if column in high_risk.columns
        ]

        st.dataframe(
            high_risk[display_columns].head(display_limit),
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "⬇ Download Predicted Attack Records",
            data=attack_results.to_csv(index=False).encode("utf-8"),
            file_name="CyberComm_Predicted_Attacks.csv",
            mime="text/csv",
        )

    st.markdown("")
    section_heading(
        "Risk-Level Breakdown",
        "Distribution of model-assigned risk scores among predicted attacks.",
    )

    if not attack_results.empty:
        risk_counts = (
            attack_results["Risk_Level"]
            .value_counts()
            .reindex(["High", "Medium", "Low"], fill_value=0)
        )
        st.bar_chart(risk_counts, height=260)


# ============================================================
# TRAFFIC EXPLORER
# ============================================================

with explorer_tab:
    st.markdown("### Traffic Explorer")
    st.caption("Filter and inspect individual network traffic records.")

    filter_col, search_col = st.columns([1, 2])

    with filter_col:
        classification_filter = st.selectbox(
            "Classification",
            ["ALL", "ATTACK", "BENIGN"],
        )

    with search_col:
        search_text = st.text_input(
            "Search records",
            placeholder="Search visible text values...",
        )

    filtered = results

    if classification_filter != "ALL":
        filtered = filtered[
            filtered["Predicted_Status"] == classification_filter
        ]

    if search_text.strip():
        search_mask = filtered.astype(str).apply(
            lambda column: column.str.contains(
                search_text,
                case=False,
                na=False,
                regex=False,
            )
        ).any(axis=1)
        filtered = filtered.loc[search_mask]

    st.markdown("")
    st.metric("Matching records", format_number(len(filtered)))

    st.dataframe(
        filtered.head(1000),
        use_container_width=True,
        hide_index=True,
        height=520,
    )

    if len(filtered) > 1000:
        st.caption(
            "Showing the first 1,000 matching records. "
            "Use the export controls to download the full filtered result."
        )

    st.download_button(
        "⬇ Download Filtered Traffic",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="CyberComm_Filtered_Traffic.csv",
        mime="text/csv",
    )


# ============================================================
# REPORTS
# ============================================================

with reports_tab:
    st.markdown("### Security Reports")
    st.caption("Export the results of the current network traffic analysis.")

    st.markdown("")
    section_heading("Analysis Summary")

    summary_rows = [
        ("Analysis source", source_name),
        ("Total source records", total_rows),
        ("Valid records analysed", total_flows),
        ("Records excluded", total_rows - total_flows),
        ("Predicted benign traffic", benign_count),
        ("Predicted attacks", attack_count),
        ("Predicted attack percentage", f"{attack_percentage:.2f}%"),
        ("High-risk records", high_risk_count),
        ("Medium-risk records", medium_risk_count),
        ("Low-risk records", low_risk_count),
    ]

    if has_ground_truth:
        summary_rows.extend(
            [
                ("Evaluation records", evaluation_count),
                ("Accuracy", f"{accuracy * 100:.2f}%"),
                ("Precision", f"{precision * 100:.2f}%"),
                ("Recall", f"{recall * 100:.2f}%"),
                ("F1-score", f"{f1 * 100:.2f}%"),
                (
                    "ROC-AUC",
                    f"{roc_auc:.5f}" if roc_auc is not None else "Not available",
                ),
            ]
        )
    else:
        summary_rows.append(
            ("Ground-truth evaluation", "Not available — labels not supplied")
        )

    summary = pd.DataFrame(summary_rows, columns=["Metric", "Value"])

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("")
    section_heading("Export Reports")

    report_col1, report_col2 = st.columns(2)

    with report_col1:
        st.download_button(
            "⬇ Download Complete Analysis",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="CyberComm_Complete_Analysis.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with report_col2:
        st.download_button(
            "⬇ Download Attack Records",
            data=attack_results.to_csv(index=False).encode("utf-8"),
            file_name="CyberComm_Attack_Report.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.markdown("")
    st.info(
        "The exported attack report contains records predicted as ATTACK by the model. "
        "Investigate these predictions before treating them as confirmed security incidents."
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        <b>CYBERCOMM INTELLIGENCE</b><br>
        An AI-Driven Framework for Threat Detection and Analytics
        in Digital Communication Networks.<br><br>
        MACHINE LEARNING · NETWORK TRAFFIC ANALYSIS · CYBERSECURITY
    </div>
    """,
    unsafe_allow_html=True,
)
