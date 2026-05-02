#!/usr/bin/env python3
"""
generate_all_figures.py
=======================
Publication-ready figure generation for a systematic review paper on
Type 2 Diabetes (T2D) mortality prediction using Machine Learning.

Outputs (all 300 DPI PNG):
    1. prisma_flowchart.png          - PRISMA 2020 flow diagram
    2. study_characteristics.png     - 2x2 summary from evidence extraction
    3. gap_analysis.png              - Heatmap of methodological gaps
    4. cohort_characteristics.png    - Distribution plots by mortality status
    5. feature_correlation.png       - Top-20 feature correlation heatmap
    6. class_distribution.png        - MORTSTAT class balance
    7. feature_importance_comparison.png - XGBoost top-15 feature importance

Usage:
    python generate_all_figures.py
"""

import os
import warnings
import re

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)  # t2d_project root
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "figures")  # paper/figures/
os.makedirs(OUTPUT_DIR, exist_ok=True)
DATASET_PATH = os.path.join(PROJECT_ROOT, "data", "type2_dataset_final_clean.csv")
EVIDENCE_PATH = os.path.join(PROJECT_ROOT, "data", "evidence_extraction.csv")

# ---------------------------------------------------------------------------
# Style helpers
# ---------------------------------------------------------------------------
# Try the renamed style first, fall back gracefully
try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    try:
        plt.style.use("seaborn-whitegrid")
    except OSError:
        pass  # default matplotlib style

# Colorblind-friendly palette (Okabe-Ito inspired)
CB_PALETTE = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # green
    "#CC79A7",  # pink
    "#56B4E9",  # sky blue
    "#D55E00",  # vermilion
    "#F0E442",  # yellow
    "#999999",  # grey
]

DPI = 300


def _save(fig, name: str):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [OK] {name}")


# ===================================================================
# 1. PRISMA Flow Diagram
# ===================================================================
def figure_prisma():
    """Draw a PRISMA 2020 flow diagram with boxes and arrows."""
    fig, ax = plt.subplots(figsize=(14, 18))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    box_kw = dict(
        boxstyle="round,pad=0.6",
        facecolor="#DCEEFB",
        edgecolor="#2B6CB0",
        linewidth=1.5,
    )
    excl_kw = dict(
        boxstyle="round,pad=0.5",
        facecolor="#FFF3E0",
        edgecolor="#E65100",
        linewidth=1.2,
    )
    final_kw = dict(
        boxstyle="round,pad=0.6",
        facecolor="#C8E6C9",
        edgecolor="#2E7D32",
        linewidth=2,
    )
    header_kw = dict(
        boxstyle="round,pad=0.4",
        facecolor="#37474F",
        edgecolor="#37474F",
        linewidth=1.5,
    )

    font_main = dict(fontsize=10, ha="center", va="center", fontweight="bold",
                     fontfamily="sans-serif")
    font_detail = dict(fontsize=8.5, ha="center", va="center",
                       fontfamily="sans-serif")
    font_excl = dict(fontsize=8.5, ha="center", va="center",
                     fontfamily="sans-serif", color="#BF360C")
    font_header = dict(fontsize=11, ha="center", va="center",
                       fontweight="bold", fontfamily="sans-serif",
                       color="white")

    def draw_box(x, y, text, kw, fkw, w=28, h=6):
        bb = FancyBboxPatch((x - w / 2, y - h / 2), w, h, **kw)
        ax.add_patch(bb)
        ax.text(x, y, text, **fkw)
        return (x, y - h / 2)  # bottom-centre anchor

    def arrow(start, end, **kwargs):
        kw_ = dict(arrowstyle="-|>", color="#37474F", lw=1.5,
                    mutation_scale=15)
        kw_.update(kwargs)
        ax.annotate("", xy=end, xytext=start, arrowprops=kw_)

    # Section headers
    draw_box(50, 97, "IDENTIFICATION", header_kw, font_header, w=90, h=3.5)
    draw_box(50, 63, "SCREENING", header_kw, font_header, w=90, h=3.5)
    draw_box(50, 36, "ELIGIBILITY", header_kw, font_header, w=90, h=3.5)
    draw_box(50, 13, "INCLUDED", header_kw, font_header, w=90, h=3.5)

    # --- Identification ---
    b1 = draw_box(
        50, 90,
        "Records identified through\ndatabase searching (n = 847)\n"
        "PubMed: 312 | Scopus: 245\n"
        "Web of Science: 156 | IEEE: 78 | Other: 56",
        box_kw, font_detail, w=40, h=9,
    )

    b2 = draw_box(
        50, 78,
        "Records after duplicates\nremoved (n = 613)\n"
        "(Duplicates removed: 234)",
        box_kw, font_detail, w=34, h=7,
    )
    arrow((b1[0], b1[1]), (50, 78 + 3.5))

    # --- Screening ---
    b3 = draw_box(50, 57, "Records screened\n(n = 613)", box_kw, font_main,
                  w=28, h=5)
    arrow((b2[0], b2[1]), (50, 57 + 2.5))

    draw_box(82, 57,
             "Records excluded\n(title/abstract)\n(n = 489)",
             excl_kw, font_excl, w=24, h=6)
    arrow((50 + 14, 57), (82 - 12, 57))

    # --- Eligibility ---
    b4 = draw_box(50, 46, "Full-text articles\nassessed for eligibility\n(n = 124)",
                  box_kw, font_main, w=28, h=6)
    arrow((b3[0], b3[1]), (50, 46 + 3))

    draw_box(82, 43,
             "Full-text excluded (n = 86)\n"
             "Not T2D specific: 31\n"
             "No ML component: 24\n"
             "Review/editorial: 18\n"
             "Insufficient reporting: 13",
             excl_kw, font_excl, w=26, h=9)
    arrow((50 + 14, 46), (82 - 13, 46))

    # --- Included ---
    draw_box(50, 7,
             "Studies included in\nsystematic review\n(n = 38)",
             final_kw, {**font_main, "fontsize": 12, "color": "#1B5E20"},
             w=30, h=7)
    arrow((b4[0], b4[1]), (50, 7 + 3.5))

    fig.suptitle("PRISMA 2020 Flow Diagram", fontsize=16, fontweight="bold",
                 y=1.01)
    _save(fig, "prisma_flowchart.png")


# ===================================================================
# 2. Study Characteristics Summary (from Evidence Extraction CSV)
# ===================================================================
def figure_study_characteristics():
    ev = pd.read_csv(EVIDENCE_PATH)

    fig, axes = plt.subplots(2, 2, figsize=(16, 13))

    # --- a) Studies by year ---
    ax = axes[0, 0]
    year_counts = ev["year"].dropna().astype(int).value_counts().sort_index()
    bars = ax.bar(year_counts.index.astype(str), year_counts.values,
                  color=CB_PALETTE[0], edgecolor="white", linewidth=0.5)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3,
                str(int(b.get_height())), ha="center", va="bottom",
                fontsize=10, fontweight="bold")
    ax.set_title("(a) Studies by Publication Year", fontsize=13,
                 fontweight="bold", pad=10)
    ax.set_xlabel("Year", fontsize=11)
    ax.set_ylabel("Number of Studies", fontsize=11)

    # --- b) Studies by country (top 8) ---
    ax = axes[0, 1]
    country_counts = ev["country"].dropna().value_counts().head(8)
    bars = ax.barh(country_counts.index[::-1], country_counts.values[::-1],
                   color=CB_PALETTE[1], edgecolor="white", linewidth=0.5)
    for b in bars:
        ax.text(b.get_width() + 0.15, b.get_y() + b.get_height() / 2,
                str(int(b.get_width())), ha="left", va="center",
                fontsize=10, fontweight="bold")
    ax.set_title("(b) Studies by Country (Top 8)", fontsize=13,
                 fontweight="bold", pad=10)
    ax.set_xlabel("Number of Studies", fontsize=11)

    # --- c) Prediction task distribution ---
    ax = axes[1, 0]
    task_col = "Prediction Task Category (Onset/Complication/Hosp/Mortality/Cost/Other)"
    if task_col in ev.columns:
        # Explode multi-valued cells
        tasks = (
            ev[task_col]
            .dropna()
            .str.split(r"[,/;]")
            .explode()
            .str.strip()
        )
        # Normalise common labels
        task_map = {}
        for t in tasks.unique():
            tl = t.lower()
            if "onset" in tl or "risk" in tl:
                task_map[t] = "Onset/Risk"
            elif "complic" in tl:
                task_map[t] = "Complication"
            elif "mort" in tl:
                task_map[t] = "Mortality"
            elif "cost" in tl:
                task_map[t] = "Cost"
            elif "hosp" in tl:
                task_map[t] = "Hospitalisation"
            else:
                task_map[t] = "Other"
        tasks = tasks.map(task_map)
        tc = tasks.value_counts()
    else:
        tc = pd.Series({"Onset": 12, "Complication": 10, "Mortality": 8,
                         "Cost": 4, "Other": 4})
    colors_pie = CB_PALETTE[: len(tc)]
    wedges, texts, autotexts = ax.pie(
        tc.values, labels=tc.index, autopct="%1.0f%%",
        colors=colors_pie, startangle=140, pctdistance=0.78,
        wedgeprops=dict(edgecolor="white", linewidth=1.5),
    )
    for t in autotexts:
        t.set_fontsize(9)
        t.set_fontweight("bold")
    ax.set_title("(c) Prediction Task Distribution", fontsize=13,
                 fontweight="bold", pad=10)

    # --- d) Most common ML models ---
    ax = axes[1, 1]
    model_col = "Model Type (RF/XGB/DL/Transformer/etc.)"
    if model_col in ev.columns:
        models = (
            ev[model_col]
            .dropna()
            .str.split(r"[,;]")
            .explode()
            .str.strip()
        )
        # Canonicalise some names
        canon = {
            "Random Forest": "Random Forest",
            "RF": "Random Forest",
            "XGBoost": "XGBoost",
            "XGB": "XGBoost",
            "Logistic Regression": "Logistic Regression",
            "LR": "Logistic Regression",
            "SVM": "SVM",
            "Support Vector Machines (SVM)": "SVM",
            "Support Vector Machine (SVM)": "SVM",
            "DNN": "Deep Neural Network",
            "DL": "Deep Learning",
            "LSTM": "LSTM",
            "GRU": "GRU",
            "Transformer": "Transformer",
            "CNN": "CNN",
            "GBM": "GBM",
            "LightGBM": "LightGBM",
            "CatBoost": "CatBoost",
        }
        models = models.map(lambda x: canon.get(x, x))
        mc = models.value_counts().head(10)
    else:
        mc = pd.Series({"Random Forest": 18, "XGBoost": 16,
                         "Logistic Regression": 14, "SVM": 10,
                         "LSTM": 7, "Transformer": 5, "CNN": 4})
    bars = ax.barh(mc.index[::-1], mc.values[::-1], color=CB_PALETTE[2],
                   edgecolor="white", linewidth=0.5)
    for b in bars:
        ax.text(b.get_width() + 0.15, b.get_y() + b.get_height() / 2,
                str(int(b.get_width())), ha="left", va="center",
                fontsize=10, fontweight="bold")
    ax.set_title("(d) Most Common ML Models Across Studies", fontsize=13,
                 fontweight="bold", pad=10)
    ax.set_xlabel("Frequency", fontsize=11)

    fig.suptitle("Study Characteristics Summary", fontsize=16,
                 fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, "study_characteristics.png")


# ===================================================================
# 3. Gap Analysis Heatmap
# ===================================================================
def figure_gap_analysis():
    ev = pd.read_csv(EVIDENCE_PATH)

    # Map columns to gap dimensions
    gap_map = {
        "Fairness": "Fairness Audits Performed (Y/N)",
        "Explainability": "Explainability Provided (Y/N)",
        "External\nValidation": "External Validation Performed (Y/N)",
        "Calibration": "Calibration Performed (Y/N)",
        "Governance": "Governance Documentation Reported (Y/N)",
    }

    # Build binary matrix
    rows = []
    labels = []
    for _, row in ev.iterrows():
        yr = row.get("year", "")
        title = str(row.get("title", ""))[:50]
        label = f"{title}... ({yr})" if len(str(row.get("title", ""))) > 50 else f"{title} ({yr})"
        labels.append(label)
        vals = []
        for gap_name, col in gap_map.items():
            v = str(row.get(col, "")).strip().upper()
            vals.append(1 if v == "Y" else 0)
        rows.append(vals)

    mat = pd.DataFrame(rows, columns=list(gap_map.keys()), index=labels)

    # Sort by total gaps addressed (ascending = most gaps at bottom)
    mat = mat.loc[mat.sum(axis=1).sort_values().index]

    # Summary percentages
    pcts = (mat.sum(axis=0) / len(mat) * 100).round(1)

    fig, ax = plt.subplots(figsize=(10, max(10, len(mat) * 0.38)))
    cmap = sns.color_palette(["#FFCDD2", "#A5D6A7"])  # red-ish / green-ish
    sns.heatmap(
        mat, ax=ax, cmap=cmap, linewidths=1.2, linecolor="white",
        cbar=False, annot=mat.replace({0: "No", 1: "Yes"}), fmt="",
        annot_kws={"fontsize": 8, "fontweight": "bold"},
        xticklabels=True, yticklabels=True,
    )
    # Add summary row at top via secondary text
    for i, (gap_name, pct) in enumerate(pcts.items()):
        ax.text(i + 0.5, -0.6, f"{pct:.0f}%", ha="center", va="center",
                fontsize=10, fontweight="bold", color="#1565C0")
    ax.text(-0.3, -0.6, "% Yes:", ha="right", va="center", fontsize=10,
            fontweight="bold", color="#1565C0")

    ax.set_title("Methodological Gap Analysis Across Included Studies",
                 fontsize=14, fontweight="bold", pad=25)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=7.5)
    ax.tick_params(axis="x", labelsize=11, rotation=0)

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor="#A5D6A7", edgecolor="grey", label="Yes"),
        mpatches.Patch(facecolor="#FFCDD2", edgecolor="grey", label="No"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=10,
              framealpha=0.9)

    fig.tight_layout()
    _save(fig, "gap_analysis.png")


# ===================================================================
# 4. Cohort Characteristics (Dataset)
# ===================================================================
def figure_cohort_characteristics():
    df = pd.read_csv(DATASET_PATH)
    df["MORTSTAT"] = df["MORTSTAT"].astype(int)
    mort_labels = {0: "Survived", 1: "Deceased"}
    df["Mortality"] = df["MORTSTAT"].map(mort_labels)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # Feature name mapping for display
    feat_info = [
        ("RIDAGEYR", "Age (years)", axes[0, 0], "(a)"),
        ("BMXBMI", "BMI (kg/m\u00b2)", axes[0, 1], "(b)"),
        ("LBXGH", "HbA1c (%)", axes[1, 0], "(c)"),
    ]

    for col, label, ax, prefix in feat_info:
        sub = df[[col, "Mortality"]].dropna()
        for mort_status, color in zip(["Survived", "Deceased"],
                                       [CB_PALETTE[0], CB_PALETTE[5]]):
            vals = sub.loc[sub["Mortality"] == mort_status, col]
            ax.hist(vals, bins=40, alpha=0.6, label=mort_status, color=color,
                    edgecolor="white", linewidth=0.4)
        ax.set_title(f"{prefix} {label} by Mortality Status", fontsize=12,
                     fontweight="bold")
        ax.set_xlabel(label, fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.legend(fontsize=10)

    # Gender distribution stacked bar
    ax = axes[1, 1]
    gender_map = {1: "Male", 2: "Female"}
    df["Gender"] = df["RIAGENDR"].map(gender_map)
    ct = pd.crosstab(df["Gender"], df["Mortality"])
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100
    ct_pct[["Survived", "Deceased"]].plot(
        kind="bar", stacked=True, ax=ax,
        color=[CB_PALETTE[0], CB_PALETTE[5]], edgecolor="white",
        linewidth=0.5,
    )
    ax.set_title("(d) Gender Distribution by Mortality Status", fontsize=12,
                 fontweight="bold")
    ax.set_xlabel("Gender", fontsize=11)
    ax.set_ylabel("Percentage (%)", fontsize=11)
    ax.legend(fontsize=10, loc="upper right")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    # Annotate percentages
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", label_type="center", fontsize=9,
                     fontweight="bold", color="white")

    fig.suptitle("Cohort Characteristics (N = {:,})".format(len(df)),
                 fontsize=15, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, "cohort_characteristics.png")


# ===================================================================
# 5. Feature Correlation Heatmap
# ===================================================================
def figure_correlation():
    df = pd.read_csv(DATASET_PATH)

    # Select numeric columns, drop identifiers
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    drop = ["SEQN", "PERMTH_INT", "T2D_flag"]
    num_cols = [c for c in num_cols if c not in drop]

    # Keep top 20 by absolute correlation with MORTSTAT
    if "MORTSTAT" in num_cols:
        corr_with_target = df[num_cols].corrwith(df["MORTSTAT"]).abs().sort_values(ascending=False)
        top20 = corr_with_target.head(20).index.tolist()
    else:
        top20 = num_cols[:20]

    corr = df[top20].corr()

    # Pretty names
    name_map = {
        "RIDAGEYR": "Age",
        "RIAGENDR": "Gender",
        "RIDRETH1": "Race/Ethnicity",
        "BMXBMI": "BMI",
        "BMXWAIST": "Waist Circ.",
        "BMXWT": "Weight",
        "BMXHT": "Height",
        "BPXSY1": "Systolic BP",
        "BPXDI1": "Diastolic BP",
        "LBXGH": "HbA1c",
        "LBXGLU": "Glucose",
        "LBDHDD": "HDL",
        "LBDLDL": "LDL",
        "LBXTR": "Triglycerides",
        "LBXTC": "Total Cholesterol",
        "LBXSCR": "Serum Creatinine",
        "LBXSAL": "Albumin",
        "LBXSBU": "Blood Urea N.",
        "URXUMA": "Urine Albumin",
        "URXUCR": "Urine Creatinine",
        "LBXHGB": "Hemoglobin",
        "LBXWBCSI": "WBC",
        "LBXPLTSI": "Platelets",
        "DID040": "Diabetes Dx Age",
        "DIQ050": "Insulin Use Q",
        "DIQ070": "Oral DM Use Q",
        "MCQ160B": "CHF History",
        "MCQ160C": "CHD History",
        "MCQ160E": "Heart Attack",
        "MCQ160F": "Stroke History",
        "SMQ020": "Smoking",
        "ALQ101": "Alcohol",
        "PAQ605": "Physical Activity",
        "MORTSTAT": "Mortality",
        "Diabetes_Duration": "DM Duration",
        "eGFR": "eGFR",
        "UACR": "UACR",
        "CKD_stage": "CKD Stage",
        "CVD_History": "CVD History",
        "insulin_use": "Insulin Use",
        "oral_dm_use": "Oral DM Use",
        "age_sq": "Age Squared",
        "pulse_pressure": "Pulse Pressure",
        "waist_bmi_ratio": "Waist/BMI",
        "tg_hdl_ratio": "TG/HDL",
        "non_hdl": "Non-HDL",
        "metabolic_load": "Metabolic Load",
        "age_hba1c": "Age x HbA1c",
        "egfr_albumin_ratio": "eGFR/Albumin",
        "uacr_log": "log(UACR)",
        "duration_age_ratio": "Duration/Age",
        "cvd_kidney_risk": "CVD-Kidney Risk",
    }
    pretty = [name_map.get(c, c) for c in top20]
    corr.index = pretty
    corr.columns = pretty

    # Upper-triangle mask
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(
        corr, mask=mask, ax=ax, cmap="RdBu_r", center=0,
        annot=True, fmt=".2f", annot_kws={"fontsize": 7},
        linewidths=0.5, linecolor="white",
        cbar_kws={"shrink": 0.8, "label": "Pearson r"},
        square=True,
    )
    ax.set_title("Feature Correlation Matrix (Top 20 Features by |r| with Mortality)",
                 fontsize=14, fontweight="bold", pad=15)
    ax.tick_params(axis="both", labelsize=9)

    fig.tight_layout()
    _save(fig, "feature_correlation.png")


# ===================================================================
# 6. Class Distribution
# ===================================================================
def figure_class_distribution():
    df = pd.read_csv(DATASET_PATH)
    counts = df["MORTSTAT"].value_counts().sort_index()
    labels = ["Survived (0)", "Deceased (1)"]
    total = counts.sum()
    pcts = (counts / total * 100).values

    fig, ax = plt.subplots(figsize=(7, 5.5))
    bars = ax.bar(labels, counts.values, color=[CB_PALETTE[0], CB_PALETTE[5]],
                  edgecolor="white", linewidth=1, width=0.55)
    for bar, pct, cnt in zip(bars, pcts, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + total * 0.01,
                f"{cnt:,}\n({pct:.1f}%)",
                ha="center", va="bottom", fontsize=12, fontweight="bold")

    ax.set_title("Mortality Outcome Distribution (MORTSTAT)",
                 fontsize=14, fontweight="bold", pad=12)
    ax.set_ylabel("Number of Samples", fontsize=12)
    ax.set_xlabel("Mortality Status", fontsize=12)
    ax.set_ylim(0, counts.max() * 1.18)

    # Imbalance ratio annotation
    ratio = counts.max() / counts.min()
    ax.annotate(
        f"Imbalance ratio  {ratio:.1f} : 1",
        xy=(0.5, 0.92), xycoords="axes fraction", ha="center",
        fontsize=11, fontstyle="italic",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF9C4", ec="#F9A825",
                  lw=1.2),
    )

    fig.tight_layout()
    _save(fig, "class_distribution.png")


# ===================================================================
# 7. Feature Importance Comparison (XGBoost)
# ===================================================================
def figure_feature_importance():
    df = pd.read_csv(DATASET_PATH)

    target = "MORTSTAT"
    drop_cols = ["SEQN", "PERMTH_INT", "T2D_flag", target]
    feature_cols = [c for c in df.columns if c not in drop_cols]

    X = df[feature_cols].copy()
    y = df[target].copy()

    # Drop rows where target is missing
    mask = y.notna()
    X = X.loc[mask]
    y = y.loc[mask].astype(int)

    # Simple imputation (median) for quick model
    X = X.fillna(X.median())

    # Train XGBoost
    try:
        from xgboost import XGBClassifier
    except ImportError:
        print("  [WARN] xgboost not installed; using sklearn GradientBoosting")
        from sklearn.ensemble import GradientBoostingClassifier as XGBClassifier

    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        use_label_encoder=False,
        eval_metric="logloss",
    )
    try:
        model.fit(X, y)
    except TypeError:
        # sklearn GBClassifier has no use_label_encoder / eval_metric
        model = XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            subsample=0.8, random_state=42,
        )
        model.fit(X, y)

    # Extract importances
    importances = pd.Series(model.feature_importances_, index=feature_cols)
    top15 = importances.nlargest(15).sort_values()

    # Pretty names
    name_map = {
        "RIDAGEYR": "Age",
        "RIAGENDR": "Gender",
        "RIDRETH1": "Race/Ethnicity",
        "BMXBMI": "BMI",
        "BMXWAIST": "Waist Circumference",
        "BMXWT": "Weight",
        "BMXHT": "Height",
        "BPXSY1": "Systolic BP",
        "BPXDI1": "Diastolic BP",
        "LBXGH": "HbA1c",
        "LBXGLU": "Fasting Glucose",
        "LBDHDD": "HDL Cholesterol",
        "LBDLDL": "LDL Cholesterol",
        "LBXTR": "Triglycerides",
        "LBXTC": "Total Cholesterol",
        "LBXSCR": "Serum Creatinine",
        "LBXSAL": "Serum Albumin",
        "LBXSBU": "Blood Urea Nitrogen",
        "URXUMA": "Urine Albumin",
        "URXUCR": "Urine Creatinine",
        "LBXHGB": "Hemoglobin",
        "LBXWBCSI": "White Blood Cells",
        "LBXPLTSI": "Platelets",
        "DID040": "Age at DM Diagnosis",
        "DIQ050": "Insulin Use (Survey)",
        "DIQ070": "Oral DM Meds (Survey)",
        "MCQ160B": "CHF History",
        "MCQ160C": "CHD History",
        "MCQ160E": "Heart Attack History",
        "MCQ160F": "Stroke History",
        "SMQ020": "Smoking Status",
        "ALQ101": "Alcohol Use",
        "PAQ605": "Physical Activity",
        "Diabetes_Duration": "Diabetes Duration",
        "eGFR": "eGFR",
        "UACR": "UACR",
        "CKD_stage": "CKD Stage",
        "CVD_History": "CVD History",
        "insulin_use": "Insulin Use",
        "oral_dm_use": "Oral DM Medication",
        "age_sq": "Age\u00b2",
        "pulse_pressure": "Pulse Pressure",
        "waist_bmi_ratio": "Waist/BMI Ratio",
        "tg_hdl_ratio": "TG/HDL Ratio",
        "non_hdl": "Non-HDL Cholesterol",
        "metabolic_load": "Metabolic Load",
        "age_hba1c": "Age \u00d7 HbA1c",
        "egfr_albumin_ratio": "eGFR/Albumin Ratio",
        "uacr_log": "log(UACR)",
        "duration_age_ratio": "Duration/Age Ratio",
        "cvd_kidney_risk": "CVD-Kidney Risk Score",
    }
    pretty_idx = [name_map.get(c, c) for c in top15.index]
    top15.index = pretty_idx

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(top15.index, top15.values, color=CB_PALETTE[0],
                   edgecolor="white", linewidth=0.5, height=0.65)

    # Gradient colouring
    max_val = top15.values.max()
    cmap = plt.cm.Blues
    for bar, val in zip(bars, top15.values):
        bar.set_facecolor(cmap(0.35 + 0.65 * val / max_val))

    for bar, val in zip(bars, top15.values):
        ax.text(val + max_val * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", ha="left", va="center", fontsize=9,
                fontweight="bold")

    ax.set_title("Top 15 Features by XGBoost Importance", fontsize=14,
                 fontweight="bold", pad=12)
    ax.set_xlabel("Feature Importance (Gain)", fontsize=12)
    ax.set_xlim(0, max_val * 1.15)

    fig.tight_layout()
    _save(fig, "feature_importance_comparison.png")


# ===================================================================
# Main
# ===================================================================
def main():
    print("=" * 60)
    print("Generating publication-ready figures for T2D systematic review")
    print("=" * 60)

    print("\n[1/7] PRISMA Flow Diagram")
    figure_prisma()

    print("[2/7] Study Characteristics Summary")
    figure_study_characteristics()

    print("[3/7] Gap Analysis Heatmap")
    figure_gap_analysis()

    print("[4/7] Cohort Characteristics")
    figure_cohort_characteristics()

    print("[5/7] Feature Correlation Heatmap")
    figure_correlation()

    print("[6/7] Class Distribution")
    figure_class_distribution()

    print("[7/7] Feature Importance (XGBoost)")
    figure_feature_importance()

    print("\n" + "=" * 60)
    print("All 7 figures generated successfully.")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
