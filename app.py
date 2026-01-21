import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

# ==================================================
# CONFIG
# ==================================================
st.set_page_config(
    page_title="Prediksi Kualitas Air Minum",
    layout="wide"
)

st.title("Prediksi Kualitas Air Minum")
st.markdown(
    "Aplikasi Machine Learning menggunakan **Random Forest** "
    "untuk menentukan kelayakan air minum."
)

# ==================================================
# LOAD MODEL & DATA TEST (UNTUK VISUALISASI)
# ==================================================
@st.cache_resource
def load_model():
    return joblib.load("model_rf.pkl")

model = load_model()

# Dataset untuk evaluasi (WAJIB ADA)
@st.cache_data
def load_data():
    return pd.read_csv("water_potability.csv")

df = load_data()

X = df.drop("Potability", axis=1)
y = df["Potability"]

y_pred = model.predict(X)
y_proba = model.predict_proba(X)[:, 1]

# ==================================================
# SIDEBAR - INPUT USER
# ==================================================
st.sidebar.header("Input Parameter Air")

def user_input():
    ph = st.sidebar.number_input("pH", 0.0, 14.0, 7.0)
    hardness = st.sidebar.number_input("Hardness", 0.0, 500.0, 150.0)
    solids = st.sidebar.number_input("Solids", 0.0, 70000.0, 20000.0)
    chloramines = st.sidebar.number_input("Chloramines", 0.0, 15.0, 7.0)
    sulfate = st.sidebar.number_input("Sulfate", 0.0, 500.0, 300.0)
    conductivity = st.sidebar.number_input("Conductivity", 0.0, 800.0, 400.0)
    organic_carbon = st.sidebar.number_input("Organic Carbon", 0.0, 30.0, 10.0)
    trihalomethanes = st.sidebar.number_input("Trihalomethanes", 0.0, 120.0, 60.0)
    turbidity = st.sidebar.number_input("Turbidity", 0.0, 10.0, 4.0)

    data = {
        "ph": ph,
        "Hardness": hardness,
        "Solids": solids,
        "Chloramines": chloramines,
        "Sulfate": sulfate,
        "Conductivity": conductivity,
        "Organic_carbon": organic_carbon,
        "Trihalomethanes": trihalomethanes,
        "Turbidity": turbidity
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input()

# ==================================================
# PREDIKSI USER
# ==================================================
st.subheader("Hasil Prediksi")

if st.button("Prediksi"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]

    st.success(
        f"Hasil Prediksi: **{'LAYAK MINUM' if prediction == 1 else 'TIDAK LAYAK MINUM'}**"
    )

    st.write(f"Probabilitas Layak Minum: **{probability[1]*100:.2f}%**")
    st.write(f"Probabilitas Tidak Layak: **{probability[0]*100:.2f}%**")

# ==================================================
# EVALUASI MODEL
# ==================================================
st.header("Evaluasi Model")

col1, col2 = st.columns(2)

# --------------------------------------------------
# CONFUSION MATRIX
# --------------------------------------------------
with col1:
    st.subheader("Confusion Matrix")
    fig_cm, ax_cm = plt.subplots()
    cm = confusion_matrix(y, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax_cm)
    st.pyplot(fig_cm)

# --------------------------------------------------
# ROC & AUC
# --------------------------------------------------
with col2:
    st.subheader("ROC Curve & AUC")
    fpr, tpr, _ = roc_curve(y, y_proba)
    roc_auc = auc(fpr, tpr)

    fig_roc, ax_roc = plt.subplots()
    ax_roc.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax_roc.plot([0, 1], [0, 1], linestyle="--")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curve")
    ax_roc.legend()
    st.pyplot(fig_roc)

# ==================================================
# CLASSIFICATION REPORT (GRAFIK BAR)
# ==================================================
st.subheader("Classification Report")

report = classification_report(
    y, y_pred, output_dict=True
)
report_df = pd.DataFrame(report).transpose()

st.bar_chart(report_df[["precision", "recall", "f1-score"]])

# ==================================================
# AKURASI TRAINING & TEST
# ==================================================
st.subheader("Hasil Training Model")

train_score = model.score(X, y)
st.write(f"Akurasi Training & Testing Global: **{train_score:.4f}**")

# ==================================================
# UPLOAD CSV
# ==================================================
st.header("Prediksi Menggunakan File CSV")

uploaded_file = st.file_uploader(
    "Upload file CSV (tanpa kolom Potability)",
    type=["csv"]
)

if uploaded_file:
    data_upload = pd.read_csv(uploaded_file)
    preds = model.predict(data_upload)
    probs = model.predict_proba(data_upload)

    result = data_upload.copy()
    result["Prediksi"] = preds
    result["Probabilitas_Layak"] = probs[:, 1]

    st.dataframe(result)
