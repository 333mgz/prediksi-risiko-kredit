import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="Prediksi Gagal Bayar Kartu Kredit",
    page_icon="💳",
    layout="wide"
)

@st.cache_resource
def load_artifact():
    artifact = joblib.load("model_credit_default.pkl")
    return artifact["model"], artifact["threshold"], artifact["features"]

model, threshold, feature_names = load_artifact()

st.title("💳 Sistem Prediksi Risiko Gagal Bayar Kartu Kredit")
st.caption("Implementasi Model Machine Learning (Tugas Besar Part 3)")

# Pilihan preset untuk mempermudah pengujian UI
preset = st.radio(
    "Mode Pengisian Data (pilih preset untuk uji coba cepat):",
    ["Manual / Default", "Simulasi Nasabah Lancar", "Simulasi Nasabah Berisiko Tinggi"],
    horizontal=True
)

if preset == "Simulasi Nasabah Lancar":
    def_limit = 150000
    def_pay = [-1, -1, -1, -1, 0, 0]
    def_bill = [12000, 10000, 8500, 9000, 7500, 6000]
    def_amt = [12000, 10000, 8500, 9000, 7500, 6000]
elif preset == "Simulasi Nasabah Berisiko Tinggi":
    def_limit = 30000
    def_pay = [2, 2, 3, 2, 1, 2]
    def_bill = [29500, 29000, 28500, 28000, 27500, 27000]
    def_amt = [0, 500, 0, 1000, 0, 500]
else:
    def_limit = 50000
    def_pay = [0, 0, 0, 0, 0, 0]
    def_bill = [10000, 10000, 10000, 10000, 10000, 10000]
    def_amt = [2000, 2000, 2000, 2000, 2000, 2000]

with st.form("form_prediksi"):
    st.subheader("1. Profil Nasabah & Limit Kredit")
    c1, c2, c3, c4, c5 = st.columns(5)
    limit_bal = c1.number_input("Limit Kredit (LIMIT_BAL)", min_value=10000, value=def_limit, step=10000)
    sex = c2.selectbox(
        "Jenis Kelamin (SEX)",
        options=[1, 2],
        format_func=lambda x: "1 - Laki-laki" if x == 1 else "2 - Perempuan"
    )
    education = c3.selectbox(
        "Pendidikan (EDUCATION)",
        options=[1, 2, 3, 4],
        index=1,
        format_func=lambda x: {1: "1 - Pascasarjana (S2/S3)", 2: "2 - Sarjana (S1)", 3: "3 - SMA", 4: "4 - Lainnya"}[x]
    )
    marriage = c4.selectbox(
        "Status Pernikahan (MARRIAGE)",
        options=[1, 2, 3],
        index=1,
        format_func=lambda x: {1: "1 - Menikah", 2: "2 - Lajang", 3: "3 - Lainnya"}[x]
    )
    age = c5.number_input("Usia (AGE)", min_value=18, max_value=100, value=30)

    st.subheader("2. Riwayat Status Pembayaran 6 Bulan Terakhir (PAY_1 s/d PAY_6)")
    st.caption("Keterangan: -1 = Bayar lunas tepat waktu, 0 = Revolving/bayar minimum, 1 = Telat 1 bulan, 2 = Telat 2 bulan, dst.")
    p_cols = st.columns(6)
    pay = [
        p_cols[i].number_input(f"PAY_{i+1}", min_value=-2, max_value=8, value=def_pay[i])
        for i in range(6)
    ]

    st.subheader("3. Jumlah Tagihan 6 Bulan Terakhir (BILL_AMT1 s/d BILL_AMT6)")
    b_cols = st.columns(6)
    bill = [
        b_cols[i].number_input(f"BILL_AMT{i+1}", value=def_bill[i], step=1000)
        for i in range(6)
    ]

    st.subheader("4. Jumlah Pembayaran 6 Bulan Terakhir (PAY_AMT1 s/d PAY_AMT6)")
    a_cols = st.columns(6)
    pay_amt = [
        a_cols[i].number_input(f"PAY_AMT{i+1}", min_value=0, value=def_amt[i], step=500)
        for i in range(6)
    ]

    submitted = st.form_submit_button("Analisis Risiko Gagal Bayar", type="primary", use_container_width=True)

if submitted:
    row = {
        "LIMIT_BAL": limit_bal,
        "SEX": sex,
        "EDUCATION": education,
        "MARRIAGE": marriage,
        "AGE": age,
    }
    for i in range(6):
        row[f"PAY_{i+1}"] = pay[i]
        row[f"BILL_AMT{i+1}"] = bill[i]
        row[f"PAY_AMT{i+1}"] = pay_amt[i]

    # 5 fitur engineering sesuai pipeline Part 2
    row["avg_delay"] = float(np.mean(pay))
    row["max_delay"] = int(np.max(pay))
    row["n_late"] = int(sum(1 for p in pay if p > 0))
    row["util_ratio"] = bill[0] / limit_bal if limit_bal > 0 else 0.0
    total_bill_pos = sum(max(b, 0) for b in bill)
    row["pay_ratio"] = sum(pay_amt) / (total_bill_pos + 1)

    input_df = pd.DataFrame([row])[feature_names]

    prob = float(model.predict_proba(input_df)[0][1])
    pred = 1 if prob >= threshold else 0

    st.divider()
    st.subheader("Hasil Evaluasi Model")
    m1, m2, m3 = st.columns(3)
    m1.metric("Probabilitas Gagal Bayar", f"{prob:.2%}")
    m2.metric("Threshold Keputusan", f"{threshold:.2f}")
    m3.metric("Rasio Pemakaian Limit", f"{row['util_ratio']:.1%}")

    if pred == 1:
        st.error("**Status: BERISIKO GAGAL BAYAR (DEFAULT)** — Nasabah diprediksi berpotensi menunggak pembayaran bulan depan.")
    else:
        st.success("**Status: AMAN (TIDAK DEFAULT)** — Nasabah diprediksi mampu melakukan pembayaran bulan depan.")
        