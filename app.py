import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from pipeline_ml_cf import (
    ATURAN_CF_DEFAULT,
    FITUR_KATEGORIK,
    FITUR_NUMERIK,
    buat_dataset_sintetis_kendari,
    jalankan_forward_chaining_cf,
    latih_dan_evaluasi_model,
    rekayasa_fitur_rasio,
)

st.set_page_config(
    page_title="Klasifikasi Pengeluaran Mahasiswa Perantau Kendari",
    layout="wide",
)

ARTIFACTS_DIR = "artifacts"


@st.cache_resource
def muat_atau_latih():
    ridge_path = os.path.join(ARTIFACTS_DIR, "ridge_classifier.joblib")
    knn_path = os.path.join(ARTIFACTS_DIR, "knn.joblib")
    eval_path = os.path.join(ARTIFACTS_DIR, "evaluasi_hasil.joblib")

    if not (os.path.exists(ridge_path) and os.path.exists(knn_path) and os.path.exists(eval_path)):
        df_init = buat_dataset_sintetis_kendari(n_samples=210, seed=42)
        latih_dan_evaluasi_model(df_init, ARTIFACTS_DIR)

    return (
        joblib.load(ridge_path),
        joblib.load(knn_path),
        joblib.load(eval_path),
    )


ridge_model, knn_model, eval_data = muat_atau_latih()

st.title("Klasifikasi Pola Pengeluaran Bulanan Mahasiswa Perantau Kendari")
st.caption(
    "Integrasi Ridge Classifier, KNN, dan Forward Chaining + Certainty Factor "
    "(dengan pemisahan fitur Transportasi dan Kuota/Pulsa)"
)

tab1, tab2, tab3 = st.tabs([
    "1. Simulasi & Rekomendasi Anggaran",
    "2. Evaluasi Ridge vs KNN",
    "3. Atur Parameter Certainty Factor (Live Q&A)",
])

# --- TAB 1: SIMULASI INPUT & INFERENSI ---
with tab1:
    col_in, col_out = st.columns([1.15, 1])

    with col_in:
        st.subheader("Input Data Bulanan Mahasiswa (Rp)")
        uang_saku = st.number_input("Total Uang Saku / Pemasukan Bulanan (Rp)", min_value=100_000, value=1_500_000, step=50_000)
        biaya_kost = st.number_input("Biaya Tempat Tinggal / Kost Bulanan (Rp)", min_value=0, value=600_000, step=50_000)
        makan = st.number_input("Pengeluaran Makan & Minum Bulanan (Rp)", min_value=0, value=550_000, step=25_000)
        transportasi = st.number_input("Pengeluaran Transportasi Bulanan (Rp)", min_value=0, value=250_000, step=25_000)
        kuota_pulsa = st.number_input("Pengeluaran Kuota / Pulsa Bulanan (Rp)", min_value=0, value=120_000, step=10_000)
        hiburan = st.number_input("Pengeluaran Hiburan / Jajan / Keinginan (Rp)", min_value=0, value=220_000, step=25_000)
        tabungan = st.number_input("Tabungan / Dana Disisihkan Bulanan (Rp)", min_value=0, value=50_000, step=25_000)

        jenis_tinggal = st.selectbox(
            "Jenis Tempat Tinggal di Kendari",
            ["Kost / Kontrakan", "Asrama / Pesantren / Pondok", "Menumpang Keluarga / Kerabat"],
        )
        dana_darurat = st.selectbox(
            "Status Dana Darurat",
            ["Tidak punya dana darurat", "Ya, punya dana darurat"],
        )
        frek_impulsif = st.slider("Frekuensi Jajan Impulsif per Minggu (Kali)", 0, 10, 3)
        sering_defisit = st.selectbox(
            "Frekuensi Kekurangan Dana Sebelum Akhir Bulan",
            options=[0, 1, 2, 3],
            format_func=lambda x: {
                0: "0 - Tidak pernah",
                1: "1 - Jarang",
                2: "2 - Sering",
                3: "3 - Sangat sering",
            }[x],
            index=1,
        )

    df_input = pd.DataFrame([{
        "jenis_tinggal": jenis_tinggal,
        "punya_dana_darurat": dana_darurat,
        "uang_saku_bulanan": uang_saku,
        "biaya_kost": biaya_kost,
        "pengeluaran_makan": makan,
        "pengeluaran_transportasi": transportasi,
        "pengeluaran_kuota_pulsa": kuota_pulsa,
        "pengeluaran_hiburan": hiburan,
        "tabungan_bulanan": tabungan,
        "frekuensi_impulsif": frek_impulsif,
        "sering_defisit": sering_defisit,
    }])
    df_fitur = rekayasa_fitur_rasio(df_input)
    X_single = df_fitur[FITUR_NUMERIK + FITUR_KATEGORIK]

    pred_ridge = ridge_model.predict(X_single)[0]
    pred_knn = knn_model.predict(X_single)[0]

    bobot_aktif = st.session_state.get("bobot_cf", ATURAN_CF_DEFAULT.copy())
    fakta_dict = df_fitur.iloc[0].to_dict()
    hasil_cf = jalankan_forward_chaining_cf(pred_ridge, pred_knn, fakta_dict, bobot_aktif)

    with col_out:
        st.subheader("Hasil Model ML & Mesin Aturan CF")
        m1, m2 = st.columns(2)
        m1.metric("Prediksi Ridge Classifier", pred_ridge)
        m2.metric("Prediksi KNN", pred_knn)

        st.metric("Certainty Factor (CF) Gabungan", f"{hasil_cf['cf_gabungan']:.4f}")

        st.markdown("**Ringkasan Rasio Pengeluaran:**")
        st.write({
            "Rasio Kebutuhan Pokok": f"{fakta_dict['rasio_kebutuhan_pokok']*100:.1f}%",
            "Rasio Transportasi": f"{fakta_dict['rasio_transportasi']*100:.1f}%",
            "Rasio Kuota/Pulsa": f"{fakta_dict['rasio_kuota_pulsa']*100:.1f}%",
            "Rasio Hiburan": f"{fakta_dict['rasio_hiburan']*100:.1f}%",
            "Rasio Sisa Saldo": f"{fakta_dict['rasio_sisa_saldo']*100:.1f}%",
        })

        st.markdown("**Rekomendasi Alokasi Anggaran:**")
        for rec in hasil_cf["rekomendasi"]:
            st.success(rec)

        st.markdown("**Aturan IF-THEN Terpicu (Forward Chaining):**")
        for kode, ket, cf_val in hasil_cf["aturan_terpicu"]:
            st.write(f"- **[{kode}]** {ket} *(CF = {cf_val:.2f})*")

# --- TAB 2: PERBANDINGAN EVALUASI MODEL ---
with tab2:
    st.subheader("Perbandingan Evaluasi Model pada Data Uji & Cross-Validation")
    ringkasan = eval_data["ringkasan"]

    tabel_rows = []
    for nama_m, r in ringkasan.items():
        tabel_rows.append({
            "Model": nama_m,
            "CV F1-Macro (Mean)": round(r["cv_f1_macro_mean"], 4),
            "CV F1-Macro (Std)": round(r["cv_f1_macro_std"], 4),
            "Test Accuracy": round(r["test_accuracy"], 4),
            "Test Precision (Macro)": round(r["test_precision_macro"], 4),
            "Test Recall (Macro)": round(r["test_recall_macro"], 4),
            "Test F1-Macro": round(r["test_f1_macro"], 4),
        })
    st.dataframe(pd.DataFrame(tabel_rows), use_container_width=True)

    c1, c2 = st.columns(2)
    labels_cm = ringkasan["Ridge Classifier"]["labels"]
    with c1:
        st.markdown("**Confusion Matrix — Ridge Classifier**")
        st.dataframe(pd.DataFrame(ringkasan["Ridge Classifier"]["confusion_matrix"], index=labels_cm, columns=labels_cm))
    with c2:
        st.markdown("**Confusion Matrix — KNN**")
        st.dataframe(pd.DataFrame(ringkasan["KNN"]["confusion_matrix"], index=labels_cm, columns=labels_cm))

# --- TAB 3: PANEL PENGUBAHAN PARAMETER CF SAAT TANYA JAWAB ---
with tab3:
    st.subheader("Penyesuaian Bobot Certainty Factor Aturan (Untuk Simulasi Tanya Jawab)")
    bobot_edit = {}
    cols = st.columns(3)
    for idx, (kode_r, nilai_awal) in enumerate(st.session_state.get("bobot_cf", ATURAN_CF_DEFAULT).items()):
        with cols[idx % 3]:
            bobot_edit[kode_r] = st.slider(
                f"CF {kode_r}",
                min_value=0.10,
                max_value=1.00,
                value=float(nilai_awal),
                step=0.05,
            )
    if st.button("Terapkan Perubahan Bobot CF"):
        st.session_state["bobot_cf"] = bobot_edit
        st.rerun()