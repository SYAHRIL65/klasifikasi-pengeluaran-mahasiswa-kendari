import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import RidgeClassifier


# ==============================================================================
# 1. PEMBUATAN / PEMUATAN DATASET & REKAYASA FITUR (TRANSPORTASI & KUOTA TERPISAH)
# ==============================================================================
def buat_dataset_sintetis_kendari(n_samples: int = 210, seed: int = 42) -> pd.DataFrame:
    """
    Membangkitkan dataset tabular terkalibrasi kondisi mahasiswa perantau di Kendari
    dengan pemisahan eksplisit antara pengeluaran transportasi dan kuota/pulsa.
    Dapat diganti dengan CSV asli hasil Google Form setelah pembersihan kolom.
    """
    rng = np.random.default_rng(seed)

    jenis_tinggal = rng.choice(
        ["Kost / Kontrakan", "Asrama / Pesantren / Pondok", "Menumpang Keluarga / Kerabat"],
        size=n_samples,
        p=[0.65, 0.15, 0.20],
    )
    punya_dana_darurat = rng.choice(
        ["Ya, punya dana darurat", "Tidak punya dana darurat"],
        size=n_samples,
        p=[0.38, 0.62],
    )
    frekuensi_impulsif = rng.choice(
        [1, 3, 5, 7],  # wakil numerik dari 0-1, 2-3, 4-5, >5 kali/minggu
        size=n_samples,
        p=[0.25, 0.35, 0.25, 0.15],
    )
    sering_defisit = rng.choice(
        [0, 1, 2, 3],  # 0: tidak pernah, 1: jarang, 2: sering, 3: sangat sering
        size=n_samples,
        p=[0.20, 0.32, 0.30, 0.18],
    )

    # Pemasukan bulanan (Rp)
    uang_saku = rng.integers(800_000, 2_600_000, size=n_samples)

    # Biaya kost berdasarkan jenis tempat tinggal
    biaya_kost = []
    for t in jenis_tinggal:
        if t == "Kost / Kontrakan":
            biaya_kost.append(int(rng.integers(450_000, 950_000)))
        elif t == "Asrama / Pesantren / Pondok":
            biaya_kost.append(int(rng.integers(250_000, 550_000)))
        else:
            biaya_kost.append(int(rng.integers(0, 200_000)))
    biaya_kost = np.array(biaya_kost)

    # Pengeluaran makan, transportasi (terpisah), kuota/pulsa (terpisah), hiburan, dan tabungan
    pengeluaran_makan = np.round(uang_saku * rng.uniform(0.24, 0.48, size=n_samples), -3).astype(int)
    pengeluaran_transportasi = np.round(uang_saku * rng.uniform(0.06, 0.24, size=n_samples), -3).astype(int)
    pengeluaran_kuota_pulsa = np.round(uang_saku * rng.uniform(0.04, 0.16, size=n_samples), -3).astype(int)
    pengeluaran_hiburan = np.round(
        uang_saku * rng.uniform(0.04, 0.32, size=n_samples) + (frekuensi_impulsif - 2) * 35_000,
        -3,
    ).clip(min=0).astype(int)

    total_pengeluaran = (
        biaya_kost
        + pengeluaran_makan
        + pengeluaran_transportasi
        + pengeluaran_kuota_pulsa
        + pengeluaran_hiburan
    )
    sisa_saldo = uang_saku - total_pengeluaran
    tabungan_bulanan = np.where(
        sisa_saldo > 0,
        np.round(sisa_saldo * rng.uniform(0.15, 0.65, size=n_samples), -3).astype(int),
        0,
    )

    df = pd.DataFrame({
        "jenis_tinggal": jenis_tinggal,
        "punya_dana_darurat": punya_dana_darurat,
        "uang_saku_bulanan": uang_saku,
        "biaya_kost": biaya_kost,
        "pengeluaran_makan": pengeluaran_makan,
        "pengeluaran_transportasi": pengeluaran_transportasi,
        "pengeluaran_kuota_pulsa": pengeluaran_kuota_pulsa,
        "pengeluaran_hiburan": pengeluaran_hiburan,
        "tabungan_bulanan": tabungan_bulanan,
        "frekuensi_impulsif": frekuensi_impulsif,
        "sering_defisit": sering_defisit,
    })

    df = rekayasa_fitur_rasio(df)

    # Penentuan label kelas pola pengeluaran (0: Hemat/Terkendali, 1: Seimbang/Moderat, 2: Boros/Defisit)
    labels = []
    for _, row in df.iterrows():
        skor_boros = 0
        if row["rasio_sisa_saldo"] < 0.05 or row["sering_defisit"] >= 2:
            skor_boros += 2
        if row["rasio_hiburan"] > 0.22 or row["frekuensi_impulsif"] >= 5:
            skor_boros += 2
        if row["rasio_transportasi"] > 0.20 or row["rasio_kuota_pulsa"] > 0.13:
            skor_boros += 1

        if skor_boros >= 3:
            labels.append("Boros / Defisit")
        elif skor_boros == 2 or (0.05 <= row["rasio_sisa_saldo"] < 0.18):
            labels.append("Seimbang / Moderat")
        else:
            labels.append("Hemat / Terkendali")

    df["pola_pengeluaran"] = labels
    return df


def rekayasa_fitur_rasio(df: pd.DataFrame) -> pd.DataFrame:
    """Menghitung fitur proporsi/rasio agar Ridge Classifier dan KNN lebih stabil."""
    out = df.copy()
    saku_aman = out["uang_saku_bulanan"].replace(0, np.nan).fillna(1.0)

    out["total_pengeluaran"] = (
        out["biaya_kost"]
        + out["pengeluaran_makan"]
        + out["pengeluaran_transportasi"]
        + out["pengeluaran_kuota_pulsa"]
        + out["pengeluaran_hiburan"]
    )
    out["sisa_saldo"] = out["uang_saku_bulanan"] - out["total_pengeluaran"]

    out["rasio_kebutuhan_pokok"] = (
        (out["biaya_kost"] + out["pengeluaran_makan"] + out["pengeluaran_transportasi"] + out["pengeluaran_kuota_pulsa"])
        / saku_aman
    ).clip(-1.0, 2.5)
    out["rasio_transportasi"] = (out["pengeluaran_transportasi"] / saku_aman).clip(0.0, 1.5)
    out["rasio_kuota_pulsa"] = (out["pengeluaran_kuota_pulsa"] / saku_aman).clip(0.0, 1.5)
    out["rasio_hiburan"] = (out["pengeluaran_hiburan"] / saku_aman).clip(0.0, 1.5)
    out["rasio_sisa_saldo"] = (out["sisa_saldo"] / saku_aman).clip(-1.5, 1.0)
    out["rasio_tabungan"] = (out["tabungan_bulanan"] / saku_aman).clip(0.0, 1.0)
    return out


# ==============================================================================
# 2. PELATIHAN & EVALUASI RIDGE CLASSIFIER VS KNN
# ==============================================================================
FITUR_NUMERIK = [
    "uang_saku_bulanan",
    "biaya_kost",
    "pengeluaran_makan",
    "pengeluaran_transportasi",
    "pengeluaran_kuota_pulsa",
    "pengeluaran_hiburan",
    "tabungan_bulanan",
    "frekuensi_impulsif",
    "sering_defisit",
    "rasio_kebutuhan_pokok",
    "rasio_transportasi",
    "rasio_kuota_pulsa",
    "rasio_hiburan",
    "rasio_sisa_saldo",
    "rasio_tabungan",
]
FITUR_KATEGORIK = ["jenis_tinggal", "punya_dana_darurat"]
TARGET_COL = "pola_pengeluaran"


def bangun_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), FITUR_NUMERIK),
            ("cat", OneHotEncoder(handle_unknown="ignore"), FITUR_KATEGORIK),
        ]
    )


def latih_dan_evaluasi_model(df: pd.DataFrame, output_dir: str = "artifacts") -> dict:
    os.makedirs(output_dir, exist_ok=True)
    X = df[FITUR_NUMERIK + FITUR_KATEGORIK]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Ridge Classifier": Pipeline([
            ("prep", bangun_preprocessor()),
            ("clf", RidgeClassifier(alpha=1.0, random_state=42)),
        ]),
        "KNN": Pipeline([
            ("prep", bangun_preprocessor()),
            ("clf", KNeighborsClassifier(n_neighbors=7, weights="distance", metric="euclidean")),
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ringkasan = {}

    for nama, pipe in models.items():
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro")
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        cm = confusion_matrix(y_test, y_pred, labels=["Hemat / Terkendali", "Seimbang / Moderat", "Boros / Defisit"])
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

        nama_file = nama.lower().replace(" ", "_") + ".joblib"
        joblib.dump(pipe, os.path.join(output_dir, nama_file))

        ringkasan[nama] = {
            "cv_f1_macro_mean": float(np.mean(cv_scores)),
            "cv_f1_macro_std": float(np.std(cv_scores)),
            "test_accuracy": float(acc),
            "test_precision_macro": float(prec),
            "test_recall_macro": float(rec),
            "test_f1_macro": float(f1),
            "confusion_matrix": cm.tolist(),
            "labels": ["Hemat / Terkendali", "Seimbang / Moderat", "Boros / Defisit"],
            "report": classification_report(y_test, y_pred, zero_division=0),
        }

    joblib.dump(
        {"X_test": X_test, "y_test": y_test, "ringkasan": ringkasan},
        os.path.join(output_dir, "evaluasi_hasil.joblib"),
    )
    return ringkasan


# ==============================================================================
# 3. KOMPONEN AI KLASIK: FORWARD CHAINING + CERTAINTY FACTOR (>= 8 ATURAN)
# ==============================================================================
def gabungkan_cf(cf1: float, cf2: float) -> float:
    """Kombinasi Certainty Factor standar (dua nilai positif [0, 1])."""
    cf1 = max(0.0, min(1.0, cf1))
    cf2 = max(0.0, min(1.0, cf2))
    return round(cf1 + cf2 * (1.0 - cf1), 4)


ATURAN_CF_DEFAULT = {
    "R1": 0.85,  # Ridge & KNN sepakat Boros / Defisit
    "R2": 0.75,  # Ridge & KNN berbeda pendapat namun rasio sisa saldo < 5%
    "R3": 0.80,  # Ridge & KNN sepakat Seimbang / Moderat
    "R4": 0.85,  # Ridge & KNN sepakat Hemat / Terkendali
    "R5": 0.90,  # Risiko defisit + rasio hiburan > 22% -> pangkas pos keinginan
    "R6": 0.85,  # Risiko defisit + rasio transportasi > 20% -> optimasi rute/transportasi
    "R7": 0.82,  # Risiko defisit + rasio kuota/pulsa > 13% -> paket data hemat/Wi-Fi kampus
    "R8": 0.80,  # Pola moderat + belum punya dana darurat -> sisihkan dana darurat
    "R9": 0.85,  # Pola sehat + rasio sisa saldo >= 20% -> pertahankan & tabungan akademik
}


def jalankan_forward_chaining_cf(
    pred_ridge: str,
    pred_knn: str,
    fakta: dict,
    bobot_cf: dict | None = None,
) -> dict:
    """
    Mesin inferensi Forward Chaining + Certainty Factor (9 aturan IF-THEN)
    yang memproses keluaran Ridge Classifier & KNN bersama rasio pengeluaran.
    """
    cf_rules = {**ATURAN_CF_DEFAULT, **(bobot_cf or {})}
    fakta_aktif = set()
    aturan_terpicu = []

    # Langkah 1: Inferensi status awal dari keluaran ML
    if pred_ridge == "Boros / Defisit" and pred_knn == "Boros / Defisit":
        fakta_aktif.add("status_awal:risiko_defisit_tinggi")
        aturan_terpicu.append(("R1", "Ridge & KNN memprediksi Boros / Defisit", cf_rules["R1"]))

    if pred_ridge != pred_knn and fakta.get("rasio_sisa_saldo", 0.0) < 0.05:
        fakta_aktif.add("status_awal:risiko_defisit_tinggi")
        aturan_terpicu.append(("R2", "Model berbeda pendapat dan rasio sisa saldo < 5%", cf_rules["R2"]))

    if pred_ridge == "Seimbang / Moderat" and pred_knn == "Seimbang / Moderat":
        fakta_aktif.add("status_awal:pola_moderat")
        aturan_terpicu.append(("R3", "Ridge & KNN memprediksi Seimbang / Moderat", cf_rules["R3"]))

    if pred_ridge == "Hemat / Terkendali" and pred_knn == "Hemat / Terkendali":
        fakta_aktif.add("status_awal:pola_sehat")
        aturan_terpicu.append(("R4", "Ridge & KNN memprediksi Hemat / Terkendali", cf_rules["R4"]))

    # Fallback jika belum ada status awal yang terpicu
    if not any(k.startswith("status_awal:") for k in fakta_aktif):
        if fakta.get("rasio_sisa_saldo", 0.0) < 0.05:
            fakta_aktif.add("status_awal:risiko_defisit_tinggi")
        else:
            fakta_aktif.add("status_awal:pola_moderat")

    # Langkah 2: Forward chaining lanjutan untuk rekomendasi alokasi anggaran spesifik
    rekomendasi_list = []
    cf_gabungan = 0.0

    def tambah_rekomendasi(kode_rule: str, deskripsi: str, saran: str, cf_val: float):
        nonlocal cf_gabungan
        aturan_terpicu.append((kode_rule, deskripsi, cf_val))
        rekomendasi_list.append(saran)
        cf_gabungan = cf_val if cf_gabungan == 0.0 else gabungkan_cf(cf_gabungan, cf_val)

    if "status_awal:risiko_defisit_tinggi" in fakta_aktif and fakta.get("rasio_hiburan", 0.0) > 0.22:
        tambah_rekomendasi(
            "R5",
            "Risiko defisit tinggi dan rasio pengeluaran hiburan/jajan > 22%",
            "Batasi pengeluaran hiburan/jajan maksimal 10%-15% uang saku dan terapkan batas belanja mingguan.",
            cf_rules["R5"],
        )

    if "status_awal:risiko_defisit_tinggi" in fakta_aktif and fakta.get("rasio_transportasi", 0.0) > 0.20:
        tambah_rekomendasi(
            "R6",
            "Risiko defisit tinggi dan rasio biaya transportasi > 20%",
            "Satukan jadwal perjalanan kampus/keperluan harian dan utamakan rute/moda paling hemat di Kendari.",
            cf_rules["R6"],
        )

    if "status_awal:risiko_defisit_tinggi" in fakta_aktif and fakta.get("rasio_kuota_pulsa", 0.0) > 0.13:
        tambah_rekomendasi(
            "R7",
            "Risiko defisit tinggi dan rasio kuota/pulsa > 13%",
            "Gunakan paket data bulanan sesuai kebutuhan kuliah dan manfaatkan akses Wi-Fi kampus saat mengerjakan tugas.",
            cf_rules["R7"],
        )

    if "status_awal:pola_moderat" in fakta_aktif and fakta.get("punya_dana_darurat") == "Tidak punya dana darurat":
        tambah_rekomendasi(
            "R8",
            "Pola moderat namun belum memiliki dana darurat",
            "Sisihkan minimal 10%-15% dari sisa/pemasukan bulanan ke pos dana darurat terpisah di awal bulan.",
            cf_rules["R8"],
        )

    if "status_awal:pola_sehat" in fakta_aktif and fakta.get("rasio_sisa_saldo", 0.0) >= 0.20:
        tambah_rekomendasi(
            "R9",
            "Pola sehat dan rasio sisa saldo >= 20%",
            "Pertahankan pola pengeluaran disiplin dan alokasikan kelebihan dana untuk tabungan studi atau investasi aman.",
            cf_rules["R9"],
        )

    if not rekomendasi_list:
        rekomendasi_list.append(
            "Catat pengeluaran harian secara rutin dan evaluasi rasio kebutuhan pokok, transportasi, kuota, serta keinginan tiap akhir pekan."
        )
        cf_gabungan = 0.70

    return {
        "fakta_aktif": sorted(fakta_aktif),
        "aturan_terpicu": aturan_terpicu,
        "rekomendasi": rekomendasi_list,
        "cf_gabungan": cf_gabungan,
    }


if __name__ == "__main__":
    csv_path = "data_pengeluaran_kendari.csv"
    if os.path.exists(csv_path):
        df_raw = pd.read_csv(csv_path)
        df_clean = rekayasa_fitur_rasio(df_raw)
    else:
        df_clean = buat_dataset_sintetis_kendari(n_samples=210, seed=42)
        df_clean.to_csv("dataset_pengeluaran_kendari_contoh.csv", index=False)

    hasil = latih_dan_evaluasi_model(df_clean)
    for nama_model, metrik in hasil.items():
        print(f"=== {nama_model} ===")
        print(f"CV F1-Macro     : {metrik['cv_f1_macro_mean']:.4f} (+/- {metrik['cv_f1_macro_std']:.4f})")
        print(f"Test Accuracy   : {metrik['test_accuracy']:.4f}")
        print(f"Test Precision  : {metrik['test_precision_macro']:.4f}")
        print(f"Test Recall     : {metrik['test_recall_macro']:.4f}")
        print(f"Test F1-Macro   : {metrik['test_f1_macro']:.4f}")
        print(f"Confusion Matrix: {metrik['confusion_matrix']}\n")