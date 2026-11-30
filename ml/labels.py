"""Class definitions shared by the model, the views and the templates.

The order is the label encoding used in the manifest and in the SVM: it must
match ml_training/prepare_dataset.py.
"""

CLASSES = ["non-acne", "papule", "pustule"]

DISPLAY_NAMES = {
    "non-acne": "Kulit normal",
    "papule": "Papula",
    "pustule": "Pustula",
}

DESCRIPTIONS = {
    "non-acne": "Tidak ditemukan lesi inflamasi pada area yang dianalisis.",
    "papule": "Benjolan inflamasi padat berukuran kecil tanpa nanah.",
    "pustule": "Lesi inflamasi dengan akumulasi material purulen (nanah).",
}

# Advice shown under the result; the journal stresses that papules and pustules
# need different topical approaches, which is why the distinction matters.
ADVICE = {
    "non-acne": "Tidak ada indikasi lesi inflamasi. Pertahankan rutinitas "
                "pembersihan dan tabir surya.",
    "papule": "Papula umumnya merespons terapi antiinflamasi topikal seperti "
              "retinoid. Konsultasikan ke dokter kulit sebelum memulai terapi.",
    "pustule": "Pustula berkaitan dengan inflamasi lanjut dan dapat memerlukan "
               "tata laksana berbeda. Sebaiknya diperiksa dokter kulit.",
}

DISCLAIMER = (
    "Hasil ini adalah keluaran model penelitian, bukan diagnosis medis. "
    "Konsultasikan kondisi kulit Anda ke dokter spesialis kulit."
)


def display_name(label: str) -> str:
    return DISPLAY_NAMES.get(label, label.capitalize())


def description(label: str) -> str:
    return DESCRIPTIONS.get(label, "")


def advice(label: str) -> str:
    return ADVICE.get(label, "")
