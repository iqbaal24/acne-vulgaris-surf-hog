"""Class definitions shared by the model, the views and the templates.

The order is the label encoding used in the manifest and in the SVM: it must
match ml_training/prepare_dataset.py.
"""

CLASSES = ["non-acne", "papule", "pustule"]

# Lesion types the pipeline can name, kept separate from CLASSES: that list is
# the whole-image classifier's vocabulary and its index order is baked into the
# saved SVM bundle, so it must not grow. The heuristic detector in ml/lesions.py
# currently emits only the generic "acne" box label; these names exist so a
# finer-grained detector can label its boxes without touching the classifier.
LESION_TYPES = ["nodule", "papule", "pustule", "comedone"]

DISPLAY_NAMES = {
    "non-acne": "Kulit normal",
    "papule": "Papula",
    "pustule": "Pustula",
    "nodule": "Nodul / kista",
    "comedone": "Komedo",
    "undetermined": "Belum dapat dipastikan",
    "acne": "Jerawat terdeteksi",
}

DESCRIPTIONS = {
    "non-acne": "Tidak ditemukan lesi inflamasi pada area yang dianalisis.",
    "papule": "Benjolan inflamasi padat berukuran kecil tanpa nanah.",
    "pustule": "Lesi inflamasi dengan akumulasi material purulen (nanah).",
    "nodule": "Lesi inflamasi yang lebih dalam dan lebih besar daripada papula, "
              "dapat berisi nanah (kista).",
    "comedone": "Por i tersumbat tanpa inflamasi: komedo putih (whitehead) atau "
                "komedo hitam (blackhead).",
    "undetermined": "Model tidak dapat mengambil keputusan yang cukup yakin pada "
                    "citra ini. Hasil seperti ini lebih baik dilaporkan apa "
                    "adanya daripada memilih kelas yang probabilitasnya tipis.",
    "acne": "Terdapat lesi inflamasi pada area yang dianalisis.",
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
    "nodule": "Nodul dan kista berada lebih dalam dan berisiko meninggalkan "
              "jaringan parut. Penanganan sebaiknya oleh dokter kulit, bukan "
              "dipencet sendiri.",
    "comedone": "Komedo non-inflamasi umumnya ditangani dengan retinoid topikal "
                "atau asam salisilat. Hindari memencet karena dapat memicu "
                "inflamasi.",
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
    if label == "acne":
        return ADVICE.get("papule", "")
    if label == "undetermined":
        return ("Model belum cukup yakin pada citra ini. Ambil foto ulang dengan "
                "pencahayaan merata dan jarak lebih dekat ke area yang "
                "dikhawatirkan, lalu periksa kembali.")
    return ADVICE.get(label, "")
