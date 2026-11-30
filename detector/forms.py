from django import forms
from django.conf import settings
from django.core.exceptions import ValidationError
from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

MODE_CHOICES = [
    ("three", "Tiga kelas — normal / papula / pustula"),
    ("binary", "Dua kelas — jerawat / tidak"),
]


class ImageUploadForm(forms.Form):
    """Validates extension, size and that the bytes really are an image.

    Uses FileField rather than ImageField so the checks run in a fixed order and
    every message is written in Indonesian for the UI.
    """

    image = forms.FileField(
        label="Foto wajah",
        help_text=f"JPG, PNG, atau WEBP. Maksimal {settings.MAX_UPLOAD_SIZE_MB} MB.",
    )
    mode = forms.ChoiceField(
        label="Mode klasifikasi",
        choices=MODE_CHOICES,
        initial="binary",
        required=False,
        widget=forms.RadioSelect,
        help_text="Mode dua kelas memakai batas keputusan yang jauh lebih akurat.",
    )

    def clean_mode(self):
        # A POST that omits the field (older clients, direct API use) falls back
        # to the default instead of failing validation.
        return self.cleaned_data.get("mode") or "binary"

    def clean_image(self):
        upload = self.cleaned_data["image"]

        suffix = ""
        if upload.name and "." in upload.name:
            suffix = "." + upload.name.rsplit(".", 1)[-1].lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise ValidationError("Format file harus JPG, PNG, atau WEBP.")

        limit = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
        if upload.size > limit:
            raise ValidationError(
                f"Ukuran file {upload.size / 1024 / 1024:.1f} MB melebihi batas "
                f"{settings.MAX_UPLOAD_SIZE_MB} MB."
            )

        try:
            Image.open(upload).verify()
        except (UnidentifiedImageError, OSError, ValueError):
            raise ValidationError("File tidak terbaca sebagai gambar.")
        finally:
            upload.seek(0)

        return upload
