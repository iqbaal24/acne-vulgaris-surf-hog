import io

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse
from PIL import Image

from .models import Detection


def make_image(name="face.jpg", size=(300, 400)):
    buf = io.BytesIO()
    Image.new("RGB", size, (226, 186, 160)).save(buf, format="JPEG")
    return SimpleUploadedFile(name, buf.getvalue(), content_type="image/jpeg")


class UploadFlowTests(TestCase):
    def test_index_renders(self):
        response = self.client.get(reverse("detector:index"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Unggah foto wajah")

    def test_valid_upload_creates_detection_and_redirects(self):
        response = self.client.post(reverse("detector:index"), {"image": make_image()})
        self.assertEqual(response.status_code, 302)

        detection = Detection.objects.get()
        self.assertEqual(detection.lesion_count, 0)
        self.assertEqual(
            response["Location"], reverse("detector:result", args=[detection.pk])
        )

    def test_result_page_renders(self):
        self.client.post(reverse("detector:index"), {"image": make_image()})
        detection = Detection.objects.get()
        response = self.client.get(reverse("detector:result", args=[detection.pk]))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Hasil deteksi")

    def test_rejects_wrong_extension(self):
        bad = SimpleUploadedFile("notes.txt", b"hello", content_type="text/plain")
        response = self.client.post(reverse("detector:index"), {"image": bad})
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Format file harus JPG")
        self.assertEqual(Detection.objects.count(), 0)

    def test_rejects_renamed_non_image(self):
        fake = SimpleUploadedFile("fake.jpg", b"not an image", content_type="image/jpeg")
        response = self.client.post(reverse("detector:index"), {"image": fake})
        self.assertContains(response, "tidak terbaca sebagai gambar")
        self.assertEqual(Detection.objects.count(), 0)

    def test_rejects_oversized_file(self):
        big = SimpleUploadedFile("big.jpg", b"x" * (6 * 1024 * 1024), content_type="image/jpeg")
        response = self.client.post(reverse("detector:index"), {"image": big})
        self.assertContains(response, "melebihi batas")
        self.assertEqual(Detection.objects.count(), 0)

    def test_history_lists_detections(self):
        self.client.post(reverse("detector:index"), {"image": make_image()})
        response = self.client.get(reverse("detector:history"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "lesi terdeteksi")
