import io

import numpy as np
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse
from PIL import Image

from ml import cam
from ml import features as feat
from ml import labels

from .models import Detection


def make_image(name="skin.jpg", size=(320, 320), textured=True):
    """A skin-toned image; `textured` adds noise so SURF finds keypoints."""
    if textured:
        rng = np.random.default_rng(7)
        base = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        base[..., 0] = 205
        base[..., 1] = 160
        base[..., 2] = 140
        noise = rng.integers(-28, 28, size=base.shape[:2])
        base = np.clip(base.astype(int) + noise[..., None], 0, 255).astype(np.uint8)
        image = Image.fromarray(base)
    else:
        image = Image.new("RGB", size, (226, 186, 160))

    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    return SimpleUploadedFile(name, buf.getvalue(), content_type="image/jpeg")


def make_flat_png(size=(320, 320)):
    """A perfectly uniform image; lossless so no compression edge appears."""
    buf = io.BytesIO()
    Image.new("RGB", size, (226, 186, 160)).save(buf, format="PNG")
    return SimpleUploadedFile("flat.png", buf.getvalue(), content_type="image/png")


class UploadFlowTests(TestCase):
    def test_index_renders(self):
        response = self.client.get(reverse("detector:index"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Unggah foto area kulit")

    def test_valid_upload_creates_detection_and_redirects(self):
        response = self.client.post(reverse("detector:index"), {"image": make_image()})
        self.assertEqual(response.status_code, 302)

        detection = Detection.objects.get()
        self.assertIn(detection.label,
                      labels.CLASSES + labels.LESION_TYPES + ["undetermined", "acne"])
        self.assertGreaterEqual(detection.confidence, 0.0)
        self.assertLessEqual(detection.confidence, 1.0)
        self.assertEqual(
            response["Location"], reverse("detector:result", args=[detection.pk])
        )

    def test_result_page_renders(self):
        self.client.post(reverse("detector:index"), {"image": make_image()})
        detection = Detection.objects.get()
        response = self.client.get(reverse("detector:result", args=[detection.pk]))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Hasil klasifikasi")
        self.assertContains(response, "Keputusan utama")
        self.assertContains(response, "Jenis lesi")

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
        big = SimpleUploadedFile("big.jpg", b"x" * (6 * 1024 * 1024),
                                 content_type="image/jpeg")
        response = self.client.post(reverse("detector:index"), {"image": big})
        self.assertContains(response, "melebihi batas")
        self.assertEqual(Detection.objects.count(), 0)

    def test_history_lists_detections(self):
        self.client.post(reverse("detector:index"), {"image": make_image()})
        response = self.client.get(reverse("detector:history"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Riwayat deteksi")
        self.assertEqual(response.context["total"], 1)

    def test_research_page_renders(self):
        response = self.client.get(reverse("detector:research"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Hasil penelitian")
        self.assertContains(response, "AcneVision")

    def test_delete_detection_removes_item(self):
        self.client.post(reverse("detector:index"), {"image": make_image()})
        detection = Detection.objects.get()
        response = self.client.post(
            reverse("detector:delete_detection", args=[detection.pk])
        )
        self.assertEqual(response.status_code, 302)
        self.assertEqual(Detection.objects.count(), 0)

    def test_clear_history_removes_all(self):
        self.client.post(reverse("detector:index"), {"image": make_image("a.jpg")})
        self.client.post(reverse("detector:index"), {"image": make_image("b.jpg")})
        self.assertEqual(Detection.objects.count(), 2)
        response = self.client.post(reverse("detector:clear_history"))
        self.assertEqual(response.status_code, 302)
        self.assertEqual(Detection.objects.count(), 0)


class FeatureContractTests(TestCase):
    """The feature pipeline is the seam the model depends on."""

    def test_extract_returns_expected_blocks(self):
        image = make_image()
        result = feat.extract(io.BytesIO(image.read()), interpolation="lanczos3",
                              cell_size=8)
        self.assertEqual(result["surf"].shape, (64,))
        self.assertEqual(result["hog"].shape, (feat.hog_dimension(8),))
        self.assertEqual(result["colour"].shape, (10,))
        self.assertEqual(result["features"].shape, (64 + feat.hog_dimension(8),))
        self.assertEqual(result["features_full"].shape,
                         (64 + feat.hog_dimension(8) + 10,))
        self.assertGreater(result["keypoints"], 0)
        self.assertIsNotNone(result["bbox"])

    def test_flat_image_has_no_keypoint_above_threshold(self):
        image = make_flat_png()
        result = feat.extract(io.BytesIO(image.read()))
        self.assertEqual(result["keypoints"], 0)
        self.assertIsNone(result["bbox"])

    def test_similarity_is_bounded(self):
        a = np.linspace(0, 1, 32)
        self.assertAlmostEqual(feat.similarity(a, a), 1.0, places=6)
        self.assertAlmostEqual(feat.similarity(a, -a), -1.0, places=6)
        self.assertEqual(feat.similarity(a, np.zeros(32)), 0.0)


class DetectorContractTests(TestCase):
    """The detector's post-processing is the seam between model and UI."""

    def test_legend_counts_and_orders_by_frequency(self):
        detections = [
            {"label": "papule", "confidence": 0.9, "box": [0, 0, 5, 5]},
            {"label": "pustule", "confidence": 0.8, "box": [5, 5, 10, 10]},
            {"label": "papule", "confidence": 0.7, "box": [10, 10, 15, 15]},
        ]
        rows = cam.legend_entries(detections)

        self.assertEqual([row["label"] for row in rows], ["papule", "pustule"])
        self.assertEqual([row["count"] for row in rows], [2, 1])
        self.assertEqual(rows[0]["name"], "Papula")
        self.assertTrue(rows[0]["color"].startswith("#"))

    def test_legend_is_empty_without_detections(self):
        self.assertEqual(cam.legend_entries([]), [])


class TypeNamingTests(TestCase):
    """A type may only be named from per-lesion evidence."""

    def test_no_type_is_named_when_detector_found_nothing(self):
        from ml.inference import _name_type_from_counts

        # No boxes -> no per-lesion evidence, so no type.
        self.assertIsNone(_name_type_from_counts([]))

    def test_most_frequent_box_type_wins(self):
        from ml.inference import _name_type_from_counts

        counts = cam.legend_entries([
            {"label": "papule", "confidence": 0.5, "box": [0, 0, 4, 4]},
            {"label": "papule", "confidence": 0.4, "box": [4, 4, 8, 8]},
            {"label": "pustule", "confidence": 0.9, "box": [8, 8, 12, 12]},
        ])
        self.assertEqual(_name_type_from_counts(counts), "papule")
