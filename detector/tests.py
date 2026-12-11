import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from django.conf import settings
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase
from django.urls import reverse
from PIL import Image

from ml import cam
from ml import features as feat
from ml import labels
from ml.inference import _decide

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
    def test_home_renders_hero_and_overview(self):
        response = self.client.get(reverse("detector:home"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "hero-about.mp4")
        self.assertContains(response, "Skrining Dini")
        self.assertContains(response, "Tiga Kelas Klasifikasi")
        # The upload workspace lives on its own page, not on the landing page.
        self.assertNotContains(response, "Unggah foto area kulit")

    def test_index_renders_upload_workspace(self):
        response = self.client.get(reverse("detector:index"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Unggah foto area kulit")
        self.assertNotContains(response, "hero-about.mp4")

    def test_nav_separates_home_and_detection(self):
        response = self.client.get(reverse("detector:home"))
        self.assertContains(response, ">Beranda<")
        self.assertContains(response, ">Deteksi<")
        self.assertContains(response, 'href="/deteksi/"')

    def test_home_hero_shows_classes_and_flow(self):
        response = self.client.get(reverse("detector:home"))
        self.assertContains(response, "Kelas klasifikasi")
        self.assertContains(response, "Potong area kulit")
        self.assertContains(response, "Hasil &amp; penanda lesi")

    def test_header_has_no_backend_badge(self):
        for name in ("home", "index", "history", "research", "about"):
            response = self.client.get(reverse(f"detector:{name}"))
            self.assertNotContains(response, "SURF · HOG · SVM")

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

    def test_research_page_draws_one_line_per_kernel_and_feature_set(self):
        grid_path = Path(settings.ML_RESULTS_DIR) / "grid.json"
        if not grid_path.is_file():
            self.skipTest("grid.json not present in this checkout")
        grid = json.loads(grid_path.read_text(encoding="utf-8"))
        feature_sets = {row["feature_set"] for row in grid["configs"]}
        kernels = {row["kernel"] for row in grid["configs"]}

        response = self.client.get(reverse("detector:research"))
        self.assertContains(response, "Kurva akurasi terhadap ukuran sel HOG")
        # One polyline per (feature set, kernel): 6 with the shipped grid.
        self.assertContains(
            response, 'class="line-series', count=len(feature_sets) * len(kernels)
        )
        # Every point is a hover target, so nothing is ink-only.
        self.assertContains(
            response, 'class="line-dot', count=len(feature_sets) * len(kernels) * 4
        )

    def test_research_line_chart_panels_share_one_axis(self):
        grid_path = Path(settings.ML_RESULTS_DIR) / "grid.json"
        if not grid_path.is_file():
            self.skipTest("grid.json not present in this checkout")
        from .views import _build_accuracy_lines

        grid = json.loads(grid_path.read_text(encoding="utf-8"))
        panels = _build_accuracy_lines(grid)
        self.assertEqual(len(panels), 2)
        # Side-by-side panels are only comparable on an identical scale.
        self.assertEqual(panels[0]["y_ticks"], panels[1]["y_ticks"])
        low = float(panels[0]["y_ticks"][0]["label"])
        high = float(panels[0]["y_ticks"][-1]["label"])
        for panel in panels:
            for line in panel["series"]:
                self.assertEqual(len(line["points"]), 4)
                for point in line["points"]:
                    # Every mean sits inside the axis, never on or past a tick.
                    self.assertGreater(point["mean"], low)
                    self.assertLess(point["mean"], high)
                # y grows downwards, so the best score must be drawn highest.
                by_y = sorted(zip([p["cy"] for p in line["points"]],
                                  [p["mean"] for p in line["points"]]))
                self.assertEqual(
                    [mean for _, mean in by_y],
                    sorted([p["mean"] for p in line["points"]], reverse=True),
                )

    def test_accuracy_line_chart_needs_two_cell_sizes(self):
        from .views import _build_accuracy_lines

        single = {
            "configs": [
                {"feature_set": "journal", "kernel": "rbf", "cellsize": 8, "test_accuracy": 70.0},
            ]
        }
        self.assertEqual(_build_accuracy_lines(single), [])
        self.assertEqual(_build_accuracy_lines(None), [])

    def test_accuracy_scatter_marks_only_the_winning_configuration(self):
        grid_path = Path(settings.ML_RESULTS_DIR) / "grid.json"
        if not grid_path.is_file():
            self.skipTest("grid.json not present in this checkout")
        from .views import _build_scatter

        grid = json.loads(grid_path.read_text(encoding="utf-8"))
        scatter = _build_scatter(grid)
        self.assertIsNotNone(scatter)
        marked = [point for point in scatter["points"] if point["is_best"]]
        # The journal and extension runs share interpolation/cellsize/kernel, so
        # a key without the feature set matched two points and ringed the wrong
        # one: the page showed "Terbaik 67.21%" above a card claiming 86.89%.
        self.assertEqual(len(marked), 1)
        self.assertAlmostEqual(marked[0]["test"], grid["best"]["test_accuracy"], places=2)
        self.assertAlmostEqual(scatter["best"]["test"], grid["best"]["test_accuracy"], places=2)

    def test_about_page_renders(self):
        response = self.client.get(reverse("detector:about"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "AcneVision")
        self.assertContains(response, "Mengenal AcneVision")

    def test_about_page_counts_every_grid_config(self):
        grid_path = Path(settings.ML_RESULTS_DIR) / "grid.json"
        if not grid_path.is_file():
            self.skipTest("grid.json not present in this checkout")
        expected = len(json.loads(grid_path.read_text(encoding="utf-8"))["configs"])
        response = self.client.get(reverse("detector:about"))
        self.assertEqual(response.context["configs"], expected)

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


class DecisionRuleTests(TestCase):
    """The label the UI prints must never contradict the binary decision."""

    def test_normal_skin_keeps_its_verdict_at_low_confidence(self):
        # 55% normal used to be relabelled "undetermined", which contradicted
        # the "Kulit normal 55%" bar on the same page.
        label, _, undetermined = _decide(
            {"non-acne": 0.55, "papule": 0.30, "pustule": 0.15},
            "non-acne", 0.55, [], "three",
        )
        self.assertEqual(label, "non-acne")
        self.assertFalse(undetermined)

    def test_binary_mode_never_reports_undetermined(self):
        label, _, undetermined = _decide(
            {"non-acne": 0.45, "papule": 0.35, "pustule": 0.20},
            "acne", 0.55, [], "binary",
        )
        self.assertEqual(label, "acne")
        self.assertFalse(undetermined)

    def test_borderline_acne_is_still_acne(self):
        # 0.55 used to be relabelled "undetermined". Calibration on the held-out
        # split showed every photo in [0.50, 0.60) really was acne, so refusing
        # to answer there was costing a correct verdict.
        label, _, undetermined = _decide(
            {"non-acne": 0.45, "papule": 0.35, "pustule": 0.20},
            "acne", 0.55, [], "three",
        )
        self.assertEqual(label, "papule")
        self.assertFalse(undetermined)

    def test_normal_with_many_blobs_is_flagged_as_conflict(self):
        # 24 blob candidates + a confident normal verdict is the case a user
        # reported: the page claimed "tidak berjerawat" over 24 red spots.
        counts = [{"label": "acne", "name": "Kandidat bercak", "count": 24,
                   "color": "#b23a2c"}]
        label, _, undetermined = _decide(
            {"non-acne": 0.997, "papule": 0.002, "pustule": 0.001},
            "non-acne", 0.997, counts, "three",
        )
        self.assertEqual(label, "undetermined")
        self.assertTrue(undetermined)

    def test_binary_mode_keeps_its_answer_even_with_many_blobs(self):
        counts = [{"label": "acne", "name": "Kandidat bercak", "count": 24,
                   "color": "#b23a2c"}]
        label, _, undetermined = _decide(
            {"non-acne": 0.997, "papule": 0.002, "pustule": 0.001},
            "non-acne", 0.997, counts, "binary",
        )
        self.assertEqual(label, "non-acne")
        self.assertFalse(undetermined)

    def test_confident_acne_takes_its_type_from_the_boxes(self):
        counts = cam.legend_entries([
            {"label": "pustule", "confidence": 0.8, "box": [0, 0, 4, 4]},
        ])
        label, _, undetermined = _decide(
            {"non-acne": 0.10, "papule": 0.30, "pustule": 0.60},
            "acne", 0.90, counts, "three",
        )
        self.assertEqual(label, "pustule")
        self.assertFalse(undetermined)


class InferenceFailureTests(TestCase):
    """A crash in the pipeline must be recorded, not turned into a fake verdict."""

    def test_failure_is_stored_and_explained_on_the_result_page(self):
        with self.assertLogs("detector.views", level="ERROR"):
            with patch("detector.views.predict", side_effect=RuntimeError("boom")):
                response = self.client.post(
                    reverse("detector:index"), {"image": make_image()}
                )
        self.assertEqual(response.status_code, 302)

        detection = Detection.objects.get()
        self.assertTrue(detection.has_error)
        self.assertIn("boom", detection.error)

        page = self.client.get(reverse("detector:result", args=[detection.pk]))
        self.assertContains(page, "Klasifikasi gagal")
        self.assertNotContains(page, "Keputusan utama")

    def test_failed_scan_is_tagged_in_history(self):
        with self.assertLogs("detector.views", level="ERROR"):
            with patch("detector.views.predict", side_effect=RuntimeError("boom")):
                self.client.post(reverse("detector:index"), {"image": make_image()})

        response = self.client.get(reverse("detector:history"))
        self.assertContains(response, "Gagal")
        # Failed scans are not counted as a normal-skin verdict.
        self.assertEqual(response.context["total"], 0)
        self.assertEqual(response.context["failed_count"], 1)
