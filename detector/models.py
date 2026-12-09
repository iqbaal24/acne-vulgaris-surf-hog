from django.db import models

from ml import labels


class Detection(models.Model):
    """One uploaded photo plus the SURF-HOG-SVM prediction for it."""

    LABEL_CHOICES = [
        ("non-acne", labels.DISPLAY_NAMES["non-acne"]),
        ("papule", labels.DISPLAY_NAMES["papule"]),
        ("pustule", labels.DISPLAY_NAMES["pustule"]),
        ("nodule", labels.DISPLAY_NAMES["nodule"]),
        ("comedone", labels.DISPLAY_NAMES["comedone"]),
        ("undetermined", labels.DISPLAY_NAMES["undetermined"]),
        ("acne", labels.DISPLAY_NAMES["acne"]),
    ]

    image = models.ImageField(upload_to="uploads/%Y/%m/")
    result_image = models.ImageField(upload_to="results/%Y/%m/", blank=True, null=True)

    label = models.CharField(max_length=16, choices=LABEL_CHOICES, default="non-acne")
    confidence = models.FloatField(default=0.0)
    probabilities = models.JSONField(default=dict, blank=True)
    mode = models.CharField(max_length=8, default="three")

    # Acne / not-acne decision, kept separately because it is far more reliable
    # than the papule-vs-pustule distinction.
    binary_label = models.CharField(max_length=16, default="non-acne")
    binary_confidence = models.FloatField(default=0.0)

    # Region of interest around the strongest SURF keypoint, in upload pixels.
    roi = models.JSONField(default=list, blank=True)
    keypoints = models.PositiveIntegerField(default=0)
    strongest = models.FloatField(default=0.0)

    # One box per detected lesion, in upload pixels: {label, confidence, box}.
    lesions = models.JSONField(default=list, blank=True)
    # Which detector drew the boxes. Only "heuristic" is produced today; the
    # field stays so a trained detector can be plugged in without a migration.
    detector = models.CharField(max_length=12, default="none")

    inference_ms = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    # Set when the inference pipeline raised. The row is kept so the result page
    # can explain what happened instead of showing default values as a verdict.
    error = models.CharField(max_length=255, blank=True, default="")

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"Detection #{self.pk} - {self.display_label}"

    @property
    def has_error(self):
        return bool(self.error)

    @property
    def display_label(self):
        return labels.display_name(self.label)

    @property
    def is_acne(self):
        return self.binary_label == "acne"

    @property
    def type_confident(self):
        """Whether the model could actually name papule or pustule."""
        return self.label in ("papule", "pustule")

    @property
    def binary_confidence_percent(self):
        return round(self.binary_confidence * 100, 1)

    @property
    def confidence_percent(self):
        return round(self.confidence * 100, 1)

    @property
    def keypoints_display(self):
        """Keypoint count for the UI, marked when it hit the extraction cap.

        `features.keypoints()` stops at MAX_KEYPOINTS, so a face that yields 400
        and one that yields 210 both store 200. Printing the bare number reads
        as a measurement that never moves; "≥200" says what was actually
        measured.
        """
        from ml.features import MAX_KEYPOINTS

        if self.keypoints >= MAX_KEYPOINTS:
            return f"≥{MAX_KEYPOINTS}"
        return str(self.keypoints)

    @property
    def ranked_probabilities(self):
        """[(display name, percent)] sorted from the most likely class down."""
        rows = [
            (labels.display_name(label), round(value * 100, 1))
            for label, value in (self.probabilities or {}).items()
        ]
        return sorted(rows, key=lambda row: row[1], reverse=True)

    @property
    def lesion_counts(self):
        """Per-type totals for the legend, derived from the stored boxes."""
        from ml import cam

        return cam.legend_entries(self.lesions or [])

    @property
    def lesion_total(self):
        return len(self.lesions or [])

    @property
    def boxes_drawn_by(self):
        """Human-readable name of the detector that produced the boxes."""
        return {
            "heuristic": "detektor bercak heuristik",
        }.get(self.detector, "tidak ada")

    @property
    def conflicting_signals(self):
        """Normal verdict the blob detector disagrees with (see CONFLICT_BOXES)."""
        from ml.inference import CONFLICT_BOXES

        return (
            self.binary_label == "non-acne"
            and self.mode == "three"
            and self.lesion_total >= CONFLICT_BOXES
        )

    @property
    def marker_color(self):
        """Hex colour for this detection's verdict chip."""
        from ml import cam

        red, green, blue = cam.marker_color(
            cam.marker_key(self.label, self.binary_label)
        )
        return f"#{red:02x}{green:02x}{blue:02x}"

    @property
    def marker_label(self):
        from ml import cam

        return cam.marker_label(cam.marker_key(self.label, self.binary_label))
