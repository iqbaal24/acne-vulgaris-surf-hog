from django.db import models

from ml import labels


class Detection(models.Model):
    """One uploaded photo plus the SURF-HOG-SVM prediction for it."""

    LABEL_CHOICES = [
        ("non-acne", labels.DISPLAY_NAMES["non-acne"]),
        ("papule", labels.DISPLAY_NAMES["papule"]),
        ("pustule", labels.DISPLAY_NAMES["pustule"]),
    ]

    image = models.ImageField(upload_to="uploads/%Y/%m/")
    result_image = models.ImageField(upload_to="results/%Y/%m/", blank=True, null=True)

    label = models.CharField(max_length=16, choices=LABEL_CHOICES, default="non-acne")
    confidence = models.FloatField(default=0.0)
    probabilities = models.JSONField(default=dict, blank=True)

    # Region of interest around the strongest SURF keypoint, in upload pixels.
    roi = models.JSONField(default=list, blank=True)
    keypoints = models.PositiveIntegerField(default=0)
    strongest = models.FloatField(default=0.0)

    inference_ms = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"Detection #{self.pk} - {self.display_label}"

    @property
    def display_label(self):
        return labels.display_name(self.label)

    @property
    def is_acne(self):
        return self.label != "non-acne"

    @property
    def confidence_percent(self):
        return round(self.confidence * 100, 1)

    @property
    def ranked_probabilities(self):
        """[(display name, percent)] sorted from the most likely class down."""
        rows = [
            (labels.display_name(label), round(value * 100, 1))
            for label, value in (self.probabilities or {}).items()
        ]
        return sorted(rows, key=lambda row: row[1], reverse=True)
