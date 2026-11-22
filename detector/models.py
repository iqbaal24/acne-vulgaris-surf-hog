from django.db import models


class Detection(models.Model):
    """One uploaded image plus the result of running the model on it."""

    image = models.ImageField(upload_to="uploads/%Y/%m/")
    result_image = models.ImageField(upload_to="results/%Y/%m/", blank=True, null=True)
    lesion_count = models.PositiveIntegerField(default=0)
    detections = models.JSONField(default=list, blank=True)
    inference_ms = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"Detection #{self.pk} - {self.lesion_count} lesion(s)"

    @property
    def summary(self):
        """Count per class, most frequent first."""
        counts = {}
        for item in self.detections:
            counts[item["label"]] = counts.get(item["label"], 0) + 1
        return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
