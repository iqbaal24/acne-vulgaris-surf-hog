from django.contrib import admin

from .models import Detection


@admin.register(Detection)
class DetectionAdmin(admin.ModelAdmin):
    list_display = ("id", "label", "confidence_percent", "keypoints",
                    "inference_ms", "created_at")
    list_filter = ("label", "created_at")
    readonly_fields = ("probabilities", "roi", "keypoints", "strongest",
                       "inference_ms", "created_at")
    search_fields = ("label",)
