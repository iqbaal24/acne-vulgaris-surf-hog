from django.contrib import admin

from .models import Detection


@admin.register(Detection)
class DetectionAdmin(admin.ModelAdmin):
    list_display = ("id", "lesion_count", "inference_ms", "created_at")
    list_filter = ("created_at",)
    readonly_fields = ("detections", "lesion_count", "inference_ms", "created_at")
