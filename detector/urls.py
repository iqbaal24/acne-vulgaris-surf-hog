from django.urls import path

from . import views

app_name = "detector"

urlpatterns = [
    path("", views.home, name="home"),
    path("deteksi/", views.index, name="index"),
    path("detections/<int:pk>/", views.result, name="result"),
    path("detections/<int:pk>/delete/", views.delete_detection, name="delete_detection"),
    path("riwayat/", views.history, name="history"),
    path("riwayat/clear/", views.clear_history, name="clear_history"),
    path("penelitian/", views.research, name="research"),
    path("tentang/", views.about, name="about"),
]
