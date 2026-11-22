from django.urls import path

from . import views

app_name = "detector"

urlpatterns = [
    path("", views.index, name="index"),
    path("detections/<int:pk>/", views.result, name="result"),
    path("history/", views.history, name="history"),
]
