
from django.urls import path
from . import views

urlpatterns = [
    path('', views.landing_page, name='landing'),
    path('login/', views.login_view, name='login'),
    path('predict/', views.predict_image, name='predict'),
    path('register/', views.register_user, name='register'),  # 👈 This fixes your error
]



