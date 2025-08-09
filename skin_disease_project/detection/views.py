import os
import json
import numpy as np
from django.shortcuts import render, redirect
from django.conf import settings
from django.contrib.auth import authenticate, login
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from django.contrib.auth.models import User


# -------------------------------
# Load Model and Class Names
# -------------------------------
MODEL_PATH = os.path.join(settings.BASE_DIR, 'detection', 'model', 'skin_disease_model.h5')
CLASS_NAMES_PATH = os.path.join(settings.BASE_DIR, 'detection', 'model', 'class_names.json')

model = load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, 'r') as f:
    CLASS_NAMES = json.load(f)

# -------------------------------
# Label Display Mapping
# -------------------------------
DISPLAY_NAME_MAPPING = {
    "Acne and Rosacea Photos": "Acne",
    "Actinic Keratosis Basal Cell Carcinoma and other Malignant Lesions": "Skin Cancer",
    "Atopic Dermatitis Photos": "Atopic Dermatitis",
    "Bullous Disease Photos": "Bullous Disease",
    "Cellulitis Impetigo and other Bacterial Infections": "Bacterial Skin Infection",
    "Eczema Photos": "Eczema",
    "Exanthems and Drug Eruptions": "Drug Eruptions",
    "Hair Loss Photos Alopecia and other Hair Diseases": "Hair Loss",
    "Herpes HPV and other STDs Photos": "HPV",
    "Light Diseases and Disorders of Pigmentation": "Pigmentation Disorders",
    "Lupus and other Connective Tissue diseases": "Lupus",
    "Melanoma Skin Cancer Nevi and Moles": "Melanoma",
    "Nail Fungus and other Nail Disease": "Nail Disease",
    "Poison Ivy Photos and other Contact Dermatitis": "Contact Dermatitis",
    "Psoriasis pictures Lichen Planus and related diseases": "Psoriasis",
    "Scabies Lyme Disease and other Infestations and Bites": "Scabies",
    "Seborrheic Keratoses and other Benign Tumors": "Benign Skin Tumors",
    "Systemic Disease": "Systemic Skin Disease",
    "Tinea Ringworm Candidiasis and other Fungal Infections": "Fungal Infection",
    "Urticaria Hives": "Hives",
    "Vascular Tumors": "Vascular Skin Tumors",
    "Vasculitis Photos": "Vasculitis",
    "Warts Molluscum and other Viral Infections": "Molluscum"
}

# -------------------------------
# Doctor Recommendations
# -------------------------------
DOCTOR_MAPPING = {
    "Acne": "Dr. Riya - Dermatologist, Hyderabad",
    "Skin Cancer": "Dr. Neha - Onco-Dermatologist, Delhi",
    "Atopic Dermatitis": "Dr. Karthik - Pediatric Dermatologist, Bangalore",
    "Bullous Disease": "Dr. Fatima - Skin Blister Specialist, Chennai",
    "Bacterial Skin Infection": "Dr. Rohit - Infection Specialist, Mumbai",
    "Eczema": "Dr. Anjali - Allergy Skin Expert, Pune",
    "Drug Eruptions": "Dr. Iqbal - Drug Allergy Specialist, Bhopal",
    "Hair Loss": "Dr. Suresh - Hair Specialist, Vizag",
    "HPV": "Dr. Sunita - STD Dermatologist, Ahmedabad",
    "Pigmentation Disorders": "Dr. Alok - Pigmentation Expert, Kolkata",
    "Lupus": "Dr. Meera - Rheuma-Dermatologist, Noida",
    "Melanoma": "Dr. Pavan - Oncology Specialist, Delhi",
    "Nail Disease": "Dr. Akash - Nail & Skin Consultant, Kochi",
    "Contact Dermatitis": "Dr. Vidya - Allergy Consultant, Jaipur",
    "Psoriasis": "Dr. Manoj - Psoriasis Expert, Patna",
    "Scabies": "Dr. Devika - Insect Bite Specialist, Ranchi",
    "Benign Skin Tumors": "Dr. Ravi - Tumor Specialist, Lucknow",
    "Systemic Skin Disease": "Dr. Ramesh - Internal Skin Disease Expert, Nagpur",
    "Fungal Infection": "Dr. Kavita - Fungal Infection Specialist, Surat",
    "Hives": "Dr. Arjun - Allergy Specialist, Goa",
    "Vascular Skin Tumors": "Dr. Sneha - Vascular Dermatologist, Mangalore",
    "Vasculitis": "Dr. Imran - Vascular Inflammation Expert, Thane",
    "Molluscum": "Dr. Radhika - Viral Skin Infection Expert, Chandigarh"
}

# -------------------------------
# Predict View
# -------------------------------
def predict_image(request):
    if request.method == 'POST' and request.FILES.get('image'):
        uploaded_file = request.FILES['image']

        # Save uploaded file
        temp_dir = os.path.join(settings.MEDIA_ROOT, 'temp')
        os.makedirs(temp_dir, exist_ok=True)

        file_path = os.path.join(temp_dir, uploaded_file.name)
        with open(file_path, 'wb+') as destination:
            for chunk in uploaded_file.chunks():
                destination.write(chunk)

        # Preprocess
        img = image.load_img(file_path, target_size=(64, 64))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0

        # Predict
        predictions = model.predict(img_array)
        predicted_index = np.argmax(predictions)
        predicted_label = CLASS_NAMES[predicted_index]
        confidence = round(np.max(predictions) * 100, 2)

        # Map display label and doctor
        display_label = DISPLAY_NAME_MAPPING.get(predicted_label, predicted_label)
        recommended_doctor = DOCTOR_MAPPING.get(display_label, "Doctor info not available")

        return render(request, 'result.html', {
            'filename': uploaded_file.name,
            'image_path': 'media/temp/' + uploaded_file.name,
            'prediction': display_label,
            'confidence': confidence,
            'doctor': recommended_doctor
        })

    return render(request, 'index.html')


def landing_page(request):
    return render(request, 'landing.html')




# -------------------------------
# Login View
# -------------------------------
def login_view(request):
    if request.method == "POST":
        username = request.POST.get("username")
        password = request.POST.get("password")
        user = authenticate(request, username=username, password=password)

        if user:
            login(request, user)
            return redirect('predict')  # Replace with your home view name
        else:
            return render(request, 'login.html', {"message": "Invalid credentials"})

    return render(request, 'login.html')

def register_user(request):
    if request.method == "POST":
        username = request.POST.get("username")
        password = request.POST.get("password")
        confirm = request.POST.get("confirm_password")

        if password != confirm:
            return render(request, 'register.html', {"message": "Passwords do not match"})

        if User.objects.filter(username=username).exists():
            return render(request, 'register.html', {"message": "Username already exists"})

        user = User.objects.create_user(username=username, password=password)
        user.save()
        if user:
            login(request, user)
            return redirect('predict')
        #return redirect('login')

    return render(request, 'register.html')