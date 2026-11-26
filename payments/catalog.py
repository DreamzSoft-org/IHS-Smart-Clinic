"""Service catalog — single source of truth for all IHS pricing.

Prices set by the client (PKR):
  Patient:  Registration 280 · Screening 560 · Full/Specialty diagnostics 840 ·
            Appointment booking 560 · Doctor consult GP 1000 / Specialist 2250
  Clinic:   Bundle of 100 registration slots 14,000 · 100 screenings 28,000 ·
            per-patient: diagnostics 560, appointment booking 280, GP 1000 / Specialist 2250
  Doctor:   Full/Specialty AI diagnostics 560 per patient · booking 30% of consult fee

IHS takes a 20% commission on doctor consultation fees (IHS_COMMISSION_DOCTOR_FEE).
"""

IHS_DOCTOR_FEE_COMMISSION = 0.20
# Clinic pays IHS 20% of each doctor consultation fee (in place of flat Rs.1000-2250).

PATIENT_SERVICES = {
    "registration": {
        "label": "Patient Registration (one-time)",
        "price": 280,
        "category": "patient",
        "description": "Initial signup fee — registration with the clinic/IHS.",
    },
    "screening": {
        "label": "Screening & Medical Record",
        "price": 560,
        "category": "patient",
        "description": "Vitals captured, baseline record created.",
    },
    "full_diagnostics": {
        "label": "Full Initial Diagnostics",
        "price": 840,
        "category": "patient",
        "description": "Multi-agent diagnostic report: medication & readmission analysis.",
    },
    "specialty_diagnostics": {
        "label": "Specialty Diagnostics",
        "price": 840,
        "category": "patient",
        "description": "Module-specific deep analysis (heart, stroke, breast cancer, etc.).",
    },
    "brain_stroke": {
        "label": "Brain Stroke Diagnosis",
        "price": 840,
        "category": "patient",
        "description": "Stroke risk assessment with AI-powered recommendations.",
    },
    "heart_disease": {
        "label": "Heart Disease Diagnosis",
        "price": 840,
        "category": "patient",
        "description": "Cardiovascular risk analysis from vitals and history.",
    },
    "breast_cancer": {
        "label": "Breast Cancer Diagnosis",
        "price": 840,
        "category": "patient",
        "description": "Breast cancer risk screening from clinical data/images.",
    },
    "clinical_chatbot": {
        "label": "Smart Clinic Self-Check (AI Chatbot + Booking)",
        "price": 560,
        "category": "patient",
        "description": "Self-check AI consultation & appointment booking (booking fee).",
    },
    "appointment_booking": {
        "label": "Appointment Booking",
        "price": 560,
        "category": "patient",
        "description": "Booking fee to schedule a doctor consultation.",
    },
    "doctor_gp": {
        "label": "Doctor Consultation — General Physician",
        "price": 1000,
        "category": "patient",
        "description": "GP consult (WhatsApp Chat / Telephonic / Video / In-patient / Home visit).",
    },
    "doctor_specialist": {
        "label": "Doctor Consultation — Specialist",
        "price": 2250,
        "category": "patient",
        "description": "Specialist consult (WhatsApp Chat / Telephonic / Video / In-patient / Home visit).",
    },
}

CLINIC_SERVICES = {
    "clinic_slot_bundle": {
        "label": "100 Registration Slots",
        "price": 14000,
        "category": "clinic",
        "description": "100 patient registration slots bundle.",
    },
    "clinic_records_bundle": {
        "label": "Screening & Records (100 patients)",
        "price": 28000,
        "category": "clinic",
        "description": "Screening + medical record creation for 100 patients.",
    },
    "clinic_diagnostics": {
        "label": "Full Initial Diagnostics (per patient)",
        "price": 560,
        "category": "clinic",
        "description": "Per-patient diagnostics cost, paid by the clinic to IHS.",
    },
    "clinic_specialty_diagnostics": {
        "label": "Specialty Diagnostics (per patient)",
        "price": 560,
        "category": "clinic",
        "description": "Per-patient specialty diagnostics cost.",
    },
    "clinic_appointment_booking": {
        "label": "Appointment Booking (per patient)",
        "price": 280,
        "category": "clinic",
        "description": "Per-patient appointment booking cost.",
    },
    "clinic_doctor_gp": {
        "label": "GP Consultation (per patient)",
        "price": 1000,
        "category": "clinic",
        "description": "Clinic pays IHS 20% of the GP consultation fee.",
    },
    "clinic_doctor_specialist": {
        "label": "Specialist Consultation (per patient)",
        "price": 2250,
        "category": "clinic",
        "description": "Clinic pays IHS 20% of the Specialist consultation fee.",
    },
    "clinic_web_partner": {
        "label": "IHS Smart Clinic — Partner Onboarding",
        "price": 14000,
        "category": "clinic",
        "description": "Clinic onboarding (100 registration slots demo/trial).",
    },
    "clinic_inbox": {
        "label": "Clinic-in-Box — Home Service / Clinical Drive",
        "price": 0,  # quoted per drive/engagement
        "category": "clinic",
        "description": "Smart e-Health Clinic-in-Box home service or clinical drive in an organization.",
    },
    "phc_smart_clinic": {
        "label": "PHC Smart Clinic — In-Patient Access",
        "price": 0,  # quoted per PHC contract
        "category": "clinic",
        "description": "PHC Smart Clinic for in-patients — service agreement / per PHC.",
    },
}

DOCTOR_SERVICES = {
    "doctor_ai_diagnostics": {
        "label": "Full Initial AI Diagnostics (per patient)",
        "price": 560,
        "category": "doctor",
        "description": "Per-patient AI diagnostics cost for doctors.",
    },
    "doctor_specialty_diagnostics": {
        "label": "Specialty AI Diagnostics (per patient)",
        "price": 560,
        "category": "doctor",
        "description": "Per-patient specialty AI diagnostics cost.",
    },
    "doctor_appointment_booking": {
        "label": "Appointment Booking",
        "price": 0,
        "category": "doctor",
        "description": "30% of the consultation fee, collected on the booking.",
    },
}

SERVICE_CATALOG = {**PATIENT_SERVICES, **CLINIC_SERVICES, **DOCTOR_SERVICES}


def get_catalog(category: str | None = None) -> dict:
    if category is None:
        return SERVICE_CATALOG
    return {k: v for k, v in SERVICE_CATALOG.items() if v["category"] == category}


def price_of(service_key: str) -> tuple[str, int]:
    entry = SERVICE_CATALOG.get((service_key or "").lower())
    if entry:
        return entry["label"], int(entry["price"])
    return service_key.replace("_", " ").title(), 0


# Plan tables used by the login page + dashboard pricing widgets.
PLAN_TABLES = {
    "patient": list(PATIENT_SERVICES.values()),
    "clinic": list(CLINIC_SERVICES.values()),
    "doctor": list(DOCTOR_SERVICES.values()),
}
