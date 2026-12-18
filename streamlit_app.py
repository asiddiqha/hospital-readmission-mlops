"""Streamlit front end for the readmission risk API.

The UI never loads the model itself: it sends the patient's details to the FastAPI
/predict endpoint, so the served model, validation and prediction logging stay in one place.

Run (with the API already running on port 8000):
    streamlit run streamlit_app.py
"""
import json
import os
from pathlib import Path

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"

AGE_BANDS = ["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)", "[50-60)",
             "[60-70)", "[70-80)", "[80-90)", "[90-100)"]
DISCHARGE = {1: "Home", 6: "Home with home health service", 3: "Skilled nursing facility",
             2: "Another short-term hospital", 22: "Rehabilitation facility",
             5: "Another inpatient care institution", 18: "Unknown"}
ADMISSION_TYPE = {1: "Emergency", 2: "Urgent", 3: "Elective", 6: "Not available"}
ADMISSION_SOURCE = {7: "Emergency room", 1: "Physician referral", 17: "Not available",
                    4: "Transfer from a hospital", 6: "Transfer from another facility"}
DIAG_GROUPS = ["Circulatory", "Respiratory", "Diabetes", "Injury", "Other"]
SPECIALTIES = ["Other", "InternalMedicine", "Family/GeneralPractice", "Emergency/Trauma",
               "Cardiology", "Surgery-General", "Orthopedics", "Nephrology"]
MED_STATUS = ["No", "Steady", "Up", "Down"]

EXAMPLES = {
    "High-risk example": dict(age_band="[70-80)", gender="Female", time_in_hospital=8, num_medications=22,
                              num_lab_procedures=60, number_diagnoses=9, number_inpatient=3,
                              number_emergency=1, number_outpatient=0, discharge=3, admission_type=1,
                              admission_source=7, diag_1="Circulatory", diag_2="Circulatory",
                              specialty="InternalMedicine", insulin="Up", metformin="No",
                              diabetes_med="Yes", a1c="Not measured"),
    "Low-risk example": dict(age_band="[30-40)", gender="Male", time_in_hospital=2, num_medications=8,
                             num_lab_procedures=30, number_diagnoses=4, number_inpatient=0,
                             number_emergency=0, number_outpatient=0, discharge=1, admission_type=3,
                             admission_source=1, diag_1="Respiratory", diag_2="Other",
                             specialty="Family/GeneralPractice", insulin="No", metformin="Steady",
                             diabetes_med="Yes", a1c="Norm"),
}
DEFAULTS = dict(age_band="[60-70)", gender="Female", time_in_hospital=4, num_medications=15,
                num_lab_procedures=44, number_diagnoses=8, number_inpatient=0, number_emergency=0,
                number_outpatient=0, discharge=1, admission_type=1, admission_source=7,
                diag_1="Circulatory", diag_2="Other", specialty="Other", insulin="No",
                metformin="No", diabetes_med="Yes", a1c="Not measured")


def band_midpoint(band: str) -> int:
    low, high = band.strip("[)").split("-")
    return (int(low) + int(high)) // 2


def build_features(v: dict) -> dict:
    """Turn the form values into the feature names the trained pipeline expects."""
    meds_changed = sum(status in ("Up", "Down") for status in (v["insulin"], v["metformin"]))
    return {
        "age": band_midpoint(v["age_band"]),
        "gender": v["gender"],
        "time_in_hospital": v["time_in_hospital"],
        "num_medications": v["num_medications"],
        "num_lab_procedures": v["num_lab_procedures"],
        "number_diagnoses": v["number_diagnoses"],
        "number_inpatient": v["number_inpatient"],
        "number_emergency": v["number_emergency"],
        "number_outpatient": v["number_outpatient"],
        "service_utilization": v["number_inpatient"] + v["number_emergency"] + v["number_outpatient"],
        "discharge_disposition_id": v["discharge"],
        "admission_type_id": v["admission_type"],
        "admission_source_id": v["admission_source"],
        "diag_1_group": v["diag_1"],
        "diag_2_group": v["diag_2"],
        "medical_specialty": v["specialty"],
        "insulin": v["insulin"],
        "metformin": v["metformin"],
        "diabetesMed": v["diabetes_med"],
        "change": "Ch" if meds_changed else "No",
        "num_med_changes": meds_changed,
        "A1Cresult": None if v["a1c"] == "Not measured" else v["a1c"],
    }


def api_health():
    try:
        return requests.get(f"{API_URL}/health", timeout=3).json()
    except requests.RequestException:
        return None


def risk_band(p: float):
    if p < 0.40:
        return "Low", "#2e7d32", "#e8f5e9"
    if p < 0.60:
        return "Moderate", "#b26a00", "#fff4e0"
    return "High", "#c62828", "#fdecea"


st.set_page_config(page_title="Readmission Risk", page_icon="🏥", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1150px;}
.risk-card {border-radius: 14px; padding: 22px 26px; border: 1px solid rgba(0,0,0,.06);}
.risk-pct {font-size: 3.1rem; font-weight: 700; line-height: 1.05; margin: 4px 0 2px;}
.risk-label {font-size: 1.05rem; font-weight: 600; letter-spacing: .02em;}
.muted {color: #6b7280; font-size: .9rem;}
.pill {display:inline-block; padding: 3px 10px; border-radius: 999px; font-size: .8rem; font-weight: 600;}
</style>""", unsafe_allow_html=True)

if "form" not in st.session_state:
    st.session_state.form = dict(DEFAULTS)

# ---------- header ----------
left, right = st.columns([3, 1])
with left:
    st.title("30-Day Readmission Risk")
    st.markdown('<span class="muted">Decision support for discharge planning of diabetic inpatients. '
                'Scores come from the production model served by the FastAPI service.</span>',
                unsafe_allow_html=True)
with right:
    health = api_health()
    if health and health.get("model_loaded"):
        st.markdown('<br><span class="pill" style="background:#e8f5e9;color:#2e7d32">● API online, model loaded</span>',
                    unsafe_allow_html=True)
    else:
        st.markdown('<br><span class="pill" style="background:#fdecea;color:#c62828">● API offline</span>',
                    unsafe_allow_html=True)

# ---------- sidebar ----------
with st.sidebar:
    st.header("Quick start")
    for name, values in EXAMPLES.items():
        if st.button(name, use_container_width=True):
            st.session_state.form = dict(values)
            st.rerun()
    if st.button("Reset form", use_container_width=True):
        st.session_state.form = dict(DEFAULTS)
        st.rerun()
    metrics_path = ARTIFACTS / "metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())
        st.divider()
        st.subheader("Production model")
        st.caption(f"{m['selected_model']} · registry version {m.get('production_alias_version', '-')}")
        c1, c2 = st.columns(2)
        c1.metric("Test ROC-AUC", f"{m['test']['roc_auc']:.3f}")
        c2.metric("Test recall", f"{m['test']['recall']:.3f}")
    st.divider()
    st.caption(f"API: {API_URL}")

f = st.session_state.form

# ---------- form ----------
with st.form("patient"):
    st.subheader("Patient and admission")
    a, b, c = st.columns(3)
    age_band = a.selectbox("Age band", AGE_BANDS, index=AGE_BANDS.index(f["age_band"]))
    gender = b.selectbox("Gender", ["Female", "Male"], index=["Female", "Male"].index(f["gender"]))
    admission_type = c.selectbox("Admission type", list(ADMISSION_TYPE), format_func=ADMISSION_TYPE.get,
                                 index=list(ADMISSION_TYPE).index(f["admission_type"]))
    a, b, c = st.columns(3)
    admission_source = a.selectbox("Admitted from", list(ADMISSION_SOURCE), format_func=ADMISSION_SOURCE.get,
                                   index=list(ADMISSION_SOURCE).index(f["admission_source"]))
    discharge = b.selectbox("Discharged to", list(DISCHARGE), format_func=DISCHARGE.get,
                            index=list(DISCHARGE).index(f["discharge"]))
    specialty = c.selectbox("Admitting specialty", SPECIALTIES, index=SPECIALTIES.index(f["specialty"]))

    st.subheader("This stay")
    a, b, c, d = st.columns(4)
    time_in_hospital = a.slider("Length of stay (days)", 1, 14, f["time_in_hospital"])
    num_medications = b.slider("Medications given", 1, 80, f["num_medications"])
    num_lab_procedures = c.slider("Lab tests", 1, 130, f["num_lab_procedures"])
    number_diagnoses = d.slider("Diagnoses recorded", 1, 16, f["number_diagnoses"])
    a, b = st.columns(2)
    diag_1 = a.selectbox("Primary diagnosis group", DIAG_GROUPS, index=DIAG_GROUPS.index(f["diag_1"]))
    diag_2 = b.selectbox("Secondary diagnosis group", DIAG_GROUPS, index=DIAG_GROUPS.index(f["diag_2"]))

    st.subheader("History in the past year")
    a, b, c = st.columns(3)
    number_inpatient = a.number_input("Inpatient stays", 0, 20, f["number_inpatient"])
    number_emergency = b.number_input("Emergency visits", 0, 40, f["number_emergency"])
    number_outpatient = c.number_input("Outpatient visits", 0, 40, f["number_outpatient"])

    st.subheader("Diabetes management")
    a, b, c, d = st.columns(4)
    insulin = a.selectbox("Insulin", MED_STATUS, index=MED_STATUS.index(f["insulin"]))
    metformin = b.selectbox("Metformin", MED_STATUS, index=MED_STATUS.index(f["metformin"]))
    diabetes_med = c.selectbox("Any diabetes medication", ["Yes", "No"], index=["Yes", "No"].index(f["diabetes_med"]))
    a1c_options = ["Not measured", "Norm", ">7", ">8"]
    a1c = d.selectbox("HbA1c result", a1c_options, index=a1c_options.index(f["a1c"]))

    submitted = st.form_submit_button("Assess readmission risk", type="primary", use_container_width=True)

# ---------- result ----------
if submitted:
    values = dict(age_band=age_band, gender=gender, time_in_hospital=time_in_hospital,
                  num_medications=num_medications, num_lab_procedures=num_lab_procedures,
                  number_diagnoses=number_diagnoses, number_inpatient=int(number_inpatient),
                  number_emergency=int(number_emergency), number_outpatient=int(number_outpatient),
                  discharge=discharge, admission_type=admission_type, admission_source=admission_source,
                  diag_1=diag_1, diag_2=diag_2, specialty=specialty, insulin=insulin, metformin=metformin,
                  diabetes_med=diabetes_med, a1c=a1c)
    st.session_state.form = values
    payload = {"features": build_features(values)}
    try:
        response = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()
    except requests.RequestException as exc:
        st.error(f"Could not reach the prediction API at {API_URL}. Start it with "
                 f"`uvicorn app:app --port 8000` and try again.\n\nDetails: {exc}")
    else:
        p = result["readmission_probability"]
        band, colour, background = risk_band(p)
        flagged = result["readmitted_30d"] == 1
        st.divider()
        card, why = st.columns([1, 1.3])
        with card:
            st.markdown(f"""
            <div class="risk-card" style="background:{background}">
              <div class="risk-label" style="color:{colour}">{band.upper()} RISK</div>
              <div class="risk-pct" style="color:{colour}">{p:.0%}</div>
              <div class="muted">predicted probability of readmission within 30 days</div>
            </div>""", unsafe_allow_html=True)
            st.progress(min(max(p, 0.0), 1.0))
            if flagged:
                st.warning(f"Flag for follow-up: score is at or above the {result['threshold']:.2f} decision threshold.")
            else:
                st.success(f"No flag: score is below the {result['threshold']:.2f} decision threshold.")
        with why:
            st.markdown("**What usually drives this score**")
            notes = []
            if values["number_inpatient"] >= 2:
                notes.append(f"{values['number_inpatient']} inpatient stays in the past year (the strongest risk factor in the data)")
            if values["discharge"] != 1:
                notes.append(f"Discharged to: {DISCHARGE[values['discharge']].lower()} rather than home")
            if values["time_in_hospital"] >= 7:
                notes.append(f"Long stay of {values['time_in_hospital']} days")
            if band_midpoint(values["age_band"]) >= 70:
                notes.append("Age 70 or over")
            if values["diag_1"] in ("Circulatory", "Injury"):
                notes.append(f"{values['diag_1']} primary diagnosis (above-average readmission rate)")
            if not notes:
                notes.append("No major risk factors from the data analysis: discharged home, no recent inpatient stays, short stay")
            for n in notes:
                st.markdown(f"- {n}")
            st.caption("These notes come from the exploratory analysis, not from the model itself. "
                       "The score is decision support for prioritising follow-up, not a diagnosis.")
        with st.expander("Request sent to the API"):
            st.json(payload)
            st.json(result)
