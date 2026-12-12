from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
DATA = pd.read_csv(BASE / "Student_Marks.csv")
@st.cache_resource
def load_model():
    return joblib.load(BASE / "student_marks_model.joblib")
model = load_model()
features = list(model.feature_names_in_)
st.set_page_config(page_title="Student Marks", page_icon="📚")
st.title("Student Marks Prediction")
st.write("Ders calisma saati ve ders sayisina gore tahmini notu hesapla.")
with st.form("marks"):
    row = {name: st.number_input(name.replace("_", " "), min_value=0.0, value=float(DATA[name].median())) for name in features}
    submit = st.form_submit_button("Notu tahmin et", type="primary")
if submit:
    pred = float(model.predict(pd.DataFrame([row], columns=features))[0])
    st.metric("Tahmini not", f"{pred:.1f}")
