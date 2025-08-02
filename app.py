import streamlit as st
import joblib
import numpy as np

# --- Page Configuration ---
st.set_page_config(page_title="Student Mental Health Risk Predictor", page_icon="🧠", layout="wide")

# --- Load the trained model ---
@st.cache_resource(show_spinner="Loading mental health risk model...")
def load_model():
    return joblib.load("mental_health_model.pkl")

model = load_model()

# --- Sidebar: User Inputs ---
st.sidebar.header("📋 Student Profile Input")
study_hours = st.sidebar.slider("Study Hours Per Week", min_value=1, max_value=80, value=20)
cgpa = st.sidebar.slider("CGPA", min_value=0.0, max_value=10.0, value=3.0, step=0.01)
sleep_quality = st.sidebar.slider("Sleep Quality (Hours/Night)", min_value=1, max_value=12, value=7)
gender = st.sidebar.selectbox("Gender", ["Male", "Female"])

# --- Course Options ---
course_columns = [
    'Course_Accounting ', 'Course_BCS', 'Course_BENL', 'Course_BIT', 'Course_Banking Studies', 'Course_Benl',
    'Course_Biomedical science', 'Course_Biotechnology', 'Course_Business Administration', 'Course_CTS',
    'Course_Communication ', 'Course_DIPLOMA TESL', 'Course_Diploma Nursing', 'Course_ENM', 'Course_Econs',
    'Course_Engine', 'Course_Engineering', 'Course_Fiqh', 'Course_Fiqh fatwa ', 'Course_Human Resources',
    'Course_Human Sciences ', 'Course_IT', 'Course_Irkhs', 'Course_Islamic Education', 'Course_Islamic education',
    'Course_KENMS', 'Course_KIRKHS', 'Course_KOE', 'Course_Kirkhs', 'Course_Koe', 'Course_Kop', 'Course_Law',
    'Course_Laws', 'Course_MHSC', 'Course_Malcom', 'Course_Marine science', 'Course_Mathemathics', 'Course_Nursing ',
    'Course_Pendidikan Islam', 'Course_Pendidikan Islam ', 'Course_Pendidikan islam', 'Course_Psychology',
    'Course_Radiography', 'Course_TAASL', 'Course_Usuluddin ', 'Course_engin', 'Course_koe', 'Course_psychology'
]
course_display_names = [col.replace('Course_', '').strip() for col in course_columns]
course_name_map = dict(zip(course_display_names, course_columns))
course_selected = st.sidebar.selectbox("Course", course_display_names)

# --- Main App Title ---
st.title("🧠 University Student Mental Health Risk Prediction")

# --- UI: Explanations and About Section ---
with st.expander("ℹ️ What does this app do?", expanded=False):
    st.markdown("""
    This professional tool predicts the **mental health risk** for university students using your input on academic, lifestyle, and demographic factors.  
    It leverages a machine learning model trained on real student data to estimate your risk of mental health concerns, aiming to help students and support staff identify possible issues early.
    """)
with st.expander("💡 How does the prediction work?", expanded=False):
    st.markdown("""
    - **Input factors:** Study hours, CGPA, sleep quality, gender, and course.
    - **Model:** Random Forest classifier trained on anonymized student data.
    - **One-hot encoding:** Course is encoded behind the scenes for accurate input to the model.
    - **Results:** You receive a prediction (High Risk or Low Risk) and the estimated probability.
    """)

# --- Prepare Input Features for Prediction ---
gender_num = 0 if gender == "Male" else 1
course_features = [1 if col == course_name_map[course_selected] else 0 for col in course_columns]
input_features = [gender_num, cgpa, sleep_quality, study_hours] + course_features
input_array = np.array(input_features).reshape(1, -1)

# --- Prediction Button and Result ---
if st.sidebar.button("🔮 Predict My Risk"):
    with st.spinner("Running prediction..."):
        pred = model.predict(input_array)[0]
        risk_proba = model.predict_proba(input_array)[0][1] if pred == 1 else model.predict_proba(input_array)[0][0]

    # --- Print Result in Main Area ---
    st.subheader("Prediction Result")
    if pred == 1:
        st.markdown(f"## :red[🚩 High Risk of Mental Health Issues!]")
        st.markdown(f"**Probability:** `{risk_proba:.2%}`")
    else:
        st.markdown(f"## :green[✅ Low Risk of Mental Health Issues]")
        st.markdown(f"**Probability:** `{risk_proba:.2%}`")

    # --- Show User Inputs ---
    with st.expander("See your input details", expanded=False):
        st.markdown(f"""
        - **Study Hours/Week:** `{study_hours}`
        - **CGPA:** `{cgpa}`
        - **Sleep Quality (hrs/night):** `{sleep_quality}`
        - **Gender:** `{gender}`
        - **Course:** `{course_selected}`
        """)

else:
    st.markdown("#### ← Use the sidebar to enter student details and click **Predict My Risk**.")

# --- Footer ---
st.markdown("""
---
<small>
Made with care for student wellbeing.<br>
This app is for informational purposes only and does not replace professional mental health advice.
</small>
""", unsafe_allow_html=True)