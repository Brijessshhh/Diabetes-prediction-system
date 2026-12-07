from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="GlucoCare | Diabetes Risk Screening",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================= PREMIUM EMERALD GLASS THEME =================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --forest:#061F18; --emerald:#145C43; --green:#29A87A;
    --mint:#91DDB5; --cream:#E7F7D4; --muted:#C2E7D0;
}
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {
    color:var(--cream);
    background:
      radial-gradient(ellipse at 7% 12%,rgba(41,168,122,.38),transparent 34%),
      radial-gradient(ellipse at 92% 78%,rgba(145,221,181,.20),transparent 34%),
      radial-gradient(ellipse at 55% 45%,rgba(20,92,67,.20),transparent 48%),
      linear-gradient(135deg,#061F18 0%,#0b3024 52%,#061F18 100%);
    background-attachment:fixed;
}
[data-testid="stHeader"] {background:rgba(6,31,24,.35);}
.block-container {max-width:1260px;padding-top:2rem;padding-bottom:3rem;}
.stApp h1,.stApp h2,.stApp h3,.stApp h4 {
    color:var(--cream)!important;font-family:'Manrope',sans-serif;
}
.stApp p,.stApp label,.stApp [data-testid="stCaptionContainer"],
.stApp .stMarkdown {color:var(--muted);}
[data-testid="stSidebar"] {
    background:rgba(6,31,24,.90)!important;
    backdrop-filter:blur(24px);-webkit-backdrop-filter:blur(24px);
    border-right:1px solid rgba(145,221,181,.22);
}
[data-testid="stSidebar"] * {color:var(--cream);}
.brand {
    font-family:'Manrope',sans-serif;color:var(--mint);
    font-size:1.35rem;font-weight:800;letter-spacing:-.5px;
}

/* Frosted glass surfaces */
.hero,div[data-testid="stForm"],div[data-testid="stMetric"],.result-card {
    position:relative;isolation:isolate;overflow:hidden;
    background:linear-gradient(135deg,
      rgba(231,247,212,.13) 0%,rgba(145,221,181,.045) 45%,
      rgba(41,168,122,.12) 100%)!important;
    backdrop-filter:blur(28px) saturate(165%);
    -webkit-backdrop-filter:blur(28px) saturate(165%);
    border:1px solid rgba(231,247,212,.24)!important;
    box-shadow:0 15px 45px rgba(0,0,0,.20),
      inset 0 1px 1px rgba(255,255,255,.25),
      inset 0 -1px 1px rgba(145,221,181,.10)!important;
}
.hero::before,div[data-testid="stForm"]::before,
div[data-testid="stMetric"]::before,.result-card::before {
    content:"";position:absolute;inset:0;z-index:-1;pointer-events:none;
    border-radius:inherit;
    background:linear-gradient(125deg,rgba(255,255,255,.20),
      rgba(255,255,255,.055) 18%,transparent 43%,
      rgba(145,221,181,.07) 76%,transparent);
}
.hero::after,div[data-testid="stForm"]::after,
div[data-testid="stMetric"]::after,.result-card::after {
    content:"";position:absolute;inset:0;z-index:-1;pointer-events:none;
    opacity:.12;border-radius:inherit;
    background-image:url("data:image/svg+xml,%3Csvg viewBox='0 0 180 180' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='.22'/%3E%3C/svg%3E");
    mix-blend-mode:soft-light;
}
.hero {
    border-radius:28px!important;padding:36px 38px!important;margin-bottom:28px;
    background:linear-gradient(125deg,rgba(20,92,67,.58),
      rgba(6,31,24,.48),rgba(41,168,122,.20))!important;
}
.hero-eyebrow {
    color:var(--mint);font-size:.76rem;font-weight:700;
    letter-spacing:1.5px;text-transform:uppercase;margin-bottom:10px;
}
.hero h1 {font-size:clamp(2rem,4vw,2.8rem);line-height:1.15;
    margin:0 0 12px;font-weight:800;letter-spacing:-1.2px;}
.hero p {color:#C7EBD7!important;font-size:1rem;line-height:1.65;
    max-width:760px;margin:0;}
.section-title {
    color:var(--cream)!important;font-family:'Manrope',sans-serif;
    font-size:1.35rem;font-weight:800;margin-bottom:3px;
}
.section-subtitle {color:#B9DCC8!important;font-size:.9rem;margin-bottom:15px;}
div[data-testid="stMetric"] {
    border-radius:21px!important;padding:17px 18px!important;
    transition:transform .25s ease,border-color .25s ease;
}
div[data-testid="stMetric"]:hover {
    transform:translateY(-4px);border-color:rgba(145,221,181,.58)!important;
}
div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricDelta"] {color:var(--cream)!important;}
div[data-testid="stForm"] {border-radius:25px!important;padding:24px!important;}

/* Readable rounded inputs */
div[data-baseweb="input"]>div,div[data-baseweb="select"]>div {
    background:rgba(6,31,24,.68)!important;
    border:1px solid rgba(145,221,181,.34)!important;
    border-radius:13px!important;min-height:44px;
    transition:border-color .2s ease,box-shadow .2s ease;
}
div[data-baseweb="input"]>div:focus-within,
div[data-baseweb="select"]>div:focus-within {
    border-color:var(--green)!important;
    box-shadow:0 0 0 3px rgba(41,168,122,.18)!important;
}
div[data-baseweb="input"] input {color:var(--cream)!important;}
.stNumberInput label {color:#C7EBD7!important;font-weight:600!important;}

/* Visible pill-shaped glossy buttons */
.stButton>button,.stFormSubmitButton>button,
button[data-testid="stBaseButton-primary"] {
    background:linear-gradient(115deg,#29A87A 0%,#145C43 100%)!important;
    color:#FFFFFF!important;
    border:1px solid rgba(231,247,212,.58)!important;
    border-radius:50px!important;min-height:50px!important;
    padding:10px 28px!important;font-size:15px!important;font-weight:700!important;
    box-shadow:0 8px 25px rgba(41,168,122,.28),
      inset 0 1px 2px rgba(255,255,255,.30)!important;
    transition:all .25s ease!important;
}
.stButton>button:hover,.stFormSubmitButton>button:hover,
button[data-testid="stBaseButton-primary"]:hover {
    background:linear-gradient(115deg,#91DDB5 0%,#29A87A 100%)!important;
    color:#061F18!important;border-color:#E7F7D4!important;
    transform:translateY(-3px);
    box-shadow:0 12px 30px rgba(41,168,122,.38)!important;
}
button[data-testid="stBaseButton-secondary"] {
    background:rgba(20,92,67,.38)!important;color:var(--cream)!important;
    border:1px solid rgba(145,221,181,.38)!important;border-radius:50px!important;
}
.result-card {border-radius:23px!important;padding:24px 26px!important;margin-top:15px;}
.result-high {background:rgba(41,168,122,.20)!important;
    border-color:rgba(145,221,181,.52)!important;}
.result-low {background:rgba(20,92,67,.34)!important;
    border-color:rgba(145,221,181,.34)!important;}
.result-title {color:var(--cream);font-family:'Manrope',sans-serif;
    font-size:1.25rem;font-weight:800;margin-bottom:7px;}
.result-copy {color:#C7EBD7;font-size:.93rem;line-height:1.6;}
.info-strip {
    background:rgba(20,92,67,.28);border:1px solid rgba(145,221,181,.25);
    border-radius:15px;padding:14px 17px;color:#D5F0DF;
    margin:14px 0 20px;line-height:1.55;
}
button[data-baseweb="tab"] {color:#B9E9CD!important;border-radius:12px 12px 0 0!important;}
button[data-baseweb="tab"][aria-selected="true"] {
    color:var(--mint)!important;border-bottom:2px solid var(--green)!important;
}
[data-testid="stAlert"] {
    background:rgba(20,92,67,.40)!important;
    border:1px solid rgba(145,221,181,.32)!important;
    border-radius:17px!important;color:var(--cream)!important;
}
hr {border-color:rgba(145,221,181,.20)!important;}
.footer-note {color:#9CCDB1;font-size:.78rem;line-height:1.55;}
@media(max-width:768px) {
    .hero {padding:23px!important;border-radius:21px!important;}
    .hero h1 {font-size:1.8rem;}
    div[data-testid="stForm"] {padding:15px!important;}
}
</style>
""", unsafe_allow_html=True)


# ================= LOAD TRAINED MODEL =================
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "diabetes_svm_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(
            "diabetes_svm_model.pkl was not found. Keep it beside app.py."
        )
    return joblib.load(model_path)


try:
    model = load_model()
except Exception as exc:
    st.error("The trained model could not be loaded.")
    st.code(str(exc))
    st.info(
        "Check that the installed scikit-learn version is compatible "
        "with the version used when the model was saved."
    )
    st.stop()


# ================= SIDEBAR =================
with st.sidebar:
    st.markdown('<div class="brand">✦ GlucoCare</div>', unsafe_allow_html=True)
    st.caption("DIABETES RISK SCREENING")
    st.divider()
    st.markdown("### About this project")
    st.write(
        "An educational machine learning application that uses a trained "
        "Support Vector Machine pipeline to classify health measurements."
    )
    st.divider()
    st.markdown("### Technology")
    st.write("""
    - Python
    - Streamlit
    - Scikit-learn
    - Support Vector Machine
    - Pandas and NumPy
    - Joblib
    """)
    st.divider()
    st.markdown("### Model details")
    st.write("**Algorithm:** SVM with RBF kernel")
    st.write("**Preprocessing:** Median imputation + StandardScaler")
    st.write("**Dataset:** Pima Indians Diabetes dataset")
    st.divider()
    st.markdown("### Privacy")
    st.caption(
        "This app does not save submitted measurements to a database "
        "or prediction-history file."
    )


# ================= HERO =================
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">HEALTH TECHNOLOGY • MACHINE LEARNING</div>
    <h1>Understand your health indicators.</h1>
    <p>
        Enter the measurements below to see how the trained model
        classifies the supplied data. This is an educational screening
        prototype, not a medical diagnosis.
    </p>
</div>
""", unsafe_allow_html=True)


# ================= MODEL PERFORMANCE =================
st.markdown('<div class="section-title">Model Performance</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-subtitle">Evaluation results from the held-out test set of 154 samples.</div>',
    unsafe_allow_html=True,
)
metrics = st.columns(4)
metrics[0].metric("Test Accuracy", "72.08%")
metrics[1].metric("Positive-class Recall", "74.00%")
metrics[2].metric("ROC-AUC", "0.804")
metrics[3].metric("Macro F1-score", "0.556")

st.markdown("""
<div class="info-strip">
<strong>How to use:</strong> Enter the eight measurements below.
For Glucose, Blood Pressure, Skin Thickness, Insulin and BMI,
enter <strong>0 only if the value is unavailable</strong>.
The saved model pipeline handles these missing values using median imputation.
</div>
""", unsafe_allow_html=True)


# ================= INPUT FORM =================
st.markdown('<div class="section-title">Patient Measurements</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-subtitle">Enter all available measurements expected by the trained model.</div>',
    unsafe_allow_html=True,
)

with st.form("diabetes_prediction_form"):
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Personal & Basic Measurements")
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=2, step=1)
        glucose = st.number_input("Glucose (mg/dL)", min_value=0.0, max_value=300.0, value=120.0, step=1.0)
        blood_pressure = st.number_input("Blood Pressure (mmHg)", min_value=0.0, max_value=200.0, value=70.0, step=1.0)
        skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0.0, max_value=100.0, value=25.0, step=1.0)
    with right:
        st.markdown("#### Additional Measurements")
        insulin = st.number_input("Insulin", min_value=0.0, max_value=900.0, value=80.0, step=1.0)
        bmi = st.number_input("BMI (kg/m²)", min_value=0.0, max_value=80.0, value=28.5, step=0.1)
        diabetes_pedigree = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=35, step=1)

    st.divider()
    submitted = st.form_submit_button(
        "✦ Run Risk Screening",
        type="primary",
        use_container_width=True,
    )


# ================= PREDICTION =================
if submitted:
    feature_columns = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
    ]
    input_data = pd.DataFrame(
        [[pregnancies, glucose, blood_pressure, skin_thickness,
          insulin, bmi, diabetes_pedigree, age]],
        columns=feature_columns,
    )

    # Match the training preprocessing: zero represented missing values
    # in these five columns before median imputation.
    zero_as_missing = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for column in zero_as_missing:
        if input_data.loc[0, column] == 0:
            input_data.loc[0, column] = np.nan

    try:
        prediction = int(model.predict(input_data)[0])
        st.divider()
        st.markdown('<div class="section-title">Screening Result</div>', unsafe_allow_html=True)

        if prediction == 1:
            st.markdown("""
            <div class="result-card result-high">
                <div class="result-title">Higher-risk class predicted</div>
                <div class="result-copy">
                    The model classified the entered measurements into the
                    positive class learned from its training dataset.
                    This result does not confirm diabetes.
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="result-card result-low">
                <div class="result-title">Lower-risk class predicted</div>
                <div class="result-copy">
                    The model classified the entered measurements into the
                    negative class learned from its training dataset.
                    This result does not rule out diabetes.
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.warning(
            "Educational screening prototype only — not a medical diagnosis. "
            "Do not use this result to start, stop or change treatment. "
            "Consult a qualified healthcare professional for appropriate "
            "clinical assessment and testing."
        )
    except Exception as exc:
        st.error("Prediction could not be completed.")
        st.code(str(exc))
        st.caption(
            "If the error mentions SimpleImputer or an internal missing "
            "attribute, check the scikit-learn version used to train and "
            "save the model against the installed version."
        )


# ================= EDUCATIONAL SECTIONS =================
st.divider()
tab_habits, tab_pipeline, tab_limitations = st.tabs(
    ["🌿 Healthy Habits", "⚙️ How It Works", "📋 Limitations"]
)

with tab_habits:
    st.markdown("### Everyday habits that support health")
    habit_left, habit_right = st.columns(2)
    with habit_left:
        st.markdown("""
        - Choose balanced meals with vegetables and fibre-rich foods.
        - Include regular physical activity appropriate to your abilities.
        - Maintain a consistent sleep routine.
        """)
    with habit_right:
        st.markdown("""
        - Avoid tobacco and limit sugary drinks.
        - Attend routine health check-ups.
        - Discuss personal risk factors with a healthcare professional.
        """)
    st.caption("General educational information. Individual needs vary.")

with tab_pipeline:
    st.markdown("### Machine Learning Pipeline")
    st.write("""
    1. Patient measurements are collected through the Streamlit form.
    2. Missing values are handled using median imputation.
    3. Features are standardized using StandardScaler.
    4. The trained RBF-kernel SVM predicts one of two classes.
    5. The application displays the predicted class.
    """)
    st.info(
        "The application displays a class prediction, not a clinically "
        "validated probability of diabetes."
    )

with tab_limitations:
    st.markdown("### Model Limitations")
    st.markdown("""
    - The model uses the Pima Indians Diabetes dataset.
    - Performance may not generalize to other populations.
    - Test accuracy was 72.08%.
    - Positive-class recall was 74%.
    - The held-out test set contained 154 samples.
    - The model has not undergone clinical validation.
    - Imputation cannot recover the original missing measurements.
    """)
    st.write(
        "In the test confusion matrix, 14 positive cases were classified "
        "as negative and 29 negative cases were classified as positive."
    )


# ================= FOOTER =================
st.divider()
st.markdown("""
<div class="footer-note">
GlucoCare · Student Machine Learning Project ·
Built with Python, Streamlit and Scikit-learn
</div>
""", unsafe_allow_html=True)
