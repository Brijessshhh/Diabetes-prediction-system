"""GlucoLens: a diabetes risk check built entirely in Python with Streamlit.

Run it with:  streamlit run app.py
"""
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")  # the model was saved with an older scikit-learn; harmless here

st.set_page_config(page_title="GlucoLens", page_icon="🩸", layout="centered")

MODEL_PATH = Path(__file__).parent / "diabetes_svm_model.pkl"

# column name, label, unit, hint, min, max, step (order matches the trained model)
FIELDS = [
    ("Pregnancies", "Pregnancies", "times", "Number of pregnancies", 0.0, 20.0, 1.0),
    ("Glucose", "Glucose", "mg/dL", "Plasma glucose, 2 hours after a glucose drink", 40.0, 300.0, 1.0),
    ("BloodPressure", "Blood pressure", "mm Hg", "Diastolic (the lower number)", 30.0, 140.0, 1.0),
    ("SkinThickness", "Skin thickness", "mm", "Triceps skinfold thickness", 5.0, 100.0, 1.0),
    ("Insulin", "Insulin", "µU/mL", "Serum insulin, 2 hours after a glucose drink", 10.0, 850.0, 1.0),
    ("BMI", "BMI", "kg/m²", "Weight in kg divided by height in m, squared", 12.0, 70.0, 0.1),
    ("DiabetesPedigreeFunction", "Family history", "index", "Diabetes pedigree score, usually 0.1 to 2.5", 0.05, 2.6, 0.01),
    ("Age", "Age", "years", "Age in years", 18.0, 100.0, 1.0),
]
GROUPS = {"Your body": [7, 5, 3, 0], "Your blood and vitals": [1, 4, 2], "Your family": [6]}
EXAMPLES = {"lo": [1, 92, 68, 19, 85, 24.3, 0.25, 25], "hi": [6, 168, 84, 35, 235, 36.4, 0.72, 49]}

TIPS = {
    "Diabetic pattern": (
        "Your numbers look like those of people with diabetes. That’s a reason to get checked, "
        "not a diagnosis, and small, steady habits really do make a difference.",
        [
            ("Confirm with a clinician", "Ask for a fasting glucose, HbA1c or oral glucose tolerance test. A diagnosis should be confirmed with repeat testing."),
            ("Build a steadier plate", "Fill half your plate with vegetables, pick whole grains and legumes over refined carbohydrates, and cut back on sugary drinks."),
            ("Move most days", "Aim for at least 150 minutes of moderate activity a week, such as brisk walking, spread across the week."),
            ("Lose weight gradually", "If you carry extra weight, losing 5% to 7% of your body weight can lower the risk of type 2 diabetes."),
            ("Check blood pressure and cholesterol", "They often rise alongside blood sugar. Ask for both at the same visit."),
            ("Protect your sleep, stop smoking", "Aim for 7 to 8 hours of sleep. Quitting smoking helps insulin work better."),
            ("Know the warning signs", "Extreme thirst, frequent urination, fatigue, blurred vision and slow-healing cuts need prompt medical attention."),
            ("Already on medication?", "Never change a dose or stop treatment without your clinician’s advice."),
        ],
    ),
    "Non-diabetic pattern": (
        "Your numbers look like those of people without diabetes. Nice! Keep up what’s working, "
        "because no tool catches everything.",
        [
            ("Stay active", "Aim for at least 150 minutes of moderate activity a week and break up long periods of sitting."),
            ("Eat for steady energy", "Favour vegetables, fruit, whole grains, legumes and nuts. Limit sugary drinks and heavily processed snacks."),
            ("Keep a healthy weight", "Small, steady changes work better than crash diets. Excess weight is the strongest risk factor for type 2 diabetes."),
            ("Get screened on schedule", "Screening is generally advised from age 35, about every three years, and earlier if you are overweight with other risk factors such as family history."),
            ("Sleep well, manage stress", "Aim for 7 to 8 hours of sleep and make time for rest and activity you enjoy."),
            ("Avoid smoking, limit alcohol", "Both raise long-term health risks, including the risk of diabetes."),
            ("Watch your family history", "A close relative with diabetes raises your risk even when today’s numbers look fine. Mention it at checkups."),
        ],
    ),
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def score(values):
    """SVM decision score for a list of 8 values (None = missing). Above 0 = diabetic pattern.

    The imputer, scaler and RBF kernel are applied with NumPy using the numbers stored inside the
    saved model, so this works with any scikit-learn version (the pickle's own .transform() methods
    break when the installed version differs from the one that saved the file).
    """
    pipe = load_model()
    imp, sc, svm = pipe.named_steps["imputer"], pipe.named_steps["scaler"], pipe.named_steps["svm"]
    x = np.array([m if v is None else v for v, m in zip(values, imp.statistics_)], dtype=float)
    z = (x - sc.mean_) / sc.scale_
    gamma = getattr(svm, "_gamma", None)
    if gamma is None:  # 'scale' gamma = 1 / (n_features * variance of the scaled training data) = 1 / 8
        gamma = 1.0 / len(z)
    d2 = ((svm.support_vectors_ - z) ** 2).sum(axis=1)
    return float(svm.dual_coef_[0] @ np.exp(-gamma * d2) + svm.intercept_[0])


def status(i, v):
    if v is None:
        return "Typical value used"
    if i == 1:
        return "Normal range" if v < 140 else "Prediabetes range" if v < 200 else "Diabetes range"
    if i == 2:
        return "Normal" if v < 80 else "Elevated" if v < 90 else "High"
    if i == 5:
        return "Underweight" if v < 18.5 else "Healthy range" if v < 25 else "Overweight" if v < 30 else "Obesity range"
    med = load_model().named_steps["imputer"].statistics_[i]
    r = v / med
    return "Above training median" if r > 1.15 else "Below training median" if r < 0.85 else "Near training median"


def read_inputs():
    return [st.session_state.get(f"f_{f[0]}") for f in FIELDS]


def analyse():
    vals = read_inputs()
    s = score(vals)
    impact = {}
    for i, v in enumerate(vals):
        if v is not None:
            rest = vals.copy()
            rest[i] = None
            impact[FIELDS[i][1]] = s - score(rest)
    return {"vals": vals, "score": s, "impact": impact, "name": st.session_state.get("name", "").strip()}


def disclaimer():
    st.info("**A friendly reminder: this isn’t a diagnosis.** The model learned from a small dataset, so it can be "
            "wrong for people unlike those it was trained on. Only a blood test ordered by a clinician can diagnose "
            "diabetes. If you have symptoms or a worrying result, talk to a doctor.")
    st.caption("Made with care as an educational demo. Everything stays on your device and nothing is uploaded.")


# ----------------------------------------------------------------------------- pages
def home_view():
    pipe = load_model()
    imp, sc, svm = pipe.named_steps["imputer"], pipe.named_steps["scaler"], pipe.named_steps["svm"]
    st.caption("Hi there 👋")
    st.title("Let’s check in on your health.")
    st.markdown("##### Share a few numbers from your last checkup. We’ll walk you through what they might mean "
                "in plain language, then offer some friendly tips that fit you.")
    st.page_link(input_page, label="Let’s get started", icon="👉")

    st.header("Here’s how it goes")
    steps = [("Tell us your numbers", "Type in what you have from a recent checkup. Skip anything you don’t know and we’ll use a typical value."),
             ("See the big picture", "We’ll show whether your numbers look more like people with or without diabetes, and what stood out most."),
             ("Get tips that fit you", "Everyday habits to try, drawn from widely used diabetes and preventive-health guidance.")]
    for col, (t, b) in zip(st.columns(3), steps):
        with col, st.container(border=True):
            st.subheader(t)
            st.write(b)

    st.header("Curious what’s under the hood?")
    st.write("We like showing our work. Here’s everything this app is made of.")
    st.markdown("**Your 8 values** › **Median fill** › **Standardise** › **SVM score** › **Your result**")
    specs = {
        "Machine learning model": [
            ("Algorithm", "Support vector machine (SVC)"), ("Kernel", svm.kernel.upper()),
            ("Regularisation C", f"{svm.C:g}"), ("Gamma", f"{svm.gamma} ({svm._gamma:g})"),
            ("Class weights", str(svm.class_weight).title()), ("Support vectors", f"{int(svm.n_support_.sum())}"),
            ("Output", "Score. Above 0 means diabetic pattern")],
        "Preprocessing": [
            ("Missing values", f"{imp.strategy.title()} imputation"), ("Scaling", "StandardScaler"),
            ("Fitted on", f"{int(sc.n_samples_seen_)} training records")],
        "Inputs": [(f[1], f"{f[2]}") for f in FIELDS],
        "App": [("Built with", "Python and Streamlit, no HTML or CSS"), ("Model file", "diabetes_svm_model.pkl (joblib)"),
                ("Libraries", "scikit-learn 1.6.1, pandas, joblib"), ("Navigation", "Three pages with st.navigation"),
                ("Your data", "Stays in your session. No accounts, no storage")],
    }
    for col, (title, rows) in zip(st.columns(2) * 2, specs.items()):
        with col, st.container(border=True):
            st.subheader(title)
            st.markdown("\n".join(f"- **{k}:** {v}" for k, v in rows))
    st.divider()
    disclaimer()


def load_example(kind):
    for f, v in zip(FIELDS, EXAMPLES[kind]):
        st.session_state[f"f_{f[0]}"] = float(v)


def clear_inputs():
    for f in FIELDS:
        st.session_state[f"f_{f[0]}"] = None


def input_view():
    med = load_model().named_steps["imputer"].statistics_
    st.title("Tell us a little about you.")
    st.write("Add whatever you have to hand, at least three numbers. Anything you skip, we’ll fill in with a "
             "typical value, so no stress about gaps.")
    b1, b2, b3 = st.columns(3)
    b1.button("Try lower-risk example", on_click=load_example, args=("lo",), use_container_width=True)
    b2.button("Try higher-risk example", on_click=load_example, args=("hi",), use_container_width=True)
    b3.button("Clear", on_click=clear_inputs, use_container_width=True)

    st.text_input("What should we call you? (optional)", key="name", max_chars=24,
                  help="Only used on this page. It isn’t saved or sent anywhere.")
    for title, ids in GROUPS.items():
        with st.container(border=True):
            st.subheader(title)
            for i in ids:
                name, label, unit, hint, lo, hi, step = FIELDS[i]
                st.number_input(f"{label} ({unit})", min_value=lo, max_value=hi, value=None, step=step,
                                format="%g", key=f"f_{name}", placeholder=f"Typical {med[i]:g}", help=hint)

    n = sum(v is not None for v in read_inputs())
    if st.button("Show me what this means", type="primary", disabled=n < 3, use_container_width=True):
        st.session_state["result"] = analyse()
        st.switch_page(results_page)
    st.caption(f"{n} of 8 entered. Looking good!" if n >= 3 else f"{n} of 8 entered. Just {3 - n} more and we can take a look.")


def results_view():
    r = st.session_state.get("result")
    if not r:
        st.title("Nothing to show yet")
        st.write("Pop in a few numbers and we’ll take a look together.")
        st.page_link(input_page, label="Add my numbers", icon="✍️")
        return
    s, vals = r["score"], r["vals"]
    hi, near = s > 0, abs(s) < 0.25
    name = f", {r['name']}" if r["name"] else ""

    st.caption(f"Here’s what we found{name}")
    st.markdown("# :orange[Diabetic pattern]" if hi else "# :green[Non-diabetic pattern]")
    st.markdown("##### " + (
        "Your numbers look more like those of people with diabetes. That doesn’t mean you have it, but it’s a good "
        "reason to talk with a doctor and get a proper blood test." if hi else
        "Good news: your numbers look more like those of people without diabetes. It’s still worth keeping up the "
        "healthy habits below.") + (" You’re close to the line, though, so please treat this as a rough guide." if near else ""))
    st.progress(min(max((s + 1.8) / 3.6, 0.0), 1.0))
    st.caption("◂ Non-diabetic   |   Diabetic ▸")
    st.caption(f"Model score {s:+.2f}, from {len(r['impact'])} of 8 measurements.")

    with st.container(border=True):
        st.subheader("What stood out")
        st.caption("Bars to the right nudged the result toward diabetes, bars to the left toward the opposite.")
        impact = pd.Series(r["impact"]).sort_values(key=abs, ascending=False)
        st.bar_chart(impact, horizontal=True, color="#0071E3")

    with st.container(border=True):
        st.subheader("Your measurements")
        st.caption("Glucose bands apply to a 2-hour glucose tolerance test.")
        table = pd.DataFrame({
            "Measure": [f[1] for f in FIELDS],
            "Your value": ["Not entered" if v is None else f"{v:g} {f[2]}" for v, f in zip(vals, FIELDS)],
            "Assessment": [status(i, v) for i, v in enumerate(vals)]})
        st.dataframe(table, hide_index=True, width="stretch")

    with st.container(border=True):
        st.subheader("In plain words")
        up = [k.lower() if k != "BMI" else k for k, d in r["impact"].items() if d > 0.05][:3]
        dn = [k.lower() if k != "BMI" else k for k, d in r["impact"].items() if d < -0.05][:3]
        st.markdown(f"- **Raising the score:** {', '.join(up) if up else 'nothing strongly'}.\n"
                    f"- **Lowering the score:** {', '.join(dn) if dn else 'nothing strongly'}.")
        if len(r["impact"]) < 8:
            st.markdown(f"- **Missing data:** {8 - len(r['impact'])} blank value(s) were replaced with typical numbers, so the score is less certain.")

    with st.container(border=True):
        st.subheader("Small steps that help")
        pick = st.radio("Show tips for", list(TIPS), index=0 if hi else 1, horizontal=True, label_visibility="collapsed")
        intro, items = TIPS[pick]
        st.write(intro)
        for t, b in items:
            st.markdown(f"**{t}**  \n{b}")
    st.page_link(input_page, label="Edit my numbers", icon="✍️")
    disclaimer()


home_page = st.Page(home_view, title="Overview", icon="🏠", url_path="home", default=True)
input_page = st.Page(input_view, title="Your numbers", icon="✍️", url_path="input")
results_page = st.Page(results_view, title="Results", icon="📊", url_path="results")
st.navigation([home_page, input_page, results_page], position="top").run()
