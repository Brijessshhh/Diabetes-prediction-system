import base64
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")  # the model was saved with an older scikit-learn; harmless here

st.set_page_config(page_title="GlycoSense", page_icon="🌿", layout="wide")

LANG = st.session_state.get("lang") or "en"  # set by the language switch in the top bar


def t(en, hi):
    """Pick the English or Hindi text for the current language."""
    return hi if LANG == "hi" else en


# Dark emerald glass theme: Manrope for headings, DM Sans for body, Noto Devanagari for Hindi.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:opsz,wght@9..40,400..700&family=Manrope:wght@500..800&family=Noto+Sans+Devanagari:wght@400..800&display=swap');
:root{--forest:#061F18;--emerald:#145C43;--green:#29A87A;--mint:#91DDB5;--cream:#E7F7D4;--muted:#C2E7D0}
.stApp, .stApp *:not([data-testid="stIconMaterial"]):not([class*="material"]){font-family:'DM Sans','Noto Sans Devanagari',sans-serif}
.stApp{color:var(--cream);background:
 radial-gradient(ellipse at 7% 12%,rgba(41,168,122,.38),transparent 34%),
 radial-gradient(ellipse at 92% 78%,rgba(145,221,181,.20),transparent 34%),
 linear-gradient(135deg,#061F18 0%,#0b3024 52%,#061F18 100%);background-attachment:fixed}

.block-container{max-width:1100px;padding-top:2rem;padding-bottom:3rem}
.stApp :is(h1,h2,h3,h4),.stApp :is(h1,h2,h3,h4) *{font-family:'Manrope','Noto Sans Devanagari',sans-serif!important;font-weight:800!important;letter-spacing:-.01em;line-height:1.25!important}
.stApp :is(h1,h2,h3,h4){color:var(--cream)}
.stApp h1{font-size:2.6rem!important}
.stApp p,.stApp li,.stApp label,[data-testid="stCaptionContainer"]{color:var(--muted)}
.stApp strong{color:var(--cream)}
[class*="st-key-card_"],.st-key-hero{border-radius:22px;padding:22px 24px;border:1px solid rgba(231,247,212,.24);
 background:linear-gradient(135deg,rgba(231,247,212,.13),rgba(145,221,181,.045) 45%,rgba(41,168,122,.12));
 backdrop-filter:blur(24px) saturate(160%);-webkit-backdrop-filter:blur(24px) saturate(160%);
 box-shadow:0 15px 45px rgba(0,0,0,.20),inset 0 1px 1px rgba(255,255,255,.22)}
.st-key-hero{border-radius:28px;padding:36px 38px;background:linear-gradient(125deg,rgba(20,92,67,.58),rgba(6,31,24,.48),rgba(41,168,122,.20))}
[data-testid="stMetric"]{border-radius:20px;padding:16px 18px;border:1px solid rgba(231,247,212,.24);background:rgba(231,247,212,.07)}
[data-testid="stMetric"] *{color:var(--cream)!important}
div[data-baseweb="input"]>div{background:rgba(6,31,24,.68)!important;border:1px solid rgba(145,221,181,.34)!important;border-radius:13px!important}
div[data-baseweb="input"]>div:focus-within{border-color:var(--green)!important;box-shadow:0 0 0 3px rgba(41,168,122,.18)!important}
div[data-baseweb="input"] input{color:var(--cream)!important}
.stButton>button,[data-testid="stPageLink-NavLink"]{border-radius:50px!important;min-height:46px;font-weight:700;
 border:1px solid rgba(231,247,212,.45)!important;background:rgba(231,247,212,.08)}
.stButton>button[kind="primary"]{background:linear-gradient(115deg,#29A87A,#145C43)!important;color:#fff!important;box-shadow:0 8px 25px rgba(41,168,122,.28)}
.stButton>button:disabled{opacity:.45}
[data-testid="stAlert"]{background:rgba(145,221,181,.10);border:1px solid rgba(145,221,181,.30);border-radius:16px}
[data-testid="stAlert"] *{color:var(--cream)!important}
[data-testid="stHeader"]{background:rgba(6,31,24,.94)!important;backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px)}
.stApp h1{padding-top:.2rem}
.stApp h2{font-size:1.9rem!important}
.stApp h3{font-size:1.3rem!important}
.stApp h5{font-weight:500!important;font-size:1.12rem!important;line-height:1.65!important;color:var(--muted)!important}
.st-key-hero [data-testid="stPageLink-NavLink"]{margin-top:12px;padding:0 24px;border:1px solid rgba(231,247,212,.5)!important;background:linear-gradient(115deg,#29A87A,#145C43)!important}
.st-key-hero [data-testid="stPageLink-NavLink"] *{color:#fff!important}
hr{border-color:rgba(145,221,181,.2)!important}
[data-testid="stAlert"],[data-testid="stAlertContainer"]{background:rgba(20,92,67,.45)!important;border:1px solid rgba(145,221,181,.32)!important;border-radius:16px!important}
[data-testid="stAlert"] *{color:#E7F7D4!important}
.st-key-lang [role="radiogroup"],.st-key-nav [role="radiogroup"]{flex-wrap:nowrap;gap:4px;padding:4px;border-radius:50px;border:1px solid rgba(231,247,212,.28);background:rgba(231,247,212,.08)}
.st-key-nav [role="radiogroup"]{width:100%}
.st-key-lang{display:flex;justify-content:flex-end}
:is(.st-key-lang,.st-key-nav) label[data-baseweb="radio"]{flex:1;justify-content:center;margin:0;padding:8px 14px;border-radius:50px;cursor:pointer;transition:.2s}
:is(.st-key-lang,.st-key-nav) label[data-baseweb="radio"]>div:first-child{display:none}
:is(.st-key-lang,.st-key-nav) label p{color:var(--cream)!important;font-weight:700;white-space:nowrap;margin:0}
:is(.st-key-lang,.st-key-nav) label:has(input:checked){background:linear-gradient(115deg,#29A87A,#145C43);box-shadow:0 6px 18px rgba(41,168,122,.3)}
.brand img{width:40px;height:40px}
@media(max-width:640px){
 .block-container{padding:1rem .8rem 3rem}
 .stApp h1{font-size:1.9rem!important}
 .st-key-hero{padding:24px 20px}
 .brand,.brand *{font-size:1.2rem}
 .st-key-topbar [data-testid="stHorizontalBlock"]{flex-wrap:nowrap!important;align-items:center;gap:.5rem}
 .st-key-topbar [data-testid="stColumn"],.st-key-topbar [data-testid="column"]{min-width:0!important}
 :is(.st-key-lang,.st-key-nav) label[data-baseweb="radio"]{padding:7px 8px}
 :is(.st-key-lang,.st-key-nav) label p{font-size:.85rem}
}
label[data-baseweb="radio"]:has(input:checked)>div:first-child{background-color:#29A87A!important;border-color:#29A87A!important}
.brand{display:flex;align-items:center;gap:12px;margin-bottom:14px}
.brand,.brand *{font-family:'Manrope',sans-serif!important;font-size:1.6rem;font-weight:800;color:#E7F7D4;letter-spacing:-.02em}
.brand b{color:#91DDB5}
.brand img{border-radius:14px}
</style>
""", unsafe_allow_html=True)

_card_n = [0]


def card():
    """A glass card (styled in the CSS above)."""
    _card_n[0] += 1
    return st.container(key=f"card_{_card_n[0]}")


LOGO_SVG = '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#91DDB5"/><stop offset="1" stop-color="#29A87A"/></linearGradient></defs><rect width="64" height="64" rx="18" fill="#0b3024"/><path d="M32 10C24 22 17 29 17 38a15 15 0 0030 0c0-9-7-16-15-28z" fill="url(#g)"/><path d="M22 38h6l3-6 4 11 3-5h4" fill="none" stroke="#061F18" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg>'''
LOGO_B64 = base64.b64encode(LOGO_SVG.encode()).decode()


def brand():
    """Logo plus wordmark."""
    img = f'<img src="data:image/svg+xml;base64,{LOGO_B64}" width="46" height="46">' if LOGO_SVG else ""
    st.markdown(f'<div class="brand">{img}<span>Glyco<b>Sense</b></span></div>', unsafe_allow_html=True)


MODEL_PATH = Path(__file__).parent / "diabetes_svm_model.pkl"

# column name, label, unit, hint, min, max, step (order matches the trained model)
FIELDS = [
    ("Pregnancies", t("Pregnancies", "गर्भधारण"), t("times", "बार"),
     t("Number of pregnancies", "गर्भधारण की संख्या"), 0.0, 20.0, 1.0),
    ("Glucose", t("Glucose", "ग्लूकोज़"), "mg/dL",
     t("Plasma glucose, 2 hours after a glucose drink", "ग्लूकोज़ ड्रिंक के 2 घंटे बाद का प्लाज़्मा ग्लूकोज़"), 40.0, 300.0, 1.0),
    ("BloodPressure", t("Blood pressure", "ब्लड प्रेशर"), "mm Hg",
     t("Diastolic (the lower number)", "डायस्टोलिक (नीचे वाली संख्या)"), 30.0, 140.0, 1.0),
    ("SkinThickness", t("Skin thickness", "त्वचा की मोटाई"), "mm",
     t("Triceps skinfold thickness", "बाजू के पिछले हिस्से (ट्राइसेप्स) पर त्वचा की तह की मोटाई"), 5.0, 100.0, 1.0),
    ("Insulin", t("Insulin", "इंसुलिन"), "µU/mL",
     t("Serum insulin, 2 hours after a glucose drink", "ग्लूकोज़ ड्रिंक के 2 घंटे बाद का सीरम इंसुलिन"), 10.0, 850.0, 1.0),
    ("BMI", t("BMI", "बीएमआई"), "kg/m²",
     t("Weight in kg divided by height in m, squared. For Indians, 23 and above counts as overweight.",
       "वज़न (किलो) को ऊँचाई (मीटर) के वर्ग से भाग दें। भारतीयों के लिए 23 या उससे ऊपर ओवरवेट माना जाता है।"), 12.0, 70.0, 0.1),
    ("DiabetesPedigreeFunction", t("Family history", "पारिवारिक इतिहास"), t("index", "सूचकांक"),
     t("Diabetes pedigree score, usually 0.1 to 2.5", "डायबिटीज़ पेडिग्री स्कोर, आमतौर पर 0.1 से 2.5"), 0.05, 2.6, 0.01),
    ("Age", t("Age", "उम्र"), t("years", "वर्ष"),
     t("Age in years", "उम्र (वर्षों में)"), 18.0, 100.0, 1.0),
]
GROUPS = {t("Your body", "आपका शरीर"): [7, 5, 3, 0],
          t("Your blood and vitals", "आपका ब्लड और वाइटल्स"): [1, 4, 2],
          t("Your family", "आपका परिवार"): [6]}
EXAMPLES = {"lo": [1, 92, 68, 19, 85, 24.3, 0.25, 25], "hi": [6, 168, 84, 35, 235, 36.4, 0.72, 49]}

TIP_TITLES = {"high": t("Diabetic pattern", "डायबिटीज़ जैसा पैटर्न"),
              "low": t("Non-diabetic pattern", "बिना डायबिटीज़ जैसा पैटर्न")}
TIPS = {
    "high": (
        t("Your numbers look like those of people with diabetes. That’s a reason to get checked, "
          "not a diagnosis, and small, steady habits really do make a difference.",
          "आपके नंबर डायबिटीज़ वाले लोगों जैसे दिखते हैं। यह जाँच करवाने की वजह है, निदान नहीं, "
          "और छोटी-छोटी नियमित आदतें सचमुच फ़र्क़ डालती हैं।"),
        [
            (t("Confirm with a clinician", "डॉक्टर से पुष्टि करवाएँ"),
             t("Ask for a fasting glucose, HbA1c or oral glucose tolerance test. A diagnosis should be confirmed with repeat testing.",
               "फास्टिंग ग्लूकोज़, HbA1c या ओरल ग्लूकोज़ टॉलरेंस टेस्ट के बारे में पूछें। निदान की पुष्टि दोबारा जाँच से होनी चाहिए।")),
            (t("Build a steadier thali", "थाली को संतुलित बनाएँ"),
             t("Fill half your thali with sabzi and salad, a quarter with dal, paneer, egg or curd, and a quarter with grain. "
               "Stick to one or two rotis or a small katori of rice, and swap some wheat or rice for millets like ragi, jowar or bajra.",
               "आधी थाली सब्ज़ी और सलाद से, चौथाई दाल, पनीर, अंडा या दही से और चौथाई अनाज से भरें। "
               "एक-दो रोटी या एक छोटी कटोरी चावल तक रहें, और कुछ गेहूँ या चावल की जगह रागी, ज्वार या बाजरा लें।")),
            (t("Rethink chai and sweets", "चाय और मिठाई पर ध्यान दें"),
             t("Cut the sugar in chai, and skip sweetened drinks, packaged juices and mithai except for the rare treat. "
               "Fried snacks like samosa and pakora add up fast.",
               "चाय में चीनी कम करें, और मीठे पेय, पैकेट वाले जूस और मिठाई को कभी-कभार तक ही रखें। "
               "समोसा-पकौड़े जैसे तले स्नैक्स जल्दी बहुत कैलोरी जोड़ देते हैं।")),
            (t("Move most days", "लगभग रोज़ चलें-फिरें"),
             t("Aim for at least 150 minutes of moderate activity a week. A 10 to 15 minute walk after meals helps blunt sugar spikes, and yoga or taking the stairs counts too.",
               "हफ़्ते में कम से कम 150 मिनट मध्यम गतिविधि करें। खाने के बाद 10 से 15 मिनट टहलना शुगर के उछाल को कम करता है, और योग या सीढ़ियाँ चढ़ना भी गिना जाता है।")),
            (t("Lose weight gradually", "वज़न धीरे-धीरे घटाएँ"),
             t("Indians tend to face risk at lower weights, so aim for a BMI under 23 and a waist under 90 cm (men) or 80 cm (women). "
               "Even losing 5% to 7% of your body weight helps.",
               "भारतीयों में जोखिम कम वज़न पर ही बढ़ जाता है, इसलिए बीएमआई 23 से कम और कमर पुरुषों में 90 सेमी, महिलाओं में 80 सेमी से कम रखने का लक्ष्य रखें। "
               "शरीर के वज़न का 5% से 7% घटाना भी फ़ायदा देता है।")),
            (t("Check blood pressure and cholesterol", "ब्लड प्रेशर और कोलेस्ट्रॉल जँचवाएँ"),
             t("They often rise alongside blood sugar. Ask for both at the same visit.",
               "ये अक्सर ब्लड शुगर के साथ बढ़ते हैं। दोनों की जाँच एक ही बार में करवा लें।")),
            (t("Protect your sleep, avoid tobacco", "नींद पूरी लें, तंबाकू से बचें"),
             t("Aim for 7 to 8 hours of sleep. Quitting smoking and chewing tobacco (gutka, khaini) protects your heart and helps insulin work better.",
               "7 से 8 घंटे सोएँ। सिगरेट और चबाने वाला तंबाकू (गुटखा, खैनी) छोड़ने से दिल सुरक्षित रहता है और इंसुलिन बेहतर काम करता है।")),
            (t("Know the warning signs", "चेतावनी के लक्षण पहचानें"),
             t("Extreme thirst, frequent urination, fatigue, blurred vision and slow-healing cuts need prompt medical attention.",
               "बहुत ज़्यादा प्यास, बार-बार पेशाब, थकान, धुँधला दिखना और देर से भरने वाले घावों पर जल्दी डॉक्टर को दिखाएँ।")),
            (t("Already on medication?", "पहले से दवा ले रहे हैं?"),
             t("Never change a dose or stop treatment without your clinician’s advice.",
               "डॉक्टर की सलाह के बिना कभी दवा की खुराक न बदलें और इलाज बंद न करें।")),
        ],
    ),
    "low": (
        t("Your numbers look like those of people without diabetes. Nice! Keep up what’s working, "
          "because no tool catches everything.",
          "आपके नंबर बिना डायबिटीज़ वाले लोगों जैसे दिखते हैं। बढ़िया! जो अच्छा चल रहा है उसे जारी रखें, "
          "क्योंकि कोई भी टूल सब कुछ नहीं पकड़ पाता।"),
        [
            (t("Stay active", "सक्रिय रहें"),
             t("Aim for at least 150 minutes of moderate activity a week, walk after meals, and break up long periods of sitting.",
               "हफ़्ते में कम से कम 150 मिनट मध्यम गतिविधि करें, खाने के बाद टहलें, और लंबे समय तक लगातार बैठे न रहें।")),
            (t("Eat for steady energy", "टिकाऊ ऊर्जा के लिए खाएँ"),
             t("Make dal, sabzi, salad and curd regulars. Choose whole wheat, brown rice or millets over maida and polished rice, "
               "keep rice and roti portions moderate, and go easy on sugar in chai, packaged juices and mithai.",
               "दाल, सब्ज़ी, सलाद और दही को रोज़ की थाली में रखें। मैदा और पॉलिश्ड चावल की जगह साबुत गेहूँ, ब्राउन राइस या मोटे अनाज चुनें, "
               "चावल-रोटी की मात्रा संतुलित रखें, और चाय, पैकेट वाले जूस और मिठाई में चीनी कम रखें।")),
            (t("Watch your waist, not just your weight", "सिर्फ़ वज़न नहीं, कमर भी देखें"),
             t("Indians face higher diabetes risk at lower BMI and with belly fat. Aim for a BMI under 23 and a waist under 90 cm (men) or 80 cm (women).",
               "भारतीयों में कम बीएमआई और पेट की चर्बी के साथ भी डायबिटीज़ का जोखिम ज़्यादा होता है। बीएमआई 23 से कम और कमर पुरुषों में 90 सेमी, महिलाओं में 80 सेमी से कम रखें।")),
            (t("Get screened on schedule", "समय पर जाँच करवाएँ"),
             t("Type 2 diabetes tends to show up earlier in Indians than in many other groups. Ask your doctor about starting screening before 35, "
               "especially with extra weight or family history, and how often to repeat it.",
               "भारतीयों में टाइप 2 डायबिटीज़ कई अन्य समूहों से जल्दी दिखती है। डॉक्टर से पूछें कि 35 से पहले जाँच कब शुरू करें, "
               "खासकर वज़न ज़्यादा हो या परिवार में डायबिटीज़ हो, और जाँच कितने समय पर दोहरानी है।")),
            (t("Sleep well, manage stress", "अच्छी नींद लें, तनाव सँभालें"),
             t("Aim for 7 to 8 hours of sleep and make time for rest and activity you enjoy, such as yoga or a walk.",
               "7 से 8 घंटे सोएँ और आराम व पसंदीदा गतिविधि, जैसे योग या सैर, के लिए समय निकालें।")),
            (t("Avoid tobacco, limit alcohol", "तंबाकू से बचें, शराब सीमित रखें"),
             t("Smoking, gutka, khaini and heavy drinking all raise long-term health risks, including the risk of diabetes.",
               "सिगरेट, गुटखा, खैनी और ज़्यादा शराब, सभी लंबे समय में सेहत का जोखिम बढ़ाते हैं, डायबिटीज़ का भी।")),
            (t("Watch your family history", "पारिवारिक इतिहास पर नज़र रखें"),
             t("A close relative with diabetes raises your risk even when today’s numbers look fine. Mention it at checkups.",
               "किसी करीबी रिश्तेदार को डायबिटीज़ हो तो आज के नंबर ठीक होने पर भी आपका जोखिम बढ़ता है। चेकअप में डॉक्टर को बताएँ।")),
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
        return t("Typical value used", "आम मान लिया गया")
    if i == 1:  # 2-hour glucose tolerance bands
        return (t("Normal range", "सामान्य दायरा") if v < 140 else
                t("Prediabetes range", "प्रीडायबिटीज़ दायरा") if v < 200 else t("Diabetes range", "डायबिटीज़ दायरा"))
    if i == 2:  # diastolic
        return t("Normal", "सामान्य") if v < 80 else t("Elevated", "थोड़ा ऊँचा") if v < 90 else t("High", "ऊँचा")
    if i == 5:  # Asian-Indian BMI cutoffs: overweight from 23, obesity from 25
        return (t("Underweight", "कम वज़न") if v < 18.5 else t("Healthy range", "सेहतमंद दायरा") if v < 23 else
                t("Overweight", "ओवरवेट") if v < 25 else t("Obesity range", "मोटापे का दायरा"))
    med = load_model().named_steps["imputer"].statistics_[i]
    r = v / med
    return (t("Above training median", "आम मान से ऊपर") if r > 1.15 else
            t("Below training median", "आम मान से नीचे") if r < 0.85 else t("Near training median", "आम मान के आसपास"))


def label(i):
    return FIELDS[i][1]


def label_in_sentence(i):
    return label(i) if LANG == "hi" or i == 5 else label(i).lower()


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
            impact[i] = s - score(rest)  # keyed by field index so labels follow the language switch
    return {"vals": vals, "score": s, "impact": impact, "name": st.session_state.get("name", "").strip()}


def disclaimer():
    st.info(t("**A friendly reminder: this isn’t a diagnosis.** The model learned from a small, older dataset that may not "
              "reflect people in India, so it can be wrong for people unlike those it was trained on. Only a blood test "
              "ordered by a clinician can diagnose diabetes. If you have symptoms or a worrying result, talk to a doctor.",
              "**एक दोस्ताना याद दिलाना: यह निदान नहीं है।** यह मॉडल एक छोटे, पुराने डेटासेट से सीखा है जो शायद भारत के लोगों "
              "को सही से न दर्शाए, इसलिए यह गलत भी हो सकता है। डायबिटीज़ की पुष्टि केवल डॉक्टर द्वारा बताया गया ब्लड टेस्ट "
              "ही कर सकता है। लक्षण हों या नतीजा चिंताजनक लगे, तो डॉक्टर से मिलें।"))
    st.caption(t("GlycoSense · Made with care as an educational demo. Everything stays on your device and nothing is uploaded.",
                 "ग्लाइकोसेन्स · शैक्षणिक डेमो के रूप में सावधानी से बनाया गया। सब कुछ आपके डिवाइस पर रहता है, कुछ अपलोड नहीं होता।"))


# ----------------------------------------------------------------------------- pages
def home_view():
    pipe = load_model()
    imp, sc, svm = pipe.named_steps["imputer"], pipe.named_steps["scaler"], pipe.named_steps["svm"]
    with st.container(key="hero"):
        st.caption(t("Namaste 🙏 Glad you’re here.", "नमस्ते 🙏 आपका स्वागत है।"))
        st.title(t("Let’s look at your health together.", "आइए, साथ मिलकर आपकी सेहत देखें।"))
        st.markdown("##### " + t(
            "Share a few numbers from your last checkup. We’ll walk you through what they might mean "
            "in plain language, then offer friendly tips that fit Indian food and daily life.",
            "पिछले चेकअप के कुछ नंबर साझा कीजिए। हम सरल भाषा में बताएँगे कि उनका क्या मतलब हो सकता है, "
            "और भारतीय खान-पान और रोज़मर्रा की ज़िंदगी के हिसाब से काम की सलाह देंगे।"))
        st.page_link(input_page, label=t("Let’s get started", "शुरू करें"), icon="👉")

    st.header(t("Here’s how it goes", "यह ऐसे काम करता है"))
    steps = [
        (t("Tell us your numbers", "अपने नंबर बताइए"),
         t("Type in what you have from a recent checkup. Skip anything you don’t know and we’ll use a typical value.",
           "हाल के चेकअप से जो नंबर आपके पास हैं, भरें। जो पता न हो उसे छोड़ दें, हम आम मान इस्तेमाल करेंगे।")),
        (t("See the big picture", "पूरी तस्वीर देखें"),
         t("We’ll show whether your numbers look more like people with or without diabetes, and what stood out most.",
           "हम बताएँगे कि आपके नंबर डायबिटीज़ वाले लोगों जैसे हैं या बिना डायबिटीज़ वाले लोगों जैसे, और सबसे ज़्यादा असर किसका रहा।")),
        (t("Get tips that fit you", "अपने लिए सुझाव पाएँ"),
         t("Everyday habits to try, from roti and dal portions to a walk after dinner, drawn from widely used diabetes and preventive-health guidance.",
           "रोज़ की आदतें, रोटी-दाल की मात्रा से लेकर खाने के बाद टहलने तक, डायबिटीज़ और रोकथाम की आम सलाह पर आधारित।")),
    ]
    for col, (title, body) in zip(st.columns(3), steps):
        with col, card():
            st.subheader(title)
            st.write(body)

    st.header(t("Model performance", "मॉडल का प्रदर्शन"))
    st.caption(t("Evaluation on a held-out test set of 154 samples.", "154 सैंपल के होल्ड-आउट टेस्ट सेट पर जाँच।"))
    for col, (k, v) in zip(st.columns(4), [(t("Test accuracy", "टेस्ट सटीकता"), "72.08%"),
                                           (t("Positive-class recall", "पॉज़िटिव-क्लास रिकॉल"), "74.00%"),
                                           ("ROC-AUC", "0.804"), (t("Macro F1-score", "मैक्रो F1-स्कोर"), "0.556")]):
        col.metric(k, v)

    st.header(t("Curious what’s under the hood?", "अंदर क्या चलता है?"))
    st.write(t("We like showing our work. Here’s everything this app is made of.",
               "हम अपना काम खुलकर दिखाते हैं। इस ऐप में जो कुछ है, यहाँ है।"))
    st.markdown(t("**Your 8 values** › **Median fill** › **Standardise** › **SVM score** › **Your result**",
                  "**आपके 8 मान** › **खाली जगह भरना** › **स्केलिंग** › **SVM स्कोर** › **आपका नतीजा**"))
    specs = {
        t("Machine learning model", "मशीन लर्निंग मॉडल"): [
            (t("Algorithm", "एल्गोरिदम"), "Support vector machine (SVC)"), (t("Kernel", "कर्नेल"), svm.kernel.upper()),
            (t("Regularisation C", "रेगुलराइज़ेशन C"), f"{svm.C:g}"), ("Gamma", f"{svm.gamma} ({svm._gamma:g})"),
            (t("Class weights", "क्लास वेट"), str(svm.class_weight).title()),
            (t("Support vectors", "सपोर्ट वेक्टर"), f"{int(svm.n_support_.sum())}"),
            (t("Output", "आउटपुट"), t("Score. Above 0 means diabetic pattern", "स्कोर। 0 से ऊपर यानी डायबिटीज़ जैसा पैटर्न"))],
        t("Preprocessing", "प्रीप्रोसेसिंग"): [
            (t("Missing values", "खाली मान"), t(f"{imp.strategy.title()} imputation", f"{imp.strategy} (माध्यिका) से भरना")),
            (t("Scaling", "स्केलिंग"), "StandardScaler"),
            (t("Fitted on", "प्रशिक्षण"), t(f"{int(sc.n_samples_seen_)} training records", f"{int(sc.n_samples_seen_)} रिकॉर्ड"))],
        t("Inputs", "इनपुट"): [(f[1], f"{f[2]}") for f in FIELDS],
        t("App", "ऐप"): [
            (t("Built with", "बनाया गया"), t("Python and Streamlit, plus a little CSS for fonts", "Python और Streamlit से, फ़ॉन्ट के लिए थोड़ी CSS के साथ")),
            (t("Languages", "भाषाएँ"), t("English and Hindi", "अंग्रेज़ी और हिन्दी")),
            (t("BMI bands", "बीएमआई श्रेणियाँ"), t("Asian-Indian cutoffs (overweight from 23, obesity from 25)", "एशियाई-भारतीय पैमाने (ओवरवेट 23 से, मोटापा 25 से)")),
            (t("Model file", "मॉडल फ़ाइल"), "diabetes_svm_model.pkl (joblib)"),
            (t("Your data", "आपका डेटा"), t("Stays in your session. No accounts, no storage", "आपके सेशन में ही रहता है। कोई अकाउंट नहीं, कोई स्टोरेज नहीं"))],
    }
    items = list(specs.items())
    items = [items[0], items[2], items[1], items[3]]  # pair similar-height cards in each row
    for row in (items[:2], items[2:]):
        for col, (title, rows) in zip(st.columns(2), row):
            with col, card():
                st.subheader(title)
                st.markdown("\n".join(f"- **{k}:** {v}" for k, v in rows))
    with card():
        st.subheader(t("Limitations", "सीमाएँ"))
        st.markdown(t(
            "- Trained on the Pima Indians Diabetes dataset, so it may not generalise to other populations, including people across India.\n"
            "- It has not been clinically validated.\n"
            "- Imputation cannot recover the measurements you left blank.\n"
            "- On the test set, 14 positive cases were classified as negative and 29 negative cases as positive.",
            "- यह मॉडल पिमा इंडियंस डायबिटीज़ डेटासेट पर बना है, इसलिए भारत समेत दूसरी आबादियों पर शायद सही न बैठे।\n"
            "- इसकी क्लिनिकल पुष्टि नहीं हुई है।\n"
            "- खाली छोड़े गए माप को इम्प्यूटेशन वापस नहीं ला सकता।\n"
            "- टेस्ट सेट में 14 पॉज़िटिव मामले नेगेटिव और 29 नेगेटिव मामले पॉज़िटिव आँके गए।"))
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
    st.title(t("Tell us a little about you.", "अपने बारे में थोड़ा बताइए।"))
    st.write(t("Add whatever you have to hand, at least three numbers. Anything you skip, we’ll fill in with a "
               "typical value, so no stress about gaps.",
               "जो नंबर आपके पास हैं, भरें (कम से कम तीन)। जो छोड़ेंगे, उसकी जगह हम आम मान लेंगे, इसलिए चिंता न करें।"))
    b1, b2, b3 = st.columns(3)
    b1.button(t("Try lower-risk example", "कम जोखिम वाला उदाहरण"), on_click=load_example, args=("lo",), use_container_width=True)
    b2.button(t("Try higher-risk example", "ज़्यादा जोखिम वाला उदाहरण"), on_click=load_example, args=("hi",), use_container_width=True)
    b3.button(t("Clear", "साफ़ करें"), on_click=clear_inputs, use_container_width=True)

    st.text_input(t("What should we call you? (optional)", "हम आपको क्या कहकर बुलाएँ? (वैकल्पिक)"), key="name", max_chars=24,
                  help=t("Only shown in your results. It isn’t saved or sent anywhere.",
                         "सिर्फ़ आपके नतीजों में दिखेगा। इसे कहीं सहेजा या भेजा नहीं जाता।"))
    for title, ids in GROUPS.items():
        with card():
            st.subheader(title)
            for i in ids:
                name, lab, unit, hint, lo, hi, step = FIELDS[i]
                st.number_input(f"{lab} ({unit})", min_value=lo, max_value=hi, value=None, step=step,
                                format="%g", key=f"f_{name}", placeholder=t(f"Typical {med[i]:g}", f"आम मान {med[i]:g}"), help=hint)

    n = sum(v is not None for v in read_inputs())
    if st.button(t("Show me what this means", "इसका मतलब बताइए"), type="primary", disabled=n < 3, use_container_width=True):
        st.session_state["result"] = analyse()
        st.switch_page(results_page)
    st.caption(t(f"{n} of 8 entered. Looking good!", f"8 में से {n} भरे। बढ़िया!") if n >= 3 else
               t(f"{n} of 8 entered. Just {3 - n} more and we can take a look.",
                 f"8 में से {n} भरे। बस {3 - n} और भरिए, फिर हम देख सकते हैं।"))


def results_view():
    r = st.session_state.get("result")
    if not r:
        st.title(t("Nothing to show yet", "अभी दिखाने को कुछ नहीं"))
        st.write(t("Pop in a few numbers and we’ll take a look together.", "कुछ नंबर भरिए, फिर हम साथ मिलकर देखेंगे।"))
        st.page_link(input_page, label=t("Add my numbers", "मेरे नंबर भरें"), icon="✍️")
        return
    s, vals = r["score"], r["vals"]
    hi, near = s > 0, abs(s) < 0.25
    name = f", {r['name']}" if r["name"] else ""

    st.caption(t(f"Here’s what we found{name}", f"आपके नतीजे{name}"))
    st.markdown(f"# :orange[{TIP_TITLES['high']}]" if hi else f"# :green[{TIP_TITLES['low']}]")
    st.markdown("##### " + (
        t("Your numbers look more like those of people with diabetes. That doesn’t mean you have it, but it’s a good "
          "reason to talk with a doctor and get a proper blood test.",
          "आपके नंबर डायबिटीज़ वाले लोगों जैसे दिखते हैं। इसका मतलब यह नहीं कि आपको डायबिटीज़ है, लेकिन डॉक्टर से मिलकर "
          "ब्लड टेस्ट करवाना अच्छा रहेगा।") if hi else
        t("Good news: your numbers look more like those of people without diabetes. It’s still worth keeping up the "
          "healthy habits below.",
          "अच्छी खबर: आपके नंबर बिना डायबिटीज़ वाले लोगों जैसे दिखते हैं। फिर भी नीचे दी गई सेहतमंद आदतें अपनाते रहना फ़ायदेमंद है।")
    ) + (t(" You’re close to the line, though, so please treat this as a rough guide.",
           " आप सीमा के काफ़ी पास हैं, इसलिए इसे मोटा अंदाज़ा ही मानें।") if near else ""))
    st.progress(min(max((s + 1.8) / 3.6, 0.0), 1.0))
    st.caption(t("◂ Non-diabetic   |   Diabetic ▸", "◂ बिना डायबिटीज़   |   डायबिटीज़ ▸"))
    st.caption(t(f"Model score {s:+.2f}, from {len(r['impact'])} of 8 measurements.",
                 f"मॉडल स्कोर {s:+.2f}, 8 में से {len(r['impact'])} माप से।"))

    with card():
        st.subheader(t("What stood out", "सबसे ज़्यादा क्या दिखा"))
        st.caption(t("Bars to the right nudged the result toward diabetes, bars to the left toward the opposite.",
                     "दाईं ओर की पट्टियों ने नतीजे को डायबिटीज़ की ओर धकेला, बाईं ओर की ने उलटी दिशा में।"))
        impact = pd.Series({label(i): d for i, d in r["impact"].items()}).sort_values(key=abs, ascending=False)
        st.bar_chart(impact, horizontal=True, color="#91DDB5")

    with card():
        st.subheader(t("Your measurements", "आपके माप"))
        st.caption(t("Glucose bands apply to a 2-hour glucose tolerance test. BMI bands use Asian-Indian cutoffs.",
                     "ग्लूकोज़ की श्रेणियाँ 2 घंटे के ग्लूकोज़ टॉलरेंस टेस्ट पर लागू होती हैं। बीएमआई की श्रेणियाँ एशियाई-भारतीय पैमानों पर आधारित हैं।"))
        table = pd.DataFrame({
            t("Measure", "माप"): [f[1] for f in FIELDS],
            t("Your value", "आपका मान"): [t("Not entered", "भरा नहीं गया") if v is None else f"{v:g} {f[2]}" for v, f in zip(vals, FIELDS)],
            t("Assessment", "आकलन"): [status(i, v) for i, v in enumerate(vals)]})
        st.dataframe(table, hide_index=True, width="stretch")

    with card():
        st.subheader(t("In plain words", "सरल शब्दों में"))
        ranked = sorted(r["impact"].items(), key=lambda kv: abs(kv[1]), reverse=True)
        up = [label_in_sentence(i) for i, d in ranked if d > 0.05][:3]
        dn = [label_in_sentence(i) for i, d in ranked if d < -0.05][:3]
        none = t("nothing strongly", "कुछ खास नहीं")
        st.markdown(f"- **{t('Raising the score:', 'स्कोर बढ़ाने वाले:')}** {', '.join(up) if up else none}.\n"
                    f"- **{t('Lowering the score:', 'स्कोर घटाने वाले:')}** {', '.join(dn) if dn else none}.")
        missing = 8 - len(r["impact"])
        if missing:
            st.markdown(t(f"- **Missing data:** {missing} blank value(s) were replaced with typical numbers, so the score is less certain.",
                          f"- **खाली मान:** {missing} खाली मान की जगह आम मान लिए गए, इसलिए स्कोर कम पक्का है।"))

    with card():
        st.subheader(t("Small steps that help", "छोटे कदम, बड़ा फ़र्क़"))
        pick = st.radio("tips", list(TIPS), index=0 if hi else 1, format_func=TIP_TITLES.get,
                        horizontal=True, label_visibility="collapsed")
        intro, items = TIPS[pick]
        st.write(intro)
        for title, body in items:
            st.markdown(f"**{title}**  \n{body}")
    st.page_link(input_page, label=t("Edit my numbers", "मेरे नंबर बदलें"), icon="✍️")
    disclaimer()


home_page = st.Page(home_view, title="home", url_path="home", default=True)
input_page = st.Page(input_view, title="input", url_path="input")
results_page = st.Page(results_view, title="results", url_path="results")
PAGES = {"home": home_page, "input": input_page, "results": results_page}
page = st.navigation(list(PAGES.values()), position="hidden")  # we draw our own nav
cur = next((k for k, p in PAGES.items() if p.title == page.title), "home")

NAV = {"home": t("🏠 Overview", "🏠 परिचय"), "input": t("✍️ Numbers", "✍️ नंबर"), "results": t("📊 Results", "📊 नतीजे")}


def _go():
    st.session_state["_goto"] = st.session_state["nav"]


goto = st.session_state.pop("_goto", None)
if goto and goto != cur:
    st.switch_page(PAGES[goto])
st.session_state["nav"] = cur  # keep the slider in sync with the current page

with st.container(key="topbar"):
    c1, c2 = st.columns([3, 2])
    with c1:
        brand()
    with c2:
        st.radio("Language / भाषा", ["en", "hi"], key="lang", horizontal=True, label_visibility="collapsed",
                 format_func=lambda c: {"en": "EN", "hi": "हिं"}[c])
st.radio("Menu", list(PAGES), key="nav", horizontal=True, label_visibility="collapsed",
         format_func=NAV.get, on_change=_go)
page.run()
