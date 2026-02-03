import streamlit as st
import pickle
from PIL import Image

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Liver Cirrhosis Assessment",
    layout="wide"
)

# ---------------- Load Encoders ----------------
with open('encoder_liver1.sav', 'rb') as f:
    labelencoders_list = pickle.load(f)

cat_cols = ['Drug', 'Sex', 'Ascites', 'Hepatomegaly', 'Spiders', 'Edema']
labelencoders = dict(zip(cat_cols, labelencoders_list))

# ---------------- Load Scaler & Model ----------------
scaler = pickle.load(open('scaler_liver1.sav', 'rb'))
model = pickle.load(open('model_liver1.sav', 'rb'))

# ---------------- Reset Function ----------------
def reset_form():
    fields = [
        "Drug", "Sex", "Ascites", "Hepatomegaly", "Spiders", "Edema",
        "Age", "Bilirubin", "Cholesterol", "Albumin", "Copper",
        "Alk_Phos", "SGOT", "Triglycerides", "Platelets", "Prothrombin"
    ]
    for field in fields:
        st.session_state[field] = ""


# ---------------- STYLE ----------------
st.markdown("""
<style>

/* Remove top whitespace */
header {visibility: hidden;}
footer {visibility: hidden;}
.block-container {padding-top: 1rem;}

/* Background */
.stApp {
    background: linear-gradient(135deg, #fff1f1, #fff7f7);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #ef5a5a, #f87171);
}
section[data-testid="stSidebar"] * {
    color: white !important;
    font-weight: 600;
}

/* Card */
.card {
    background: #fff5f5;
    padding: 28px;
    border-radius: 20px;
    border: 1px solid #f3dcdc;
}

/* Inputs */
input {
    border-radius: 14px !important;
    padding: 12px !important;
}

/* Selectbox */
div[data-baseweb="select"] > div {
    border-radius: 14px;
}

/* Buttons */
.stButton > button {
    background: #ef4444;
    color: white;
    font-weight: 700;
    border-radius: 999px;
    padding: 12px 24px;
    border: none;
}
.stButton > button:hover {
    background: #dc2626;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 16px;
    font-weight: 700;
}

</style>
""", unsafe_allow_html=True)

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("## 🏥 MyClinic")
    st.markdown("### Liver Health Tool")
    st.markdown("""
    - AI-based cirrhosis assessment  
    - Clinical & lab parameters  
    - Educational purpose only  
    """)
    st.markdown("---")
    st.markdown("### Workflow")
    st.markdown("✔ Enter Data\n✔ Predict Stage\n✔ Review Results")

# ---------------- Main Header ----------------
st.title("Liver Cirrhosis Assessment")
st.caption("Enter clinical and laboratory values to predict disease stage")

# ---------------- Image + Info ----------------
col_img, col_text = st.columns([1.1, 1.6])

with col_img:
    img = Image.open("liverimg.avif")
    st.image(img, use_container_width=True)

with col_text:
    st.markdown("""
    ### About Liver Cirrhosis
    Liver cirrhosis is an advanced stage of liver fibrosis characterized by
    irreversible scarring of liver tissue.

    **Disease Stages:**
    - **Stage 1:** Compensated  
    - **Stage 2–3:** Progressive damage  
    - **Stage 4:** Decompensated cirrhosis  

    Early diagnosis can significantly improve patient outcomes.
    """)

# ---------------- Form ----------------
st.markdown("<div class='card'>", unsafe_allow_html=True)

with st.form("prediction_form"):

    st.subheader("Patient Information")

    c1, c2, c3 = st.columns(3)
    with c1:
        Drug = st.selectbox("Drug", [" ", "Placebo", "D-penicillamine"], key="Drug")
        Sex = st.selectbox("Sex", [" ", "F", "M"], key="Sex")
    with c2:
        Ascites = st.selectbox("Ascites", [" ", "N", "Y"], key="Ascites")
        Hepatomegaly = st.selectbox("Hepatomegaly", [" ", "N", "Y"], key="Hepatomegaly")
    with c3:
        Spiders = st.selectbox("Spiders", [" ", "N", "Y"], key="Spiders")
        Edema = st.selectbox("Edema", [" ", "N", "S", "Y"], key="Edema")

    st.subheader("Laboratory Values")

    c4, c5, c6 = st.columns(3)
    with c4:
        Age = st.text_input("Age (years)", key="Age")
        Bilirubin = st.text_input("Bilirubin", key="Bilirubin")
        Cholesterol = st.text_input("Cholesterol", key="Cholesterol")
    with c5:
        Albumin = st.text_input("Albumin", key="Albumin")
        Copper = st.text_input("Copper", key="Copper")
        Alk_Phos = st.text_input("Alkaline Phosphatase", key="Alk_Phos")
    with c6:
        SGOT = st.text_input("SGOT", key="SGOT")
        Triglycerides = st.text_input("Triglycerides", key="Triglycerides")
        Platelets = st.text_input("Platelets", key="Platelets")
        Prothrombin = st.text_input("Prothrombin Time", key="Prothrombin")

    colp, colc = st.columns([2, 1])
    with colp:
        submitted = st.form_submit_button("🔍 Predict Stage")
    with colc:
        st.form_submit_button("🧹 Clear", on_click=reset_form)

st.markdown("</div>", unsafe_allow_html=True)

# ---------------- Prediction Logic (UNCHANGED) ----------------
if submitted:

    if (
        Drug == " " or Sex == " " or Ascites == " " or
        Hepatomegaly == " " or Spiders == " " or Edema == " " or
        not all([Age, Bilirubin, Cholesterol, Albumin, Copper,
                 Alk_Phos, SGOT, Triglycerides, Platelets, Prothrombin])
    ):
        st.error("Please fill all fields before prediction.")

    else:
        try:
            features = [
                labelencoders['Drug'].transform([Drug])[0],
                float(Age),
                labelencoders['Sex'].transform([Sex])[0],
                labelencoders['Ascites'].transform([Ascites])[0],
                labelencoders['Hepatomegaly'].transform([Hepatomegaly])[0],
                labelencoders['Spiders'].transform([Spiders])[0],
                labelencoders['Edema'].transform([Edema])[0],
                float(Bilirubin),
                float(Cholesterol),
                float(Albumin),
                float(Copper),
                float(Alk_Phos),
                float(SGOT),
                float(Triglycerides),
                float(Platelets),
                float(Prothrombin)
            ]

            prediction = model.predict(scaler.transform([features]))[0]
            st.success(f"🧬 Predicted Liver Disease Stage: {prediction}")

        except ValueError:
            st.error("Please enter valid numeric values.")
