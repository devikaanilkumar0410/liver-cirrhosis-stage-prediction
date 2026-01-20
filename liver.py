import streamlit as st
import pickle
from PIL import Image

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
        st.session_state[field] = " " if field in cat_cols else ""

# ---------------- BACKGROUND & UI STYLE ----------------
st.markdown(
    """
    <style>
    /* App background */
    .stApp {
        background: linear-gradient(135deg, #e3f2fd, #f1f8ff);
    }

    /* Page container */
    .block-container {
        max-width: 900px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Form card */
    div[data-testid="stForm"] {
        background-color: #ffffff;
        padding: 30px;
        border-radius: 16px;
        box-shadow: 0px 8px 24px rgba(0, 0, 0, 0.08);
        border: 1px solid #dbeafe;
    }

    /* Title */
    h1 {
        text-align: center;
        color: #0d47a1;
        font-weight: 800;
        margin-bottom: 15px;
    }

    /* Buttons */
    .stButton > button {
        width: 100%;
        padding: 10px;
        border-radius: 10px;
        font-size: 16px;
        font-weight: 600;
        background-color: #1976d2;
        color: white;
        border: none;
    }

    .stButton > button:hover {
        background-color: #1565c0;
        color: white;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# ---------------- UI ----------------
st.title("Liver Cirrhosis Stage Prediction")

img = Image.open("liverimg.avif")
col1, col2, col3 = st.columns([1.5, 2, 1.5])
with col2:
    st.image(img, width=280)

# ---------------- FORM ----------------
with st.form("prediction_form"):

    Drug = st.selectbox("Drug", [" ", "Placebo", "D-penicillamine"], key="Drug")
    Sex = st.selectbox("Sex", [" ", "F", "M"], key="Sex")
    Ascites = st.selectbox("Ascites", [" ", "N", "Y"], key="Ascites")
    Hepatomegaly = st.selectbox("Hepatomegaly", [" ", "N", "Y"], key="Hepatomegaly")
    Spiders = st.selectbox("Spiders", [" ", "N", "Y"], key="Spiders")
    Edema = st.selectbox("Edema", [" ", "N", "S", "Y"], key="Edema")

    Age = st.text_input("Age (years)", key="Age")
    Bilirubin = st.text_input("Bilirubin", key="Bilirubin")
    Cholesterol = st.text_input("Cholesterol", key="Cholesterol")
    Albumin = st.text_input("Albumin", key="Albumin")
    Copper = st.text_input("Copper", key="Copper")
    Alk_Phos = st.text_input("Alkaline Phosphatase", key="Alk_Phos")
    SGOT = st.text_input("SGOT", key="SGOT")
    Triglycerides = st.text_input("Triglycerides", key="Triglycerides")
    Platelets = st.text_input("Platelets", key="Platelets")
    Prothrombin = st.text_input("Prothrombin Time", key="Prothrombin")

    col_pred, col_clear = st.columns(2)

    with col_pred:
        submitted = st.form_submit_button("Predict Stage")

    with col_clear:
        st.form_submit_button("🧹 Clear", on_click=reset_form)

# ---------------- Prediction ----------------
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

            features_scaled = scaler.transform([features])
            stage_pred = model.predict(features_scaled)[0]

            st.success(f"Predicted Liver Disease Stage: {stage_pred}")

        except ValueError:
            st.error("Please enter valid numeric values.")
