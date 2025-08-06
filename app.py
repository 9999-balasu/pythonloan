import streamlit as st
import pandas as pd
import shap
import matplotlib.pyplot as plt
import joblib
import spacy
import docx
import PyPDF2
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Set page config
st.set_page_config(page_title="Loan Eligibility Predictor", layout="wide")

# Title
st.title("💳 Loan Eligibility Predictor")
st.markdown("Enhanced with 📊 Charts, 📤 Resume Parsing & 🧠 SHAP Explainability")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("loan_data.csv")

df = load_data()

# Encode categorical data
df_encoded = df.copy()
le_dict = {}
for col in df_encoded.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df_encoded[col])
    le_dict[col] = le

# Split data
X = df_encoded.drop("Loan_Status", axis=1)
y = df_encoded["Loan_Status"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# SHAP explainer
explainer = shap.TreeExplainer(model)

# Sidebar input
st.sidebar.header("📥 User Inputs")
user_input = {}
for col in X.columns:
    if col in le_dict:
        val = st.sidebar.selectbox(f"{col}", df[col].unique())
        val = le_dict[col].transform([val])[0]
    else:
        val = st.sidebar.number_input(f"{col}", float(df[col].min()), float(df[col].max()), float(df[col].mean()))
    user_input[col] = val

input_df = pd.DataFrame([user_input])

# Predict button
if st.button("🔍 Predict Loan Eligibility"):
    prediction = model.predict(input_df)[0]
    pred_text = "✅ Eligible for Loan" if prediction == 1 else "❌ Not Eligible for Loan"
    st.success(pred_text)

    # SHAP Explanation
    st.subheader("🧠 SHAP Explainability")
    shap_values = explainer.shap_values(input_df)
   # st.set_option('deprecation.showPyplotGlobalUse', False)
    shap.summary_plot(shap_values, input_df, plot_type="bar")
    st.pyplot(bbox_inches='tight')

# Charts
st.subheader("📊 Exploratory Data Analysis")
chart_option = st.selectbox("Choose a chart", ["Gender vs Loan Status", "Education vs Loan Status"])
if chart_option == "Gender vs Loan Status":
    st.bar_chart(df.groupby(['Gender', 'Loan_Status']).size().unstack())
elif chart_option == "Education vs Loan Status":
    st.bar_chart(df.groupby(['Education', 'Loan_Status']).size().unstack())

# Resume Parsing
st.subheader("📤 Upload Resume to Auto-extract Job Info")
resume_file = st.file_uploader("Upload .pdf or .docx", type=["pdf", "docx"])

def extract_text_from_resume(file):
    text = ""
    if file.name.endswith(".pdf"):
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            text += page.extract_text() or ""
    elif file.name.endswith(".docx"):
        doc = docx.Document(file)
        for para in doc.paragraphs:
            text += para.text + " "
    return text

if resume_file:
    text = extract_text_from_resume(resume_file)
    nlp = spacy.load("en_core_web_sm")
    doc = nlp(text)
    jobs = [ent.text for ent in doc.ents if ent.label_ in ["ORG", "WORK_OF_ART", "PERSON", "DATE"]]
    st.write("🧾 Extracted Employment Info:")
    st.write(jobs[:10])

# Technologies used
st.subheader("🛠️ Technologies Used in this App")

if st.button("🔍 Show Technologies"):
    st.markdown("""
    ### 💡 Technologies & Libraries Used:
    - **Python** 🐍
    - **Streamlit** – Web UI Framework
    - **Pandas** – Data manipulation
    - **scikit-learn** – Machine Learning (RandomForestClassifier, Label Encoding, Train-Test Split)
    - **SHAP** – Model Explainability
    - **Matplotlib** – Visualization
    - **SpaCy** – NLP for resume parsing
    - **PyPDF2 / python-docx** – Resume file reading
    - **Joblib** – Model saving/loading (optional, if used)
    - **CSV Dataset** – Loan data input
    """)
