import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# ==============================
# Load & Prepare Dataset
# ==============================

data = pd.read_csv("MentalDisorder.csv")

# Remove Patient Number
data = data.drop("Patient Number", axis=1)

# Remove extra spaces
data = data.apply(lambda x: x.str.strip().str.upper() if x.dtype == "object" else x)

# Keep original text for UI
data_ui = data.copy()

# Encode text → numbers for ML
encoded_data = data.copy()
mappings = {}

for col in encoded_data.columns:
    encoded_data[col], mapping = pd.factorize(encoded_data[col])
    mappings[col] = mapping

# Features & Target
X = encoded_data.drop("Type of Disorder", axis=1)
y = encoded_data["Type of Disorder"]

# ==============================
# Train Test Split (for accuracy)
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", round(accuracy * 100, 2), "%")

# ==============================
# UI SECTION
# ==============================

st.set_page_config(page_title="Mental Disorder Prediction", layout="centered")

st.title("🧠 Mental Disorder Prediction System")
st.write("Select your symptom levels:")

# Show accuracy in UI
st.write("### Model Accuracy:", round(accuracy * 100, 2), "%")

user_input = []

# Create dropdowns
for col in X.columns:
    options = list(data_ui[col].unique())
    val = st.selectbox(col, ["Select"] + options)
    user_input.append(val)

# Prediction
if st.button("Predict Result"):

    if "Select" in user_input:
        st.warning("⚠ Please select all options before predicting.")
    else:

        encoded_input = []

        for i, col in enumerate(X.columns):
            mapping_list = list(mappings[col])
            code = mapping_list.index(user_input[i])
            encoded_input.append(code)

        prediction = model.predict([encoded_input])[0]
        disorder_name = mappings["Type of Disorder"][prediction]

        # Confidence
        prob = model.predict_proba([encoded_input])
        confidence = round(max(prob[0]) * 100, 2)

        # ===============================
        # STAGE + GUIDANCE LOGIC
        # ===============================

        if disorder_name == "Normal":
            stage = "Healthy"
            color = "green"
            doctor = "Doctor consultation not required."
            guidance = """
✔ Maintain regular sleep schedule  
✔ Balanced diet & physical activity  
✔ Social interaction  
✔ Stress management practices  
✔ Periodic self-assessment  
"""

        elif disorder_name == "Depression":
            stage = "Moderate Risk"
            color = "orange"
            doctor = "Consult a mental health professional if symptoms persist for 2 weeks."
            guidance = """
✔ Talk to family or friends  
✔ Avoid isolation  
✔ Regular exercise  
✔ Practice relaxation techniques  
✔ Maintain daily routine  
✔ Avoid alcohol & negative triggers  
"""

        elif disorder_name == "Bipolar Type-1":
            stage = "High Risk"
            color = "red"
            doctor = "Immediate psychiatric consultation strongly recommended."
            guidance = """
✔ Professional treatment required  
✔ Medication adherence  
✔ Regular therapy sessions  
✔ Avoid stress triggers  
✔ Maintain strict sleep routine  
✔ Family support is essential  
"""

        else:
            stage = "High Risk"
            color = "red"
            doctor = "Consult a psychiatrist for proper diagnosis and treatment."
            guidance = """
✔ Psychological therapy recommended  
✔ Mood monitoring  
✔ Lifestyle stabilization  
✔ Avoid sleep deprivation  
✔ Stress management  
✔ Support system involvement  
"""

        # ===============================
        # RESULT DISPLAY
        # ===============================

        st.markdown("## 🧾 Mental Health Assessment Result")

        st.markdown(
            f"""
            <div style="padding:20px;border-radius:12px;
            background-color:#f4f6f9;">
            <h2 style="color:{color};">
            🧠 Condition: {disorder_name}
            </h2>
            <h3>📊 Stage: {stage}</h3>
            <h4>📈 Confidence: {confidence}%</h4>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("### ❤️ Care & Precautions")
        st.info(guidance)

        st.markdown("### 👨‍⚕️ Doctor Consultation Advice")
        st.warning(doctor)

        st.markdown("### ⚠ Disclaimer")
        st.caption(
            "This system is for educational purposes only and not a substitute for professional medical advice."
        )
