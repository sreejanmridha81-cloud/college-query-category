
import streamlit as st
import pickle
import pandas as pd
from pathlib import Path

# PAGE CONFIGURATION 
st.set_page_config(
    page_title="Student Query Classification",
    page_icon="🎓",
    layout="centered"
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model1.pkl"

# LOAD MODEL 
@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)

model = load_model()

# CUSTOM UI 
st.title("🎓 Student Query Classification System")

st.write(
    "Welcome to the University Student Support System. "
    "Enter your query below to automatically identify its category."
)

st.divider()

#  INPUT SECTION 
st.subheader("📝 Submit Your Query")

student_name = st.text_input(
    "Student Name",
    placeholder="Enter your name"
)

query = st.text_area(
    "Student Query",
    placeholder="Example: I am unable to access my university portal.",
    height=150
)

# PREDICTION
if st.button("🔍 Predict Category", type="primary", use_container_width=True):

    if not query.strip():
        st.warning("Please enter a student query.")

    else:
        try:
            # Predict category
            prediction = model.predict([query])[0]

            # Get confidence score if supported
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba([query])[0]
                confidence = max(probabilities) * 100

            elif hasattr(model, "decision_function"):
                scores = model.decision_function([query])
                import numpy as np
                if scores.ndim == 1:
                    confidence = (
                        1 / (1 + np.exp(-abs(scores[0])))
                    ) * 100
                else:
                    exp_scores = np.exp(scores[0] - np.max(scores[0]))
                    probabilities = exp_scores / exp_scores.sum()
                    confidence = max(probabilities) * 100

            else:
                confidence = None

            #  RESULTS 
            st.divider()
            st.subheader("✅ Prediction Results")

            st.success("Query classified successfully!")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Category",
                    str(prediction)
                )

            with col2:
                if confidence is not None:
                    st.metric(
                        "Confidence Score",
                        f"{confidence:.2f}%"
                    )
                else:
                    st.write("Confidence score unavailable")

            if confidence is not None:
                st.write("**Model Confidence**")
                st.progress(int(confidence))

            st.divider()

            st.subheader("📋 Query Summary")

            st.write("**Student Name:**", student_name or "Not provided")
            st.write("**Student Query:**", query)
            st.write("**Predicted Category:**", prediction)

        except Exception as e:
            st.error(f"Prediction error: {e}")

st.divider()

st.caption(
    "University Support System | AI-Based Student Query Classification"
)
