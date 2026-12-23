import time
import numpy as np
import pickle
import streamlit as st

st.set_page_config(
    page_title="Student Score Classifier",
    page_icon="🎓",
    layout="wide",
)

# Custom CSS for an attractive card layout & animated result banner
st.markdown(
    """
    <style>
        .main-header {
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
            padding: 1.8rem 2rem;
            border-radius: 16px;
            color: white;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 25px rgba(30, 60, 114, 0.2);
        }
        .main-header h1 {
            margin: 0;
            font-size: 2rem;
        }
        .main-header p {
            margin: 0.4rem 0 0 0;
            opacity: 0.9;
        }
        @keyframes popIn {
            0% { transform: scale(0.92); opacity: 0; }
            100% { transform: scale(1); opacity: 1; }
        }
        .result-card {
            animation: popIn 0.45s ease-out;
            background: linear-gradient(135deg, #0f9b0f 0%, #00b09b 100%);
            color: white;
            padding: 1.5rem;
            border-radius: 14px;
            text-align: center;
            box-shadow: 0 8px 24px rgba(0, 176, 155, 0.28);
            margin-top: 1rem;
        }
        .result-label {
            font-size: 0.95rem;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            opacity: 0.9;
        }
        .result-value {
            font-size: 2.4rem;
            font-weight: 800;
            margin-top: 0.25rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def load_model(path: str = "model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)

st.markdown(
    """
    <div class="main-header">
        <h1>🎓 KNN Score Classifier</h1>
        <p>Enter subject marks to predict the target class using your trained KNeighborsClassifier.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    model = load_model("model.pkl")
except FileNotFoundError:
    st.error("`model.pkl` was not found in the app directory. Place it next to `app.py` and refresh.")
    st.stop()
except Exception as exc:
    st.error(f"Failed to load `model.pkl`: {exc}")
    st.stop()

# Sidebar info & options
with st.sidebar:
    st.header("Model Info")
    st.write("**Algorithm:** KNeighborsClassifier")
    st.write(f"**Neighbors (`k`):** {getattr(model, 'n_neighbors', 'N/A')}")
    st.write(f"**Features:** {getattr(model, 'n_features_in_', 7)}")
    auto_total = st.toggle("Auto-calculate Total", value=True)
    play_effect = st.selectbox("Predict Effect", ["Balloons", "Snow", "Toast + Pulse"])

# Input grid
col1, col2 = st.columns(2)
with col1:
    hindi = st.number_input("Hindi", min_value=0.0, max_value=100.0, value=75.0, step=1.0)
    science = st.number_input("Science", min_value=0.0, max_value=100.0, value=75.0, step=1.0)
    history = st.number_input("History", min_value=0.0, max_value=100.0, value=75.0, step=1.0)

with col2:
    english = st.number_input("English", min_value=0.0, max_value=100.0, value=75.0, step=1.0)
    maths = st.number_input("Maths", min_value=0.0, max_value=100.0, value=75.0, step=1.0)
    geography = st.number_input("Geography", min_value=0.0, max_value=100.0, value=75.0, step=1.0)

computed_total = hindi + english + science + maths + history + geography
if auto_total:
    total = st.number_input("Total (Auto)", value=float(computed_total), disabled=True)
else:
    total = st.number_input("Total", min_value=0.0, max_value=700.0, value=float(computed_total), step=1.0)

# Match exact feature_names_in_ order (including the model's "Geograpgy" spelling)
feature_names = list(getattr(model, "feature_names_in_", [
    "Hindi", "English", "Science", "Maths", "History", "Geograpgy", "Total"
]))
values_map = {
    "Hindi": hindi,
    "English": english,
    "Science": science,
    "Maths": maths,
    "History": history,
    "Geograpgy": geography,
    "Geography": geography,
    "Total": total,
}
X = np.array([[values_map.get(name, 0.0) for name in feature_names]], dtype=float)

predict_clicked = st.button("✨ Predict", type="primary", use_container_width=True)

if predict_clicked:
    with st.status("Running KNN inference...", expanded=False) as status:
        time.sleep(0.35)
        prediction = model.predict(X)[0]
        proba = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else None
        status.update(label="Prediction ready!", state="complete", expanded=False)

    if play_effect == "Balloons":
        st.balloons()
    elif play_effect == "Snow":
        st.snow()
    else:
        st.toast(f"Predicted: {prediction}", icon="🎉")

    st.markdown(
        f"""
        <div class="result-card">
            <div class="result-label">Predicted Class</div>
            <div class="result-value">{prediction}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if proba is not None and hasattr(model, "classes_"):
        st.subheader("Class Probabilities")
        prob_map = {str(cls): float(p) for cls, p in zip(model.classes_, proba)}
        st.bar_chart(prob_map)
