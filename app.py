
import pickle
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Smart Crop Recommendation",
    page_icon="🌱",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.stApp {
    background: #edf5e9;
}

.block-container {
    max-width: 1100px;
    padding-top: 2rem;
}

h1, h2, h3, p, label {
    color: #234b2c !important;
}

.hero {
    background: linear-gradient(120deg, #174d32, #39834c);
    padding: 35px;
    border-radius: 20px;
    color: white !important;
    margin-bottom: 25px;
}

.hero h1, .hero p {
    color: white !important;
}

[data-testid="stForm"] {
    background: white;
    padding: 25px;
    border-radius: 18px;
    border: 1px solid #d4e6d0;
    box-shadow: 0 5px 20px #234b2c12;
}

.stNumberInput input {
    background: #f6faf4 !important;
    color: #234b2c !important;
    border-radius: 10px;
}

.stFormSubmitButton button {
    background: #267443 !important;
    color: white !important;
    border-radius: 10px;
    width: 100%;
    height: 48px;
    font-weight: bold;
}

.result {
    background: white;
    border-left: 6px solid #39834c;
    padding: 25px;
    border-radius: 15px;
    margin-top: 25px;
    box-shadow: 0 5px 20px #234b2c12;
}

.result h2, .result h1 {
    color: #267443 !important;
}
</style>
""", unsafe_allow_html=True)

# Load trained model
@st.cache_resource
def load_model():
    with open("crop_model.pkl", "rb") as f:
        return pickle.load(f)

try:
    model = load_model()
except FileNotFoundError:
    st.error("Model missing. Run python train_model.py first.")
    st.stop()

# Header
st.markdown("""
<div class="hero">
    <h1>🌱 Smart Crop Recommendation</h1>
    <p style="font-size:18px;">
    Smart farming starts with the right crop.
    Enter your soil and weather details to get a recommendation.
    </p>
</div>
""", unsafe_allow_html=True)

st.subheader("🌾 Soil & Weather Information")
st.write("Provide the following details for crop prediction.")

with st.form("crop_form"):
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🧪 Soil Parameters")
        n = st.number_input("Nitrogen (N)", 0.0, 140.0, 50.0)
        p = st.number_input("Phosphorus (P)", 0.0, 145.0, 50.0)
        k = st.number_input("Potassium (K)", 0.0, 205.0, 50.0)
        ph = st.number_input("Soil pH", 3.5, 9.5, 6.5)

    with col2:
        st.markdown("### ☀️ Weather Parameters")
        temperature = st.number_input("Temperature (°C)", 8.0, 45.0, 25.0)
        humidity = st.number_input("Humidity (%)", 10.0, 100.0, 70.0)
        rainfall = st.number_input("Rainfall (mm)", 20.0, 300.0, 100.0)

    submitted = st.form_submit_button("🌱 Recommend Crop")

if submitted:
    values = pd.DataFrame([{
        "N": n,
        "P": p,
        "K": k,
        "temperature": temperature,
        "humidity": humidity,
        "ph": ph,
        "rainfall": rainfall
    }])

    prediction = model.predict(values)[0]
    confidence = model.predict_proba(values).max() * 100

    st.markdown(f"""
    <div class="result">
        <h2>🌿 Recommended Crop</h2>
        <h1>{prediction.replace('_', ' ').title()}</h1>
        <p>Model confidence: {confidence:.1f}%</p>
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        "Prototype prediction only. Confirm recommendations "
        "using local soil testing and agricultural expertise."
    )

st.markdown("---")
st.markdown(
    "<center>🌱 Smart Crop Recommendation System | "
    "Machine Learning Project</center>",
    unsafe_allow_html=True
)
