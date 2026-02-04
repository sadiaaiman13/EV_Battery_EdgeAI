import streamlit as st
import pandas as pd
import numpy as np
import onnxruntime as ort
import matplotlib.pyplot as plt

# Load ONNX model
ort_session = ort.InferenceSession(r"C:\Users\mdasa\OneDrive\ドキュメント\EV_Battery_EdgeAI\models\rf_battery.onnx")

st.title("EV Battery SoH Dashboard")
st.write("Simulated real-time battery State of Health (SoH) prediction using Edge AI.")

# Simulate user input for new cycles
cycle_number = st.slider("Select Cycle Number", 51, 100, 51)
voltage = 3.94 - 0.001*(cycle_number-51)  # simple voltage degradation
current = 1.0
temperature = 25

# Predict capacity
X_new = np.array([[cycle_number, voltage, current, temperature]], dtype=np.float32)
predicted_capacity = ort_session.run(None, {"float_input": X_new})[0][0]

# Convert NumPy array to Python float
predicted_capacity_float = predicted_capacity.item()
st.write(f"Predicted Battery Capacity (Ah): {predicted_capacity_float:.4f}")


# Optional: visualize trend for multiple cycles
cycles = np.array([[i, 3.94 - 0.001*(i-51), 1.0, 25] for i in range(51, cycle_number+1)], dtype=np.float32)
preds = ort_session.run(None, {"float_input": cycles})[0].flatten()

df_preds = pd.DataFrame({
    'Cycle': range(51, cycle_number+1),
    'Predicted_Capacity': preds
})

st.line_chart(df_preds.set_index('Cycle'))
# Set threshold (Ah)
threshold_capacity = 2.0  # example, adjust based on your dataset
# Predict capacity
X_new = np.array([[cycle_number, voltage, current, temperature]], dtype=np.float32)
predicted_capacity = ort_session.run(None, {"float_input": X_new})[0].item()

# Display prediction
st.write(f"Predicted Battery Capacity (Ah): {predicted_capacity:.4f}")

# Alert system
if predicted_capacity < threshold_capacity:
    st.error("⚠ Warning: Battery capacity below threshold! Consider maintenance.")
else:
    st.success("Battery capacity is healthy ✅")
# Predict multiple cycles for trend
cycles = np.array([[i, 3.94 - 0.001*(i-51), 1.0, 25] for i in range(51, cycle_number+1)], dtype=np.float32)
preds = ort_session.run(None, {"float_input": cycles})[0].flatten()

# Create DataFrame
df_preds = pd.DataFrame({
    'Cycle': range(51, cycle_number+1),
    'Predicted_Capacity': preds
})

# Streamlit line chart
st.line_chart(df_preds.set_index('Cycle'))

# Highlight if last value is below threshold
if preds[-1] < threshold_capacity:
    st.warning("⚠ Capacity trend indicates low SoH!")
