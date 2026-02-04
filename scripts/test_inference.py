import onnxruntime as ort
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load ONNX model
ort_session = ort.InferenceSession(r"C:\Users\mdasa\OneDrive\ドキュメント\EV_Battery_EdgeAI\models\rf_battery.onnx")

# Simulate battery cycles 51–60
cycles = np.array([[i, 3.94 - 0.001*(i-51), 1.0, 25] for i in range(51, 61)], dtype=np.float32)

# Predict capacity
preds = ort_session.run(None, {"float_input": cycles})[0]

# Create DataFrame for visualization
df_preds = pd.DataFrame({
    'Cycle': range(51, 61),
    'Predicted_Capacity': preds
})

print(df_preds)
