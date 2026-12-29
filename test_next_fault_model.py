import numpy as np
from tensorflow.keras.models import load_model

labels = ["normal","drift","misfire","overheat","load_surge"]

model = load_model("next_fault_predictor.h5")

# random feature vector (12 features)
sample = np.random.rand(1,12)

pred = model.predict(sample)

next_fault = labels[np.argmax(pred)]
confidence = np.max(pred)

print("Predicted Next Fault:", next_fault)
print("Confidence:", confidence)