import pandas as pd
import numpy as np

df = pd.read_csv("engine_fault_multiclass.csv")

# convert faults to numbers
faults = df["fault_type"].astype("category")
df["fault_id"] = faults.cat.codes

label_map = dict(enumerate(faults.cat.categories))

SEQ = 12

X = []
y = []

fault_series = df["fault_id"].values

for i in range(len(fault_series) - SEQ):
    
    X.append(fault_series[i:i+SEQ])
    y.append(fault_series[i+SEQ])

X = np.array(X)
y = np.array(y)

print("Dataset shape:", X.shape, y.shape)

np.save("X_next_fault.npy", X)
np.save("y_next_fault.npy", y)