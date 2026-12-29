import pandas as pd
import matplotlib.pyplot as plt

# load dataset
df = pd.read_csv("engine_fault_multiclass.csv")

# convert fault to numeric index
fault_labels = df["fault_type"].astype("category")
df["fault_id"] = fault_labels.cat.codes

label_names = dict(enumerate(fault_labels.cat.categories))

plt.figure(figsize=(14,4))

plt.scatter(
    df["time"],
    df["fault_id"],
    c=df["fault_id"],
    cmap="tab10",
    s=10
)

plt.yticks(
    list(label_names.keys()),
    list(label_names.values())
)

plt.title("Engine Fault Timeline Over Time")
plt.xlabel("Time")
plt.ylabel("Fault Type")

plt.grid(True)
plt.show()