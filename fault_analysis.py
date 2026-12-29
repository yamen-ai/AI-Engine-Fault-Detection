import pandas as pd

df = pd.read_csv("engine_fault_multiclass.csv")

fault_blocks = []

current_fault = df["fault_type"][0]
start_time = df["time"][0]
duration = 1

for i in range(1, len(df)):
    
    if df["fault_type"][i] == current_fault:
        duration += 1
        
    else:
        fault_blocks.append([current_fault, start_time, duration])
        
        current_fault = df["fault_type"][i]
        start_time = df["time"][i]
        duration = 1

fault_blocks.append([current_fault, start_time, duration])

analysis = pd.DataFrame(
    fault_blocks,
    columns=["fault","start_time","duration"]
)

summary = analysis.groupby("fault").agg(
    count=("duration","count"),
    avg_duration=("duration","mean"),
    max_duration=("duration","max")
)

print(summary)