import pandas as pd

df = pd.read_csv("engine_fault_multiclass.csv")

faults = df["fault_type"].values

transitions = {}

for i in range(len(faults)-1):
    
    pair = (faults[i], faults[i+1])
    
    if pair not in transitions:
        transitions[pair] = 0
        
    transitions[pair] += 1

transition_df = pd.DataFrame([
    [k[0], k[1], v] for k,v in transitions.items()
],
columns=["from","to","count"])

print(transition_df.sort_values("count",ascending=False))