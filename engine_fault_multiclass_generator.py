import numpy as np
import pandas as pd
import random

simulation_time = 1200
rpm = 900
temp = 70
load = 30

fault_mode = None
fault_timer = 0

data = []

for t in range(simulation_time):

    throttle = random.uniform(0.2,0.9)

    rpm += (throttle*3200 - rpm)*0.04 + np.random.normal(0,15)
    temp += (rpm/6500*95 - temp)*0.02 + np.random.normal(0,0.4)
    load = throttle*100 + np.random.normal(0,4)

    fault_type = "normal"

    if fault_timer == 0 and random.random() < 0.02:
        fault_mode = random.choice(["overheat","misfire","load_surge","drift"])
        fault_timer = random.randint(40,90)

    if fault_timer > 0:
        fault_timer -= 1
        fault_type = fault_mode

        if fault_mode == "overheat":
            temp += np.random.uniform(0.6,1.6)

        elif fault_mode == "misfire":
            rpm += np.random.normal(0,130)

        elif fault_mode == "load_surge":
            load += np.random.uniform(25,45)

        elif fault_mode == "drift":
            temp += 0.07
            rpm += 1.5

    data.append([t,rpm,temp,load,fault_type])

df = pd.DataFrame(data,columns=[
"time","rpm","engine_temperature","engine_load","fault_type"
])

df.to_csv("engine_fault_multiclass.csv",index=False)

print("Multiclass dataset generated.")