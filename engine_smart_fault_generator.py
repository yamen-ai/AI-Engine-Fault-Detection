import numpy as np
import pandas as pd
import random

simulation_time = 1200
dt = 1
steps = int(simulation_time/dt)

rpm = 900
temp = 70
load = 25

data = []

fault_mode = None
fault_timer = 0

for t in range(steps):

    throttle = random.uniform(0.2,0.9)

    # Normal dynamics
    rpm += (throttle*3200 - rpm)*0.04 + np.random.normal(0,15)
    temp += (rpm/6500*95 - temp)*0.02 + np.random.normal(0,0.4)
    load = throttle*100 + np.random.normal(0,4)

    anomaly = 0

    # Inject smart faults
    if fault_timer == 0 and random.random() < 0.015:
        fault_mode = random.choice(["overheat","misfire","load_surge","drift"])
        fault_timer = random.randint(30,80)

    if fault_timer > 0:
        anomaly = 1
        fault_timer -= 1

        if fault_mode == "overheat":
            temp += np.random.uniform(0.5,1.5)

        elif fault_mode == "misfire":
            rpm += np.random.normal(0,120)

        elif fault_mode == "load_surge":
            load += np.random.uniform(20,40)

        elif fault_mode == "drift":
            temp += 0.05
            rpm += 1

    data.append([t,rpm,temp,load,anomaly])

df = pd.DataFrame(data,columns=[
"time","rpm","engine_temperature","engine_load","anomaly"
])

df.to_csv("engine_smart_fault_data.csv",index=False)

print("Smart anomaly dataset generated.")