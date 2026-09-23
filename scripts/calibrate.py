import pandas as pd
df = pd.read_csv("experiments/results/calibration/t1_sweep.csv")  # adjust path to whatever you actually saved
print(df.to_string())