import pandas as pd

df = pd.read_csv("spambase.data", header=None)
df.columns = [f"f{i}" for i in range(57)] + ["class"]
df.to_csv("data/dataset.csv", index=False)
print(df.shape)