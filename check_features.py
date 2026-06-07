import pandas as pd

df = pd.read_csv("data/train.csv")

drop_cols = [
    "attack_class",
    "label",
    "Label"
]

features = df.drop(
    columns=[c for c in drop_cols if c in df.columns]
)

print(features.columns.tolist())
print("\nTotal Features:", len(features.columns))