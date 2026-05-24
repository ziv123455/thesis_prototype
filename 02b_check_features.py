import pandas as pd

df = pd.read_csv("features_numeric.csv")
print(df.shape)

print("\nLabel balance:")
print(df["label_above_avg"].value_counts(dropna=False))

print("\nMissing values (top 15 columns):")
na = df.isna().mean().sort_values(ascending=False)
print(na.head(15))