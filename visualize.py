from data.load_data import load_data
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

X, y = load_data()

df = X.copy()
df["Price"] = y


# 1. Price dağılım grafiği

plt.figure()
df["Price"].hist(bins=50)
plt.title("Price Distribution")
plt.xlabel("Price")
plt.ylabel("Count")
plt.show()



# 2. Korelasyon Heatmap

plt.figure(figsize=(10,8))
corr = df.corr()

sns.heatmap(corr, annot=True)
plt.title("Correlation Matrix")
plt.show()