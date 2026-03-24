import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


np.random.seed(42)

N_SAMPLES = 50000          # Reduced for faster demo; scale up for production
FRAUD_RATE = 0.00172       # ~0.172% fraud rate (same as real dataset)
N_FRAUD = int(N_SAMPLES * FRAUD_RATE * 10)  # Slightly inflated for demo
N_LEGIT = N_SAMPLES - N_FRAUD

print(f"Generating {N_SAMPLES:,} transactions ({N_FRAUD} fraud, {N_LEGIT:,} legitimate)...")

# --- Generate legitimate transactions ---
legit_features = np.random.randn(N_LEGIT, 28)
# Introduce some correlation structure (mimics PCA components)
for i in range(1, 28):
    legit_features[:, i] += 0.1 * legit_features[:, i - 1]

legit_time = np.sort(np.random.uniform(0, 172800, N_LEGIT))  # 48h window
legit_amount = np.abs(np.random.lognormal(mean=3.5, sigma=1.5, size=N_LEGIT))
legit_amount = np.clip(legit_amount, 0.01, 5000)
legit_class = np.zeros(N_LEGIT, dtype=int)

# --- Generate fraudulent transactions ---
fraud_features = np.random.randn(N_FRAUD, 28)
# Fraud transactions have shifted distributions in certain components
fraud_features[:, 0] -= 3.0   # V1: strongly negative for fraud
fraud_features[:, 1] += 2.0   # V2: positive shift
fraud_features[:, 2] -= 2.5   # V3: negative shift
fraud_features[:, 3] += 1.5   # V4
fraud_features[:, 9] -= 2.0   # V10: key discriminator
fraud_features[:, 10] -= 3.0  # V11
fraud_features[:, 11] += 2.5  # V12
fraud_features[:, 13] -= 1.5  # V14: very important feature
fraud_features[:, 15] -= 1.0  # V16
fraud_features[:, 16] -= 1.5  # V17
fraud_features[:, 18] -= 1.0  # V19

fraud_time = np.sort(np.random.uniform(0, 172800, N_FRAUD))
# Fraud amounts tend to be smaller (card testing) or larger (big purchases)
fraud_amount = np.where(
    np.random.rand(N_FRAUD) > 0.5,
    np.abs(np.random.uniform(1, 50, N_FRAUD)),       # small testing transactions
    np.abs(np.random.lognormal(mean=4.5, sigma=1.2, size=N_FRAUD))  # large fraud
)
fraud_amount = np.clip(fraud_amount, 0.01, 10000)
fraud_class = np.ones(N_FRAUD, dtype=int)

# --- Combine and shuffle ---
features = np.vstack([legit_features, fraud_features])
times = np.concatenate([legit_time, fraud_time])
amounts = np.concatenate([legit_amount, fraud_amount])
classes = np.concatenate([legit_class, fraud_class])

# Shuffle
idx = np.random.permutation(N_SAMPLES)
features, times, amounts, classes = (
    features[idx], times[idx], amounts[idx], classes[idx]
)

# --- Build DataFrame ---
col_names = [f"V{i}" for i in range(1, 29)]
df = pd.DataFrame(features, columns=col_names)
df.insert(0, "Time", times)
df["Amount"] = amounts
df["Class"] = classes

# Scale Amount and Time (as in the real dataset)
scaler = StandardScaler()
df["Amount"] = scaler.fit_transform(df[["Amount"]])
df["Time"] = scaler.fit_transform(df[["Time"]])

# Add synthetic user IDs for feature engineering
n_users = 5000
df["user_id"] = np.random.randint(0, n_users, size=N_SAMPLES)

print(f"Dataset shape: {df.shape}")
print(f"Fraud rate: {df['Class'].mean():.4%}")
print(f"Columns: {list(df.columns)}")

df.to_csv("./fraud_detection_system/data/creditcard.csv")
print("Dataset saved to data/creditcard.csv")