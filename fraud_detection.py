import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load data
df = pd.read_csv('./data/creditcard.csv')
#Quick look
print(df.head())
print(df['Class'].value_counts())  # 0: legit, 1: fraud

# Visualize imbalance
df['Class'].value_counts().plot(kind='bar')
plt.title('Transaction Class Distribution')
plt.show()

# Split features/labels
X = df.drop('Class', axis=1)
y = df['Class']

# Scale features (important for ML)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)