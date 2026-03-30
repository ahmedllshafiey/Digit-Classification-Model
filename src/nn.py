# ============================================
# MNIST Digit Classification (FAST VERSION)
# Author: Ahmed Sayed
# ============================================

import os
from pathlib import Path

# Import dependencies
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from datetime import datetime

# -------------------------------
# 0) Setup output directories
# -------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
FIGURES_DIR = BASE_DIR / "images"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

print(f"Figures will be saved to: {FIGURES_DIR}")

# -------------------------------
# 1) Load dataset
# -------------------------------
print("Loading MNIST dataset...")
mnist = fetch_openml('mnist_784', version=1, as_frame=True)

X = mnist.data
y = mnist.target.astype(int)

# -------------------------------
# 2) Reduce dataset size (FAST)
# -------------------------------
X = X[:10000]
y = y[:10000]

# -------------------------------
# 3) Scale data
# -------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------------
# 4) PCA (Reduce 784 → 50 features)
# -------------------------------
print("Applying PCA...")
pca = PCA(n_components=50)
X_pca = pca.fit_transform(X_scaled)

# -------------------------------
# 5) Split data
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.2, random_state=42
)

# -------------------------------
# 6) Logistic Regression (FAST)
# -------------------------------
print("Training Logistic Regression...")
log_model = LogisticRegression(
    max_iter=200,
    solver='lbfgs',
    n_jobs=-1
)
log_model.fit(X_train, y_train)

log_acc = log_model.score(X_test, y_test)
print("Logistic Regression Accuracy:", round(log_acc, 4))

# -------------------------------
# 7) Random Forest (Optimized)
# -------------------------------
print("Training Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=30,
    max_depth=15,
    n_jobs=-1,
    random_state=42
)
rf_model.fit(X_train, y_train)

rf_acc = rf_model.score(X_test, y_test)
print("Random Forest Accuracy:", round(rf_acc, 4))

# -------------------------------
# 8) Choose model to visualize
# -------------------------------
model = rf_model  # change if needed

# -------------------------------
# 9) Visualize predictions
# -------------------------------
print("Generating visualization...")

samples = X.iloc[:50]
true_labels = y.iloc[:50]

# Transform samples for prediction
samples_scaled = scaler.transform(samples)
samples_pca = pca.transform(samples_scaled)
predictions = model.predict(samples_pca)

# Plot
fig, ax = plt.subplots(5, 10, figsize=(12, 6))

for i in range(5):
    for j in range(10):
        idx = 10 * i + j

        img = samples.iloc[idx].values.reshape(28, 28)
        pred = predictions[idx]
        true = true_labels.iloc[idx]

        color = 'green' if pred == true else 'red'

        ax[i, j].imshow(img, cmap='binary')
        ax[i, j].set_title(f"P:{pred}/T:{true}", color=color)
        ax[i, j].axis('off')

plt.tight_layout()

# -------------------------------
# 10) Save figure
# -------------------------------
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
figure_path = FIGURES_DIR / f"mnist_{timestamp}.png"
plt.savefig(figure_path, dpi=300)
print(f"Figure saved at: {figure_path}")

# Optional: also display
plt.show()

print("Done ✅")