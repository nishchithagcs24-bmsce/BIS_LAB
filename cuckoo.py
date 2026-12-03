
import numpy as np
from scipy.special import gamma
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Load breast cancer dataset
data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Cuckoo Search parameters
n = 15
iterations = 30
pa = 0.25
dimensions = X_train.shape[1]
beta = 1.5

# Lévy flight
sigma = (
    gamma(1 + beta) * np.sin(np.pi * beta / 2) /
    (gamma((1 + beta) / 2) * beta *
     2 ** ((beta - 1) / 2))
) ** (1 / beta)

def levy_flight():
    u = np.random.normal(0, sigma, dimensions)
    v = np.random.normal(0, 1, dimensions)
    return u / (np.abs(v) ** (1 / beta))

# Convert continuous nest into binary feature selection
def select_features(nest):
    probability = 1 / (1 + np.exp(-np.clip(nest, -50, 50)))
    mask = np.random.rand(dimensions) < probability

    if not np.any(mask):
        mask[np.argmax(probability)] = True

    return mask

# Fitness function
def fitness(nest):
    mask = select_features(nest)

    model = LogisticRegression(max_iter=2000)
    model.fit(X_train[:, mask], y_train)

    prediction = model.predict(X_test[:, mask])
    accuracy = accuracy_score(y_test, prediction)

    return accuracy - 0.01 * (np.sum(mask) / dimensions)

# Initialize nests
nests = np.random.uniform(-1, 1, (n, dimensions))
scores = np.array([fitness(x) for x in nests])

# Cuckoo Search Algorithm
for t in range(iterations):

    for i in range(n):
        candidate = nests[i] + 0.01 * levy_flight()
        candidate = np.clip(candidate, -5, 5)

        j = np.random.randint(n)

        if fitness(candidate) > scores[j]:
            nests[j] = candidate
            scores[j] = fitness(candidate)

    # Abandon worst nests
    count = max(1, int(pa * n))
    worst = np.argsort(scores)[:count]

    for j in worst:
        nests[j] = np.random.uniform(-1, 1, dimensions)
        scores[j] = fitness(nests[j])

    best = np.argmax(scores)
    print("Iteration:", t + 1,
          "Best Fitness:", round(scores[best], 4))

# Final classification
best_nest = nests[np.argmax(scores)]
best_mask = select_features(best_nest)

model = LogisticRegression(max_iter=2000)
model.fit(X_train[:, best_mask], y_train)

predictions = model.predict(X_test[:, best_mask])

print("\nSelected Features:", np.sum(best_mask))
print("Total Features:", dimensions)
print("Classification Accuracy:",
      accuracy_score(y_test, predictions) * 100, "%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))
