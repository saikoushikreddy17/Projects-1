import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

# Load dataset
df = pd.read_csv('dataset.csv')

# Encode categorical columns
le_genre = LabelEncoder()
df['genre_enc'] = le_genre.fit_transform(df['genre'])

# Features & Target
X = df[['budget','duration','genre_enc','director_popularity',
        'actor1_popularity','critic_rating','audience_rating','box_office_numeric']]
y = df['success']

le_y = LabelEncoder()
y_enc = le_y.fit_transform(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Models
models = {
    'DecisionTree': DecisionTreeClassifier(random_state=42),
    'NaiveBayes': GaussianNB(),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'GradientBoosting': GradientBoostingClassifier(random_state=42)
}

results = {}
os.makedirs('outputs', exist_ok=True)

# Train models
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    preds = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds)
    cr = classification_report(y_test, preds, target_names=le_y.classes_)

    results[name] = {
        'accuracy': acc,
        'confusion_matrix': cm.tolist(),
        'report': cr
    }

    joblib.dump(model, f'outputs/{name}.joblib')
    print(f"{name} Accuracy:", acc)

# Save results
with open('outputs/results.txt', 'w') as f:
    for name, r in results.items():
        f.write(f"Model: {name}\n")
        f.write(f"Accuracy: {r['accuracy']:.4f}\n")
        f.write("Classification Report:\n")
        f.write(r['report'])
        f.write("\n-----------------------------------\n\n")

# Select Best Model
best_model_name = max(results.items(), key=lambda x: x[1]['accuracy'])[0]
best_model = models[best_model_name]

# Predictions
y_pred = best_model.predict(X_test_scaled)

pred_df = X_test.copy()
pred_df['true_label'] = le_y.inverse_transform(y_test)
pred_df['predicted'] = le_y.inverse_transform(y_pred)
pred_df.to_csv('outputs/predictions.csv', index=False)

print("Best model:", best_model_name)

# Confusion matrix plot
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=le_y.classes_, yticklabels=le_y.classes_)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title(f'Confusion Matrix - {best_model_name}')
plt.tight_layout()
plt.savefig('outputs/confusion_matrix_best.png')
plt.show()
