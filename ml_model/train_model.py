import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings("ignore")

file_path = "Fabricated_AI_Career_Recommendation_1000.csv"
df = pd.read_csv(file_path)

# 2. CREATE PROFILE TEXT
df["ProfileText"] = (
    df["Skills"].astype(str).str.replace(";", " ") + " " +
    df["Interests"].astype(str).str.replace(";", " ")
)

# 3. SELECT FEATURES AND TARGET
X = df[["Age", "Education", "ProfileText"]]
y = df["Recommended_Career"]

# 4. SPLIT DATA
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. BUILD PREPROCESSOR
tfidf = TfidfVectorizer(max_features=1000, ngram_range=(1, 2), stop_words="english")
ohe = OneHotEncoder(handle_unknown="ignore")
scaler = StandardScaler()

preprocessor = ColumnTransformer(
    transformers=[
        ("text", tfidf, "ProfileText"),
        ("edu", ohe, ["Education"]),
        ("age", scaler, ["Age"]),
    ],
    remainder="drop"
)

#  6. DEFINE MODEL PIPELINE
model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)

pipeline = Pipeline(steps=[
    ("pre", preprocessor),
    ("clf", model)
]) 

# 7. TRAIN MODEL
pipeline.fit(X_train, y_train)
print("\n✅ Model trained successfully.")

# 8. EVALUATE MODEL

y_pred = pipeline.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\nModel accuracy: {acc*100:.2f}")

# 9. DEFINE PREDICTION FUNCTION 

def predict_career(age, education, skills_list, interests_list, top_k=3):
    """
    Predict top-k career suggestions based on user input.
    """
    profile_text = (
        " ".join([s.replace(";", " ") for s in skills_list]) + " " +
        " ".join([i.replace(";", " ") for i in interests_list])
    )
    input_df = pd.DataFrame([{
        "Age": age,
        "Education": education,
        "ProfileText": profile_text
    }])
    probs = pipeline.predict_proba(input_df)[0]
    classes = pipeline.named_steps["clf"].classes_
    top_idx = np.argsort(probs)[::-1][:top_k]
    results = [
        {"career": classes[i], "probability": float(probs[i])}
        for i in top_idx
    ]
    return results


import joblib

# Save the trained model
joblib.dump(pipeline, "career_recommender_model.pkl")
print("✅ Model saved as career_recommender_model.pkl")
