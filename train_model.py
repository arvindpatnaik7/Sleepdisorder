import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.metrics import accuracy_score
from imblearn.over_sampling import SMOTE
import joblib

# Load dataset
df = pd.read_csv("sleep_dataset.csv")  # <-- change name if different

# Drop unnecessary column
df = df.drop(columns=["Person ID"])

# Encode categorical columns
for col in ["Gender", "Occupation", "BMI Category", "Blood Pressure", "Sleep Disorder"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

# Split features and target
X = df.drop("Sleep Disorder", axis=1)
y = df["Sleep Disorder"]

# Scale
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Apply SMOTE
smote = SMOTE()
X_resampled, y_resampled = smote.fit_resample(X, y)

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42
)

# Models
gb = GradientBoostingClassifier()
nb = GaussianNB()
qda = QuadraticDiscriminantAnalysis()

voting = VotingClassifier(
    estimators=[('gb', gb), ('nb', nb), ('qda', qda)],
    voting='hard'
)

# Train
voting.fit(X_train, y_train)

# Predict
y_pred = voting.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Save model
joblib.dump(voting, "sleep_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Model saved successfully!")