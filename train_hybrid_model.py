import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.metrics import accuracy_score
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Conv1D, Flatten, Input
import joblib

# Load dataset
df = pd.read_csv("sleep_dataset.csv")

# Drop ID
df = df.drop(columns=["Person ID"])

# Encode categorical columns
for col in ["Gender", "Occupation", "BMI Category", "Blood Pressure", "Sleep Disorder"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

# Split features and target
X = df.drop("Sleep Disorder", axis=1).values
y = df["Sleep Disorder"].values

# Scale
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Reshape for CNN (samples, features, 1)
X = X.reshape(X.shape[0], X.shape[1], 1)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Improved CNN
cnn = Sequential([
    Input(shape=(X_train.shape[1], 1)),
    Conv1D(64, kernel_size=2, activation='relu'),
    Flatten(),
    Dense(64, activation='relu'),
    Dense(32, activation='relu'),
    Dense(3, activation='softmax')
])

cnn.compile(optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy'])

# Train CNN (increased epochs)
cnn.fit(X_train, y_train, epochs=15, batch_size=32, verbose=1)

# Feature extractor
feature_extractor = Model(inputs=cnn.inputs,
                          outputs=cnn.layers[-2].output)

# Extract features
train_features = feature_extractor.predict(X_train)
test_features = feature_extractor.predict(X_test)

# Apply SMOTE
smote = SMOTE()
train_features_res, y_train_res = smote.fit_resample(train_features, y_train)

# Tuned ML models
gb = GradientBoostingClassifier(n_estimators=200, learning_rate=0.05)
nb = GaussianNB()
qda = QuadraticDiscriminantAnalysis(reg_param=0.1)

voting = VotingClassifier(
    estimators=[('gb', gb), ('nb', nb), ('qda', qda)],
    voting='soft'   # changed to soft voting
)

voting.fit(train_features_res, y_train_res)

# Predict
y_pred = voting.predict(test_features)

print("Improved Hybrid Model Accuracy:", accuracy_score(y_test, y_pred))

# Save models
joblib.dump(voting, "hybrid_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Improved hybrid model saved successfully!")