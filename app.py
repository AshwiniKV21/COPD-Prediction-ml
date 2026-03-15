import pandas as pd  
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from flask import Flask, render_template, request, jsonify

# Initialize Flask app
app = Flask(__name__, template_folder='templates')

# Load dataset and preprocess
def load_and_train_model():
    data = pd.read_csv(r'E:\saj\data.csv')

    categorical_columns = ['Gender', 'Smoking_History', 'Cough', 'Breathlessness', 'Fatigue', 'Chest_Tightness']
    label_encoders = {}
    
    for col in categorical_columns:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col].astype(str))
        label_encoders[col] = le
    
    features = ['Age', 'Gender', 'BMI', 'Smoking_History', 'Cough', 'Breathlessness',
                'Fatigue', 'Chest_Tightness', 'FEV1', 'FVC', 'PEF', 'FEV1_FVC_Ratio']
    target = 'COPD_Diagnosis'

    data[features] = data[features].apply(pd.to_numeric, errors='coerce')
    data.fillna(data.median(), inplace=True)

    X = data[features]
    y = data[target]
    
    print("Class distribution:", y.value_counts())
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {acc:.2f}")

    return model, scaler, label_encoders, features

model, scaler, label_encoders, feature_names = load_and_train_model()

# Define risk levels
risk_levels = {"moderate": "Moderate Risk. Lifestyle changes and regular check-ups recommended.",
               "low": "Low Risk. Maintain a healthy lifestyle."}

def determine_risk(prediction_prob):
    if prediction_prob >= 0.7:
        return "Moderate Risk", risk_levels["moderate"]
    else:
        return "Low Risk", risk_levels["low"]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No input data received"}), 400

        input_data = []
        for feature in feature_names:
            value = str(data.get(feature, "")).strip()
            if value == "":
                return jsonify({"error": f"Missing input for {feature}"}), 400

            if feature in label_encoders:
                if value not in label_encoders[feature].classes_:
                    return jsonify({"error": f"Invalid input for {feature}"}), 400
                value = label_encoders[feature].transform([value])[0]
            else:
                try:
                    value = float(value)
                except ValueError:
                    return jsonify({"error": f"Invalid numeric input for {feature}"}), 400
            input_data.append(value)

        input_df = pd.DataFrame([input_data], columns=feature_names)
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)[0]
        prediction_prob = model.predict_proba(input_scaled)[0][1]
        
        result = "Positive" if prediction == 1 else "Negative"
        risk, suggestion = determine_risk(prediction_prob)
        
        return jsonify({
            "Result": f'COPD Diagnosis: {result}',
            "Risk Level": risk,
            "Suggestion": suggestion
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)

