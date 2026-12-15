import pandas as pd
from sklearn.preprocessing import LabelEncoder
import numpy as np
from sklearn.model_selection import train_test_split
from transformers import pipeline
from IPython.display import Image, display
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

print("\n--------------  DATA SELECTION   --------------\n")

# Load CSV
file_path = r"mental_health_dataset_10k_with_health_status.csv"
data = pd.read_csv(file_path)

print("First 20 rows of the data:")
print(data.head(20))

print("\n--------------  DATA PREPROCESSING   --------------\n")

# Fill missing values
print(data.isnull().sum())
data = data.fillna(0)
print("\nAfter replacing null values with 0:")
print(data.isnull().sum())

# Check duplicates
print(data.duplicated().sum())

print("\n--------------  LABEL ENCODING   --------------\n")

# Label encode
categorical_columns = [
    'user_id', 'gender', 'occupation', 'location', 'language_preference',
    'emotion_label', 'timestamp', 'mental_health', 'physical_health',
    'emotional_health', 'workplace_stressors', 'recommendation_type',
    'recommendation_content', 'user_engagement'
]
for col in categorical_columns:
    data[col] = pd.factorize(data[col])[0]

# Convert numerical columns
numerical_columns = [
    'exercise_minutes', 'water_intake', 'meditation_minutes',
    'social_interaction_quality', 'diet_quality'
]
for col in numerical_columns:
    data[col] = pd.to_numeric(data[col], errors='coerce').fillna(0)

print(data.head(20))

print("\n--------------  DATA SPLITTING   --------------\n")

X = data.drop(columns='mental_health')
Y = data['mental_health']
X_train1, X_test, Y_train1, Y_test = train_test_split(X, Y, test_size=0.2)

print("\nData Shapes:")
print("Data:", data.shape)
print("X_train:", X_train1.shape)
print("Y_train:", Y_train1.shape)
print("X_test:", X_test.shape)
print("Y_test:", Y_test.shape)

print("\n--------------  RANDOM FOREST CLASSIFIER   --------------\n")

# Train model
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train1, Y_train1)
Y_pred = rf_model.predict(X_test)

# Classification report
print("\nClassification Report:")
print(classification_report(Y_test, Y_pred))

# Feature importance
importances = rf_model.feature_importances_
print("\nFeature Importances:")
for feature, importance in zip(X.columns, importances):
    print(f"{feature}: {importance}")

# Confusion matrix
cm = confusion_matrix(Y_test, Y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Pred Excellent', 'Good', 'Poor'], yticklabels=['Actual Excellent', 'Good', 'Poor'])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

# Accuracy from confusion matrix
TP = cm[1, 1]
TN = cm[0, 0]
FP = cm[0, 1]
FN = cm[1, 0]
accuracy = (TP + TN) / float(TP + TN + FP + FN)
print("\nCalculated Accuracy: ", accuracy * 100)

############## PREDICTION SECTION ##############

# Feature selection
selected_features = [
    'age', 'gender', 'mood_score', 'stress_level', 'anxiety_level', 'sleep_hours',
    'exercise_minutes', 'water_intake', 'meditation_minutes',
    'social_interaction_quality', 'diet_quality'
]
X = data[selected_features]
Y = data[['mental_health', 'physical_health', 'emotional_health']]
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Train separate models
models = {
    'mental_health': RandomForestClassifier(n_estimators=100, random_state=42),
    'physical_health': RandomForestClassifier(n_estimators=100, random_state=42),
    'emotional_health': RandomForestClassifier(n_estimators=100, random_state=42)
}
for target in models:
    models[target].fit(X_train, Y_train[target])

# Get input
def get_input():
    print("\nPlease enter the following details:")
    age = int(input("Age: "))
    gender = int(input("Gender (0 for male, 1 for female): "))
    mood_score = int(input("Mood Score (1-10): "))
    stress_level = int(input("Stress Level (1-10): "))
    anxiety_level = int(input("Anxiety Level (1-10): "))
    sleep_hours = float(input("Sleep Hours (1-24): "))
    exercise_minutes = int(input("Exercise Minutes: "))
    water_intake = int(input("Water Intake (litres): "))
    meditation_minutes = int(input("Meditation Minutes: "))
    social_interaction_quality = int(input("Social Interaction Quality (1-10): "))
    diet_quality = int(input("Diet Quality (1-10): "))
    
    return np.array([[age, gender, mood_score, stress_level, anxiety_level, sleep_hours,
                      exercise_minutes, water_intake, meditation_minutes,
                      social_interaction_quality, diet_quality]])

new_data = get_input()

# Predict
new_predictions = {target: models[target].predict(new_data)[0] for target in models}
print("\n----------Predictions----------\n")
for target in new_predictions:
    label = ["Poor", "Good", "Excellent"][new_predictions[target]]
    print(f"{target}: {label}")

# Mood analysis
def predict_mood(score):
    if score <= 3:
        return "Low mood (Depressed)"
    elif score <= 7:
        return "Moderate mood"
    else:
        return "High mood (Happy)"

def detect_stress(stress, anxiety, sleep):
    if stress > 7 or anxiety > 7:
        return "High stress level detected. Consider relaxation or stress relief exercises."
    elif stress > 4 or anxiety > 4:
        return "Moderate stress level detected. Try mindfulness techniques or light exercise."
    elif sleep < 6:
        return "Lack of sleep detected. Please ensure you get enough rest."
    else:
        return "Low stress level detected. Keep up with your healthy habits!"

def personalized_wellness_intervention(mood, stress_msg, physical_health):
    # Mood
    if mood == "Low mood (Depressed)":
        mood_tip = "Try listening to music, journaling, or talking to someone."
    elif mood == "High mood (Happy)":
        mood_tip = "Stay positive! Maintain a balanced routine."
    elif "High stress" in stress_msg:
        mood_tip = "Try mindfulness, yoga, or deep breathing."
    elif "Moderate stress" in stress_msg:
        mood_tip = "Take breaks, go for walks, listen to calm music."
    else:
        mood_tip = "You're doing great! Maintain healthy habits."

    # Physical Health
    if physical_health == 0:
        health_tip = "Start light exercise, improve diet, or consult a doctor."
    elif physical_health == 1:
        health_tip = "Maintain your current healthy routine!"
    else:
        health_tip = "Excellent! Keep it up and inspire others."

    return mood_tip, health_tip

mood_prediction = predict_mood(new_data[0][2])
stress_detection = detect_stress(new_data[0][3], new_data[0][4], new_data[0][5])
physical_health_prediction = new_predictions['physical_health']
wellness_tips = personalized_wellness_intervention(mood_prediction, stress_detection, physical_health_prediction)

print("\n----------Mood Prediction----------")
print(f"Mood: {mood_prediction}")

print("\n----------Stress Detection----------")
print(f"Stress: {stress_detection}")

print("\n----------Personalized Tips----------")
print(f"Mood Tip: {wellness_tips[0]}")
print(f"Physical Health Tip: {wellness_tips[1]}")

# Food & Yoga with image support
def food_and_yoga_suggestions(mood_prediction, physical_health_prediction):
    suggestions = {"mental_health": {}, "physical_health": {}}
    
    # Mental health
    if mood_prediction == "Low mood (Depressed)":
        suggestions["mental_health"]["food"] = [
            "Salmon, walnuts, flaxseeds",
            "Berries, leafy greens, bananas",
            "Oats, quinoa, brown rice"
        ]
        suggestions["mental_health"]["yoga"] = ["Child's Pose", "Seated Forward Bend", "Corpse Pose"]
        suggestions["mental_health"]["image"] = r"C:\Users\sweta\OneDrive\Desktop\Major Project\Web\Web\static\mental_health_low.png"

    elif mood_prediction == "Moderate mood":
        suggestions["mental_health"]["food"] = [
            "Lean proteins, whole grains, veggies",
            "Water and herbal teas"
        ]
        suggestions["mental_health"]["yoga"] = ["Warrior II", "Tree Pose", "Bridge Pose"]
        suggestions["mental_health"]["image"] = r"C:\Users\sweta\OneDrive\Desktop\Major Project\Web\Web\static\mental_health_moderate.png"

    elif mood_prediction == "High mood (Happy)":
        suggestions["mental_health"]["food"] = ["Avocados, nuts, dark chocolate", "Yogurt, kimchi, sauerkraut"]
        suggestions["mental_health"]["yoga"] = ["Sun Salutations", "Cobra Pose", "Lotus Pose"]
        suggestions["mental_health"]["image"] = r"C:\Users\sweta\OneDrive\Desktop\Major Project\Web\Web\static\mental_health_high.png"

    # Physical health
    if physical_health_prediction == 0:
        suggestions["physical_health"]["food"] = ["Beans, lentils, whole grains", "Chicken, fish, tofu"]
        suggestions["physical_health"]["yoga"] = ["Cat-Cow", "Downward Dog", "Gentle Twists"]
        suggestions["physical_health"]["image"] = r"C:\Users\sweta\OneDrive\Desktop\Major Project\Web\Web\static\physical_health_poor.png"

    elif physical_health_prediction == 1:
        suggestions["physical_health"]["food"] = ["Balanced meals", "Nuts, yogurt, fruits"]
        suggestions["physical_health"]["yoga"] = ["Chair Pose", "Plank Pose", "Pigeon Pose"]
        suggestions["physical_health"]["image"] = r"C:\Users\sweta\OneDrive\Desktop\Major Project\Web\Web\static\physical_health_good.png"

    else:
        suggestions["physical_health"]["food"] = ["Quinoa, chia seeds, blueberries", "Coconut water, green juices"]
        suggestions["physical_health"]["yoga"] = ["Headstand", "Warrior III", "Meditative Breathing"]
        suggestions["physical_health"]["image"] = r"C:\Users\sweta\OneDrive\Desktop\Major Project\Web\Web\static\physical_health_excellent.png"

    return suggestions

# Show suggestions
suggestions = food_and_yoga_suggestions(mood_prediction, physical_health_prediction)

print("\n----------Food Suggestions----------")
for food in suggestions["mental_health"]["food"]:
    print(f"- {food}")

print("\n----------Yoga Exercises----------")
for yoga in suggestions["mental_health"]["yoga"]:
    print(f"- {yoga}")

print("\nMental Health Suggestion Visual:")
display(Image(filename=suggestions["mental_health"]["image"]))

print("\n----------Physical Health Food Suggestions----------")
for food in suggestions["physical_health"]["food"]:
    print(f"- {food}")

print("\n----------Physical Health Yoga Exercises----------")
for yoga in suggestions["physical_health"]["yoga"]:
    print(f"- {yoga}")

print("\nPhysical Health Suggestion Visual:")
display(Image(filename=suggestions["physical_health"]["image"]))
