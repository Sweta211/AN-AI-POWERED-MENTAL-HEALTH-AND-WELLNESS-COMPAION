import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from flask import Flask, render_template, request, jsonify
import pickle

app = Flask(__name__)

# Global variables to hold the trained models
models = {}
##########################
from flask import Flask, render_template, request, redirect, url_for, flash, session
import sqlite3

app.secret_key = 'your_secret_key'  # Required for using sessions

# Database Setup: Function to connect to SQLite database
def get_db_connection():
    conn = sqlite3.connect('user_db.db')
    conn.row_factory = sqlite3.Row
    return conn

# Create the users table if it doesn't exist
def create_table():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            password TEXT NOT NULL
        )
    ''')
    conn.commit()
    conn.close()

# Home route (default landing page)
@app.route('/')
def index():
    return render_template('indexlog.html')

# Register route
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Check if the username already exists
        cursor.execute("SELECT * FROM users WHERE username = ?", (username,))
        existing_user = cursor.fetchone()
        
        if existing_user:
            flash('Username already exists!', 'error')
        else:
            # Insert the new user into the database
            cursor.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, password))
            conn.commit()
            flash('Registration successful! You can now log in.', 'success')
            return redirect(url_for('login'))
        
        conn.close()
    
    return render_template('register.html')

# Login route
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        conn = get_db_connection()
        cursor = conn.cursor()
        
        cursor.execute("SELECT * FROM users WHERE username = ? AND password = ?", (username, password))
        user = cursor.fetchone()
        
        if user:
            session['user_id'] = user['id']
            session['username'] = user['username']
            flash('Login successful!', 'success')
            return redirect(url_for('home'))
        else:
            flash('Invalid credentials. Please try again.', 'error')
        
        conn.close()

    return render_template('login.html')
# Logout route
@app.route('/logout')
def logout():
    session.pop('user_id', None)
    session.pop('username', None)
    flash('You have been logged out.', 'info')
    return redirect(url_for('login'))

##########################



##################################
import os
import google.generativeai as genai
from langdetect import detect, LangDetectException
from googletrans import Translator
from flask import Flask, render_template, request, jsonify
import base64



# Set the background image for the web page
def get_base64(bin_file):
    with open(bin_file, 'rb') as f:
        data = f.read()
    return base64.b64encode(data).decode()

def set_background(png_file):
    bin_str = get_base64(png_file)
    page_bg_img = f'''
    <style>
    .stApp {{
        background-image: url("data:image/jpeg;base64,{bin_str}");
        background-position: center;
        background-size: cover;
    }}
    </style>
    '''
    return page_bg_img

# Configure the API key
genai.configure(api_key="AIzaSyClwCo8aIpV8gieeDQ5HsjiASODhGkxt-0")

# Set the generation configuration
generation_config = {
    "temperature": 1,
    "top_p": 0.95,
    "top_k": 40,
    "max_output_tokens": 8192,
    "response_mime_type": "text/plain",
}

# Create the model instance
model = genai.GenerativeModel(
    model_name="gemini-1.5-flash",
    generation_config=generation_config,
    system_instruction="chatting a bot for mental health, physical health, emotional health, food recommendation, mental health recommendation, exercise recommendations, and yoga recommendations",
)

# Start a chat session
chat_session = model.start_chat(
    history=[{
        "role": "user",
        "parts": ["I'm sleeping only 2 hrs every day\n"],
    }, {
        "role": "model",
        "parts": ["Sleeping only two hours a day is extremely detrimental to your physical and mental health. This level of sleep deprivation can lead to serious consequences. It's crucial that you address this immediately.\n\nI can't provide medical advice, but I strongly recommend you seek professional help. Here's why and what you should do:\n\n* **Consult a Doctor:** This is the most important step. Chronic sleep deprivation can contribute to or worsen many health problems, including: ...\n"]
    }]
)

# Initialize the Translator
translator = Translator()



@app.route('/chatbot')
def chatbot():
    background_image = set_background('static/images.jpeg')
    return render_template('chatbot.html', background_image=background_image)

from gtts import gTTS
import uuid

@app.route('/get_response', methods=['POST'])
def get_response():
    try:
        user_input = request.form.get('user_input')
        if not user_input or user_input.strip() == '':
            return jsonify({'response': 'Please enter a valid message.'})

        # Detect language
        try:
            lang_code = detect(user_input)
        except LangDetectException:
            lang_code = 'en'

        # Translate to English
        try:
            translation = translator.translate(user_input, src=lang_code, dest='en')
            user_input_in_english = translation.text
        except:
            user_input_in_english = user_input

        # Get model response
        try:
            response = chat_session.send_message(user_input_in_english)
            bot_response = response.text
        except Exception as e:
            print(f"Model error: {e}")
            return jsonify({'response': 'Sorry, I encountered an error processing your request.'})

        # Translate back
        try:
            if lang_code != 'en':
                response_translation = translator.translate(bot_response, src='en', dest=lang_code)
                final_response = response_translation.text
            else:
                final_response = bot_response
        except:
            final_response = bot_response

    
        audio_file_name = f"response_audio_{uuid.uuid4()}.mp3"
        tts = gTTS(final_response)
        tts.save(f"static/{audio_file_name}")

        return jsonify({
            'response': final_response,
            'audio': url_for('static', filename=audio_file_name)
        })

    except Exception as e:
        print(f"Unexpected error: {e}")
        return jsonify({'response': 'An unexpected error occurred. Please try again.'})


##################################
# Load the dataset and train the models
def train_models():
    file_path = 'mental_health_dataset_10k_with_health_status.csv'
    data = pd.read_csv(file_path)

    # Data Preprocessing
    data = data.fillna(0)
    data['user_id'] = pd.factorize(data['user_id'])[0]
    data['gender'] = pd.factorize(data['gender'])[0]
    data['occupation'] = pd.factorize(data['occupation'])[0]
    data['location'] = pd.factorize(data['location'])[0]
    data['language_preference'] = pd.factorize(data['language_preference'])[0]
    data['emotion_label'] = pd.factorize(data['emotion_label'])[0]
    data['timestamp'] = pd.factorize(data['timestamp'])[0]
    data['mental_health'] = pd.factorize(data['mental_health'])[0]
    data['physical_health'] = pd.factorize(data['physical_health'])[0]
    data['emotional_health'] = pd.factorize(data['emotional_health'])[0]
    data['workplace_stressors'] = pd.factorize(data['workplace_stressors'])[0]
    data['recommendation_type'] = pd.factorize(data['recommendation_type'])[0]
    data['recommendation_content'] = pd.factorize(data['recommendation_content'])[0]
    data['user_engagement'] = pd.factorize(data['user_engagement'])[0]

    # Select features and target columns for predictions
    selected_features = [
        'age', 'gender', 'mood_score', 'stress_level', 'anxiety_level', 'sleep_hours',
        'exercise_minutes', 'water_intake', 'meditation_minutes', 'social_interaction_quality', 'diet_quality'
    ]

    X = data[selected_features]
    Y = data[['mental_health', 'physical_health', 'emotional_health']]

    # Train separate models for each health condition
    models['mental_health'] = RandomForestClassifier(n_estimators=100, random_state=42)
    models['mental_health'].fit(X, Y['mental_health'])

    models['physical_health'] = RandomForestClassifier(n_estimators=100, random_state=42)
    models['physical_health'].fit(X, Y['physical_health'])

    models['emotional_health'] = RandomForestClassifier(n_estimators=100, random_state=42)
    models['emotional_health'].fit(X, Y['emotional_health'])

    # Save models using pickle for reuse (optional)
    with open('mental_health_model.pkl', 'wb') as f:
        pickle.dump(models, f)

@app.route('/home')
def home():
    return render_template('index.html')

# Mood Prediction Function
def predict_mood(mood_score):
    if mood_score <= 3:
        return "Low mood (Depressed)"
    elif mood_score <= 7:
        return "Moderate mood"
    else:
        return "High mood (Happy)"

# Stress Detection Function
def detect_stress(stress_level, anxiety_level, sleep_hours):
    if stress_level > 7 or anxiety_level > 7:
        return "High stress level detected. Consider relaxation or stress relief exercises."
    elif stress_level > 4 or anxiety_level > 4:
        return "Moderate stress level detected. Try mindfulness techniques or light exercise."
    elif sleep_hours < 6:
        return "Lack of sleep detected. Please ensure you get enough rest."
    else:
        return "Low stress level detected. Keep up with your healthy habits!"

# Wellness Intervention Function
def personalized_wellness_intervention(mood, stress_detection, physical_health_prediction):
    if mood == "Low mood (Depressed)":
        mood_intervention = "Wellness suggestion: Try engaging in activities like listening to music, journaling, or talking to a close friend."
    elif mood == "High mood (Happy)":
        mood_intervention = "Wellness suggestion: Keep up with your positive energy! Stay active and maintain a healthy routine."
    elif "High stress" in stress_detection:
        mood_intervention = "Wellness suggestion: Practice mindfulness, do yoga, or try deep-breathing exercises to manage your stress."
    elif "Moderate stress" in stress_detection:
        mood_intervention = "Wellness suggestion: Take short breaks, go for a walk, or listen to calming music."
    else:
        mood_intervention = "Wellness suggestion: Keep up your healthy lifestyle habits!"

    if physical_health_prediction == 0:
        physical_health_intervention = "Physical health suggestion: Consider starting a gentle workout routine or seeking medical advice."
    elif physical_health_prediction == 1:
        physical_health_intervention = "Physical health suggestion: Maintain your routine with regular exercise and healthy eating."
    else:
        physical_health_intervention = "Physical health suggestion: You're in excellent physical shape! Keep up with your active lifestyle."

    return mood_intervention, physical_health_intervention

# Function for Food and Yoga Suggestions
def food_and_yoga_suggestions(mood_prediction, physical_health_prediction):
    suggestions = {
        "mental_health": {},
        "physical_health": {}
    }
    if mood_prediction == "Low mood (Depressed)":
        suggestions["mental_health"]["food"] = [
            "Omega-3 Rich Foods: Salmon, walnuts, flaxseeds",
            "Fruits and Vegetables: Berries, leafy greens, bananas",
            "Whole Grains: Oats, quinoa, brown rice"
        ]
        suggestions["mental_health"]["yoga"] = [
            "Child's Pose: Helps in relaxation and reducing stress.",
            "Seated Forward Bend: Calms the mind and stretches the spine.",
            "Corpse Pose: Promotes deep relaxation and stress relief."
        ]
        suggestions["mental_health"]["image"] = "static/mental_health_low.png"
    elif mood_prediction == "Moderate mood":
        suggestions["mental_health"]["food"] = [
            "Balanced Diet: Include lean proteins, whole grains, and plenty of vegetables.",
            "Hydration: Drink plenty of water and herbal teas."
        ]
        suggestions["mental_health"]["yoga"] = [
            "Warrior II Pose: Builds confidence and strength.",
            "Tree Pose: Enhances balance and focus.",
            "Bridge Pose: Opens the chest and improves mood."
        ]
        suggestions["mental_health"]["image"] = "static/mental_health_moderate.png"
    elif mood_prediction == "High mood (Happy)":
        suggestions["mental_health"]["food"] = [
            "Nutrient-Dense Foods: Avocados, nuts, dark chocolate (in moderation).",
            "Fermented Foods: Yogurt, kimchi, sauerkraut for gut health."
        ]
        suggestions["mental_health"]["yoga"] = [
            "Sun Salutations: Energizing and uplifting.",
            "Cobra Pose: Opens the heart and stimulates energy flow.",
            "Lotus Pose: Promotes meditation and mindfulness."
        ]
        suggestions["mental_health"]["image"] = "static/mental_health_high.png"
    if physical_health_prediction == 0:
        suggestions["physical_health"]["food"] = [
            "High-Fiber Foods: Beans, lentils, whole grains to aid digestion.",
            "Lean Proteins: Chicken, fish, tofu for muscle repair."
        ]
        suggestions["physical_health"]["yoga"] = [
            "Cat-Cow Stretch: Improves flexibility and relieves tension.",
            "Downward Dog: Strengthens the entire body and improves circulation.",
            "Gentle Twists: Helps in detoxification and digestion."
        ]
        suggestions["physical_health"]["image"] = "static/physical_health_poor.png"
    elif physical_health_prediction == 1:
        suggestions["physical_health"]["food"] = [
            "Balanced Meals: Include a variety of proteins, healthy fats, and carbohydrates.",
            "Snacks: Nuts, yogurt, and fruits for sustained energy."
        ]
        suggestions["physical_health"]["yoga"] = [
            "Chair Pose: Strengthens legs and core.",
            "Plank Pose: Builds core strength and stability.",
            "Pigeon Pose: Opens hips and improves flexibility."
        ]
        suggestions["physical_health"]["image"] = "static/physical_health_good.png"

    else:
        suggestions["physical_health"]["food"] = [
            "Superfoods: Quinoa, chia seeds, blueberries for optimal nutrition.",
            "Hydration: Coconut water, herbal infusions, and green juices."
        ]
        suggestions["physical_health"]["yoga"] = [
            "Handstand or Headstand: Builds strength and confidence.",
            "Warrior III Pose: Enhances balance and coordination.",
            "Meditative Breathing: Promotes overall well-being and relaxation."
        ]
        suggestions["physical_health"]["image"] = "static/physical_health_excellent.png"
    return suggestions

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get user input
        age = int(request.form['age'])
        gender = int(request.form['gender'])
        mood_score = int(request.form['mood_score'])
        stress_level = int(request.form['stress_level'])
        anxiety_level = int(request.form['anxiety_level'])
        sleep_hours = float(request.form['sleep_hours'])
        exercise_minutes = int(request.form['exercise_minutes'])
        water_intake = int(request.form['water_intake'])
        meditation_minutes = int(request.form['meditation_minutes'])
        social_interaction_quality = int(request.form['social_interaction_quality'])
        diet_quality = int(request.form['diet_quality'])

        # Prepare input data for prediction
        input_data = np.array([[age, gender, mood_score, stress_level, anxiety_level, sleep_hours,
                                exercise_minutes, water_intake, meditation_minutes, social_interaction_quality, diet_quality]])

        # Make predictions
        mental_health_prediction = models['mental_health'].predict(input_data)[0]
        physical_health_prediction = models['physical_health'].predict(input_data)[0]
        emotional_health_prediction = models['emotional_health'].predict(input_data)[0]

        # Map predictions to labels
        health_labels = {0: 'Poor', 1: 'Good', 2: 'Excellent'}
        
        # Mood Prediction
        mood_prediction = predict_mood(mood_score)
        
        # Stress Detection
        stress_detection = detect_stress(stress_level, anxiety_level, sleep_hours)

        # Wellness Intervention
        wellness_interventions = personalized_wellness_intervention(mood_prediction, stress_detection, physical_health_prediction)

        # Food and Yoga Suggestions
        suggestions = food_and_yoga_suggestions(mood_prediction, physical_health_prediction)

        # Return the results
        return render_template('prediction_results.html', 
                               mental_health=health_labels[mental_health_prediction],
                               physical_health=health_labels[physical_health_prediction],
                               emotional_health=health_labels[emotional_health_prediction],
                               mood_prediction=mood_prediction,
                               stress_detection=stress_detection,
                               wellness_interventions=wellness_interventions,
                               suggestions=suggestions)

    except Exception as e:
        return jsonify({"error": str(e)})
if __name__ == "__main__":
    # Train models when app starts (for the first time)
    train_models()
    app.run(debug=True)
