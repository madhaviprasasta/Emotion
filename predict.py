# ==========================================
# EMOTION PREDICTOR - LOAD MODEL & PREDICT
# ==========================================

import pickle
import re

# ------------------------------------------------------
# TEXT CLEANING FUNCTION
# ------------------------------------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)  # Remove URLs
    text = re.sub(r"@\w+", "", text)            # Remove mentions  
    text = re.sub(r"[^a-z\s]", "", text)        # Keep only letters
    text = re.sub(r"\s+", " ", text).strip()    # Remove extra spaces
    return text

def predict_emotion(text):
    """
    Predict the emotion of any text
    Returns: 'anger', 'fear', 'fun', 'happiness', 'sadness', 'love', etc.
    """
    try:
        with open('models/emotion_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('models/emotion_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        with open('models/emotion_encoder.pkl', 'rb') as f:
            label_encoder = pickle.load(f)
        
        # Clean and predict
        cleaned_text = clean_text(text)
        features = vectorizer.transform([cleaned_text])
        prediction = model.predict(features)[0]
        emotion = label_encoder.inverse_transform([prediction])[0]
        
        return emotion
    
    except FileNotFoundError:
        return "Error: Model files not found. Please train the model first."
    except Exception as e:
        return f"Error: {str(e)}"


test_texts = [
    "I'm so angry about this situation!",
    "I love spending time with my family!",
    "I'm worried about the future...",
    "This party is so much fun!",
    "I feel so sad and lonely today.",
    "Wow! This is amazing news!",
    "I'm so bored, there's nothing to do.",
    "This makes me really happy!",
    "I'm terrified of what might happen.",
    "I hate this so much!"
]



# ------------------------------------------------------
# BATCH PREDICTION FUNCTION
# ------------------------------------------------------
def predict_emotions_batch(text_list):
    """
    Predict emotions for multiple texts at once
    """
    try:
        # Load saved components
        with open('emotion_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('emotion_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        with open('emotion_encoder.pkl', 'rb') as f:
            label_encoder = pickle.load(f)
        
        # Clean all texts
        cleaned_texts = [clean_text(text) for text in text_list]
        
        # Transform and predict
        features = vectorizer.transform(cleaned_texts)
        predictions = model.predict(features)
        emotions = label_encoder.inverse_transform(predictions)
        
        return emotions
    
    except FileNotFoundError:
        return ["Error: Model files not found"] * len(text_list)
    except Exception as e:
        return [f"Error: {str(e)}"] * len(text_list)


