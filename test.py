# ==========================================
# COMPLETE SENTIMENT ANALYSIS - ALL EMOTIONS
# ==========================================

import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle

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

# ------------------------------------------------------
# 1️⃣ LOAD AND PREPARE DATA (KEEP ALL EMOTIONS)
# ------------------------------------------------------
print("📊 Loading dataset...")
df = pd.read_csv("tweet_emotions.csv")

# Clean data
df = df.dropna(subset=['content', 'sentiment'])
df = df[df['content'].str.strip() != ""]
df = df.drop_duplicates(subset=['content'])

# Filter to keep only emotions with sufficient data
emotion_counts = df['sentiment'].value_counts()
min_samples = 100  # Minimum samples per emotion
valid_emotions = emotion_counts[emotion_counts >= min_samples].index
df = df[df['sentiment'].isin(valid_emotions)]

print("🎯 Original Emotion Distribution:")
print(df['sentiment'].value_counts())

# ------------------------------------------------------
# 2️⃣ CLEAN TEXT DATA
# ------------------------------------------------------
df['clean_text'] = df['content'].apply(clean_text)
df = df[df['clean_text'].str.len() > 5]  # Remove empty texts

print(f"✅ Final dataset: {len(df)} samples")
print(f"🎯 Number of emotions: {df['sentiment'].nunique()}")

# ------------------------------------------------------
# 3️⃣ PREPARE FEATURES AND TRAIN MODEL
# ------------------------------------------------------
X = df['clean_text']
y = df['sentiment']

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print(f"🎭 Emotions: {list(label_encoder.classes_)}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"📊 Training: {len(X_train)}, Testing: {len(X_test)}")

# TF-IDF Vectorization
vectorizer = TfidfVectorizer(
    max_features=15000,
    ngram_range=(1, 3),
    min_df=2,
    max_df=0.9,
    stop_words='english',
    sublinear_tf=True
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print(f"🔧 Feature dimensions: {X_train_tfidf.shape[1]}")

# ------------------------------------------------------
# 4️⃣ TRAIN ENSEMBLE MODEL FOR ALL EMOTIONS
# ------------------------------------------------------
ensemble = VotingClassifier(
    estimators=[
        ('lr', LogisticRegression(C=1.2, max_iter=2000, class_weight='balanced', random_state=42)),
        ('svm', LinearSVC(C=1.0, class_weight='balanced', random_state=42, max_iter=3000)),
        ('nb', MultinomialNB(alpha=0.7))
    ],
    voting='hard'
)

print("🧪 Training ensemble model for all emotions...")
ensemble.fit(X_train_tfidf, y_train)

# Evaluate
y_pred = ensemble.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)

print(f"🎯 Model Accuracy: {accuracy*100:.2f}%")
print("\n📊 Detailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# ------------------------------------------------------
# 5️⃣ SAVE THE TRAINED MODEL
# ------------------------------------------------------
print("\n💾 Saving model...")

with open('models/emotion_model.pkl', 'wb') as f:
    pickle.dump(ensemble, f)

with open('models/emotion_vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

with open('models/emotion_encoder.pkl', 'wb') as f:
    pickle.dump(label_encoder, f)

print("✅ Emotion model saved successfully!")

# ------------------------------------------------------
# 6️⃣ PREDICTION FUNCTION FOR ALL EMOTIONS
# ------------------------------------------------------
def predict_emotion(text):
    """
    Predict specific emotion of any text
    Returns: 'anger', 'fear', 'fun', 'happiness', 'sadness', 'love', etc.
    """
    # Load saved components
    with open('emotion_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('emotion_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    with open('emotion_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)
    
    # Clean and predict
    cleaned_text = clean_text(text)
    features = vectorizer.transform([cleaned_text])
    prediction = model.predict(features)[0]
    emotion = label_encoder.inverse_transform([prediction])[0]
    
    return emotion

# ------------------------------------------------------
# 7️⃣ TEST PREDICTIONS WITH ALL EMOTIONS
# ------------------------------------------------------
print("\n🧪 Testing emotion predictions...")

# Test cases for different emotions
test_texts = [
    # Anger
    "I'm so furious right now! This is unacceptable!",
    "How dare you do that? I'm absolutely livid!",
    
    # Fear/Worry
    "I'm really scared about what might happen tomorrow...",
    "I'm so worried about the test results.",
    
    # Fun/Enjoyment
    "This is so much fun! I'm having a great time!",
    "Haha that was hilarious! I can't stop laughing!",
    
    # Happiness/Joy
    "I'm so happy today! Everything is perfect!",
    "This makes me feel absolutely joyful and content!",
    
    # Sadness
    "I feel so empty and sad today...",
    "This news just broke my heart, I can't stop crying.",
    
    # Love
    "I love you more than anything in this world!",
    "You mean everything to me, I adore you!",
    
    # Surprise
    "Wow! I can't believe this! This is amazing!",
    "Oh my god! I'm so surprised by this news!",
    
    # Neutral
    "The weather is okay today, nothing special.",
    "I'm just going about my daily routine.",
    
    # Enthusiasm
    "I'm so excited about this project! Let's do this!",
    "This is absolutely fantastic! I'm thrilled!",
    
    # Boredom
    "I'm so bored, there's nothing to do...",
    "This is so monotonous and uninteresting."
]

print("\n🎭 EMOTION PREDICTION RESULTS:")
print("=" * 70)

for text in test_texts:
    emotion = predict_emotion(text)
    print(f"📝 Text: '{text[:50]}{'...' if len(text) > 50 else ''}'")
    print(f"🎯 Emotion: {emotion.upper()}")
    print("-" * 70)

# ------------------------------------------------------
# 8️⃣ EMOTION DISTRIBUTION ANALYSIS
# ------------------------------------------------------
print("\n📊 EMOTION CATEGORIES ANALYSIS:")
emotions = label_encoder.classes_
emotion_groups = {
    'NEGATIVE': ['anger', 'sadness', 'fear', 'worry', 'hate', 'boredom', 'empty'],
    'POSITIVE': ['happiness', 'love', 'fun', 'enthusiasm', 'surprise', 'relief'],
    'NEUTRAL': ['neutral']
}

print("Emotions available for prediction:")
for group, emotions_list in emotion_groups.items():
    available_emotions = [e for e in emotions_list if e in emotions]
    if available_emotions:
        print(f"  {group}: {', '.join(available_emotions)}")

# ------------------------------------------------------
# 9️⃣ USER INPUT LOOP FOR EMOTION PREDICTION
# ------------------------------------------------------
print("\n🎯 READY FOR EMOTION PREDICTIONS!")
print("Type 'quit' to exit\n")

while True:
    user_input = input("Enter text to analyze emotion: ")
    
    if user_input.lower() == 'quit':
        print("Goodbye!")
        break
    
    if user_input.strip():
        emotion = predict_emotion(user_input)
        
        # Color code the emotions
        if emotion in ['anger', 'sadness', 'fear', 'worry', 'hate', 'boredom']:
            color = "🔴"  # Negative
        elif emotion in ['happiness', 'love', 'fun', 'enthusiasm', 'surprise', 'relief']:
            color = "🟢"  # Positive
        else:
            color = "🟡"  # Neutral
            
        print(f"{color} PREDICTED EMOTION: {emotion.upper()}\n")
    else:
        print("Please enter some text.\n")

# ------------------------------------------------------
# 🔟 BATCH PREDICTION FUNCTION
# ------------------------------------------------------
def predict_emotions_batch(texts):
    """
    Predict emotions for multiple texts at once
    """
    with open('emotion_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('emotion_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    with open('emotion_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)
    
    cleaned_texts = [clean_text(text) for text in texts]
    features = vectorizer.transform(cleaned_texts)
    predictions = model.predict(features)
    emotions = label_encoder.inverse_transform(predictions)
    
    return emotions

# Example batch prediction
print("\n🧪 BATCH PREDICTION EXAMPLE:")
batch_texts = [
    "I'm so angry about this situation!",
    "I love spending time with my family!",
    "I'm worried about the future...",
    "This party is so much fun!"
]

batch_emotions = predict_emotions_batch(batch_texts)
for text, emotion in zip(batch_texts, batch_emotions):
    print(f"'{text}' → {emotion}")