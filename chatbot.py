import pandas as pd
import nltk
import string

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download required NLTK data
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# FAQ Dataset
faq_data = {
    "question": [
        "What are your working hours?",
        "How can I contact customer support?",
        "What is your return policy?",
        "Do you offer home delivery?",
        "How can I track my order?"
    ],

    "answer": [
        "We are open from 9 AM to 6 PM Monday to Saturday.",
        "You can contact customer support at support@example.com.",
        "Products can be returned within 30 days of purchase.",
        "Yes, we offer home delivery across India.",
        "You can track your order using the tracking ID sent to your email."
    ]
}

# Create DataFrame
df = pd.DataFrame(faq_data)

# Text preprocessing
def preprocess(text):
    text = text.lower()

    tokens = word_tokenize(text)

    tokens = [
        word for word in tokens
        if word not in stopwords.words('english')
        and word not in string.punctuation
    ]

    return " ".join(tokens)

# Process FAQ questions
df["processed_question"] = df["question"].apply(preprocess)

# TF-IDF Vectorization
vectorizer = TfidfVectorizer()

faq_vectors = vectorizer.fit_transform(
    df["processed_question"]
)

# Chatbot response function
def get_response(user_question):

    processed_input = preprocess(user_question)

    user_vector = vectorizer.transform(
        [processed_input]
    )

    similarity_scores = cosine_similarity(
        user_vector,
        faq_vectors
    )

    best_match = similarity_scores.argmax()

    confidence = similarity_scores[0][best_match]

    if confidence > 0.2:
        return df.iloc[best_match]["answer"]
    else:
        return "Sorry, I couldn't understand your question."

# Chat Interface
print("FAQ Chatbot")
print("Type 'exit' to quit")

while True:

    user_input = input("\nYou: ")

    if user_input.lower() == "exit":
        print("Chatbot: Goodbye!")
        break

    response = get_response(user_input)

    print("Chatbot:", response)