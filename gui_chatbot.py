import tkinter as tk
from tkinter import scrolledtext
import pandas as pd
import nltk
import string

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download NLTK data
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

# FAQ Data
faq_data = {
    "question": [
        "What are your working hours?",
        "How can I contact customer support?",
        "What is your return policy?",
        "Do you offer home delivery?",
        "How can I track my order?",
        "What payment methods do you accept?",
        "Do you offer discounts?",
        "How can I cancel my order?",
        "Where are you located?",
        "How long does delivery take?"
    ],
    "answer": [
        "We are open from 9 AM to 6 PM Monday to Saturday.",
        "You can contact customer support at support@example.com.",
        "Products can be returned within 30 days of purchase.",
        "Yes, we offer home delivery across India.",
        "You can track your order using the tracking ID sent to your email.",
        "We accept UPI, debit cards, credit cards and net banking.",
        "Yes, discounts are available during special sales.",
        "You can cancel your order before it is shipped.",
        "We are located in Mumbai, Maharashtra.",
        "Delivery usually takes 3 to 7 business days."
    ]
}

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

df["processed_question"] = df["question"].apply(preprocess)

# TF-IDF
vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(df["processed_question"])

# Response function
def get_response(user_question):

    processed_input = preprocess(user_question)

    user_vector = vectorizer.transform([processed_input])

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

# Send Message
def send_message():

    user_input = entry_box.get()

    if user_input.strip() == "":
        return

    chat_area.insert(tk.END, f"You: {user_input}\n")

    response = get_response(user_input)

    chat_area.insert(tk.END, f"Bot: {response}\n\n")

    entry_box.delete(0, tk.END)

# GUI Window
root = tk.Tk()
root.title("🤖 Smart FAQ Chatbot")
root.geometry("600x500")

# Heading
heading = tk.Label(
    root,
    text="🤖 Smart FAQ Chatbot",
    font=("Arial", 16, "bold")
)
heading.pack(pady=10)

# Chat Area
chat_area = scrolledtext.ScrolledText(
    root,
    wrap=tk.WORD,
    width=70,
    height=20
)
chat_area.pack(padx=10, pady=10)

chat_area.insert(
    tk.END,
    "Bot: Hello! Ask me anything about orders, delivery, returns, or support.\n\n"
)

# Input Box
entry_box = tk.Entry(
    root,
    width=50,
    font=("Arial", 12)
)
entry_box.pack(side=tk.LEFT, padx=10, pady=10)

# Send Button
send_button = tk.Button(
    root,
    text="Send",
    command=send_message
)
send_button.pack(side=tk.LEFT)

root.mainloop()