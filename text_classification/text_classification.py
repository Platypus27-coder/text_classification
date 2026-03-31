import string
import numpy as np
import nltk
import pandas as pd
import streamlit as st

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import  MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer
nltk.download('stopwords')
nltk.download('punkt')
nltk.download('punkt_tab')

## data preprocessing
def lowcase(text):
    return text.lower()

def punctuation_removal(text):
    translator = str.maketrans('', '', string.punctuation)
    return text.translate(translator)

def tokenize(text):
    return word_tokenize(text)

def remove_stop_words(tokens):
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word for word in tokens if word not in stop_words]
    return filtered_tokens

def stemming(tokens):
    stemmer = nltk.PorterStemmer()
    return [stemmer.stem(token) for token in tokens]

def process_text(text):
    text = lowcase(text)
    text = punctuation_removal(text)
    tokens = tokenize(text)
    filter_tokens = remove_stop_words(tokens)
    final_tokens = stemming(filter_tokens)
    return " ".join(final_tokens)

# Train model
@st.cache_resource
def load_and_train_model():
    data_frame = pd.read_csv('2cls_spam_text_cls.csv')
    Messages = data_frame['Message'].astype(str).values.tolist()
    labels = data_frame['Category'].values.tolist()
    Messages = [process_text(message) for message in Messages]
    le = LabelEncoder()
    y = le.fit_transform(labels)
    VAL_SIZE = 0.2
    TEST_SIZE = 0.125
    X_train_text, X_val_text, y_train, y_val = train_test_split(
        Messages, y, test_size=VAL_SIZE, shuffle=True, random_state=0, stratify=y
    )
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_train_text, y_train, test_size=TEST_SIZE, shuffle=True, random_state=0, stratify=y_train
    )

    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(X_train_text)
    X_val = vectorizer.transform(X_val_text)
    X_test= vectorizer.transform(X_test_text)

    clf =  MultinomialNB()
    clf.fit(X_train, y_train)

    y_val_pred = clf.predict(X_val)
    y_test_pred = clf.predict(X_test)

    val_acc = accuracy_score(y_val, y_val_pred)
    test_acc = accuracy_score(y_test, y_test_pred)

    return clf, vectorizer, le, val_acc, test_acc

# Predict
def predict_text(text, clf, vectorizer, le):
    processed_text = process_text(text)
    feature_text = vectorizer.transform([processed_text])
    prediction = clf.predict(feature_text)
    prediction_cls = le.inverse_transform(prediction)[0]
    return prediction_cls

# Streamlit UI
st.title("Spam Text Classification")

st.write("Ứng dụng phân loại tin nhắn spam/ham (tf-idf).")

clf, vectorizer, le, val_acc, test_acc = load_and_train_model()

st.subheader("Kết quả huấn luyện")
st.write(f"Validation accuracy: {val_acc:.4f}")
st.write(f"Test accuracy: {test_acc:.4f}")

user_input = st.text_input("Nhập nội dung tin nhắn:", value="I am actually thinking a way of doing something useful")

if st.button("Dự đoán"):
    prediction_cls = predict_text(user_input, clf, vectorizer, le)
    st.success(f"Kết quả dự đoán: {prediction_cls}")