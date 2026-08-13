from flask import Flask, render_template, request
import torch
import re
import contractions
import emoji

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


app = Flask(__name__)


# ==================================================
# MODEL PATH
# ==================================================

MODEL_PATH = "./distilbert_sentiment_model"


# ==================================================
# LOAD TOKENIZER
# ==================================================

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH
)


# ==================================================
# LOAD MODEL
# ==================================================

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.eval()


# ==================================================
# LABELS
# ==================================================

id2label = {
    0: "Negative",
    1: "Neutral",
    2: "Positive"
}


# ==================================================
# TEXT PREPROCESSING
# ==================================================

def preprocess_text(text):

    text = str(text)

    # Lowercase
    text = text.lower()

    # Expand contractions
    text = contractions.fix(text)

    # Remove HTML tags
    text = re.sub(
        r"<[^>]+>",
        " ",
        text
    )

    # Remove URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    # Convert emojis to text
    text = emoji.demojize(
        text,
        delimiters=(" ", " ")
    )

    # Remove unnecessary special characters
    text = re.sub(
        r"[^a-zA-Z0-9\s.,!?'\-:]",
        " ",
        text
    )

    # Remove extra whitespace
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ==================================================
# SENTIMENT PREDICTION
# ==================================================

def predict_sentiment(text):

    # Preprocess
    cleaned_text = preprocess_text(text)

    # Tokenization
    inputs = tokenizer(
        cleaned_text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )

    # Prediction
    with torch.no_grad():

        outputs = model(**inputs)

    # Convert logits to probabilities
    probabilities = torch.softmax(
        outputs.logits,
        dim=1
    )

    # Highest probability
    confidence, predicted_class = torch.max(
        probabilities,
        dim=1
    )

    predicted_class = predicted_class.item()

    confidence = confidence.item() * 100

    sentiment = id2label[predicted_class]

    return sentiment, confidence


# ==================================================
# HOME ROUTE
# ==================================================

@app.route("/", methods=["GET", "POST"])
def home():

    sentiment = None
    confidence = None
    review = ""

    if request.method == "POST":

        review = request.form.get(
            "review",
            ""
        ).strip()

        if review:

            sentiment, confidence = predict_sentiment(
                review
            )

    return render_template(
        "index.html",
        sentiment=sentiment,
        confidence=confidence,
        review=review
    )


# ==================================================
# RUN APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )