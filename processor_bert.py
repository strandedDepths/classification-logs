# Second stage of the hybrid classification pipeline.
# Handles log messages that are too varied for regex rules but have enough
# labeled training data to support a supervised ML approach.
#
# Architecture:
#   1. Sentence Transformer (all-MiniLM-L6-v2) converts the log text into a
#      dense semantic embedding vector.
#   2. A pre-trained Logistic Regression model (log_classifier.joblib) predicts
#      the category from that embedding.
#
# The model is trained separately (see training/ folder) and loaded once at
# module import time so it is ready to serve without re-loading on each call.


import joblib
from sentence_transformers import SentenceTransformer

# Load the lightweight sentence embedding model.
# 'all-MiniLM-L6-v2' produces 384-dimensional vectors and is a good balance
# between speed and semantic quality for short log messages.

transformer_model = SentenceTransformer('all-MiniLM-L6-v2')  # Lightweight embedding model
classifier_model = joblib.load("models/log_classifier.joblib")


def classify_with_bert(log_message):
    """
    Classify a log message using Sentence Transformer embeddings + Logistic Regression.

    Steps:
        1. Encode the log message into a semantic embedding vector.
        2. Get class probabilities from the Logistic Regression model.
        3. If the maximum probability is below 0.5, the model is not confident
           enough and we return "Unclassified" rather than risk a wrong label.
        4. Otherwise, return the predicted class label.

    Args:
        log_message (str): The raw log text to classify.

    Returns:
        str: Predicted category label, or "Unclassified" if confidence is too low.
    """
    # encode() expects a list; we wrap the single message and get back shape (1, 384)
    embeddings = transformer_model.encode([log_message])
    # predict_proba returns a (1, n_classes) array; take the first (and only) row
    probabilities = classifier_model.predict_proba(embeddings)[0]
    # Confidence gate: avoid returning a noisy label when the model is unsure
    if max(probabilities) < 0.5:
        return "Unclassified"
    
    # Return the label with the highest probability
    predicted_label = classifier_model.predict(embeddings)[0]
    
    return predicted_label


if __name__ == "__main__":
    logs = [
        "alpha.osapi_compute.wsgi.server - 12.10.11.1 - API returned 404 not found error",
        "GET /v2/3454/servers/detail HTTP/1.1 RCODE   404 len: 1583 time: 0.1878400",
        "System crashed due to drivers errors when restarting the server",
        "Hey bro, chill ya!",
        "Multiple login failures occurred on user 6454 account",
        "Server A790 was restarted unexpectedly during the process of data transfer"
    ]
    for log in logs:
        label = classify_with_bert(log)
        print(log, "->", label)