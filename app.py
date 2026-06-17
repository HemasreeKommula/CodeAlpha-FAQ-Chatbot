from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

faq_data = pd.read_csv("faq.csv")
faq_data = faq_data.dropna()

questions = faq_data["question"].astype(str)

vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

@app.route("/", methods=["GET", "POST"])
def home():

    response = ""

    if request.method == "POST":

        user_question = request.form["question"]

        user_vector = vectorizer.transform([user_question])

        similarity_scores = cosine_similarity(
            user_vector,
            question_vectors
        )

        best_match_index = similarity_scores.argmax()

        response = str(
            faq_data.iloc[best_match_index]["answer"]
        )

    return render_template(
        "index.html",
        response=response
    )

if __name__ == "__main__":
    app.run(debug=True)