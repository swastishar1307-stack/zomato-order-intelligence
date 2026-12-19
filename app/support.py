"""Support assistant (free fallback version): TF-IDF retrieval over the help-centre corpus.
TF-IDF vectors with cosine similarity stand in for the sentence-embedding model, and the answer is the top
retrieved policy text returned verbatim (the deterministic stub from the brief)."""
import json

from sklearn.feature_extraction.text import TfidfVectorizer

HELP_CENTER_PATH = "data/help_center.json"
SIMILARITY_THRESHOLD = 0.20                       # below this the assistant refuses instead of guessing
REFUSAL = "I don't have information about that. Please contact support."


class SupportAssistant:
    def __init__(self, path=HELP_CENTER_PATH):
        docs = json.load(open(path, encoding="utf-8"))
        self.doc_ids = [d["doc_id"] for d in docs]
        self.texts = [d["text"] for d in docs]
        # each document is indexed as "<doc_id>: <text>" so customers can search by policy identifier
        self.indexed = [f"{d['doc_id']}: {d['text']}" for d in docs]
        self.vectorizer = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9]+",
                                          stop_words="english", sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(self.indexed)

    def retrieve(self, question):
        """Return (doc_id, policy text, cosine similarity) of the best matching document."""
        sims = (self.vectorizer.transform([question]) @ self.matrix.T).toarray()[0]
        i = int(sims.argmax())
        return self.doc_ids[i], self.texts[i], float(sims[i])