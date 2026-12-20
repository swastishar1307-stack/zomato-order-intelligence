"""Retrieval for the support assistant (Part D).

Free fallback path from the brief: TF-IDF vectors with cosine similarity stand in for the sentence-embedding model
("dense" below), stored in a persisted ChromaDB collection that uses cosine distance. BM25, reciprocal-rank-fusion
hybrid retrieval and metrics are implemented here too. No cross-encoder is used, so row (d) equals row (c)."""
import json
import math
import re
import shutil

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

HELP_CENTER_PATH = "data/help_center.json"
CHROMA_PATH = "chroma_store"
COLLECTION = "help_center"
TOKEN_RE = re.compile(r"[a-z0-9]+")           # splits on anything that is not a letter or a digit: ZPOL-GC-04 -> zpol, gc, 04


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def content_tokens(text):
    return [t for t in tokenize(text) if t not in ENGLISH_STOP_WORDS]


def load_docs(path=HELP_CENTER_PATH):
    return json.load(open(path, encoding="utf-8"))


def indexed_string(doc):
    """Every document is indexed as '<doc_id>: <text>' because customers quote policy identifiers."""
    return f"{doc['doc_id']}: {doc['text']}"


def recursive_split(text, chunk_size=300, separators=("\n\n", "\n", ". ", " ")):
    """A short recursive character splitter: split on the first separator that occurs, then pack pieces up to chunk_size."""
    if len(text) <= chunk_size:
        return [text]
    for sep in separators:
        if sep in text:
            parts, chunks, current = text.split(sep), [], ""
            for p in parts:
                candidate = p if not current else current + sep + p
                if len(candidate) <= chunk_size:
                    current = candidate
                else:
                    if current:
                        chunks.append(current)
                    current = p
            if current:
                chunks.append(current)
            out = []
            for c in chunks:
                out.extend(recursive_split(c, chunk_size, separators[1:]) if len(c) > chunk_size else [c])
            return out
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]


class Embedder:
    """TF-IDF vectors with unit length (normalised), used for documents AND queries."""

    def __init__(self, texts):
        self.vectorizer = TfidfVectorizer(lowercase=True, token_pattern=r"[a-z0-9]+", stop_words="english",
                                          sublinear_tf=True, norm="l2")
        self.vectorizer.fit(texts)
        self.dim = len(self.vectorizer.vocabulary_)

    def embed(self, texts):
        return self.vectorizer.transform(texts).toarray()


class BM25:
    """Okapi BM25: term frequency, inverse document frequency and length normalisation."""

    def __init__(self, texts, k1=1.5, b=0.75):
        self.docs = [content_tokens(t) for t in texts]
        self.k1, self.b = k1, b
        self.avgdl = sum(len(d) for d in self.docs) / len(self.docs)
        n = len(self.docs)
        df = {}
        for d in self.docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log((n - c + 0.5) / (c + 0.5) + 1) for t, c in df.items()}

    def scores(self, query):
        q = content_tokens(query)
        out = np.zeros(len(self.docs))
        for i, d in enumerate(self.docs):
            for t in set(q):
                if t in self.idf:
                    f = d.count(t)
                    if f:
                        out[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
        return out


def rrf(rankings, k=60, top=10):
    """Reciprocal rank fusion: score = sum over rankings of 1 / (k + rank), rank starting at 1."""
    score = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            score[doc_id] = score.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:top]


def rank_of(expected, ranked_ids):
    return ranked_ids.index(expected) + 1 if expected in ranked_ids else None


def hit_rate_at(ranks, k=3):
    return float(np.mean([r is not None and r <= k for r in ranks]))


def mrr(ranks):
    return float(np.mean([1 / r if r else 0.0 for r in ranks]))


class SupportIndex:
    """The persisted ChromaDB collection plus BM25 over the same '<doc_id>: <text>' strings."""

    def __init__(self, rebuild=True, chroma_path=CHROMA_PATH):
        import chromadb
        self.docs = load_docs()
        self.ids = [d["doc_id"] for d in self.docs]
        self.indexed = [indexed_string(d) for d in self.docs]
        self.text_by_id = {d["doc_id"]: d["text"] for d in self.docs}
        self.embedder = Embedder(self.indexed)
        self.vectors = self.embedder.embed(self.indexed)
        self.bm25 = BM25(self.indexed)
        self.client = chromadb.PersistentClient(path=chroma_path)
        if rebuild:
            try:
                self.client.delete_collection(COLLECTION)
            except Exception:
                pass
        self.collection = self.client.get_or_create_collection(COLLECTION, configuration={"hnsw": {"space": "cosine"}})
        if self.collection.count() == 0:
            self.collection.add(ids=self.ids, embeddings=self.vectors.tolist(), documents=self.indexed,
                                metadatas=[{"category": i.split("-")[1]} for i in self.ids])   # ZPOL-RF-01 -> RF

    # ---- checks required by the brief ----
    def assert_embeddings(self):
        norms = np.linalg.norm(self.vectors, axis=1)
        assert self.vectors.shape == (len(self.docs), self.embedder.dim), "unexpected embedding shape"
        assert np.all(np.abs(norms - 1.0) < 1e-6), "an embedding does not have unit length"
        return self.embedder.dim, float(np.abs(norms - 1).max())

    # ---- the four retrievers: each returns [(doc_id, score), ...] best first ----
    def dense(self, query, k=10, where=None):
        q = self.embedder.embed([query])
        res = self.collection.query(query_embeddings=q.tolist(), n_results=min(k, self.collection.count()), where=where)
        return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]     # similarity = 1 - cosine distance

    def bm25_search(self, query, k=10):
        s = self.bm25.scores(query)
        order = sorted(range(len(s)), key=lambda i: (-s[i], self.ids[i]))
        return [(self.ids[i], float(s[i])) for i in order if s[i] > 0][:k]            # only positive scores

    def hybrid(self, query, k=10):
        return rrf([[i for i, _ in self.dense(query, 10)], [i for i, _ in self.bm25_search(query, 10)]], k=60, top=k)

    def rerank(self, query, k=10):
        """No cross-encoder is available on this machine, so the re-ranked list equals the hybrid list (row d = row c)."""
        return self.hybrid(query, k)

    def search(self, name, query, k=10):
        return {"dense": self.dense, "bm25": self.bm25_search, "hybrid": self.hybrid, "rerank": self.rerank}[name](query, k)
