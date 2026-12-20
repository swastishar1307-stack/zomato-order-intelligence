"""Grounded answers (Part D task 4): retrieve with the best retriever, build the RAG prompt, generate.
Generation is the deterministic stub from the brief: the top retrieved policy text is returned verbatim."""
REFUSAL = "I don't have information about that. Please contact support."
RAG_PROMPT_PATH = "prompts/rag_answer.txt"


def build_prompt(question, context_docs):
    template = open(RAG_PROMPT_PATH, encoding="utf-8").read()
    context = "\n".join(f"[{doc_id}] {text}" for doc_id, text in context_docs)
    return template.replace("{context}", context).replace("{question}", question)


def answer(question, index, retriever="hybrid", threshold=0.25):
    """Refuse if the best dense cosine similarity is below the threshold; otherwise answer from the policies."""
    dense = index.dense(question, 1)
    top_sim = dense[0][1] if dense else 0.0
    if top_sim < threshold:
        return {"answer": REFUSAL, "refused": True, "sources": [], "similarity": top_sim, "prompt": None, "retriever": retriever}
    ranked = index.search(retriever, question, 3)
    if not ranked:
        return {"answer": REFUSAL, "refused": True, "sources": [], "similarity": top_sim, "prompt": None, "retriever": retriever}
    context = [(i, index.text_by_id[i]) for i, _ in ranked]
    prompt = build_prompt(question, context)
    text = context[0][1]                                  # stub generation: the top policy text, verbatim
    return {"answer": text, "refused": False, "sources": [context[0][0]], "similarity": top_sim, "prompt": prompt, "retriever": retriever}
