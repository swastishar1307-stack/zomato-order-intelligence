"""Rebuild the persisted ChromaDB collection with one command (the chroma_store folder is not committed).
    $env:PYTHONPATH = "."
    python scripts/partD_build_index.py"""
from src.retrieval import SupportIndex

index = SupportIndex(rebuild=True)
dim, max_dev = index.assert_embeddings()
print(f"Collection '{index.collection.name}' rebuilt: {index.collection.count()} documents, vector dimension {dim}, "
      f"largest deviation of a vector length from 1 = {max_dev:.1e}")
