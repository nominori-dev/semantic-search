from pathlib import Path
from semantic_search.vectorizer import vectorize
from semantic_search.similarity import cosine_similarity
from semantic_search.tokenizer import tokenize
import numpy as np

from semantic_search.vocabulary import build_vocabulary_from_docs

def load_documents(directory: str) -> list[list[str]]:
    documents = {}

    for path in Path(directory).rglob("*.md"):
        documents[path.name] = path.read_text(encoding="utf-8")

    return documents

def search(query: str, corpus_dir: str) -> list[tuple[str, float]]:
    documents = load_documents(corpus_dir)
    tokenized_documents = {
        name: tokenize(text)
        for name, text in documents.items()
    }

    vocabulary = build_vocabulary_from_docs(list(tokenized_documents.values()))

    document_vectors = {
        name: vectorize(tokens, vocabulary)
        for name, tokens in tokenized_documents.items()
    }

    query_tokens = tokenize(query)
    query_vector = vectorize(query_tokens, vocabulary)

    results = []
    for name, doc_vector in document_vectors.items():
        similarity = cosine_similarity(query_vector, doc_vector)
        results.append((name, similarity))

    return sorted(results, key=lambda result: result[1], reverse=True)