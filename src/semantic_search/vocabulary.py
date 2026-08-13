def build_vocabulary(tokens: list[str]) -> dict[str, int]:
    vocabulary = {}
    for token in tokens:
        if token not in vocabulary:
            vocabulary[token] = len(vocabulary)
    return vocabulary

def build_vocabulary_from_docs(docs: list[list[str]]) -> dict[str, int]:
    vocabulary = {}
    for doc in docs:
        for token in doc:
            if token not in vocabulary:
                vocabulary[token] = len(vocabulary)
    return vocabulary