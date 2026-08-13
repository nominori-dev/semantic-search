from semantic_search.vocabulary import build_vocabulary, build_vocabulary_from_docs

def test_build_vocabulary():
    tokens = ["this", "is", "a", "test", "this", "is", "only", "a", "test"]
    expected_vocabulary = {
        "this": 0,
        "is": 1,
        "a": 2,
        "test": 3,
        "only": 4
    }
    assert build_vocabulary(tokens) == expected_vocabulary

def test_build_vocabulary_empty():
    tokens = []
    expected_vocabulary = {}
    assert build_vocabulary(tokens) == expected_vocabulary

def test_build_vocabulary_unique_tokens():
    tokens = ["unique", "tokens", "only"]
    expected_vocabulary = {
        "unique": 0,
        "tokens": 1,
        "only": 2
    }
    assert build_vocabulary(tokens) == expected_vocabulary

def test_build_vocabulary_repeated_tokens():
    tokens = ["repeat", "repeat", "repeat"]
    expected_vocabulary = {
        "repeat": 0
    }
    assert build_vocabulary(tokens) == expected_vocabulary

# build from docs check

def test_build_vocabulary_from_docs():
    documents = [
        ["this", "is", "the", "first", "document"],
        ["this", "document", "is", "the", "second", "document"],
        ["and", "this", "is", "the", "third", "one"],
        ["is", "this", "the", "first", "document"],
    ]
    expected_vocabulary = {
        "this": 0,
        "is": 1,
        "the": 2,
        "first": 3,
        "document": 4,
        "second": 5,
        "and": 6,
        "third": 7,
        "one": 8
    }
    assert build_vocabulary_from_docs(documents) == expected_vocabulary

def test_build_vocabulary_from_docs_empty():
    documents = []
    expected_vocabulary = {}
    assert build_vocabulary_from_docs(documents) == expected_vocabulary

def test_build_vocabulary_from_docs_unique_tokens():
    documents = [
        ["unique", "tokens"],
        ["only", "unique", "tokens"]
    ]
    expected_vocabulary = {
        "unique": 0,
        "tokens": 1,
        "only": 2
    }
    assert build_vocabulary_from_docs(documents) == expected_vocabulary

def test_build_vocabulary_from_docs_repeated_tokens():
    documents = [
        ["repeat", "repeat"],
        ["repeat", "repeat"]
    ]
    expected_vocabulary = {
        "repeat": 0
    }
    assert build_vocabulary_from_docs(documents) == expected_vocabulary

def test_build_vocabulary_from_docs_mixed():
    documents = [
        ["this", "is", "a", "test"],
        ["this", "test", "is", "only", "a", "test"]
    ]
    expected_vocabulary = {
        "this": 0,
        "is": 1,
        "a": 2,
        "test": 3,
        "only": 4
    }
    assert build_vocabulary_from_docs(documents) == expected_vocabulary