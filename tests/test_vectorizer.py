from semantic_search.vectorizer import vectorize

def test_vectorize():
    tokens = ["this", "is", "a", "test", "this", "is", "only", "a", "test"]
    vocabulary = {
        "this": 0,
        "is": 1,
        "a": 2,
        "test": 3,
        "only": 4
    }
    expected_vector = [2, 2, 2, 2, 1]  # counts of each word in the vocabulary
    assert vectorize(tokens, vocabulary) == expected_vector

def test_vectorize_empty():
    tokens = []
    vocabulary = {
        "this": 0,
        "is": 1,
        "a": 2,
        "test": 3,
        "only": 4
    }
    expected_vector = [0, 0, 0, 0, 0]  # no words in the tokens
    assert vectorize(tokens, vocabulary) == expected_vector

def test_vectorize_with_unknown_tokens():
    tokens = ["this", "is", "a", "test", "unknown"]
    vocabulary = {
        "this": 0,
        "is": 1,
        "a": 2,
        "test": 3,
        "only": 4
    }
    expected_vector = [1, 1, 1, 1, 0]  # counts of known words, unknown words are ignored
    assert vectorize(tokens, vocabulary) == expected_vector

def test_vectorize_with_repeated_tokens():
    tokens = ["repeat", "repeat", "repeat"]
    vocabulary = {
        "repeat": 0,
        "once": 1
    }
    expected_vector = [3, 0]  # counts of each word in the vocabulary
    assert vectorize(tokens, vocabulary) == expected_vector