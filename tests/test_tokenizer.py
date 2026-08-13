from semantic_search.tokenizer import tokenize

def test_simple_sentence():
    text = "This is a simple sentence."
    expected_tokens = ["this", "is", "a", "simple", "sentence"]
    assert tokenize(text) == expected_tokens

def test_sentence_with_punctuation():
    text = "Hello, world! This is a test."
    expected_tokens = ["hello", "world", "this", "is", "a", "test"]
    assert tokenize(text) == expected_tokens

def test_sentence_with_numbers():
    text = "There are 2 apples and 3 oranges."
    expected_tokens = ["there", "are", "2", "apples", "and", "3", "oranges"]
    assert tokenize(text) == expected_tokens

def test_sentence_with_special_characters():
    text = "Special characters: @#$%^&*()!"
    expected_tokens = ["special", "characters"]
    assert tokenize(text) == expected_tokens

def test_empty_string():
    text = ""
    expected_tokens = []
    assert tokenize(text) == expected_tokens

def test_sentence_with_mixed_case():
    text = "This Is A Mixed Case Sentence."
    expected_tokens = ["this", "is", "a", "mixed", "case", "sentence"]
    assert tokenize(text) == expected_tokens