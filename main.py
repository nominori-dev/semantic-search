from semantic_search.tokenizer import tokenize
from semantic_search.vocabulary import build_vocabulary, build_vocabulary_from_docs


def main():
    print("semantic-search is running!")

if __name__ == "__main__":

    text = """
    This is a sample-text for testing the tokenizer function.
"""

    tokens = tokenize(text)
    vocabulary = build_vocabulary(tokens)
    print(vocabulary)

    documents = [
        ["this", "is", "the", "first", "document"],
        ["this", "document", "is", "the", "second", "document"],
        ["and", "this", "is", "the", "third", "one"],
        ["is", "this", "the", "first", "document"],
    ]

    print(build_vocabulary_from_docs(documents))

    #main()