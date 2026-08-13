from semantic_search.tokenizer import tokenize


def main():
    print("semantic-search is running!")

if __name__ == "__main__":

    text = """
    This is a sample-text for testing the tokenizer function.
"""

    tokens = tokenize(text)
    print(tokens)

    #main()