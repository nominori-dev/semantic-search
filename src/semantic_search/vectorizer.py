
# main idea is to create bag of words with every each word appearance in the document (how many times each word appears).
# order of words is not important, only the count of each word matters.

def vectorize(tokens: list[str], vocabulary: dict[str, int]) -> list[int]:
    vector = [0] * len(vocabulary) # size of vector is equal to the size of the vocabulary
    for token in tokens:
        if token in vocabulary:
            index = vocabulary[token]
            vector[index] += 1
    return vector