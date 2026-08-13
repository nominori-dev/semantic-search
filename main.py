from semantic_search.search import search


def main():
    query = input("Search: ")

    results = search(query, "corpus")

    for filename, score in results:
        print(f"{filename}: {score:.4f}")

if __name__ == "__main__":
    main()