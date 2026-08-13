from semantic_search.similarity import dot_product, dot_product_numpy

def test_dot_product():
    vector1 = [1, 2, 3]
    vector2 = [4, 5, 6]
    expected_result = 32  # 1*4 + 2*5 + 3*6
    assert dot_product(vector1, vector2) == expected_result

def test_dot_product_numpy():
    vector1 = [1, 2, 3]
    vector2 = [4, 5, 6]
    expected_result = 32  # 1*4 + 2*5 + 3*6
    assert dot_product_numpy(vector1, vector2) == expected_result

def test_dot_product_different_lengths():
    vector1 = [1, 2, 3]
    vector2 = [4, 5]
    try:
        dot_product(vector1, vector2)
        assert False, "Expected ValueError for vectors of different lengths"
    except ValueError:
        pass  # Expected exception

def test_dot_product_numpy_different_lengths():
    vector1 = [1, 2, 3]
    vector2 = [4, 5]
    try:
        dot_product_numpy(vector1, vector2)
        assert False, "Expected ValueError for vectors of different lengths"
    except ValueError:
        pass  # Expected exception