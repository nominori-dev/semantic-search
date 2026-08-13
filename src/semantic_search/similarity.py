import numpy as np

def dot_product_numpy(vector1: list[int | float], vector2: list[int | float]) -> float:
    vector1_np = np.array(vector1)
    vector2_np = np.array(vector2)
    return float(np.dot(vector1_np, vector2_np))

def dot_product(vector1: list[int | float], vector2: list[int | float]) -> float:
    if len(vector1) != len(vector2):
        raise ValueError("Vectors must be of the same length")

    result = 0.0
    for i in range (len(vector1)):
        result += vector1[i] * vector2[i]

    return result

def norm(vector1: list[int | float]) -> float:
    return float(np.linalg.norm(np.array(vector1)))

def cosine_similarity(vector1: list[int | float], vector2: list[int | float]) -> float:
    vector1_np = np.array(vector1)
    vector2_np = np.array(vector2)
    denominator = np.linalg.norm(vector1_np) * np.linalg.norm(vector2_np)
    if denominator == 0:
        return 0.0
    
    return float(np.dot(vector1_np, vector2_np) / denominator)