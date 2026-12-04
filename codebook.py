
import numpy as np

def find_nearest(vectors, codebook):

    vectors = vectors.astype(float)

    best_distance = np.sum((vectors - codebook[0]) ** 2, axis=1)
    best_index = np.zeros(len(vectors), dtype=int)

    for k in range(1, len(codebook)):

        distance = np.sum((vectors - codebook[k]) ** 2, axis=1)

        closer = distance < best_distance

        best_distance[closer] = distance[closer]
        best_index[closer] = k

    return best_index


def generate_codebook(vectors, K, max_iterations=100, tolerance=0.0001):

    if K <= 0 or K > len(vectors):
        raise ValueError("Invalid codebook size")

    vectors = vectors.astype(float)

    random_indices = np.random.choice(len(vectors), K, replace=False)

    codebook = vectors[random_indices]

    old_error = None

    for iteration in range(max_iterations):

        labels = find_nearest(vectors, codebook)

        error = np.mean((vectors - codebook[labels]) ** 2)

        if old_error is not None and (old_error - error) <= tolerance * old_error:
            break

        for i in range(K):

            cluster = vectors[labels == i]

            if len(cluster) > 0:
                codebook[i] = np.mean(cluster, axis=0)

        old_error = error

    print("K-Means stopped after", iteration + 1, "iterations")

    return codebook


def encode_vectors(vectors, codebook):

    return find_nearest(vectors, codebook)
