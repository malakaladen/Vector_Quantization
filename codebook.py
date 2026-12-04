
import numpy as np


def find_nearest(vectors, codebook):

    best_index = np.zeros(len(vectors), dtype=int)

    for i in range(len(vectors)):

        best_distance = np.sum(np.abs(vectors[i] - codebook[0]))
        best_index[i] = 0

        for k in range(1, len(codebook)):

            distance = np.sum(np.abs(vectors[i] - codebook[k]))

            if distance < best_distance:
                best_distance = distance
                best_index[i] = k

    return best_index


def generate_codebook(vectors, K, delta=1, max_iterations=100):

    if K <= 0 or K > len(vectors) or (K & (K - 1)) != 0:
        raise ValueError("K must be a positive power of 2 and not exceed the number of vectors")

    vectors = vectors.astype(float)

    initial_centroid = np.mean(vectors, axis=0)
    codebook = np.array([initial_centroid])

    while len(codebook) < K:

        new_codebook = []

        for centroid in codebook:
            new_codebook.append(centroid - delta)
            new_codebook.append(centroid + delta)

        codebook = np.array(new_codebook)

        old_labels = None

        for iteration in range(max_iterations):

            labels = find_nearest(vectors, codebook)

            updated_codebook = codebook.copy()

            for i in range(len(codebook)):

                cluster = vectors[labels == i]

                if len(cluster) > 0:
                    updated_codebook[i] = np.mean(cluster, axis=0)

            if old_labels is not None and np.array_equal(labels, old_labels):
                codebook = updated_codebook
                break

            old_labels = labels.copy()
            codebook = updated_codebook

    return codebook


def encode_vectors(vectors, codebook):

    return find_nearest(vectors, codebook)
