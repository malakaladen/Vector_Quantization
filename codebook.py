
import numpy as np


# Calculate Euclidean distance between two vectors
def calculate_distance(vector1, vector2):

    distance = 0

    for i in range(len(vector1)):
        distance += (vector1[i] - vector2[i]) ** 2

    return distance


# Generate the codebook using K-Means
def generate_codebook(vectors, K):

    if K <= 0 or K > len(vectors):
        raise ValueError("Invalid codebook size")

    # Initialize K random vectors from the image vectors
    random_indices = np.random.choice(len(vectors), K, replace=False)

    codebook = vectors[random_indices].astype(float)

    # Repeat until the codebook stops changing
    for iteration in range(100):

        clusters = []

        # Create K empty clusters
        for i in range(K):
            clusters.append([])

        # Assign each vector to its nearest codebook vector
        for vector in vectors:

            distances = []

            for codeword in codebook:
                distances.append(calculate_distance(vector, codeword))

            nearest_index = distances.index(min(distances))

            clusters[nearest_index].append(vector)

        # Update codebook vectors
        new_codebook = []

        for i in range(K):

            if len(clusters[i]) > 0:
                average = np.mean(clusters[i], axis=0)
                new_codebook.append(average)

            else:
                new_codebook.append(codebook[i])

        new_codebook = np.array(new_codebook)

        # Check if the codebook has stopped changing
        if np.allclose(codebook, new_codebook):
            break

        codebook = new_codebook

    return codebook


# Encode vectors using the codebook
def encode_vectors(vectors, codebook):

    indices = []

    for vector in vectors:

        distances = []

        for codeword in codebook:
            distances.append(calculate_distance(vector, codeword))

        nearest_index = distances.index(min(distances))

        indices.append(nearest_index)

    return np.array(indices)
