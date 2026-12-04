import numpy as np


# Find the nearest codeword for EVERY vector at once
def find_nearest(vectors, codebook):

    vectors = vectors.astype(float)

    # Smallest distance found so far for each vector
    best_distance = np.full(len(vectors), np.inf)

    # Index of the closest codeword found so far for each vector
    best_index = np.zeros(len(vectors), dtype=int)

    # Loop over the codewords only (K is small)
    for k in range(len(codebook)):

        # Squared Euclidean distance between all vectors and codeword k
        distance = np.sum((vectors - codebook[k]) ** 2, axis=1)

        # Which vectors are closer to codeword k than to the previous best?
        closer = distance < best_distance

        best_distance[closer] = distance[closer]
        best_index[closer] = k

    return best_index


# Generate the codebook using K-Means
def generate_codebook(vectors, K, max_iterations=100, tolerance=0.0001):

    if K <= 0 or K > len(vectors):
        raise ValueError("Invalid codebook size")

    vectors = vectors.astype(float)

    # Initialize K random vectors from the image vectors
    random_indices = np.random.choice(len(vectors), K, replace=False)

    codebook = vectors[random_indices]

    old_error = None

    for iteration in range(max_iterations):

        # Assign each vector to its nearest codeword
        labels = find_nearest(vectors, codebook)

        # Average squared error between each vector and its codeword
        error = np.mean((vectors - codebook[labels]) ** 2)

        # Stop when the error is almost not improving anymore
        if old_error is not None and (old_error - error) <= tolerance * old_error:
            break

        # Update each codeword to be the average of its cluster
        for i in range(K):

            cluster = vectors[labels == i]

            if len(cluster) > 0:
                codebook[i] = np.mean(cluster, axis=0)

        old_error = error

    print("K-Means stopped after", iteration + 1, "iterations")

    return codebook


# Encode vectors using the codebook
def encode_vectors(vectors, codebook):

    return find_nearest(vectors, codebook)
