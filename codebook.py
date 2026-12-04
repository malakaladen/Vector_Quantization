import numpy as np


# Squared Euclidean distance between every vector and every codeword (vectorized)
def _distances(vectors, codebook):
    v = vectors.astype(np.float32)
    c = codebook.astype(np.float32)
    # |v - c|^2 = |v|^2 - 2 v.c + |c|^2
    return (v ** 2).sum(axis=1)[:, None] - 2 * v @ c.T + (c ** 2).sum(axis=1)[None, :]


# Index of the nearest codeword for each vector (processed in chunks to save memory)
def _nearest(vectors, codebook, chunk=4096):
    out = np.empty(len(vectors), dtype=np.int64)
    for s in range(0, len(vectors), chunk):
        out[s:s + chunk] = np.argmin(_distances(vectors[s:s + chunk], codebook), axis=1)
    return out


# Generate the codebook using K-Means
def generate_codebook(vectors, K, max_iter=100):

    if K <= 0 or K > len(vectors):
        raise ValueError("Invalid codebook size")

    random_indices = np.random.choice(len(vectors), K, replace=False)
    codebook = vectors[random_indices].astype(np.float64)

    for iteration in range(max_iter):

        labels = _nearest(vectors, codebook)

        new_codebook = codebook.copy()
        sums = np.zeros_like(codebook)
        np.add.at(sums, labels, vectors)
        counts = np.bincount(labels, minlength=K)
        nonempty = counts > 0
        new_codebook[nonempty] = sums[nonempty] / counts[nonempty][:, None]

        print(f"K-Means iteration {iteration + 1}/{max_iter}", end="\r")

        if np.allclose(codebook, new_codebook):
            break

        codebook = new_codebook

    print()
    return codebook


# Encode vectors using the codebook
def encode_vectors(vectors, codebook):
    return _nearest(vectors, codebook)