
import numpy as np


# Save the codebook to a file
def save_codebook(codebook, path):

    with open(path, "wb") as file:
        np.save(file, codebook)


# Load the codebook from a file
def load_codebook(path):

    with open(path, "rb") as file:
        codebook = np.load(file)

    return codebook
