
from PIL import Image
import numpy as np


# Rebuild the image from vectors
def vectors_to_image(vectors, padded_h, padded_w, block_h, block_w):

    image = np.zeros((padded_h, padded_w), dtype=np.uint8)

    index = 0

    for i in range(0, padded_h, block_h):

        for j in range(0, padded_w, block_w):

            block = vectors[index].reshape(block_h, block_w)

            image[i:i + block_h, j:j + block_w] = block

            index += 1

    return image


# Remove padding and restore original image dimensions
def remove_padding(image, original_h, original_w):

    image = image[:original_h, :original_w]

    return image


# Save the reconstructed image
def save_image(image, path):

    result = Image.fromarray(image)

    result.save(path)
