from PIL import Image, ImageOps
import numpy as np


# Read the image
def load_image(path):
    image = Image.open(path)
    image = ImageOps.exif_transpose(image)  # respect the EXIF rotation tag
    image = image.convert("L")
    image = np.array(image)

    return image


# Check block dimensions
def validate_block_size(block_h, block_w):

    if block_h <= 0 or block_w <= 0:
        raise ValueError("Block dimensions must be positive")

    return True


# Add padding to the image if needed
def pad_image(image, block_h, block_w):

    validate_block_size(block_h, block_w)

    height, width = image.shape

    new_height = height
    new_width = width

    # Calculate the new dimensions
    while new_height % block_h != 0:
        new_height += 1

    while new_width % block_w != 0:
        new_width += 1

    # Create a new image with zeros
    padded_image = np.zeros((new_height, new_width), dtype=np.uint8)

    # Copy the original image
    padded_image[:height, :width] = image

    return padded_image


# Split image into blocks and convert them into vectors
def image_to_vectors(image, block_h, block_w):

    validate_block_size(block_h, block_w)

    height, width = image.shape

    if height % block_h != 0 or width % block_w != 0:
        raise ValueError("Image must be padded first")

    vectors = []

    for i in range(0, height, block_h):

        for j in range(0, width, block_w):

            block = image[i:i + block_h, j:j + block_w]

            vector = block.flatten()

            vectors.append(vector)

    return np.array(vectors)