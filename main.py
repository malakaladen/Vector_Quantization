
import os
import numpy as np

from image_processing import load_image, pad_image, image_to_vectors
from reconstruction import vectors_to_image, remove_padding, save_image

from codebook import generate_codebook, encode_vectors
from codebook_io import save_codebook, load_codebook

from compression import compress_indices, calculate_compression_ratio
from decompression import decompress_indices


# Create output folder
os.makedirs("output", exist_ok=True)


while True:

    print("\n===== Vector Quantization =====")
    print("1. Compression")
    print("2. Decompression")
    print("3. Exit")

    choice = input("Choose an option: ")

    # Compression
    if choice == "1":

        image_path = input("Enter image path: ")

        block_h = int(input("Enter block height: "))
        block_w = int(input("Enter block width: "))

        K = int(input("Enter codebook size K: "))

        # Read image
        image = load_image(image_path)

        original_h, original_w = image.shape

        # Apply padding
        padded_image = pad_image(image, block_h, block_w)

        padded_h, padded_w = padded_image.shape

        # Convert image into vectors
        vectors = image_to_vectors(padded_image, block_h, block_w)

        # Generate codebook
        codebook = generate_codebook(vectors, K)

        # Encode vectors
        indices = encode_vectors(vectors, codebook)

        # Save codebook
        codebook_path = "output/codebook.bin"

        save_codebook(codebook, codebook_path)

        # Save compressed binary stream
        compressed_path = "output/compressed.bin"

        compress_indices(
            indices, K, compressed_path,
            original_h, original_w,
            block_h, block_w,
            padded_h, padded_w
        )

        # Calculate compression ratio
        original_size = os.path.getsize(image_path)

        ratio, compressed_size, codebook_size = calculate_compression_ratio(
            original_size, compressed_path, codebook_path
        )

        print("\nCompression completed successfully!")

        print("Original size:", original_size, "bytes")
        print("Compressed stream size:", compressed_size, "bytes")
        print("Codebook size:", codebook_size, "bytes")

        print("Total compressed size:", compressed_size + codebook_size, "bytes")

        print("Compression Ratio:", round(ratio, 2))


    # Decompression
    elif choice == "2":

        compressed_path = input("Enter compressed file path: ")
        codebook_path = input("Enter codebook file path: ")

        # Read compressed indices
        indices, metadata = decompress_indices(compressed_path)

        # Load codebook
        codebook = load_codebook(codebook_path)

        # Convert indices into vectors
        decoded_vectors = codebook[indices]

        # Convert pixel values to integers
        decoded_vectors = np.round(decoded_vectors)
        decoded_vectors = np.clip(decoded_vectors, 0, 255)
        decoded_vectors = decoded_vectors.astype(np.uint8)

        # Rebuild image
        image = vectors_to_image(
            decoded_vectors,
            metadata["padded_h"],
            metadata["padded_w"],
            metadata["block_h"],
            metadata["block_w"]
        )

        # Remove padding
        image = remove_padding(
            image,
            metadata["original_h"],
            metadata["original_w"]
        )

        # Save reconstructed image
        save_image(image, "output/reconstructed.png")

        print("\nDecompression completed successfully!")
        print("Image saved in output/reconstructed.png")


    # Exit
    elif choice == "3":

        print("Goodbye!")
        break

    else:

        print("Invalid choice. Please try again.")
