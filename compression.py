import math
import struct
import os


# Compress indices and save them as a binary stream
def compress_indices(indices, K, output_path,
                     original_h, original_w,
                     block_h, block_w,
                     padded_h, padded_w):

    # Calculate bits needed for each index
    if K == 1:
        bits = 1
    else:
        bits = math.ceil(math.log2(K))

    count = len(indices)

    # Convert indices to a packed bit stream (fast, numpy)
    import numpy as np
    idx = np.asarray(indices, dtype=np.uint32)
    bit_matrix = ((idx[:, None] >> np.arange(bits - 1, -1, -1)) & 1).astype(np.uint8)
    binary_data = np.packbits(bit_matrix.flatten()).tobytes()

    # Save metadata and binary stream
    with open(output_path, "wb") as file:

        file.write(struct.pack(
            ">4s8I",
            b"VQ01",
            original_h,
            original_w,
            block_h,
            block_w,
            padded_h,
            padded_w,
            K,
            count
        ))

        file.write(binary_data)


# Calculate compression ratio
def calculate_compression_ratio(original_size, compressed_path, codebook_path):

    compressed_size = os.path.getsize(compressed_path)

    codebook_size = os.path.getsize(codebook_path)

    total_size = compressed_size + codebook_size

    ratio = original_size / total_size

    return ratio, compressed_size, codebook_size