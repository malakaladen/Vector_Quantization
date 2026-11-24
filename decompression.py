
import math
import struct


# Decompress the binary stream and return indices
def decompress_indices(stream_path):

    with open(stream_path, "rb") as file:

        # Read metadata
        header = file.read(36)

        magic, original_h, original_w, block_h, block_w, padded_h, padded_w, K, count = struct.unpack(
            ">4s8I", header
        )

        if magic != b"VQ01":
            raise ValueError("Invalid compressed file")

        # Calculate bits per index
        if K == 1:
            bits = 1
        else:
            bits = math.ceil(math.log2(K))

        # Read binary data
        binary_data = file.read()

    # Convert bytes to binary string
    binary_stream = ""

    for byte in binary_data:
        binary_stream += format(byte, '08b')

    # Read each index
    indices = []

    for i in range(count):

        start = i * bits
        end = start + bits

        index = int(binary_stream[start:end], 2)

        if index >= K:
            raise ValueError("Invalid index in binary stream")

        indices.append(index)

    # Save image information
    metadata = {
        "original_h": original_h,
        "original_w": original_w,
        "block_h": block_h,
        "block_w": block_w,
        "padded_h": padded_h,
        "padded_w": padded_w,
        "K": K,
        "count": count
    }

    return indices, metadata
