
import math
import struct


def decompress_indices(stream_path):

    with open(stream_path, "rb") as file:

        header = file.read(32)

        original_h, original_w, block_h, block_w, padded_h, padded_w, K, count = struct.unpack(
            ">8I", header
        )


        if K == 1:
            bits = 1
        else:
            bits = math.ceil(math.log2(K))

        binary_data = file.read()

    binary_stream = ""

    for byte in binary_data:
        binary_stream += format(byte, '08b')

    indices = []

    for i in range(count):

        start = i * bits
        end = start + bits

        index = int(binary_stream[start:end], 2)

        if index >= K:
            raise ValueError("Invalid index in binary stream")

        indices.append(index)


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
