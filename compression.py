import math
import struct
import os


# Compress indices and save them as a binary stream
def compress_indices(indices, K, output_path,
                    original_h, original_w,
                    block_h, block_w,
                    padded_h, padded_w):

    if K == 1:
        bits = 1
    else:
        bits = math.ceil(math.log2(K))

    count = len(indices)

    binary_stream = ""

    for index in indices:

        binary_index = format(int(index), '0' + str(bits) + 'b')

        binary_stream += binary_index


    while len(binary_stream) % 8 != 0:
        binary_stream += '0'


    binary_data = bytearray()

    for i in range(0, len(binary_stream), 8):

        byte = binary_stream[i:i + 8]

        binary_data.append(int(byte, 2))

    with open(output_path, "wb") as file:

        file.write(struct.pack(
            ">8I",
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


def calculate_compression_ratio(original_size, compressed_path, codebook_path):

    compressed_size = os.path.getsize(compressed_path)

    codebook_size = os.path.getsize(codebook_path)

    total_size = compressed_size + codebook_size

    ratio = original_size / total_size

    return ratio, compressed_size, codebook_size
