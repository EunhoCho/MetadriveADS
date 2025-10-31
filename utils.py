import os
import pickle

import zstandard as zstd


def make_directories(path):
    dir_path = os.path.dirname(path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)

def store_object(obj, path):
    make_directories(path)
    with open(path, 'wb') as f:
        cctx = zstd.ZstdCompressor()
        with cctx.stream_writer(f) as writer:
            pickle.dump(obj, writer)


def import_object(path):
    with open(path, 'rb') as f:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(f) as reader:
            loaded_object = pickle.load(reader)

    return loaded_object
