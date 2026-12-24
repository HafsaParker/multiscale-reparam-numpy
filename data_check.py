"""Train/test split-disjointness assertion (R1-m1).

Confirms zero overlap between the 60k Fashion-MNIST training images and the 10k test
images by hashing each raw image. Exits non-zero if any test image also appears in train.

    python data_check.py --data data
"""
import argparse
import hashlib
import os

import numpy as np

from train import load_fmnist


def row_hashes(x):
    # hash the raw bytes of each image
    return {hashlib.md5(img.tobytes()).hexdigest() for img in x}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    a = ap.parse_args()
    xtr, ytr, xte, yte = load_fmnist(a.data)
    assert len(xtr) == 60000 and len(xte) == 10000, (len(xtr), len(xte))
    htr, hte = row_hashes(xtr), row_hashes(xte)
    overlap = htr & hte
    print(f"train images: {len(xtr)}  unique: {len(htr)}")
    print(f"test images:  {len(xte)}  unique: {len(hte)}")
    print(f"train/test overlap: {len(overlap)} images")
    assert len(overlap) == 0, f"SPLIT NOT DISJOINT: {len(overlap)} shared images"
    print("PASS: train and test sets are disjoint")


if __name__ == "__main__":
    main()
