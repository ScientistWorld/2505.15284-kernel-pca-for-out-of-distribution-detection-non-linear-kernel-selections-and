#!/bin/bash
# Fetch the raw sources of the hidden test set into eval/test/_cache/ (gitignored).
# Only needed to rebuild eval/test/hidden_features.npz with eval/test/build_splits.py;
# the hidden test itself reads the committed hidden_features.npz.
set -euo pipefail
cd "$(dirname "$0")/../.."
C=eval/test/_cache
mkdir -p "$C"
if [ ! -f "$C/cifar-10-batches-py/test_batch" ]; then
  wget -q -O "$C/cifar-10-python.tar.gz" https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
  tar -xzf "$C/cifar-10-python.tar.gz" -C "$C" cifar-10-batches-py/test_batch cifar-10-batches-py/batches.meta
  rm -f "$C/cifar-10-python.tar.gz"
fi
if [ ! -f "$C/cifar-100-python/test" ]; then  # hidden near-OOD source
  wget -q -O "$C/cifar-100-python.tar.gz" https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz
  tar -xzf "$C/cifar-100-python.tar.gz" -C "$C" cifar-100-python/test cifar-100-python/meta
  rm -f "$C/cifar-100-python.tar.gz"
fi
mkdir -p "$C/svhn"
[ -f "$C/svhn/test_32x32.mat" ] || wget -q -O "$C/svhn/test_32x32.mat" http://ufldl.stanford.edu/housenumbers/test_32x32.mat
if [ ! -d "$C/LSUN" ]; then
  curl -sL -o "$C/LSUN.tar.gz" "https://www.dropbox.com/s/fhtsw1m3qxlwj6h/LSUN.tar.gz?dl=1" && tar -xzf "$C/LSUN.tar.gz" -C "$C" && rm -f "$C/LSUN.tar.gz"
fi
if [ ! -d "$C/iSUN" ]; then
  curl -sL -o "$C/iSUN.tar.gz" "https://www.dropbox.com/s/ssz7qxfqae0cca5/iSUN.tar.gz?dl=1" && tar -xzf "$C/iSUN.tar.gz" -C "$C" && rm -f "$C/iSUN.tar.gz"
fi
if [ ! -d "$C/dtd/dtd/images" ]; then
  mkdir -p "$C/dtd"
  wget -q -O "$C/dtd/dtd-r1.0.1.tar.gz" https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz
  tar -xzf "$C/dtd/dtd-r1.0.1.tar.gz" -C "$C/dtd" && rm -f "$C/dtd/dtd-r1.0.1.tar.gz"
fi
if [ ! -d "$C/places365/val_256" ]; then
  mkdir -p "$C/places365"
  curl -sL -o "$C/places365_val_256.tar" https://data.csail.mit.edu/places/places365/val_256.tar
  tar -xf "$C/places365_val_256.tar" -C "$C/places365" && rm -f "$C/places365_val_256.tar"
fi
echo "hidden sources ready in $C"
