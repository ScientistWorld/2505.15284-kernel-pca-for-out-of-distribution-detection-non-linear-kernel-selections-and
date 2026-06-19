#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.98 GB
# Estimated disk usage after extraction: 1.35 GB
#
# This portability script should fetch resources into workspace-local paths
# such as data/downloads/ and checkpoints/ so a future user with only this
# repository can recreate the environment.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -e data/downloads/cifar-10-batches-py ]; then
  wget -O data/downloads/cifar-10-python.tar.gz https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
  tar -xzf data/downloads/cifar-10-python.tar.gz -C data/downloads
fi

if [ ! -e data/downloads/cifar-100-python ]; then
  wget -O data/downloads/cifar-100-python.tar.gz https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz
  tar -xzf data/downloads/cifar-100-python.tar.gz -C data/downloads
fi

mkdir -p data/downloads/svhn
if [ ! -e data/downloads/svhn/test_32x32.mat ]; then
  wget -O data/downloads/svhn/test_32x32.mat http://ufldl.stanford.edu/housenumbers/test_32x32.mat
fi

if [ ! -e data/downloads/dtd/dtd/images ]; then
  mkdir -p data/downloads/dtd
  wget -O data/downloads/dtd/dtd-r1.0.1.tar.gz https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz
  tar -xzf data/downloads/dtd/dtd-r1.0.1.tar.gz -C data/downloads/dtd
fi
