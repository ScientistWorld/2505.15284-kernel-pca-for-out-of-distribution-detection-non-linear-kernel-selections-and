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
# Estimated total download size: 0.32 GB
# Estimated disk usage after extraction: 0.34 GB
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
