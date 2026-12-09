#!/bin/bash
# Download every public artifact this gym needs into data/downloads/ (idempotent).
#
# Estimated total download size: ~0.8 GB (CIFAR-10 0.17 GB, CIFAR-100 0.17 GB, KNN-OOD checkpoint
# zip 0.44 GB, ODIN OOD validation sets 0.03 GB). Disk after extraction/cleanup: ~0.5 GB.
#
#  * CIFAR-10 training batches (the in-distribution fit set). Only the training batches are
#    extracted: the CIFAR-10 test images are evaluation inputs and are not shipped in data/.
#  * The frozen backbone: standard cross-entropy CIFAR-10 ResNet-18 released by the KNN-OOD
#    authors (Sun et al., ICML 2022; github.com/deeplearning-wisc/knn-ood "Pre-trained models"),
#    the checkpoint the KPCA paper uses for its CIFAR-10 table.
#  * Visible OOD validation images (ODIN release): LSUN (resize), TinyImageNet (resize / crop);
#    CIFAR-100 training images for the near-OOD experiment.
#
# Precomputed feature sets: data/val_features.npz is committed; the fit-set features are
# rebuilt from the downloads by `bash scripts/build_features.sh` (CPU, a few minutes).
set -euo pipefail
cd "$(dirname "$0")/.."
D=data/downloads
mkdir -p "$D" "$D/ood_val"

if [ ! -f "$D/cifar-10-batches-py/data_batch_5" ]; then
  wget -q -O "$D/cifar-10-python.tar.gz" https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
  tar -xzf "$D/cifar-10-python.tar.gz" -C "$D" \
    cifar-10-batches-py/data_batch_1 cifar-10-batches-py/data_batch_2 cifar-10-batches-py/data_batch_3 \
    cifar-10-batches-py/data_batch_4 cifar-10-batches-py/data_batch_5 cifar-10-batches-py/batches.meta
  rm -f "$D/cifar-10-python.tar.gz"
fi

# CIFAR-100 *training* images: the visible near-OOD validation source. Only `train` and `meta`
# are extracted; the CIFAR-100 test set is a hidden-test input and is not shipped in data/.
if [ ! -f "$D/cifar-100-python/train" ]; then
  wget -q -O "$D/cifar-100-python.tar.gz" https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz
  tar -xzf "$D/cifar-100-python.tar.gz" -C "$D" cifar-100-python/train cifar-100-python/meta
  rm -f "$D/cifar-100-python.tar.gz"
fi

CKPT="$D/knn_ood/CIFAR-10/resnet18/checkpoint_100.pth.tar"
if [ ! -f "$CKPT" ]; then
  mkdir -p "$D/knn_ood"
  curl -sL -o "$D/knn_ood/checkpoints.zip" \
    "https://drive.usercontent.google.com/download?id=13qZeK05YgVWRAHHdl_s20Yb8gKZgP0dG&export=download&confirm=t"
  unzip -o -q "$D/knn_ood/checkpoints.zip" "CIFAR-10/resnet18/*" -d "$D/knn_ood"
  rm -f "$D/knn_ood/checkpoints.zip"
fi

fetch_odin() {  # name dropbox-id
  if [ ! -d "$D/ood_val/$1" ]; then
    curl -sL -o "$D/ood_val/$1.tar.gz" "https://www.dropbox.com/s/$2/$1.tar.gz?dl=1"
    tar -xzf "$D/ood_val/$1.tar.gz" -C "$D/ood_val"
    rm -f "$D/ood_val/$1.tar.gz"
  fi
}
fetch_odin LSUN_resize moqh2wh8696c3yl
fetch_odin Imagenet_resize kp3my3412u5k9rl
fetch_odin Imagenet avgm2u562itwpkl

echo "downloads complete"
