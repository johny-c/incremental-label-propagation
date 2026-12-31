#!/bin/sh
# Usage: docker/fetch_mnist.sh <dir>
# yann.lecun.com (used by the code) no longer serves MNIST; this is the mirror used by torchvision.
set -eu
dir=${1:?usage: fetch_mnist.sh <dir>}
base=https://ossci-datasets.s3.amazonaws.com/mnist
mkdir -p "$dir"
cd "$dir"
while read -r sum file; do
  [ -f "$file" ] || curl -fsSL --retry 5 -o "$file" "$base/$file"
  echo "$sum  $file" | md5sum -c -
done <<LIST
f68b3c2dcbeaaa9fbdd348bbdeb94873 train-images-idx3-ubyte.gz
d53e105ee54ea40749a09fcbcd1e9432 train-labels-idx1-ubyte.gz
9fb629c4189551a2d022fa330f9573f3 t10k-images-idx3-ubyte.gz
ec29112dd5afa0611ce80d1b7f02629c t10k-labels-idx1-ubyte.gz
LIST
