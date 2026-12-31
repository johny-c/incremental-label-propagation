# Incremental Label Propagation (Chiotellis et al., IROS 2018), CPU only.
#
#   docker build -t ilp:demo .
#   docker run --rm ilp:demo          # KITTI demo
#
# MNIST (not in the image):
#   docker/fetch_mnist.sh <data>/mnist
#   docker run --rm -v <data>/mnist:/opt/ilp/data/mnist:ro -v <out>:/out -e OUT_DIR=/out \
#     ilp:demo \
#     python docker/run_experiment.py -d mnist --theta 0.3 --per-class 2 10 50 100 200 --test-every 10000
#
# /opt/ilp holds the upstream code unmodified; /opt/ilp_fix1 and /opt/ilp_fix12 hold
# copies with our corrections (docker/fix*.patch), used only for comparison.
FROM python:3.6-slim-bullseye

RUN pip install --no-cache-dir numpy==1.15.4 scipy==1.1.0 scikit-learn==0.19.2 \
      matplotlib==2.2.3 PyYAML==3.13 tabulate==0.8.2 \
 && apt-get update && apt-get install -y --no-install-recommends patch \
 && rm -rf /var/lib/apt/lists/*

COPY LICENSE /opt/ilp/LICENSE
COPY ilp /opt/ilp/ilp
COPY data/kitti_features.zip /opt/ilp/data/
COPY docker /opt/ilp/docker

# The code looks for the files in data/kitti_features/, so unpack them there.
RUN cd /opt/ilp/data && python -m zipfile -e kitti_features.zip . && mkdir -p mnist \
 && for v in fix1 fix12; do mkdir /opt/ilp_$v && cp -r /opt/ilp/ilp /opt/ilp_$v/ \
      && ln -s /opt/ilp/data /opt/ilp_$v/data \
      && patch -d /opt/ilp_$v/ilp -p1 < /opt/ilp/docker/fix1_unlabeled_distances.patch; done \
 && patch -d /opt/ilp_fix12/ilp -p1 < /opt/ilp/docker/fix2_radii_burn_in.patch \
 && useradd -m demo

ENV PYTHONPATH=/opt/ilp MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /opt/ilp
USER demo
CMD ["sh", "docker/demo.sh"]
