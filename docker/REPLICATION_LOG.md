---
venue: IROS
year: 2018
repo: johny-c__incremental-label-propagation
url: https://github.com/johny-c/incremental-label-propagation
commit: 29c413d
paper: Incremental Semi-Supervised Learning from Streams for Object Classification
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/{run_experiment.py,check_graph.py,check_results.py,check_demo.py,demo.sh,fetch_mnist.sh,fix1_unlabeled_distances.patch,fix2_radii_burn_in.patch}
base_image: python:3.6-slim-bullseye
gpu_required: "no"
data: bundled KITTI features (16000 training, 9090 test samples); MNIST downloaded (11 MB, mirror used by torchvision, MD5 checked)
demo: "Table II of the paper (KITTI features, 5/10/20 % labels, theta 1.0) on one split, compared with the paper, plus the k-nn error recomputed with own code"
run_command: docker build -t ilp:demo . && docker run --rm ilp:demo
result: success
result_detail: "Table II exact on split 0 (10.75/10.18/9.53 %), mean of 5 splits 11.31/10.78/9.98 %; MNIST Table I ILP test error 40.11/26.61/14.14/10.66/8.14 % (paper 40.11/26.61/14.09/10.68/8.20). In the code, samples added online do not get the neighbours that the graph construction would give them"
fixes: pinned 2018 libraries (scikit-learn 0.19.2, PyYAML 3.13; no requirements file); KITTI zip unpacked where the code looks; MNIST from a working mirror; light statistics instead of huge files; test predictions in chunks
image_size: 375 MB
build_minutes: 1
work_minutes: 268
date: "2026-12-31"
---

## Summary

The repository holds the authors' code of ILP: samples arrive one by one, few have labels, and labels
spread over a k-nn graph. With the algorithm files unmodified, the paper's numbers come back. On the first split
(seed 0) all three ILP values of Table II are equal to the paper's to two decimals, and so are all five
k-nn values of Table I. The original criterion is met, so the result is `success`.

In the code, the online graph differs from the graph of the paper: new unlabelled samples are compared with the labelled ones,
and samples added online never get new neighbours (see "Observations in the graph code"). A corrected copy did not lower the
test error on KITTI, but it did on MNIST with 5 % labels (see "Test of this branch"). Whether this is the version behind the paper is a question for the authors.

## Repository

- `ilp/algo/`: learner and graph. `ilp/experiments/`: one script per experiment, options in `cfg/*.yml`.
- `data/kitti_features.zip`: features and labels. OMCGB, ORF and MF (Table II) are not in the repository.
- The configurations differ from the paper: `var_n_L.yml` has 300 and 500 labels per class (Table I: 2 to 200);
  `var_theta.yml` has 20 % labels (paper: 5 %). We used the paper's values.
- KITTI burn-in: the paper says 50 labelled and 50 unlabelled samples. The code draws the labels at random over the
  whole stream, so at 5 % the first 100 samples hold about 5 labels.

## Steps

1. Read the paper and the code, then wrote the criterion before the first build. It was not changed later:
   - A. Table II, mean of 5 splits within 1.5 points, error falls with more labels.
   - B. Table I, one split: within 10 / 4 / 2 / 1.5 / 1 points for 20 / 100 / 500 / 1000 / 2000 labels (all three columns).
   - C. ILP better than k-nn in every row of Table I. D. Fig. 4 within 0.7 points, ILP better than k-nn.
   - E. Fig. 2 trends with theta. F. kl=1 loses 2.5 to 7.5 points (paper: 5).
2. Built an image with libraries of 2018. `tabulate` was also missing (not mentioned in the README).
3. The upstream script stopped on KITTI: `No such file or directory: data/kitti_features`. With the zip copied
   there it stopped again: `kitti_all_train.data not found` (it unpacks one folder too deep). The image has the files in place.
4. `docker/run_experiment.py` uses the upstream experiment classes and learner. It replaces only the statistics
   thread (which evaluates after every sample and saves large files) and predicts the test set in chunks of 500.
   Control: the upstream script `var_stream_labeled.py`, with its own statistics thread, gives the same 10.75 % (k-nn 10.77 %) at
   5 %. At 10 % it gives 11.52 %, because it draws a second split from the same random stream. Our 9 minute limit stopped it during 20 %.
5. KITTI: 5 splits per ratio. At 5 %, split 2 (seed 84) crashed, `kth(=2) out of bounds (2)`: only 2 labelled samples in the
   burn-in and 3 neighbours wanted. It was replaced by split 5, as the criterion says.
6. MNIST: 5 rows of Table I, 4 values of theta, kl=1. Full stream of 60000 samples each time, one split.
7. A count on the finished graphs, two corrected copies of the code, and checks with our own code (below).

## Result

Errors in %. MNIST: seed 0. "Est." is the error on the unlabelled training samples.

| Experiment | Paper: est. / k-nn / ILP | Ours: est. / k-nn / ILP |
| --- | --- | --- |
| MNIST, 20 labels | 42.35 / 41.17 / 40.11 | 42.36 / 41.17 / 40.11 |
| MNIST, 100 labels (code gives 93) | 35.17 / 27.01 / 26.61 | 34.84 / 27.01 / 26.61 |
| MNIST, 500 (495) | 23.54 / 14.54 / 14.09 | 22.96 / 14.54 / 14.14 |
| MNIST, 1000 (996) | 18.73 / 11.27 / 10.68 | 19.82 / 11.27 / 10.66 |
| MNIST, 2000 (1995) | 14.17 / 8.56 / 8.20 | 14.13 / 8.56 / 8.14 |
| MNIST, 5 % (Fig. 4) | - / 7.67 / 7.22 | 12.53 / 7.78 / 7.33 |

| KITTI, ILP test error | Paper | Split 0 | 5 splits | Mean | k-nn, mean |
| --- | --- | --- | --- | --- | --- |
| 5 % labels | 10.75 | 10.75 | 10.75, 11.14, 12.67, 11.64, 10.33 | 11.31 | 11.97 |
| 10 % labels | 10.18 | 10.18 | 10.18, 10.55, 11.22, 10.88, 11.06 | 10.78 | 11.47 |
| 20 % labels | 9.53 | 9.53 | 9.53, 10.15, 9.87, 9.99, 10.39 | 9.98 | 10.64 |

The paper gives one split, and it is a favourable one: our means are about 0.5 points higher. With 20 % labels the
mean (9.98 %) equals the 10.00 % of Mondrian Forests in Table II, so "outperforms" holds for split 0, not on average.

| MNIST, 5 % labels | theta 0 | 0.3 | 1 | 2 |
| --- | --- | --- | --- | --- |
| l1 error | 0.5054 | 0.5060 | 0.5092 | 0.5143 |
| LP iterations per sample | 0.0272 | 0.0047 | 0.0041 | 0.0038 |
| ILP test error (%) | 7.31 | 7.33 | 7.34 | 7.35 |
| total time (s) | 2290 | 1245 | 1014 | 1189 |

The l1, iteration and time trends agree with the paper (4162 s at theta 0, 3143 s at theta 1). Load was between 1 and 6
on 8 threads, so only the large difference at theta 0 counts. On KITTI (10 % labels) theta 0 took 570 s, the
others 116-117 s. The claim that an intermediate theta is best on the test set was not seen: the four values differ by 4 images in 10000.
kl=1: the estimation error rises from 12.53 to 17.28 (4.75 points, paper: 5). The test error changes only from 7.33 to 7.85;
the paper does not say which accuracy it means.

**Observations in the graph code**:

- `ilp/algo/knn_sl_graph.py:157`: `X_u = self.datastore.X_labeled[:self.n_unlabeled]`. A new unlabelled sample is
  compared with labelled samples, and their indices are then used as indices of unlabelled ones. In the KITTI run with 5 % labels
  only 2 of 6000 checked edges led to a true nearest neighbour, and no edge went past index 785 of 15200.
- `ilp/algo/knn_sl_subgraph.py:76-101`: `append_row` never sets `self.radii`, and line 114 needs it. Of the samples
  added online, 0 have a radius, so none of them ever takes a new neighbour, labelled or not.
- `ilp/algo/incremental_label_prop.py:134`: the result of the offline propagation on the burn-in set is not stored.
- Withdrawn: `predict` normalises the labelled and the unlabelled votes separately. The paper (F_T = P_TL F_L + P_TU F_U) does not say
  how P_T is normalised, so this is a possible reading and not a defect.

**Corrected copies** (our patches, one split, not the paper's results). fix1 = first point, fix12 = all three.

| ILP test error / est. error (%) | Upstream | fix1 | fix12 |
| --- | --- | --- | --- |
| KITTI 5 % | 10.75 / 16.17 | 11.82 / 16.76 | 11.55 / 16.05 |
| KITTI 10 % | 10.18 / 14.72 | 10.30 / 14.88 | 10.22 / 14.17 |
| KITTI 20 % | 9.53 / 13.36 | 9.81 / 13.48 | 9.63 / 12.73 |
| KITTI 10 %, theta 0 | 10.12 / 14.73 | not run | 10.11 / 12.59 |
| MNIST 5 % | 7.33 / 12.53 | 7.49 / 28.44 | not run |

The corrections do not lower the test error on this split. fix12 lowers the error on the training stream a little; fix1
alone makes it much worse on MNIST (cause not studied). One split is not enough to rank the versions.

**Independent checks** (`docker/check_results.py`, own code): weighted 3-nn gives the same labels as upstream on
100 % of the KITTI test samples (10.77 %) and of the MNIST test samples (495 labels, 14.54 %). Ordinary offline label propagation on a correct graph (KITTI, 5 %) gives 10.59 % test error
(ILP 10.75 %) and 13.63 % on the training samples (ILP 16.17 %); it was stopped at 5000 iterations, before our 1e-6 limit.

Demo output:

```
[demo]  5 % labels: ILP test error 10.75 % (paper 10.75 %), knn 10.77 %: ok
[demo] 10 % labels: ILP test error 10.18 % (paper 10.18 %), knn 10.94 %: ok
[demo] 20 % labels: ILP test error 9.53 % (paper 9.53 %), knn 10.50 %: ok
[demo] RESULT: PASS
```

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/johny-c__incremental-label-propagation.git
cd johny-c__incremental-label-propagation
docker build -t ilp . && docker run --rm ilp                      # KITTI demo, 6.5 minutes here
docker/fetch_mnist.sh <data>/mnist
docker run --rm --user $(id -u) -v <data>/mnist:/opt/ilp/data/mnist:ro -v <out>:/out -e OUT_DIR=/out ilp \
  python docker/run_experiment.py -d mnist --theta 0.3 --per-class 2 10 50 100 200 --test-every 10000   # Table I, 78 minutes
```

Other runs: `--ratio 0.05 --theta 0 0.3 1 2` (Fig. 2, 4), `--kl 1`, `-n 5` (more splits), and
`-e PYTHONPATH=/opt/ilp_fix12` for the corrected code. An MNIST run needs about 1.5 GB of memory.

## Limitations / notes

- MNIST on one split only. Since it is the split of Table I, the agreement says little about the spread.
- Not run: OMCGB, ORF, MF; values of ku and kl up to 19; theta 0.1, 0.5 and 1.5 on MNIST. Figs. 3 and 5 were not compared point by point.
- Fig. 4 differs by 0.11 points in both columns; the paper probably used another split (not confirmed).

## Reviewer note (2026-12-31)

- All k-nn, ILP and estimation errors of the 37 saved runs were recounted from the saved predictions with a separate script and agree.
  A second own implementation of the weighted 3-nn vote (labelled plus unlabelled neighbours) gives the same final KITTI test errors,
  k-nn and ILP, for the seed 0 runs at theta 1.
- The first three points on the graph were confirmed by reading the source. `success` means that the published code gives the published
  numbers under the criterion written beforehand. It does not mean that label propagation, as described in the paper, was shown to work.
- With kl=1 the ILP and k-nn test errors are equal (7.85 %). Point F of the criterion holds only if "accuracy" means the estimation
  error on the training samples, which is the metric of that section of the paper, but the paper does not say so.

## Test of this branch

Second computer (2026-12-31), image built from a fresh clone of this branch. CPU only: one core and 8 GB per container, up to three
containers at the same time, load of the computer between 4 and 10. Every error below was recounted from the saved predictions with a
separate script that reads the labels directly from the KITTI zip and the MNIST files.

Changes against the replication: `docker/check_graph.py` is new, `LICENSE` is copied into the image, and image names and comments are shorter.
The algorithm, the settings and the limits of the demo are the same.

- Demo: 10.75 / 10.18 / 9.53 %, `RESULT: PASS`, twice (first build, and the fresh clone).
- KITTI, 5 splits for each ratio (5 %: seeds 0, 42, 126, 168, 210; the others: seeds 0 to 168 in steps of 42). Seed 84 stops at 5 % in all three versions, with 2 labelled samples in the burn-in.

| Mean of 5 splits, ILP test error / error on the unlabelled training samples (%) | 5 % | 10 % | 20 % |
| --- | --- | --- | --- |
| Released code | 11.31 / 15.62 | 10.78 / 14.54 | 9.98 / 13.72 |
| fix1 (first point) | 11.71 / 16.66 | 10.93 / 15.14 | 10.25 / 14.15 |
| fix12 (all three points) | 11.56 / 15.73 | 10.70 / 14.29 | 10.07 / 13.14 |
| Weighted k-nn | 11.97 | 11.47 | 10.64 |

  Per split, fix12 minus released, test error: 5 %: +0.80, +0.04, +0.11, +0.20, +0.09; 10 %: +0.04, -0.09, -0.36, -0.29, +0.32;
  20 %: +0.10, +0.02, +0.03, +0.19, +0.07. On KITTI the correction does not lower the test error. The error on the training samples falls at 10 and 20 %
  (by 0.25 and 0.57 points on average), but not at 5 %. In the released code 7 to 8 % of the online samples start a propagation, with fix12 87 to 89 %.

- MNIST, Table I, theta 0.3, seed 0 (95 minutes for the five rows):

| Labels | Est. / k-nn / ILP, released code |
| --- | --- |
| 20 | 42.36 / 41.17 / 40.11 |
| 93 | 34.84 / 27.01 / 26.61 |
| 495 | 22.96 / 14.54 / 14.14 |
| 996 | 19.82 / 11.27 / 10.66 |
| 1995 | 14.13 / 8.56 / 8.14 |

- MNIST, 5 % labels (3012), theta 0.3, 3 splits:

| Seed | Released: est. / k-nn / ILP | fix12: est. / k-nn / ILP |
| --- | --- | --- |
| 0 | 12.53 / 7.78 / 7.33 | 17.03 / 7.78 / 6.90 |
| 42 | 12.55 / 7.72 / 7.21 | 18.81 / 7.72 / 6.66 |
| 84 | 12.68 / 7.59 / 7.02 | 19.64 / 7.59 / 6.67 |
| Mean | 12.59 / 7.70 / 7.19 | 18.49 / 7.70 / 6.74 |

  Here the correction lowers the test error in all three splits, but the error on the training samples is much higher (cause not studied).
  A run takes about 20 minutes with the released code and about an hour with fix12.

- `docker/check_graph.py`: share of the edges of the repository's own `build()` that are in the online graph.

| First 2000 KITTI samples, 10 % labels | uu | ul | lu | ll | online samples with a radius (uu) |
| --- | --- | --- | --- | --- | --- |
| Released code | 0.4 % | 52.8 % | 52.8 % | 56.3 % | 0 of 1719 |
| fix1 | 53.2 % | 52.8 % | 52.8 % | 56.3 % | 0 of 1719 |
| fix12 | 100.0 % | 99.5 % | 100.0 % | 99.8 % | 1716 of 1719 |

  With synthetic data fix12 gives 100 % in all four blocks, and also with 1500 MNIST samples. The smaller `eps` in fix2 is needed there: with
  the released `eps=1e-12` and the other changes, MNIST gives only 71 to 80 %. The burn-in labels of the released code are still uniform
  after the burn-in (88 of 88 samples).
- KITTI loader in a copy of the repository: it stops as described in step 3. With `os.path.isfile` and `DATA_DIR` in `fetch_kitti` it loads the bundled zip.

Not repeated on this computer: the other values of theta, kl=1, fix1 on MNIST, and the control run with the upstream script.
