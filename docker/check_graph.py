"""Small test of the online graph: is it the graph that `build` gives for the same samples?

A stream is fed to the learner one sample at a time. Then the graph is compared
with a second one, made by the repository's own `KnnSemiLabeledGraph.build` from
all samples at once. The burn-in labels are compared with the result of `_offline_lp`.
Select the code with PYTHONPATH (/opt/ilp, /opt/ilp_fix1 or /opt/ilp_fix12).
"""
import argparse
import contextlib
import io
import logging

import numpy as np

import ilp
from ilp.algo.datastore import SemiLabeledDataStore
from ilp.algo.incremental_label_prop import IncrementalLabelPropagation
from ilp.algo.knn_sl_graph import KnnSemiLabeledGraph
from ilp.helpers.data_fetcher import fetch_load_data

logging.disable(logging.INFO)


def edges(subgraph):
    return {(int(i), int(j)) for i, heap in subgraph.adj.items() for _, j in heap.data}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('-d', '--dataset', default='blobs', help='blobs (synthetic), kitti_features or mnist')
    p.add_argument('-n', type=int, default=600, help='samples in the stream')
    p.add_argument('--burn-in', type=int, default=100)
    p.add_argument('--ratio', type=float, default=0.2, help='ratio of labels')
    a = p.parse_args()

    rng = np.random.RandomState(0)
    if a.dataset == 'blobs':  # three overlapping Gaussian clusters in the plane
        y = rng.randint(3, size=a.n)
        X = np.array([[0., 0.], [2., 0.], [0., 2.]])[y] + 0.7 * rng.randn(a.n, 2)
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            X, y = fetch_load_data(a.dataset)[:2]
        X, y = X[:a.n], y[:a.n]
    labelled = rng.rand(a.n) < a.ratio
    params = dict(kernel='knn', n_neighbors_labeled=3, n_neighbors_unlabeled=3)
    store = SemiLabeledDataStore(a.n, int(labelled.sum()), np.unique(y), 'float64')
    learner = IncrementalLabelPropagation(
        store, params_graph=params, params_offline_lp=dict(tol=1e-3, max_iter=30),
        n_burn_in=a.burn_in, theta=0., iprint=10 ** 9)

    returned = []
    offline_lp = learner._offline_lp

    def spy(**kwargs):
        returned.append(offline_lp(**kwargs).copy())
        return returned[-1]
    learner._offline_lp = spy

    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(a.n):
            learner.fit_incremental(X[i], y[i] if labelled[i] else -1)
            if i == a.burn_in - 1:
                f_burn = learner.y_unlabeled[:store.n_unlabeled].copy()
        reference = KnnSemiLabeledGraph(store, **params)
        reference.build(store.get_X_l(), store.get_X_u())

    n_burn_l = int(labelled[:a.burn_in].sum())
    first = dict(ll=n_burn_l, lu=n_burn_l, ul=a.burn_in - n_burn_l, uu=a.burn_in - n_burn_l)
    print('[graph] {} | {}: {} samples, {} labelled, burn-in {}'.format(
        ilp.__path__[0], a.dataset, a.n, store.n_labeled, a.burn_in))
    for name in ('uu', 'ul', 'lu', 'll'):
        sub, ref = getattr(learner.graph, 'subgraph_' + name), getattr(reference, 'subgraph_' + name)
        got, want = edges(sub), edges(ref)
        n_rows = store.n_unlabeled if name[0] == 'u' else store.n_labeled
        radii = np.count_nonzero(sub.radii[first[name]:n_rows])
        print('[graph]   {}: {:5.1f} % of the edges of build() are in the online graph; '
              'online samples with a radius: {} of {}'.format(
                  name, 100. * len(got & want) / len(want), radii, n_rows - first[name]))
    print('[graph]   burn-in labels: largest difference to the result of _offline_lp {:.3f}; '
          'still uniform: {} of {}'.format(
              np.abs(f_burn - returned[0]).max(),
              int(np.isclose(f_burn, 1. / f_burn.shape[1]).all(axis=1).sum()), len(f_burn)))


if __name__ == '__main__':
    main()
