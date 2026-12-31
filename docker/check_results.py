"""Independent checks of one stored run (numpy + scikit-learn, no ilp algorithm code).

1. knn: weighted 3-nn from the labelled samples only, by our own code.
2. offline LP: ordinary label propagation on the final graph, built correctly.
"""
import argparse
import os
import sys

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

from ilp.helpers.data_fetcher import fetch_load_data


def knn(ref, query, k):
    nn = NearestNeighbors(n_neighbors=k, algorithm='brute').fit(ref)
    parts = [nn.kneighbors(q) for q in np.array_split(query, max(1, len(query) // 500))]
    return np.concatenate([p[0] for p in parts]) ** 2, np.concatenate([p[1] for p in parts])


def rows(d2, ind, n_ref, scale):
    n, k = ind.shape
    w = np.exp(-(d2 - scale))
    return csr_matrix((w.ravel(), (np.repeat(np.arange(n), k), ind.ravel())), (n, n_ref))


def vote(d2, ind, labels):
    """Weighted vote with rows normalised by their nearest distance (no underflow)."""
    p = rows(d2, ind, len(labels), d2.min(axis=1, keepdims=True)).dot(labels)
    return p / p.sum(axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('npz')
    ap.add_argument('-d', '--dataset', default='kitti_features')
    ap.add_argument('--offline', action='store_true', help='also run offline LP (KITTI)')
    a = ap.parse_args()
    run = np.load(a.npz)
    X_tr, y_tr, X_te, y_te = fetch_load_data(a.dataset)
    classes = np.unique(y_tr)
    one_hot = np.eye(len(classes))[run['y_l']]
    if a.dataset == 'kitti_features':
        assert np.array_equal(X_tr[run['mask']], run['X_l'])
        assert np.array_equal(classes[run['y_l']], y_tr[run['mask']])
    f_l = vote(*knn(run['X_l'], X_te, 3), labels=one_hot)
    pred = classes[f_l.argmax(axis=1)]
    same = np.mean(pred == run['y_pred_knn'])
    err, err_up = np.mean(pred != y_te), np.mean(run['y_pred_knn'] != y_te)
    print('[check] {}: knn test error own {:.2f} %, upstream {:.2f} %, same label {:.2f} %'
          .format(os.path.basename(a.npz), 100 * err, 100 * err_up, 100 * same))
    ok = abs(err - err_up) < 0.002 and same > 0.995

    if a.offline:
        X_u, y_u = X_tr[~run['mask']], y_tr[~run['mask']]
        d_l, i_l = knn(run['X_l'], X_u, 3)
        d_u, i_u = knn(X_u, X_u, 4)
        own = i_u == np.arange(len(X_u))[:, None]
        own[~own.any(axis=1), -1] = True
        d_u, i_u = d_u[~own].reshape(-1, 3), i_u[~own].reshape(-1, 3)
        scale = np.minimum(d_l.min(axis=1), d_u.min(axis=1))[:, None]
        w_l, w_u = rows(d_l, i_l, len(one_hot), scale), rows(d_u, i_u, len(X_u), scale)
        total = np.asarray(w_l.sum(axis=1) + w_u.sum(axis=1))
        static, f_u = w_l.dot(one_hot) / total, np.full((len(X_u), len(classes)), 1. / len(classes))
        for n_iter in range(1, 5001):
            new = static + w_u.dot(f_u) / total
            change, f_u = np.abs(new - f_u).max(), new
            if change < 1e-6:
                break
        ilp_u = classes[run['y_u'].argmax(axis=1)]
        off_u = classes[f_u.argmax(axis=1)]
        f_t = f_l + vote(*knn(X_u, X_te, 3), labels=f_u)
        off_t = classes[f_t.argmax(axis=1)]
        print('[check]   offline LP: {} iterations; unlabelled training error: offline {:.2f} %, '
              'ILP {:.2f} %, same label {:.2f} %'.format(
                  n_iter, 100 * np.mean(off_u != y_u), 100 * np.mean(ilp_u != y_u),
                  100 * np.mean(off_u == ilp_u)))
        print('[check]   test error: offline {:.2f} %, ILP {:.2f} %, same label {:.2f} %'.format(
            100 * np.mean(off_t != y_te), 100 * np.mean(run['y_pred_lp'] != y_te),
            100 * np.mean(off_t == run['y_pred_lp'])))
    print('[check] knn check: {}'.format('OK' if ok else 'MISMATCH'))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
