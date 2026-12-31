"""Headless runner for the experiments of the paper.

The upstream experiment classes and learner are used as they are. Only two
things around them change:
  * statistics are computed in the main thread every --eval-every samples and
    written as a small JSON file, not after every sample into huge shelves;
  * test predictions are made in chunks (same result, less memory) and
    only every --test-every samples plus at the end.
"""
import argparse
import json
import logging
import os
import tempfile
import time

import numpy as np

from ilp.algo.incremental_label_prop import IncrementalLabelPropagation
from ilp.algo.datastore import SemiLabeledDataStore
from ilp.constants import CONFIG_DIR
from ilp.experiments.var_n_labeled import VarSamplesLabeled
from ilp.experiments.var_theta import VarTheta
from ilp.helpers.data_fetcher import IS_DATASET_STREAM
from ilp.helpers.params_parse import parse_yaml
from ilp.helpers.stats import JobType, Statistics

CHUNK = 500


class LightStats:
    """Same interface as upstream's StatisticsWorker, but synchronous."""

    def __init__(self, eval_every):
        self.eval_every = eval_every
        self.stats = Statistics()
        self.n_eval = 0
        self.t_eval = 0.
        self.skip_test = False
        self.res = {'eval_at': [], 'test_at': []}
        self.n_seen = lambda: 0
        self.pred = {}

    def start(self):
        pass

    def stop(self):
        pass

    def _eval(self, job):
        self.stats.evaluate(job['y_est'], job['y_true'])
        self.res['eval_at'].append(int(self.n_seen()))

    def send(self, job):
        kind = job['job_type']
        tic = time.time()
        if kind == JobType.EVAL:
            self.n_eval += 1
            if self.n_eval % self.eval_every == 0:
                self._eval(job)
        elif kind == JobType.TRAIN_PRED:
            self._eval(job)
            self.pred['y_u'] = job['y_est'].copy()
            self.pred['y_u_true'] = job['y_true'].argmax(axis=1)
        elif kind == JobType.ONLINE_ITER:
            self.stats.iter_online_count.append(job['n_in_iter'])
            self.stats.iter_online_duration.append(job['dt'])
        elif kind == JobType.TEST_PRED and not self.skip_test:
            for key, name in (('y_pred_knn', 'test_error_knn'),
                              ('y_pred_lp', 'test_error_ilp')):
                err = np.mean(job[key] != job['y_true'])
                getattr(self.stats, name).append(float(err))
                self.pred[key] = job[key]
            self.res['test_at'].append(int(self.n_seen()))
        elif kind == JobType.RUNTIME:
            self.stats.runtime = job['t']
        self.t_eval += time.time() - tic


class ChunkedLearner(IncrementalLabelPropagation):
    test_every = 1000
    t_test = 0.
    _last = None

    def predict(self, X, mode=None):
        if mode != 'pair' or len(X) <= CHUNK:
            return super().predict(X, mode)
        n = self.datastore.get_n_samples()
        final = n == self.datastore.max_samples
        self.stats_worker.skip_test = not final and (n - 1) % self.test_every != 0
        if self.stats_worker.skip_test:
            return np.zeros(len(X)), np.zeros(len(X))
        tic = time.time()
        parts = [super(ChunkedLearner, self).predict(X[i:i + CHUNK], mode)
                 for i in range(0, len(X), CHUNK)]
        self.t_test += time.time() - tic
        return tuple(np.concatenate(p) for p in zip(*parts))


def audit_graph(learner, n_sample=2000):
    """Compare stored unlabelled-unlabelled edges with the real distances."""
    ds, sub = learner.datastore, learner.graph.subgraph_uu
    u = ds.n_unlabeled
    burn = learner.n_unlabeled_burn_in
    nodes = np.random.RandomState(0).choice(
        np.arange(burn, u), min(n_sample, u - burn), replace=False)
    right = nearest = total = 0
    for i in nodes:
        d_prev = ((ds.X_unlabeled[:i] - ds.X_unlabeled[i]) ** 2).sum(axis=1)
        k = sub.n_neighbors
        limit = np.partition(d_prev, k - 1)[k - 1]
        for w, j in sub.adj[i].data:
            total += 1
            d = ((ds.X_unlabeled[j] - ds.X_unlabeled[i]) ** 2).sum()
            right += bool(np.isclose(w, np.exp(-d), rtol=1e-4, atol=0))
            nearest += bool(j < i and d <= limit * (1 + 1e-9))
    radii = {name: int(np.count_nonzero(getattr(learner.graph, name).radii[first:last]))
             for name, first, last in
             (('subgraph_uu', burn, u), ('subgraph_ul', burn, u))}
    max_target = max(j for i in nodes for _, j in sub.adj[i].data)
    return {'edges_checked': total, 'edges_with_true_weight': right,
            'edges_to_a_true_nearest_neighbour_at_insertion': nearest,
            'largest_uu_target_index': int(max_target),
            'n_unlabeled': int(u), 'n_labeled': int(ds.n_labeled),
            'online_nodes': int(u - burn),
            'online_nodes_with_nonzero_radius': radii}


class Light:
    """Mixin: replaces only the statistics worker and stores small results."""
    opts = None
    current = None

    def init_learner(self, stats_path, datastore_params, random_state, n_burn_in):
        cfg = self.config
        sink = LightStats(self.opts.eval_every)
        learner = ChunkedLearner(
            datastore=SemiLabeledDataStore(**datastore_params),
            stats_worker=sink, random_state=random_state, n_burn_in=n_burn_in,
            params_offline_lp=cfg['offline_lp'], params_graph=cfg['graph'],
            **cfg['online_lp'])
        learner.test_every = self.opts.test_every
        sink.n_seen = learner.datastore.get_n_samples
        self.current = learner
        return learner

    def _single_run(self, X, y, mask_labeled, n_burn_in, stats_path,
                    random_state, X_test=None, y_test=None):
        if random_state < 42 * self.opts.first_run:
            return
        load0 = os.getloadavg()[0]
        name = '{}_{}_L{}_th{}_kl{}_ku{}_s{}'.format(
            self.opts.tag, self.dataset, int(mask_labeled.sum()),
            self.config['online_lp']['theta'],
            self.config['graph']['n_neighbors_labeled'],
            self.config['graph']['n_neighbors_unlabeled'], random_state)
        try:
            super()._single_run(X, y, mask_labeled, n_burn_in, stats_path,
                                random_state, X_test, y_test)
        except (ValueError, IndexError) as err:
            print('[run] {} CRASH in burn-in/stream: {} (labelled samples in burn-in: {})'
                  .format(name, err, int(mask_labeled[:n_burn_in].sum())), flush=True)
            return
        learner, sink = self.current, self.current.stats_worker
        learner.n_unlabeled_burn_in = int((~mask_labeled[:n_burn_in]).sum())
        st = sink.stats
        res = dict(sink.res, name=name, seed=random_state,
                   n_labeled=int(mask_labeled.sum()), n=len(y),
                   est_error=100 * st.clf_error_mixed[-1],
                   l1_error=st.l1_error_mixed[-1],
                   cross_entropy=st.cross_ent_mixed[-1],
                   entropy=st.entropy_pred_mixed[-1],
                   knn_error=100 * st.test_error_knn[-1],
                   ilp_error=100 * st.test_error_ilp[-1],
                   mean_iter=float(np.mean(st.iter_online_count)),
                   samples_with_lp=int(np.count_nonzero(st.iter_online_count)),
                   t_online=float(np.sum(st.iter_online_duration)),
                   t_total=st.runtime, t_test=learner.t_test, t_stats=sink.t_eval,
                   load=[load0, os.getloadavg()[0]],
                   curve_est=[100 * v for v in st.clf_error_mixed],
                   curve_l1=st.l1_error_mixed,
                   curve_knn=[100 * v for v in st.test_error_knn],
                   curve_ilp=[100 * v for v in st.test_error_ilp],
                   graph=audit_graph(learner))
        os.makedirs(self.opts.out, exist_ok=True)
        path = os.path.join(self.opts.out, name)
        with open(path + '.json', 'w') as f:
            json.dump(res, f)
        np.savez_compressed(path + '.npz', mask=mask_labeled,
                            X_l=learner.get_X_l(), y_l=learner.datastore.get_y_l_int(),
                            **sink.pred)
        print('[run] {name}: est {est_error:.2f}  knn {knn_error:.2f}  ILP {ilp_error:.2f} %'
              '  l1 {l1_error:.4f}  iter/sample {mean_iter:.4f}  online {t_online:.0f} s'
              '  total {t_total:.0f} s  load {load}'.format(**res), flush=True)
        print('[run]   graph: {}'.format(res['graph']), flush=True)


class LightTheta(Light, VarTheta):
    pass


class LightLabels(Light, VarSamplesLabeled):
    pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('-d', '--dataset', default='kitti_features')
    p.add_argument('--ratio', type=float, default=0.05, help='ratio of labels')
    p.add_argument('--per-class', type=int, nargs='*',
                   help='labels per class (Table I); overrides --ratio')
    p.add_argument('--theta', type=float, nargs='+', default=[1.0])
    p.add_argument('--kl', type=int, default=3)
    p.add_argument('--ku', type=int, default=3)
    p.add_argument('-n', '--n-runs', type=int, default=1)
    p.add_argument('--first-run', type=int, default=0,
                   help='skip the splits before this one (split i has seed 42*i)')
    p.add_argument('--eval-every', type=int, default=100)
    p.add_argument('--test-every', type=int, default=1000)
    p.add_argument('--tag', default='upstream')
    p.add_argument('--out', default=os.environ.get('OUT_DIR') or tempfile.mkdtemp())
    opts = p.parse_args()

    for name in list(logging.root.manager.loggerDict):
        if name.startswith('ilp'):
            logging.getLogger(name).setLevel(logging.WARNING)

    cfg = parse_yaml(os.path.join(CONFIG_DIR, 'default.yml'))
    cfg['dataset'] = {'name': opts.dataset,
                      'is_stream': IS_DATASET_STREAM.get(opts.dataset, False)}
    cfg['graph'].update(n_neighbors_labeled=opts.kl, n_neighbors_unlabeled=opts.ku)
    cfg['data']['stream']['ratio_labeled'] = opts.ratio
    cfg['online_lp']['theta'] = opts.theta[0]
    Light.opts = opts
    if opts.per_class:
        exp = LightLabels(opts.per_class, params=cfg, n_runs=opts.n_runs)
    else:
        exp = LightTheta(opts.theta, params=cfg, n_runs=opts.n_runs)
    exp.run(opts.dataset)


if __name__ == '__main__':
    main()
