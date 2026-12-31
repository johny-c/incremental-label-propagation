"""Compare the demo runs with Table II of the paper (final ILP test error, %)."""
import json
import os
import sys

PAPER = {800: 10.75, 1600: 10.18, 3200: 9.53}
TOLERANCE = 1.5

ok = True
errors = []
for n_labeled, paper in sorted(PAPER.items()):
    name = 'demo_kitti_features_L{}_th1.0_kl3_ku3_s0.json'.format(n_labeled)
    with open(os.path.join(sys.argv[1], name)) as f:
        res = json.load(f)
    good = abs(res['ilp_error'] - paper) <= TOLERANCE and res['n'] == 16000
    ok = ok and good
    errors.append(res['ilp_error'])
    print('[demo] {:2.0f} % labels: ILP test error {:.2f} % (paper {:.2f} %), knn {:.2f} %: {}'.format(
        100. * n_labeled / res['n'], res['ilp_error'], paper, res['knn_error'],
        'ok' if good else 'out of tolerance'))
if errors != sorted(errors, reverse=True):
    ok = False
    print('[demo] the error does not fall with more labels')
sys.exit(0 if ok else 1)
