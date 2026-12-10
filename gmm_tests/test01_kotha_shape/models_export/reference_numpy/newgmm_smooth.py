# -*- coding: utf-8 -*-
"""Plain-numpy evaluator for the smooth (no-hinge) regression
(reads ../coefficients/coefficients_smooth_rockavg.json; fm = raw training code, 1 = strike-slip)."""
import json, os
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(os.path.join(_HERE, '..', 'coefficients', 'coefficients_smooth_rockavg.json')))


def _design(mw, rjb, dep, fm, th):
    h = th['h0'] + th['h1'] * np.clip(mw - 5.0, 0, None)
    lr = 0.5 * np.log(rjb ** 2 + h ** 2)
    return np.column_stack([np.ones_like(mw), mw, np.clip(mw - th['Mh'], 0, None), lr, (mw - 5.0) * lr,
                            rjb, fm, dep])


def _col(region, im):
    d = C[region]
    per = np.array(d['periods'])
    if im == 'PGA':
        return d['ims'].index('PGA'), None
    if im == 'PGV':
        return d['ims'].index('PGV'), None
    T = float(im)
    sa = [k for k, p in enumerate(per) if p > 0.015]
    order = sorted(sa, key=lambda k: per[k])
    lt = np.log(per[order])
    return order, (lt, np.log(T))


def predict_ln(region, mw, rjb, im, dep, fm):
    d = C[region]
    mw, rjb = np.broadcast_arrays(np.asarray(mw, float), np.asarray(rjb, float))
    shp = mw.shape
    X = _design(mw.ravel(), rjb.ravel(), np.broadcast_to(dep, mw.shape).ravel().astype(float),
                np.broadcast_to(fm, mw.shape).ravel().astype(float), d['theta'])
    beta = np.array(d['beta'])
    col, extra = _col(region, im)
    if extra is None:
        return (X @ beta[:, col]).reshape(shp)
    lt, lT = extra
    allsa = X @ beta[:, col]
    out = np.array([np.interp(lT, lt, row) for row in allsa])
    return out.reshape(shp)


def predict(region, mw, rjb, im, dep=10.0, fm=0):
    return np.exp(predict_ln(region, mw, rjb, im, dep, fm))


def sigma(region, im):
    d = C[region]
    per = np.array(d['periods'])
    if im in ('PGA', 'PGV'):
        k = d['ims'].index(im)
        return d['sigma'][k], d['tau'][k], d['phi'][k]
    order = sorted([k for k, p in enumerate(per) if p > 0.015], key=lambda k: per[k])
    lt = np.log(per[order])
    f = lambda arr: float(np.interp(np.log(float(im)), lt, np.array(arr)[order]))
    return f(d['sigma']), f(d['tau']), f(d['phi'])
