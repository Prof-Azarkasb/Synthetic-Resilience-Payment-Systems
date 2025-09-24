# eval.py
"""
آزمون‌های آماری لازم برای مقاله:
- آزمون کولموگروف–اسمیرنوف (KS) برای مقایسه توزیع مقدار تراکنش/ویژگی‌ها
- آزمون کای-دو برای جداول فراوانی
- آزمون مک‌نمار برای مقایسه دو مدل باینری روی همان نمونه‌ها
- بوت‌استرپ برای فواصل اطمینانِ معیارها
"""
import numpy as np
from scipy.stats import ks_2samp, chi2_contingency
from statsmodels.stats.contingency_tables import mcnemar
from sklearn.utils import resample

def ks_test(a, b):
    stat, p = ks_2samp(a, b)
    return stat, p

def chi2_test(table):
    chi2, p, dof, ex = chi2_contingency(table)
    return chi2, p

def mcnemar_test(a_pred, b_pred, true):
    # a_pred, b_pred, true : arrays of 0/1
    # contingency table for mcnemar: [[n00, n01],[n10,n11]] where n01 = a=0,b=1 etc
    n00 = np.sum((a_pred==0)&(b_pred==0)&(true==1))
    n01 = np.sum((a_pred==0)&(b_pred==1)&(true==1))
    n10 = np.sum((a_pred==1)&(b_pred==0)&(true==1))
    n11 = np.sum((a_pred==1)&(b_pred==1)&(true==1))
    table = np.array([[n00,n01],[n10,n11]])
    # use statsmodels
    try:
        res = mcnemar(table, exact=True)
        return res.pvalue
    except Exception:
        return None

def bootstrap_ci_metric(scores, metric_func, n_boot=2000, alpha=0.95):
    """
    scores: array-like of per-sample metrics (e.g. 0/1 correct)
    metric_func: function(arr)->scalar (e.g., lambda y: y.mean())
    returns: (low, high)
    """
    n = len(scores)
    boots = []
    for i in range(n_boot):
        s = resample(scores, replace=True, n_samples=n)
        boots.append(metric_func(s))
    lo = np.percentile(boots, (1-alpha)/2*100)
    hi = np.percentile(boots, (1+(alpha))/2*100)
    return lo, hi
