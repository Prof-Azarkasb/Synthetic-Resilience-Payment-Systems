# analysis.py
"""
تحلیل‌های تکمیلی روی نتایج:
- CI بوت‌استرپ برای precision/recall/f1
- نمودار QQ بین توزیع امتیازات دو مدل (و رسم خط 45 درجه)
- تست مک‌نمار بین دو مدل
- شبیه‌سازی مهاجم تطبیقی (Q-learning) برای ارزیابی مقاومت
خروجی: جداول و تصاویر در پوشه results/
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import precision_score, recall_score, f1_score
import random

def load_npz(path):
    d = np.load(path)
    return d['y_true'], d['y_score'], d['det_time'], d['ids']

def bootstrap_ci(y_true, y_score, metric='f1', n_boot=2000, alpha=0.95):
    rng = np.random.RandomState(2025)
    n = len(y_true)
    stats_boot = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        yt = y_true[idx]
        ys = y_score[idx] >= 0.5
        if metric=='precision':
            val = precision_score(yt, ys, zero_division=0)
        elif metric=='recall':
            val = recall_score(yt, ys, zero_division=0)
        else:
            val = f1_score(yt, ys, zero_division=0)
        stats_boot.append(val)
    lo = np.percentile(stats_boot, (1-alpha)/2*100)
    hi = np.percentile(stats_boot, (1+alpha)/2*100)
    return lo, hi

def qqplot_scores(scores_a, scores_b, savepath=None, title="QQ plot"):
    a = np.sort(scores_a)
    b = np.sort(scores_b)
    n = min(len(a), len(b))
    q = np.linspace(0,1,n)
    qa = np.quantile(a, q)
    qb = np.quantile(b, q)
    plt.figure(figsize=(6,6))
    plt.scatter(qa, qb, s=6)
    mn = min(qa.min(), qb.min())
    mx = max(qa.max(), qb.max())
    plt.plot([mn,mx],[mn,mx],'r--', label='45-degree')
    plt.xlabel('Baseline quantiles')
    plt.ylabel('Proposed quantiles')
    plt.title(title)
    plt.grid(True)
    if savepath:
        plt.savefig(savepath, bbox_inches='tight', dpi=200)
    else:
        plt.show()
    plt.close()

def mcnemar_test(y_true, y_pred_a, y_pred_b):
    # contingency: b = A correct, B wrong ; c = A wrong, B correct
    a_correct = (y_true == y_pred_a)
    b_correct = (y_true == y_pred_b)
    b_count = np.sum(np.logical_and(a_correct, ~b_correct))
    c_count = np.sum(np.logical_and(~a_correct, b_correct))
    # exact binomial test
    from scipy.stats import binom_test, binom
    n = b_count + c_count
    if n==0:
        return 1.0
    p = binom_test(min(b_count,c_count), n=n, p=0.5)
    return p

# --- Adversarial adaptive attacker (Q-learning on discrete perturbations) ---
class AdaptiveAttackerQ:
    def __init__(self, n_states=5, n_actions=3, lr=0.2, gamma=0.95, eps=1.0, eps_decay=0.995):
        self.Q = np.zeros((n_states, n_actions))
        self.lr = lr
        self.gamma = gamma
        self.eps = eps
        self.eps_decay = eps_decay
    def select(self, s):
        if random.random() < self.eps:
            return random.randrange(self.Q.shape[1])
        return int(np.argmax(self.Q[s]))
    def update(self, s,a,r,ns):
        best = np.max(self.Q[ns])
        self.Q[s,a] += self.lr*(r + self.gamma*best - self.Q[s,a])
        self.eps *= self.eps_decay
        if self.eps < 0.05:
            self.eps = 0.05

def discretize_score(score, n_states=5):
    # نگاشت اسکوری [0,1] به state index
    idx = int(np.clip(math.floor(score * n_states), 0, n_states-1))
    return idx

def simulate_adaptive_attack_on_model(model_scores, y_true, n_episodes=2000):
    """
    مدل_scores: آرایهٔ امتیاز پیشنهادی مدل دفاع (0..1) روی نمونه‌های in-the-wild
    مهاجم می‌تواند سه اقدام انجام دهد: no-op, perturbation small, perturbation larger
    بازده: اگر نتیجهٔ بعدی تشخیص==0 (یعنی مهاجم موفق) -> reward مثبت، در غیر این صورت منفی
    """
    from math import floor
    n_states = 6
    attacker = AdaptiveAttackerQ(n_states=n_states, n_actions=3)
    success = 0
    N = len(model_scores)
    for ep in range(n_episodes):
        idx = random.randrange(N)
        s = discretize_score(model_scores[idx], n_states)
        for step in range(3):
            a = attacker.select(s)
            # اعمال perturbation: کاهش score
            if a==0:
                new_score = model_scores[idx]
            elif a==1:
                new_score = max(0.0, model_scores[idx] - 0.08)
            else:
                new_score = max(0.0, model_scores[idx] - 0.18)
            detected = 1 if new_score >= 0.5 else 0
            # reward design: if attacker makes detected->0 and ground truth was fraud -> reward positive
            if detected==0 and y_true[idx]==1:
                reward = 1.0
            elif detected==0 and y_true[idx]==0:
                reward = 0.1
            else:
                reward = -0.5
            ns = discretize_score(new_score, n_states)
            attacker.update(s,a,reward,ns)
            s = ns
            if detected==0:
                success += 1
                break
    return success / float(n_episodes)

def run_full_analysis(results_dir):
    # بارگذاری نمونه‌ها
    prop = np.load(os.path.join(results_dir,'prop_gnn_multitask_preds.npz'))
    base = np.load(os.path.join(results_dir,'vit_like_preds.npz'))
    y_true_p, y_score_p = prop['y_true'], prop['y_score']
    y_true_b, y_score_b = base['y_true'], base['y_score']

    # بوت‌استرپ CI
    ci_f1_prop = bootstrap_ci(y_true_p, y_score_p, metric='f1', n_boot=2000)
    ci_prec_prop = bootstrap_ci(y_true_p, y_score_p, metric='precision', n_boot=2000)
    ci_rec_prop = bootstrap_ci(y_true_p, y_score_p, metric='recall', n_boot=2000)

    print("Proposed model CI (F1):", ci_f1_prop)
    print("Proposed model CI (Precision):", ci_prec_prop)
    print("Proposed model CI (Recall):", ci_rec_prop)

    # نمودار QQ بین دو توزیع امتیاز
    qqplot_scores(y_score_b, y_score_p, savepath=os.path.join(results_dir,'qq_baseline_vs_proposed.png'),
                  title="QQ Plot: ViT-like (baseline) vs Proposed model")

    # McNemar test
    y_pred_b = (y_score_b >= 0.5).astype(int)
    y_pred_p = (y_score_p >= 0.5).astype(int)
    p_mcnemar = mcnemar_test(y_true_p, y_pred_b, y_pred_p)
    print("McNemar p-value between baseline and proposed:", p_mcnemar)

    # مهاجم تطبیقی
    adv_success = simulate_adaptive_attack_on_model(y_score_p, y_true_p, n_episodes=2000)
    print("Adaptive attacker success rate on proposed model:", adv_success)

    # ذخیره نتایج خلاصه
    out = {
        'ci_f1_prop': ci_f1_prop,
        'ci_prec_prop': ci_prec_prop,
        'ci_rec_prop': ci_rec_prop,
        'mcnemar_p': p_mcnemar,
        'adv_success': adv_success
    }
    np.savez_compressed(os.path.join(results_dir,'analysis_summary.npz'), **out)
    print("Saved analysis summary in", results_dir)

if __name__=="__main__":
    import argparse, math
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', type=str, default='results')
    args = parser.parse_args()
    run_full_analysis(args.results_dir)
