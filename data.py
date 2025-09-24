# data.py
"""
تولید داده‌های مصنوعی برای بخش تراکنشی و چندرسانه‌ای (تصویر + صوت)
هدف: داده‌هایی با الگوهای آماری مشابه واقعیت ولی بدون اطلاعات حساس
"""
import numpy as np
import torch
from torch.utils.data import Dataset
import math
import random

SEED = 2025
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)

def synth_transactions(n_customers=500, n_merchants=200, n_records=200000, fraud_rate=0.015):
    """
    خروجی:
      records: ndarray shape (n_records, features)
        features: [customer_id, merchant_id, amount, hour, weekday, device_type, acct_age_days, label]
      adj: adjacency matrix for simple graph between customers and merchants (dense float32)
      node_features: per-node numeric features (customers+merchants, dim)
    """
    customers = np.arange(n_customers)
    merchants = np.arange(n_merchants)
    n_nodes = n_customers + n_merchants

    # پایهٔ آماری مبالغ: log-normal-like
    amt_mu = math.log(2300000)
    amt_sigma = 0.8

    records = np.zeros((n_records, 8), dtype=np.float32)
    for i in range(n_records):
        c = np.random.choice(customers, p=_zipf_prob(n_customers, 1.1))
        m = np.random.choice(merchants, p=_zipf_prob(n_merchants, 1.05))
        amount = np.random.lognormal(mean=amt_mu, sigma=amt_sigma)
        hour = np.random.randint(0,24)
        weekday = np.random.randint(0,7)
        device = np.random.randint(0,4)  # 0..3 device types
        acct_age = np.random.exponential(scale=400)  # days
        is_fraud = np.random.rand() < fraud_rate
        # Inject pattern: fraud more likely at odd hours and new accounts
        if acct_age < 30 and hour in [0,1,2,3,4]:
            if np.random.rand() < 0.2: is_fraud = True
        records[i] = [c, m, amount, hour, weekday, device, acct_age, float(is_fraud)]

    # adjacency: customers (0..n_customers-1) connected to merchants (n_customers..)
    adj = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    for r in records[:min(len(records), n_records)]:
        c = int(r[0])
        m = int(r[1]) + n_customers
        adj[c, m] += 1.0
        adj[m, c] += 1.0
    # normalize adjacency (row-normalize)
    row_sums = adj.sum(axis=1, keepdims=True) + 1e-6
    adj = adj / row_sums

    # node features: for customers and merchants
    node_feats = np.zeros((n_nodes, 6), dtype=np.float32)
    # customers features
    for i in range(n_customers):
        node_feats[i,0] = np.random.exponential(300)  # avg txn count proxy
        node_feats[i,1] = np.random.normal(0,1)       # synthetic embedding
        node_feats[i,2] = np.random.randint(0,4)      # dominant device
        node_feats[i,3] = np.random.uniform(0,1)      # risk propensity
        node_feats[i,4] = np.random.exponential(365)  # account age
        node_feats[i,5] = np.random.uniform(0,1)      # activity ratio
    for j in range(n_merchants):
        idx = n_customers + j
        node_feats[idx,0] = np.random.exponential(1000)
        node_feats[idx,1] = np.random.normal(0,1)
        node_feats[idx,2] = np.random.randint(0,4)
        node_feats[idx,3] = np.random.uniform(0,1)
        node_feats[idx,4] = np.random.exponential(1000)
        node_feats[idx,5] = np.random.uniform(0,1)

    return records, adj.astype(np.float32), node_feats.astype(np.float32)

def _zipf_prob(n, a=1.0):
    ranks = np.arange(1, n+1)
    probs = 1.0 / (ranks ** a)
    probs = probs / probs.sum()
    return probs

def synth_media(n_samples=20000, img_size=64, audio_len=16000, fake_fraction=0.2):
    """
    تولید تصاویر و بردارهای صوتی مصنوعی (نه فایل صوتی واقعی)
    تصاویر: نویز + الگوهای هندسی ساده
    صوت: سینوسی با نویز و تغییرات فرکانسی
    خروجی:
      imgs: numpy float32 (n,3,H,W)
      aud_features: numpy float32 (n,1,mel_bins) -- ساده‌سازی به ویژگی‌های کوتاه‌شده
      labels: binary (1 = fake)
    """
    imgs = np.zeros((n_samples,3,img_size,img_size), dtype=np.float32)
    aud_feats = np.zeros((n_samples,1,128), dtype=np.float32)
    labels = np.zeros((n_samples,), dtype=np.int64)
    n_fake = int(n_samples * fake_fraction)
    fake_idx = np.random.choice(np.arange(n_samples), n_fake, replace=False)
    for i in range(n_samples):
        # image: base texture
        base = np.random.rand(img_size, img_size)
        if i in fake_idx:
            # fake image: overlay synthetic face-like blobs (ellipses)
            im = base * 0.6 + _make_blob_pattern(img_size) * 0.4
            labels[i] = 1
        else:
            im = base * 0.9 + np.random.rand(img_size,img_size)*0.1
            labels[i] = 0
        # three channels variation
        imgs[i,0] = im * (0.9 + 0.2*np.random.rand())
        imgs[i,1] = im * (0.85 + 0.3*np.random.rand())
        imgs[i,2] = im * (0.8 + 0.4*np.random.rand())

        # audio features: simple spectral-like vector
        freqs = np.linspace(100, 4000, 128)
        if labels[i]==1:
            # fake audio: sinusoid with harmonics + noise
            base_signal = np.sin(2*np.pi*freqs*(0.0001 + np.random.rand(128)))
            aud_feats[i,0] = np.abs(base_signal) * (0.6 + 0.8*np.random.rand(128))
        else:
            base_signal = np.sin(2*np.pi*freqs*(0.00005 + np.random.rand(128)))
            aud_feats[i,0] = np.abs(base_signal) * (0.4 + 0.6*np.random.rand(128))
    # normalize
    imgs = (imgs - imgs.min()) / (imgs.max() - imgs.min() + 1e-9)
    aud_feats = (aud_feats - aud_feats.mean()) / (aud_feats.std() + 1e-9)
    return imgs.astype(np.float32), aud_feats.astype(np.float32), labels

class MultiModalFraudDataset(Dataset):
    """
    هر نمونه: (img, aud_feat, txn_vector, label)
    txn_vector: sampled transaction row (amount,hour,weekday,device,acct_age)
    """
    def __init__(self, records, imgs, auds, labels, n_samples=None):
        self.records = records
        self.imgs = imgs
        self.auds = auds
        self.labels = labels
        if n_samples is None:
            self.n = min(len(labels), len(records))
        else:
            self.n = n_samples
    def __len__(self):
        return self.n
    def __getitem__(self, idx):
        idx_img = idx % len(self.imgs)
        idx_rec = idx % len(self.records)
        img = torch.tensor(self.imgs[idx_img], dtype=torch.float32)
        aud = torch.tensor(self.auds[idx_img], dtype=torch.float32)
        rec = self.records[idx_rec]
        txn_vec = torch.tensor([rec[2], rec[3], rec[4], rec[5], rec[6]], dtype=torch.float32)
        label = torch.tensor(self.labels[idx_img], dtype=torch.long)
        return img, aud, txn_vec, label
