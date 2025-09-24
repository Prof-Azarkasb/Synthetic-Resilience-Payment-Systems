# train.py
"""
حلقه‌های آموزش و ارزیابی:
- آموزش مدل‌های پایه (SimpleCNN, ViTLike, ResNetLight)
- آموزش مدل‌های گرافی و مدل پیشنهادی
- ارزیابی معیارها: precision, recall, f1 و میانگین زمان تشخیص (per-sample)
- شبیه‌سازی واکنش با عامل DQN: سنجش نرخ موفقیت و زمان واکنش (میانگین)
"""
import time
import torch
import torch.nn as nn
from sklearn.metrics import precision_score, recall_score, f1_score
import numpy as np

def train_media_model(model, dataloader, device, epochs=3, lr=1e-3):
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    model.train()
    for ep in range(epochs):
        epoch_loss = 0.0
        for imgs, auds, txns, labels in dataloader:
            imgs = imgs.to(device)
            labels = labels.to(device).float()
            emb = model(imgs)
            logits = nn.Linear(emb.size(1),1).to(device)(emb)  # local head
            loss = criterion(logits.squeeze(), labels)
            opt.zero_grad(); loss.backward(); opt.step()
            epoch_loss += loss.item()
    return model

def eval_binary_model(model, dataloader, device):
    model = model.to(device)
    model.eval()
    preds = []
    trues = []
    times = []
    with torch.no_grad():
        for imgs, auds, txns, labels in dataloader:
            imgs = imgs.to(device)
            t0 = time.time()
            emb = model(imgs)
            # apply local linear layer (simulate detection head)
            logits = nn.Linear(emb.size(1),1).to(device)(emb)
            out = torch.sigmoid(logits).squeeze().cpu().numpy()
            t1 = time.time()
            times.append((t1-t0)/imgs.size(0))
            pred = (out>0.5).astype(int)
            preds.append(pred)
            trues.append(labels.numpy())
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    prec = precision_score(trues, preds, zero_division=0)
    rec = recall_score(trues, preds, zero_division=0)
    f1 = f1_score(trues, preds, zero_division=0)
    mean_time = np.mean(times)
    return prec, rec, f1, mean_time

def train_gnn(model, node_feats, adj, labels_node=None, epochs=20, lr=1e-3, device='cpu'):
    """
    ساده: آموز‌ش بر اساس سیگنال نودها اگر labels_node موجود باشد
    node_feats: torch tensor (N, feat)
    adj: torch tensor (N,N)
    """
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    # pseudo labels: if not provided, use aggregated transaction labels heuristic
    N = node_feats.size(0)
    if labels_node is None:
        labels_node = torch.zeros(N, dtype=torch.float32).to(device)
    for ep in range(epochs):
        opt.zero_grad()
        cls, score = model(node_feats.to(device), adj.to(device))
        # classification loss (binary)
        loss_cls = nn.BCELoss()(cls, labels_node)
        # regularization: score closeness
        loss_reg = 0.1 * torch.mean(score**2)
        loss = loss_cls + loss_reg
        loss.backward()
        opt.step()
    return model

def evaluate_gnn_classification(model, node_feats, adj, node_labels, device='cpu'):
    model = model.to(device)
    model.eval()
    with torch.no_grad():
        cls, score = model(node_feats.to(device), adj.to(device))
    preds = (cls.cpu().numpy() > 0.5).astype(int)
    trues = node_labels.cpu().numpy().astype(int)
    prec = precision_score(trues, preds, zero_division=0)
    rec = recall_score(trues, preds, zero_division=0)
    f1 = f1_score(trues, preds, zero_division=0)
    return prec, rec, f1

def simulate_reaction(agent, detections, max_steps=5):
    """
    شبیه‌سازی وظیفهٔ واکنش:
      detections: لیستی از ویژگی‌های حالت برای هر رخداد (tensor)
    رفتار ساده:
      - اگر مدل تشخیص داده باشد (label=1) و عامل عمل مناسب انتخاب کند، آن رخداد خنثی می‌شود.
      - نرخ موفقیت: درصد رخدادهای مخرب که قبل از تکمیل تراکنش متوقف شدند.
      - زمان واکنش: میانگین تعداد گام‌های لازم تا واکنش مناسب.
    این تابع نمونه‌ای است تا متریک واکنش را بسنجیم.
    """
    successes = 0
    steps_taken = []
    for state, true_label in detections:
        s = state
        done = False
        for step in range(max_steps):
            a = agent.select(s)
            # تعریف فضای عمل: 0 = no-op, 1 = request_2fa, 2 = block
            if true_label==1 and a==2:
                # موفق
                successes += 1
                steps_taken.append(step+1)
                done=True
                break
            if true_label==1 and a==1 and np.random.rand()<0.6:
                # 2FA ممکن است موفق باشد
                successes += 1
                steps_taken.append(step+1)
                done=True
                break
        if not done:
            steps_taken.append(max_steps)
    success_rate = successes / len(detections)
    mean_steps = float(np.mean(steps_taken))
    return success_rate, mean_steps
