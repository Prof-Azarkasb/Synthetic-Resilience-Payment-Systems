# main.py
"""
اسکریپت اصلی: تولید داده، آموزش مدل‌ها، ارزیابی و چاپ جداول
پارامترها قابل تنظیم با argparse
"""
import argparse
import torch
from torch.utils.data import DataLoader
import numpy as np
from data import synth_transactions, synth_media, MultiModalFraudDataset
from models import SimpleCNN, ViTLike, ResNetLight, GCNClassifier, GNNMultiTask, FusionEnsemble, DQNAgent
from train import train_media_model, eval_binary_model, train_gnn, evaluate_gnn_classification, simulate_reaction
from eval import ks_test, chi2_test, bootstrap_ci_metric
import time

def to_tensor(x, device):
    return torch.tensor(x, dtype=torch.float32).to(device)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_txn', type=int, default=200000)
    parser.add_argument('--n_media', type=int, default=20000)
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--epochs_media', type=int, default=4)
    parser.add_argument('--epochs_gnn', type=int, default=20)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device:", device)

    # 1) تولید داده
    print("Generating transaction data...")
    records, adj_np, node_feats_np = synth_transactions(n_records=args.n_txn)
    print("Generating media data...")
    imgs, auds, labels = synth_media(n_samples=args.n_media)

    # 2) dataset + dataloader
    dataset = MultiModalFraudDataset(records, imgs, auds, labels, n_samples=10000)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, drop_last=False)

    # 3) Baseline media models: CNN, ViT, ResNet
    print("Training/evaluating media baselines...")
    cnn = SimpleCNN()
    cnn = train_media_model(cnn, loader, device, epochs=args.epochs_media, lr=1e-3)
    prec_cnn, rec_cnn, f1_cnn, t_cnn = eval_binary_model(cnn, loader, device)
    print(f"[CNN] Prec {prec_cnn:.3f} Rec {rec_cnn:.3f} F1 {f1_cnn:.3f} dt {t_cnn:.4f}s")

    vit = ViTLike()
    vit = train_media_model(vit, loader, device, epochs=args.epochs_media, lr=1e-3)
    prec_vit, rec_vit, f1_vit, t_vit = eval_binary_model(vit, loader, device)
    print(f"[ViT-like] Prec {prec_vit:.3f} Rec {rec_vit:.3f} F1 {f1_vit:.3f} dt {t_vit:.4f}s")

    resnet = ResNetLight()
    resnet = train_media_model(resnet, loader, device, epochs=args.epochs_media, lr=1e-3)
    prec_res, rec_res, f1_res, t_res = eval_binary_model(resnet, loader, device)
    print(f"[ResNetLight] Prec {prec_res:.3f} Rec {rec_res:.3f} F1 {f1_res:.3f} dt {t_res:.4f}s")

    # 4) Transaction baseline: GCN simple
    print("Training GCN baseline on node-level proxy labels (heuristic)...")
    # create node-level labels heuristically: if a node (customer) has > threshold fraud txns
    # from records, mark corresponding customer nodes as 1 else 0
    n_customers = int(records[:,0].max())+1
    n_nodes = node_feats_np.shape[0]
    # create node labels: customers only (others zero)
    node_labels = torch.zeros(n_nodes, dtype=torch.float32)
    cust_fraud_counts = {}
    for r in records:
        c = int(r[0])
        lab = int(r[7])
        if lab==1:
            cust_fraud_counts[c] = cust_fraud_counts.get(c,0)+1
    for c in range(n_customers):
        node_labels[c] = 1.0 if cust_fraud_counts.get(c,0) >= 2 else 0.0
    node_feats = torch.tensor(node_feats_np, dtype=torch.float32)
    adj = torch.tensor(adj_np, dtype=torch.float32)
    gcn = GCNClassifier(in_dim=node_feats.shape[1])
    gcn = train_gnn(gcn, node_feats, adj, labels_node=node_labels, epochs=args.epochs_gnn, lr=1e-3, device=device)
    prec_gcn, rec_gcn, f1_gcn = evaluate_gnn_classification(gcn, node_feats, adj, node_labels, device=device)
    print(f"[GCN] Prec {prec_gcn:.3f} Rec {rec_gcn:.3f} F1 {f1_gcn:.3f}")

    # 5) Proposed model: GNN multi-task + fusion ensemble
    print("Training proposed GNN multi-task...")
    gnn = GNNMultiTask(in_dim=node_feats.shape[1])
    gnn = train_gnn(gnn, node_feats, adj, labels_node=node_labels, epochs=args.epochs_gnn, lr=1e-3, device=device)
    prec_gnn, rec_gnn, f1_gnn = evaluate_gnn_classification(gnn, node_feats, adj, node_labels, device=device)
    print(f"[GNN-MultiTask node-level] Prec {prec_gnn:.3f} Rec {rec_gnn:.3f} F1 {f1_gnn:.3f}")

    # fusion ensemble: use resnet as media encoder and pooled node repr for txn
    print("Evaluating fusion ensemble...")
    fusion = FusionEnsemble(media_encoder=resnet, txn_encoder=None)
    fusion = fusion.to(device)
    # quick evaluation: for each sample, build txn_emb by averaging node_feats (as example)
    preds=[]
    trues=[]
    times=[]
    with torch.no_grad():
        for img, aud, txn_vec, lab in loader:
            img = img.to(device)
            t0 = time.time()
            # node_repr: use node_feats mean (as simple proxy)
            node_repr = torch.tensor(node_feats_np.mean(axis=0)).unsqueeze(0).to(device)
            node_repr = node_repr.unsqueeze(0).expand(img.size(0), -1)  # B,feat
            out = fusion(img, None, node_repr, node_repr)
            t1 = time.time()
            probs = out.cpu().numpy()
            preds.append((probs>0.5).astype(int))
            trues.append(lab.numpy())
            times.append((t1-t0)/img.size(0))
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    prec_f, rec_f, f1_f = (precision_recall_f1(trues, preds))
    mean_dt = np.mean(times)
    print(f"[Ensemble] Prec {prec_f:.3f} Rec {rec_f:.3f} F1 {f1_f:.3f} dt {mean_dt:.4f}s")

    # 6) DQN agent simulation for reaction
    print("Simulating reaction agent (DQN) ...")
    from models import DQNAgent
    # state_dim: we define simple state = [detection_score, txn_amount_norm, hour_norm, acct_age_norm]
    state_dim = 4
    action_dim = 3  # 0 noop, 1 request_2fa, 2 block
    agent = DQNAgent(state_dim, action_dim)
    # build detection list: for N events sample features and true labels
    detection_list = []
    loader_small = DataLoader(dataset, batch_size=1, shuffle=True)
    cnt=0
    for img, aud, txn_vec, lab in loader_small:
        # detection score: use fusion output as proxy
        with torch.no_grad():
            media_emb = resnet(img.to(device))
            # txn features normalized
            amount = (txn_vec[:,0] - 2300000.0) / 1e6
            hour = txn_vec[:,1]/23.0
            acct_age = txn_vec[:,4]/365.0
            state = torch.tensor([float(media_emb.mean().cpu().numpy()), float(amount), float(hour), float(acct_age)], dtype=torch.float32)
            detection_list.append((state, int(lab.item())))
        cnt+=1
        if cnt>=500:
            break
    success, mean_steps = simulate_reaction(agent, detection_list, max_steps=3)
    print(f"[DQN-sim] success_rate {success:.3f}, mean_steps {mean_steps:.3f}")

    # 7) Print summary table 
    print("\nSummary Table (example):")
    print("Model\tPrecision\tRecall\tF1\tDetectionTime(s)")
    print(f"CNN\t{prec_cnn:.2f}\t{rec_cnn:.2f}\t{f1_cnn:.2f}\t{t_cnn:.4f}")
    print(f"ViT\t{prec_vit:.2f}\t{rec_vit:.2f}\t{f1_vit:.2f}\t{t_vit:.4f}")
    print(f"ResNet\t{prec_res:.2f}\t{rec_res:.2f}\t{f1_res:.2f}\t{t_res:.4f}")
    print(f"GCN\t{prec_gcn:.2f}\t{rec_gcn:.2f}\t{f1_gcn:.2f}\t-")
    print(f"Ensemble\t{prec_f:.2f}\t{rec_f:.2f}\t{f1_f:.2f}\t{mean_dt:.4f}")
    print(f"GNN-MT\t{prec_gnn:.2f}\t{rec_gnn:.2f}\t{f1_gnn:.2f}\t-")

def precision_recall_f1(y_true, y_pred):
    from sklearn.metrics import precision_score, recall_score, f1_score
    p = precision_score(y_true, y_pred, zero_division=0)
    r = recall_score(y_true, y_pred, zero_division=0)
    f = f1_score(y_true, y_pred, zero_division=0)
    return p,r,f

if __name__ == "__main__":
    main()
