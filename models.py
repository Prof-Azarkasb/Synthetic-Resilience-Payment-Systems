# models.py
"""
معماری‌ها:
- SimpleCNN (media baseline)
- ViT-like (image transformer baseline)
- ResNetBasic (سبک ResNet برای baseline)
- GCN (برای تراکنش‌ها)
- GNN_MultiTask (پیشنهادی) -> خروجی: (cls_prob_per_node, reg_score_per_node)
- Ensemble fusion (ترکیب مدیا + تراکنش)
- DQN agent (عامل واکنش)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ---------------------------
#  Media models (image / audio fusion)
# ---------------------------
class SimpleCNN(nn.Module):
    def __init__(self, out_dim=64):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32,64,kernel_size=3,padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.AdaptiveAvgPool2d((8,8))
        self.fc = nn.Linear(64*8*8, out_dim)
    def forward(self, img):
        x = F.relu(self.bn1(self.conv1(img)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return F.relu(self.fc(x))

class ResNetBasicBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.downsample = None
        if stride!=1 or in_ch!=out_ch:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )
    def forward(self,x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(identity)
        out += identity
        return F.relu(out)

class ResNetLight(nn.Module):
    def __init__(self, out_dim=64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(3,2,1)
        )
        self.layer1 = ResNetBasicBlock(32,64,stride=2)
        self.layer2 = ResNetBasicBlock(64,128,stride=2)
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(128, out_dim)
    def forward(self,img):
        x = self.stem(img)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.pool(x).view(x.size(0), -1)
        return F.relu(self.fc(x))

class ViTLike(nn.Module):
    def __init__(self, img_size=64, patch=8, d_model=128, nhead=4, nlayers=3, out_dim=64):
        super().__init__()
        assert img_size % patch == 0
        num_patches = (img_size//patch)**2
        self.patch = patch
        self.flatten_dim = 3 * patch * patch
        self.patch_proj = nn.Linear(self.flatten_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, d_model)*0.02)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead)
        self.encoder = nn.TransformerEncoder(encoder_layer, nlayers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(d_model, out_dim)
    def forward(self, img):
        # img: B,3,H,W
        B,C,H,W = img.shape
        p = self.patch
        patches = img.unfold(2, p, p).unfold(3, p, p)  # B,C, n_h, n_w, p, p
        patches = patches.contiguous().view(B, C, -1, p, p)
        patches = patches.permute(0,2,1,3,4).contiguous()  # B, N, C, p, p
        patches = patches.view(B, patches.shape[1], -1)  # B,N, C*p*p
        x = self.patch_proj(patches) + self.pos_embed
        x = self.encoder(x)  # B,N,d
        x = x.mean(dim=1)
        return F.relu(self.fc(x))

# ---------------------------
#  Transaction graph models (GCN / GNN multitask)
# ---------------------------
class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
    def forward(self, x, adj):
        # adj: dense row-normalized adjacency
        out = torch.matmul(adj, x)
        out = self.linear(out)
        return F.relu(out)

class GCNClassifier(nn.Module):
    def __init__(self, in_dim=6, hidden=64):
        super().__init__()
        self.g1 = GCNLayer(in_dim, hidden)
        self.g2 = GCNLayer(hidden, hidden)
        self.classifier = nn.Linear(hidden, 1)
    def forward(self, x, adj):
        h = self.g1(x,adj)
        h = self.g2(h,adj)
        logits = torch.sigmoid(self.classifier(h)).squeeze(-1)
        return logits  # per node

class GNNMultiTask(nn.Module):
    def __init__(self, in_dim=6, hidden=96):
        super().__init__()
        self.g1 = GCNLayer(in_dim, hidden)
        self.g2 = GCNLayer(hidden, hidden)
        # classification head (per-node)
        self.cls = nn.Linear(hidden, 1)
        # regression / scoring head
        self.score = nn.Linear(hidden, 1)
    def forward(self, x, adj):
        h = self.g1(x,adj)
        h = self.g2(h,adj)
        cls_p = torch.sigmoid(self.cls(h)).squeeze(-1)
        sc = torch.tanh(self.score(h)).squeeze(-1)
        return cls_p, sc

# ---------------------------
#  Ensemble fusion (media + txn)
# ---------------------------
class FusionEnsemble(nn.Module):
    def __init__(self, media_encoder, txn_encoder, hidden=64):
        super().__init__()
        self.media = media_encoder
        self.txn = txn_encoder
        self.fc1 = nn.Linear(self.media_out_dim()+self.txn_out_dim(), hidden)
        self.out = nn.Linear(hidden,1)
    def media_out_dim(self):
        # heuristic: encoder returns vector dim
        return 64
    def txn_out_dim(self):
        return 64
    def forward(self, img, aud_feat, txn_vec, node_repr=None):
        # media encoder returns embedding; discard aud for simplicity or concat if available
        med = self.media(img)
        # txn aggregator: if node_repr given, use pooled node features else use txn_vec FC
        if node_repr is not None:
            txn_emb = node_repr.mean(dim=0, keepdim=True).expand(med.size(0), -1)
        else:
            txn_emb = txn_vec  # assume shape B,64 or so
        x = torch.cat([med, txn_emb], dim=1)
        x = F.relu(self.fc1(x))
        return torch.sigmoid(self.out(x)).squeeze(-1)

# ---------------------------
#  DQN agent (reaction)
# ---------------------------
class ReactionDQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.q = nn.Linear(128, action_dim)
    def forward(self, s):
        x = F.relu(self.fc1(s))
        x = F.relu(self.fc2(x))
        return self.q(x)

class DQNAgent:
    def __init__(self, state_dim, action_dim, lr=1e-3, gamma=0.99, eps_start=1.0, eps_end=0.05, eps_decay=0.995):
        self.net = ReactionDQN(state_dim, action_dim)
        self.target = ReactionDQN(state_dim, action_dim)
        self.target.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma = gamma
        self.eps = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay
        self.replay = []
        self.max_mem = 20000
    def select(self, state):
        if torch.rand(1).item() < self.eps:
            return int(torch.randint(0, self.net.q.out_features, (1,)).item())
        with torch.no_grad():
            q = self.net(state.unsqueeze(0))
            return int(q.argmax().item())
    def store(self, s,a,r,s2,done):
        if len(self.replay)>=self.max_mem:
            self.replay.pop(0)
        self.replay.append((s.detach().clone(), a, r, s2.detach().clone() if s2 is not None else None, done))
    def update(self, batch_size=64):
        if len(self.replay) < batch_size:
            return
        import random
        batch = random.sample(self.replay, batch_size)
        s = torch.stack([b[0] for b in batch])
        a = torch.tensor([b[1] for b in batch], dtype=torch.long)
        r = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        s2 = torch.stack([b[3] if b[3] is not None else torch.zeros_like(b[0]) for b in batch])
        done = torch.tensor([b[4] for b in batch], dtype=torch.float32)
        qvals = self.net(s)
        q_sel = qvals[torch.arange(batch_size), a]
        with torch.no_grad():
            qnext = self.target(s2).max(1)[0]
        target = r + (1-done) * self.gamma * qnext
        loss = F.mse_loss(q_sel, target)
        self.opt.zero_grad(); loss.backward(); self.opt.step()
        self.eps = max(self.eps * self.eps_decay, self.eps_end)
    def sync(self):
        self.target.load_state_dict(self.net.state_dict())
