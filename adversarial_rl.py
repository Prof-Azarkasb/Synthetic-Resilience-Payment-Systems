# adversarial_rl.py
"""
شبیه‌سازی مهاجم تطبیقی که با RL ساده می‌کوشد تصمیم مدل دفاع را دور بزند.
در این مثال یک عامل Q-learning سعی می‌کند ویژگی‌های ورودی را دستکاری کند
تا احتمال شناسایی توسط مدل پیشنهادی کاهش یابد.
"""

import numpy as np
import torch

class AdaptiveAttacker:
    def __init__(self, state_dim, action_dim, lr=0.1, gamma=0.95, eps=1.0, eps_decay=0.995):
        self.q_table = np.zeros((state_dim, action_dim))
        self.lr=lr
        self.gamma=gamma
        self.eps=eps
        self.eps_decay=eps_decay
        self.state_dim=state_dim
        self.action_dim=action_dim
    def select(self,state_idx):
        if np.random.rand()<self.eps:
            return np.random.randint(self.action_dim)
        return np.argmax(self.q_table[state_idx])
    def update(self,s,a,r,s2):
        best=np.max(self.q_table[s2])
        self.q_table[s,a]=self.q_table[s,a]+self.lr*(r+self.gamma*best-self.q_table[s,a])
        self.eps=max(0.05,self.eps*self.eps_decay)

def simulate_adversarial(model, device, n_episodes=1000):
    """
    شبیه‌سازی: مهاجم می‌تواند یک ویژگی را ±δ تغییر دهد
    state = باینری: آیا شناسایی شده یا نه
    action = تغییر ویژگی یا عدم تغییر
    هدف مهاجم: کاهش احتمال شناسایی (افزایش reward)
    """
    attacker=AdaptiveAttacker(state_dim=2,action_dim=3) # state:0 not detected,1 detected
    success=0
    for ep in range(n_episodes):
        # نمونه جعلی
        x=torch.rand(1,3,64,64).to(device)
        with torch.no_grad():
            emb=model(x)
            logits=torch.sigmoid(torch.nn.Linear(emb.size(1),1).to(device)(emb))
            detected=int(logits.item()>0.5)
        state=detected
        for step in range(3):
            a=attacker.select(state)
            # اعمال حمله: a=0 no change, a=1 noise-, a=2 noise+
            if a==1:
                x=x-0.05*torch.randn_like(x)
            elif a==2:
                x=x+0.05*torch.randn_like(x)
            x=torch.clamp(x,0,1)
            with torch.no_grad():
                emb=model(x)
                logits=torch.sigmoid(torch.nn.Linear(emb.size(1),1).to(device)(emb))
                detected=int(logits.item()>0.5)
            reward=1.0 if detected==0 else -0.5
            attacker.update(state,a,reward,detected)
            state=detected
            if detected==0:
                success+=1
                break
    print("Adaptive attacker success rate:",success/n_episodes)
    return success/n_episodes

# مثال استفاده:
if __name__=="__main__":
    from models import SimpleCNN
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=SimpleCNN().to(device)
    simulate_adversarial(model,device)
