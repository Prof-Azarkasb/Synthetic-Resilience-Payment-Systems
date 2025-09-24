# qqplot.py
"""
تولید نمودار QQ (Quantile-Quantile) بین دو توزیع:
مثلاً بین توزیع امتیازهای مدل پیشنهادی و مدل مرجع.
می‌توانید هر دو آرایه‌ی numpy را به آن بدهید.
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats

def qqplot(arr1, arr2, title="QQ Plot"):
    """
    arr1, arr2: numpy arrays (امتیاز یا خطا یا هر متریک)
    """
    arr1 = np.sort(arr1.ravel())
    arr2 = np.sort(arr2.ravel())
    # تعداد کم‌تر را مبنا قرار بده
    n = min(len(arr1), len(arr2))
    quantiles = np.linspace(0,1,n)
    q1 = np.quantile(arr1, quantiles)
    q2 = np.quantile(arr2, quantiles)
    # رسم
    plt.figure(figsize=(6,6))
    plt.scatter(q1,q2,s=10,c='blue')
    minv,maxv = min(q1.min(),q2.min()), max(q1.max(),q2.max())
    plt.plot([minv,maxv],[minv,maxv],'r--')
    plt.xlabel('Quantiles arr1')
    plt.ylabel('Quantiles arr2')
    plt.title(title)
    plt.grid(True)
    plt.show()

# مثال استفاده:
if __name__=="__main__":
    np.random.seed(0)
    x = np.random.normal(0,1,1000)
    y = np.random.normal(0.1,1.1,1000)
    qqplot(x,y,title="QQ plot of Proposed vs Baseline scores")
