import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei']
rcParams['axes.unicode_minus'] = False

# ========== 1. 数据集 ==========
np.random.seed(42)
N = 100
X = 2 * np.random.rand(N, 1)
y = 4 + 3 * X + np.random.randn(N, 1)  # y = 4 + 3x + 噪声

X_b = np.c_[np.ones((N, 1)), X]  # 添加偏置项

# ========== 2. 梯度下降实现 ==========
def batch_gradient_descent(X, y, lr=0.1, n_iters=1000):
    m = len(y)
    theta = np.random.randn(2, 1)
    for i in range(n_iters):
        gradients = 2/m * X.T @ (X @ theta - y)
        theta -= lr * gradients
    return theta

def stochastic_gradient_descent(X, y, lr=0.1, n_iters=1000):
    m = len(y)
    theta = np.random.randn(2, 1)
    for i in range(n_iters):
        idx = np.random.randint(m)
        xi = X[idx:idx+1]
        yi = y[idx:idx+1]
        gradients = 2 * xi.T @ (xi @ theta - yi)
        theta -= lr * gradients
    return theta

def mini_batch_gradient_descent(X, y, lr=0.1, n_iters=1000, batch_size=20):
    m = len(y)
    theta = np.random.randn(2, 1)
    for i in range(n_iters):
        idx = np.random.choice(m, batch_size, replace=False)
        xi = X[idx]
        yi = y[idx]
        gradients = 2/batch_size * xi.T @ (xi @ theta - yi)
        theta -= lr * gradients
    return theta

# ========== 3. 多次实验 ==========
def run_experiments(method, X, y, runs=50):
    thetas = []
    for _ in range(runs):
        theta = method(X, y)
        thetas.append(theta)
    return np.array(thetas)

bgd_thetas = run_experiments(batch_gradient_descent, X_b, y)
sgd_thetas = run_experiments(stochastic_gradient_descent, X_b, y)
mbgd_thetas = run_experiments(mini_batch_gradient_descent, X_b, y)

# ========== 4. 偏差和方差 ==========
def bias_variance_analysis(thetas, X, y):
    preds = np.array([X @ theta for theta in thetas])  # (runs, N, 1)
    mean_pred = np.mean(preds, axis=0)   # 平均预测
    bias2 = np.mean((mean_pred - y) ** 2)  # 偏差的平方
    var = np.mean(np.mean((preds - mean_pred) ** 2, axis=0))  # 方差
    return bias2, var

bgd_bias, bgd_var = bias_variance_analysis(bgd_thetas, X_b, y)
sgd_bias, sgd_var = bias_variance_analysis(sgd_thetas, X_b, y)
mbgd_bias, mbgd_var = bias_variance_analysis(mbgd_thetas, X_b, y)

print("批量梯度下降: 偏差^2 =", bgd_bias, ", 方差 =", bgd_var)
print("随机梯度下降: 偏差^2 =", sgd_bias, ", 方差 =", sgd_var)
print("小批量梯度下降: 偏差^2 =", mbgd_bias, ", 方差 =", mbgd_var)

# ========== 5. 可视化 ==========
labels = ["批量", "随机", "小批量"]
biases = [bgd_bias, sgd_bias, mbgd_bias]
variances = [bgd_var, sgd_var, mbgd_var]

x = np.arange(len(labels))
bar1 = plt.bar(x - 0.2, biases, 0.4, label='偏差^2')
bar2 = plt.bar(x + 0.2, variances, 0.4, label='方差')

# 在柱形图上标注数值
for rect in bar1 + bar2:
    height = rect.get_height()
    plt.text(rect.get_x() + rect.get_width()/2, height, f'{height:.3f}',
             ha='center', va='bottom', fontsize=9)

plt.xticks(x, labels)
plt.ylabel('误差')
plt.legend()
plt.title("三种梯度下降方法的偏差-方差分析")
plt.show()
