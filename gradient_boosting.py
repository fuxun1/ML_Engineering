# gradient_boosting.py（梯度提升）
import numpy as np
from sklearn.base import clone
from sklearn.tree import DecisionTreeRegressor
from sklearn.datasets import make_regression
from sklearn.metrics import mean_squared_error

class GradientBoosting:
    """
    简化版 Gradient Boosting 回归器
    """
    def __init__(self, base_learner, n_learners=10, learning_rate=0.1):
        """
        :param base_learner: 弱学习器，比如决策树
        :param n_learners: 弱学习器数量
        :param learning_rate: 学习率 eta
        """
        self.learners = [clone(base_learner) for _ in range(n_learners)]
        self.lr = learning_rate

    def fit(self, X, y):
        """
        训练 Gradient Boosting 模型
        """
        residual = y.copy()  # 初始残差（y - F0(x)，F0(x)=0，即将真实值y作为初始残差）
        for learner in self.learners:
            learner.fit(X, residual)               # 拟合残差（负梯度）
            residual -= self.lr * learner.predict(X)  # 更新残差（沿负梯度走一步），注意残差是全局变量

    def predict(self, X):
        """
        预测
        """
        preds = [learner.predict(X) for learner in self.learners]  # 弱学习器预测
        return np.array(preds).sum(axis=0) * self.lr              # 累加得到最终预测