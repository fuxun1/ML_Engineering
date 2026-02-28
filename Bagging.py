import numpy as np
from sklearn.base import clone


class Bagging:
    """
    Bagging (Bootstrap Aggregating) 集成学习实现
    适用于回归任务（预测结果取平均）
    """

    def __init__(self, base_learner, n_learners):
        """
        初始化Bagging模型
        :param base_learner: 基学习器（如决策树、线性回归等）
        :param n_learners: 基学习器的数量
        """
        self.learners = [clone(base_learner) for _ in range(n_learners)]

    def fit(self, X, y):
        """
        训练模型：对每个基学习器进行自助采样后训练
        :param X: 特征矩阵 (DataFrame/ndarray)
        :param y: 标签向量 (Series/ndarray)
        """
        for learner in self.learners:
            # 自助采样：有放回地抽取与原数据集大小相同的样本
            examples = np.random.choice(np.arange(len(X)), len(X), replace=True)
            # 用采样后的数据集训练当前基学习器
            learner.fit(X.iloc[examples, :] if hasattr(X, 'iloc') else X[examples],
                        y.iloc[examples] if hasattr(y, 'iloc') else y[examples])

    def predict(self, X):
        """
        预测：对所有基学习器的预测结果取平均
        :param X: 待预测的特征矩阵
        :return: 最终预测结果
        """
        # 获取每个基学习器的预测结果
        preds = [learner.predict(X) for learner in self.learners]
        # 按列取平均（axis=0），得到最终预测值
        return np.array(preds).mean(axis=0)