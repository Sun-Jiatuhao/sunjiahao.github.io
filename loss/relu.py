import numpy as np
# 最常用的激活函数，简单高效，但存在“神经元死亡”问题。
def relu(x):
    return np.maximum(0, x)