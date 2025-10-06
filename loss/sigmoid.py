import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))


x = np.array([-1, 0, 1])
print(sigmoid(x))  # Output: [0.26894142 0.5        0.73105858]