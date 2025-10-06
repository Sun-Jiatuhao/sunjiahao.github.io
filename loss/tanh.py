import numpy as np

def tanh(x):
    return np.tanh(x)

def tanh_original(x):
    return (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))