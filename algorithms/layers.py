import numpy as np

from algorithms.activations import make_activation
from algorithms.core import Module, Parameter
from algorithms.initialization import dense_start_values, rbf_start_values


class Dense(Module):
    def __init__(self, in_features, out_features, rng, activation="identity"):
        super().__init__()
        activation = activation.lower()
        self.activation = make_activation(activation)

        weights, bias = dense_start_values(in_features, out_features, rng)
        self.weight = Parameter(weights, "dense.weight")
        self.bias = Parameter(bias, "dense.bias")

    def forward(self, x):
        self._input = np.asarray(x, dtype=np.float64)
        return self.activation.forward(self._input @ self.weight.data + self.bias.data)

    def backward(self, grad_output):
        grad_linear = self.activation.backward(grad_output)
        self.weight.grad += self._input.T @ grad_linear
        self.bias.grad += grad_linear.sum(axis=0)
        return grad_linear @ self.weight.data.T

    def parameters(self):
        return [self.weight, self.bias]

    def children(self):
        return [self.activation]


class RBF(Module):
    def __init__(self, in_features, out_features, rng, trainable_gamma=True):
        super().__init__()
        self.out_features = int(out_features)
        self.trainable_gamma = bool(trainable_gamma)

        centers, log_gamma = rbf_start_values(in_features, out_features, rng)
        self.centers = Parameter(centers, "rbf.centers")
        self.log_gamma = Parameter(log_gamma, "rbf.log_gamma")

    def gamma(self):
        return np.exp(self.log_gamma.data)

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64)
        self._input = x
        self._distance_squared = np.empty((len(x), self.out_features))
        for j, center in enumerate(self.centers.data):
            difference = x - center
            self._distance_squared[:, j] = (difference**2).sum(axis=1)

        self._output = np.exp(-self._distance_squared * self.gamma())
        return self._output

    def backward(self, grad_output):
        grad_distances = -grad_output * self._output * self.gamma()
        grad_input = np.zeros_like(self._input)
        for j, center in enumerate(self.centers.data):
            grad_distance = grad_distances[:, j]
            difference = self._input - center
            grad_difference = 2 * difference * grad_distance.reshape(-1, 1)
            grad_input += grad_difference
            self.centers.grad[j] -= grad_difference.sum(axis=0)

            if self.trainable_gamma:
                distance_squared = self._distance_squared[:, j]
                self.log_gamma.grad[j] += (grad_distance * distance_squared).sum()
        return grad_input

    def parameters(self):
        if self.trainable_gamma:
            return [self.centers, self.log_gamma]
        return [self.centers]


class Residual(Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, x):
        return x + self.module.forward(x)

    def backward(self, grad_output):
        return grad_output + self.module.backward(grad_output)

    def children(self):
        return [self.module]


class BatchNorm1d(Module):
    def __init__(self, num_features, momentum=0.1, eps=1e-5):
        super().__init__()
        self.momentum = float(momentum)
        self.eps = float(eps)
        self.weight = Parameter(np.ones(num_features), "batchnorm.weight")
        self.bias = Parameter(np.zeros(num_features), "batchnorm.bias")
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)

    def forward(self, x):
        x = np.asarray(x, dtype=np.float64)
        if self.training:
            mean = x.mean(axis=0)
            variance = x.var(axis=0)
            decay = 1 - self.momentum
            self.running_mean = decay * self.running_mean + self.momentum * mean
            self.running_var = decay * self.running_var + self.momentum * variance
        else:
            mean = self.running_mean
            variance = self.running_var

        self._inverse_std = 1 / np.sqrt(variance + self.eps)
        self._normalized = (x - mean) * self._inverse_std
        return self.weight.data * self._normalized + self.bias.data

    def backward(self, grad_output):
        self.weight.grad += (grad_output * self._normalized).sum(axis=0)
        self.bias.grad += grad_output.sum(axis=0)
        grad_normalized = grad_output * self.weight.data

        if not self.training:
            return grad_normalized * self._inverse_std

        batch_size = len(grad_output)
        grad_sum = grad_normalized.sum(axis=0)
        projection = (grad_normalized * self._normalized).sum(axis=0)
        grad_input = batch_size * grad_normalized - grad_sum - self._normalized * projection
        return self._inverse_std / batch_size * grad_input

    def parameters(self):
        return [self.weight, self.bias]


class Dropout(Module):
    def __init__(self, probability, rng):
        super().__init__()
        self.probability = float(probability)
        self.rng = rng
        self._mask = None

    def forward(self, x):
        if not self.training or self.probability == 0:
            self._mask = None
            return x
        keep_probability = 1 - self.probability
        mask = self.rng.random(x.shape) < keep_probability
        self._mask = mask / keep_probability
        return x * self._mask

    def backward(self, grad_output):
        if not self.training or self._mask is None:
            return grad_output
        return grad_output * self._mask
