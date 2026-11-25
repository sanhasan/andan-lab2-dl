import numpy as np

from algorithms.core import Module


def make_activation(name: str) -> Module:
    activations = {
        "elu": ELU,
        "softplus": Softplus,
        "swish": Swish,
        "identity": Identity,
    }
    return activations[name.lower()]()


def stable_sigmoid(x: np.ndarray) -> np.ndarray:
    result = np.empty_like(x, dtype=np.float64)
    positive = x >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    exp_x = np.exp(x[~positive])
    result[~positive] = exp_x / (1.0 + exp_x)
    return result


class ELU(Module):
    def __init__(self, alpha: float = 1.0):
        super().__init__()
        self.alpha = float(alpha)
        self._output: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._output = np.where(x > 0.0, x, self.alpha * np.expm1(x))
        return self._output

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        derivative = np.where(self._output > 0.0, 1.0, self._output + self.alpha)
        return grad_output * derivative


class Softplus(Module):
    def __init__(self, beta: float = 1.0):
        super().__init__()
        self.beta = float(beta)
        self._input: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._input = x
        scaled = self.beta * x
        return (np.maximum(scaled, 0.0) + np.log1p(np.exp(-np.abs(scaled)))) / self.beta

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output * stable_sigmoid(self.beta * self._input)


class Swish(Module):
    def __init__(self, beta: float = 1.0):
        super().__init__()
        self.beta = float(beta)
        self._input: np.ndarray | None = None
        self._sigmoid: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._input = x
        self._sigmoid = stable_sigmoid(self.beta * x)
        return x * self._sigmoid

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        derivative = self._sigmoid + self.beta * self._input * self._sigmoid * (
            1.0 - self._sigmoid
        )
        return grad_output * derivative


class Identity(Module):
    def forward(self, x: np.ndarray) -> np.ndarray:
        return x

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output

