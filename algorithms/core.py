import numpy as np


class Parameter:
    def __init__(self, data, name="parameter"):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self.name = name

    def zero_grad(self):
        self.grad.fill(0.0)


class Module:
    def __init__(self):
        self.training = True

    def children(self):
        return []

    def parameters(self):
        parameters = []
        for child in self.children():
            parameters.extend(child.parameters())
        return parameters

    def train(self, mode=True):
        self.training = mode
        for child in self.children():
            child.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def count_parameters(self):
        count = 0
        for parameter in self.parameters():
            count += parameter.data.size
        return count

    def state_dict(self):
        state = []
        for parameter in self.parameters():
            state.append(parameter.data.copy())
        return state

    def load_state_dict(self, state):
        for parameter, value in zip(self.parameters(), state):
            parameter.data[...] = value
        return self


class Pipeline(Module):
    def __init__(self, *modules):
        super().__init__()
        self.modules = list(modules)

    def children(self):
        return self.modules

    def forward(self, x):
        for module in self.modules:
            x = module.forward(x)
        return x

    def backward(self, grad_output):
        for module in reversed(self.modules):
            grad_output = module.backward(grad_output)
        return grad_output

