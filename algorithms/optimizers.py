import numpy as np


class AdaMax:
    def __init__(
        self,
        parameters,
        learning_rate=0.01,
        beta1=0.9,
        beta2=0.999,
        eps=1e-8,
        weight_decay=0,
    ):
        self.parameters = list(parameters)
        self.learning_rate = float(learning_rate)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.step_number = 0
        self.first_moments = []
        self.infinity_norms = []
        for parameter in self.parameters:
            self.first_moments.append(np.zeros_like(parameter.data))
            self.infinity_norms.append(np.zeros_like(parameter.data))

    def step(self):
        self.step_number += 1
        correction = 1 - self.beta1**self.step_number
        for i, parameter in enumerate(self.parameters):
            gradient = parameter.grad
            m = self.first_moments[i]
            u = self.infinity_norms[i]

            np.copyto(m, self.beta1 * m + (1 - self.beta1) * gradient)
            np.copyto(u, np.maximum(self.beta2 * u, np.abs(gradient)))
            parameter.data -= self.learning_rate * m / (correction * (u + self.eps))
            if self.weight_decay:
                parameter.data *= 1 - self.learning_rate * self.weight_decay

    def zero_grad(self):
        for parameter in self.parameters:
            parameter.zero_grad()

    def set_learning_rate(self, value):
        self.learning_rate = float(value)


def clip_grad_norm(parameters, max_norm):
    squared_norms = []
    for parameter in parameters:
        squared_norms.append(float((parameter.grad**2).sum()))
    total_norm = float(np.sqrt(sum(squared_norms)))
    if 0 < max_norm < total_norm:
        scale = max_norm / (total_norm + 1e-12)
        for parameter in parameters:
            parameter.grad *= scale
    return total_norm
