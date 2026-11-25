import numpy as np


class SoftArgMaxCrossEntropy:
    def __init__(self):
        self.probabilities = None
        self._targets = None

    def forward(self, logits, targets):
        logits = np.asarray(logits, dtype=np.float64)
        targets = np.array(targets, dtype=np.float64)
        if targets.ndim == 1:
            labels = targets
            targets = np.zeros_like(logits)
            for i, label in enumerate(labels):
                targets[i, int(label)] = 1

        shifted = logits - logits.max(axis=1, keepdims=True)
        exp_shifted = np.exp(shifted)
        normalizer = exp_shifted.sum(axis=1, keepdims=True)
        self.probabilities = exp_shifted / normalizer
        self._targets = targets

        log_probabilities = shifted - np.log(normalizer)
        return float(-(targets * log_probabilities).sum() / len(logits))

    def backward(self):
        return (self.probabilities - self._targets) / len(self._targets)

    def __call__(self, logits, targets):
        return self.forward(logits, targets)
