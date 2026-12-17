"""Elementary gates, shared by the circuit modules.

A gate is a real matrix on the wires it touches, the first wire being the most significant bit of the
matrix index.  controlled() puts the control first.  CRy is the exception: its wires are (target,
control), the order in which the rotation ladder of the networks meets them (target above control).
"""
import numpy as np

H2 = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
X2 = np.array([[0.0, 1.0], [1.0, 0.0]])
Z2 = np.diag([1.0, -1.0])


def controlled(U, on=1):
    """U controlled by one more wire, which comes first; U acts if the control bit equals `on`."""
    d = len(U)
    C = np.eye(2 * d)
    C[on * d:(on + 1) * d, on * d:(on + 1) * d] = U
    return C


CNOT = controlled(X2)
CZ = controlled(Z2)


def Ry(th):
    return np.array([[np.cos(th / 2), -np.sin(th / 2)], [np.sin(th / 2), np.cos(th / 2)]])


def CRy(th):
    """controlled R_y, wire order (target, control)"""
    U = np.eye(4)
    U[np.ix_([1, 3], [1, 3])] = Ry(th)          # control bit (second wire) = 1
    return U


def sigma(m):
    """bit rotation on m wires: the first wire moves to the last position"""
    d = 2 ** m
    U = np.zeros((d, d))
    for i in range(d):
        bits = [(i >> (m - 1 - w)) & 1 for w in range(m)]
        U[sum(bits[w] << (m - 1 - ((w - 1) % m)) for w in range(m)), i] = 1.0
    return U


def on_wires(U, wires, n):
    """the dense 2^n x 2^n matrix of the gate U on the given wires of an n-wire register"""
    k = len(wires)
    rest = [w for w in range(n) if w not in wires]
    X = np.tensordot(U.reshape([2] * (2 * k)), np.eye(2 ** len(rest)).reshape([2] * (2 * len(rest))), axes=0)
    # axes of X: gate outputs, gate inputs, other outputs, other inputs
    cur = ([('o', w) for w in wires] + [('i', w) for w in wires]
           + [('o', w) for w in rest] + [('i', w) for w in rest])
    want = [('o', w) for w in range(n)] + [('i', w) for w in range(n)]
    return np.transpose(X, [cur.index(t) for t in want]).reshape(2 ** n, 2 ** n)


class Gate:
    """a named gate of a network: the layer it belongs to, its wires and its matrix"""

    def __init__(self, name, layer, wires, mat):
        self.name, self.layer, self.wires, self.mat = name, layer, tuple(wires), mat

    def span_dense(self):
        """dense matrix on the contiguous span min(wires)..max(wires), and the first wire of the span"""
        a = min(self.wires)
        return on_wires(self.mat, [w - a for w in self.wires], max(self.wires) - a + 1), a
