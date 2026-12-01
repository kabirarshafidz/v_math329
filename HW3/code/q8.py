import numpy as np
import matplotlib.pyplot as plt
from q3 import construct_AC

M = np.kron([[1, 1], [0, 1]], np.eye(2))   # 4x4
B = np.kron([[0], [1]], np.eye(2))         # 4x2
U_MAX = 0.01


def mpcpgd(A, C, z, step_size, u0, steps=1000, tol=1e-8, u_max=U_MAX):
    """Projected gradient descent for min 1/2||Au + Cz||^2 s.t. |u_i| <= u_max."""
    c = C @ z
    u = np.clip(u0, -u_max, u_max)
    for i in range(steps):
        grad = A.T @ (A @ u + c)
        u_new = np.clip(u - step_size * grad, -u_max, u_max)
        if  np.linalg.norm(u_new - u) / step_size < tol:
            u = u_new
            break
        u = u_new

    return u, i + 1                                           # full plan, iterations used


def simulate_con(sigma, T, steps, init, seed=0):
    A, C = construct_AC(T)
    step_size = 1 / np.linalg.eigvalsh(A.T @ A)[-1]
    rng = np.random.default_rng(seed)
    z = init
    Z = [z]
    U = []
    iters = []
    for t in range(steps):
        u, it = mpcpgd(A, C, z, step_size, np.zeros(2 * T))
        z = M @ z + B @ u[:2] + sigma * rng.standard_normal(4)

        Z.append(z)
        U.append(u[:2])
        iters.append(it)
        
    return np.array(Z), np.array(U), np.array(iters)