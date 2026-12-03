from q1 import construct_AC
import numpy as np

M = np.kron([[1, 1], [0, 1]], np.eye(2))   # 4x4
B = np.kron([[0], [1]], np.eye(2))         # 4x2

def conjugate_gradient(H, b, tol=1e-6):
    v = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rr = r @ r
    for i in range(len(b)):
        Hp = H @ p
        alpha = rr / (p @ Hp)
        v = v + alpha * p
        r = r - alpha * Hp
        rr_new = r @ r
        if np.sqrt(rr_new) < tol:
            break
        beta = rr_new / rr
        p = r + beta * p
        rr = rr_new
    return v, i + 1


def mpcfree(Mat1, Mat2, z_t, T=1, tol=1e-6):
    """
    outputs u_t
    """
    # construct A and C
    A, C = Mat1, Mat2

    # H and b
    H = A.T @ A
    b = - A.T @ C @ z_t

    # solve for u
    u, iter = conjugate_gradient(H, b, tol=tol)

    return u[:2], iter

def simulate_uncon(sigma, T, steps, init, seed=0):
    rng = np.random.default_rng(seed)
    z = init
    A, C = construct_AC(T)
    Z, U = [z], []
    iters = []
    for t in range(steps):
        u, _ = mpcfree(A, C, z, T)                                   # solve, keep only the first control
        z = M @ z + B @ u + sigma * rng.standard_normal(4)  # true dynamics WITH noise

        Z.append(z)
        U.append(u)
        iters.append(t)
        
    return np.array(Z), np.array(U), np.array(iters)
