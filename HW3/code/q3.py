import numpy as np
import matplotlib.pyplot as plt

M = np.kron([[1, 1], [0, 1]], np.eye(2))   # 4x4
B = np.kron([[0], [1]], np.eye(2))         # 4x2

def conjugate_gradient(H, b, tol=1e-6):
    v = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    rr = r @ r
    for _ in range(len(b)):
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
    return v

def construct_AC(T=1):
    I2 = np.eye(2)
    A = np.zeros((4*T, 2*T))
    C = np.zeros((4*T, 4))
    for i in range(1, T+1): 
        rows = slice(4*(i-1), 4*i)
        C[rows, :] = np.kron([[1, i], [0, 1]], I2)
        for j in range(1, i+1):
            A[rows, slice(2*(j-1), 2*j)] = np.kron([[i-j], [1]], I2)

    return A, C

def mpcfree(z_t, T=1):
    """
    outputs u_t
    """
    # construct A and C
    A, C = construct_AC(T)

    # H and b
    H = A.T @ A
    b = - A.T @ C @ z_t

    # solve for u
    u = conjugate_gradient(H, b, tol=1e-6)

    return u[:2]

def simulate(sigma, T, steps, init, seed=0):
    rng = np.random.default_rng(seed)
    z = init
    Z, U = [z], []
    for t in range(steps):
        u = mpcfree(z, T)                                   # solve, keep only the first control
        z = M @ z + B @ u + sigma * rng.standard_normal(4)  # true dynamics WITH noise
        Z.append(z); U.append(u)
    return np.array(Z), np.array(U) 

def run(sigma, T, steps=200, init=(1, 0, 0, 0.25), seed=0):
    return simulate(sigma, T, steps, np.array(init, float), seed)

def plot_main(sigma=0.01, T=10):
    Z, U = run(sigma, T)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 4))

    a.plot(Z[:15, 0], Z[:15, 1], "o-")
    a.plot(0, 0, "r*", ms=12)
    a.set(title="Path (first 15 steps)", xlabel="x", ylabel="y", xlim=(-1.1, 1.1), ylim=(-1.1, 1.1))

    b.plot(np.linalg.norm(Z[:, :2], axis=1), label="distance")
    b.plot(np.linalg.norm(Z[:, 2:], axis=1), label="speed")
    b.set(title="Distance and speed", xlabel="step"); b.legend()

    c.plot(U); c.set(title="Controls", xlabel="step"); c.legend(["$u_x$", "$u_y$"])
    plt.tight_layout(); plt.show()

plot_main()