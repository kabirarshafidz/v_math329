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
        done = np.linalg.norm(u_new - u) / step_size < tol   # compare BEFORE overwriting u
        u = u_new
        if done:
            break
    return u, i + 1                                           # full plan, iterations used


def simulate(sigma, T, steps, init, seed=0):
    A, C = construct_AC(T)                                    # built once
    step_size = 1 / np.linalg.eigvalsh(A.T @ A)[-1]           # 1/L, computed once
    rng = np.random.default_rng(seed)
    z, u = init, np.zeros(2 * T)
    Z, U, iters = [z], [], []
    for t in range(steps):
        u, it = mpcpgd(A, C, z, step_size, u)                 # warm-started from the previous plan
        z = M @ z + B @ u[:2] + sigma * rng.standard_normal(4)
        Z.append(z); U.append(u[:2]); iters.append(it)
        u = np.concatenate([u[2:], np.zeros(2)])              # shift the plan by one step
    return np.array(Z), np.array(U), np.array(iters)


def run(sigma, T, steps=200, init=(1, 0, 0, 0.25), seed=0):
    return simulate(sigma, T, steps, np.array(init, float), seed)


def plot_main(sigma=0.01, T=200):
    Z, U, iters = run(sigma, T)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 4))

    lim = 1.1 * np.abs(Z[:, :2]).max()
    a.plot(Z[:, 0], Z[:, 1], "o-", ms=2)
    a.plot(0, 0, "r*", ms=12)
    a.set(title="Path", xlabel="x", ylabel="y", xlim=(-lim, lim), ylim=(-lim, lim))

    b.plot(np.linalg.norm(Z[:, :2], axis=1), label="distance")
    b.plot(np.linalg.norm(Z[:, 2:], axis=1), label="speed")
    b.set(title="Distance and speed", xlabel="step"); b.legend()

    c.plot(U); c.set(title="Controls", xlabel="step"); c.legend(["$u_x$", "$u_y$"])
    plt.tight_layout(); plt.show()


if __name__ == "__main__":
    plot_main()