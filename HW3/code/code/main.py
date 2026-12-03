from q3 import construct_AC, simulate_uncon
from q8 import simulate_con
import matplotlib.pyplot as plt
import numpy as np
import os


def run(simulate, sigma, T, steps=200, init=(1, 0, 0, 0.25), seed=0):
    return simulate(sigma, T, steps, np.array(init, float), seed)


def plot_main(simulate, sigma=0.01, T=10):
    Z, U, iters = run(simulate, sigma, T)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 4))

    lim = 1.1 * np.abs(Z[:, :2]).max()
    a.plot(Z[:, 0], Z[:, 1], "o-", ms=2)
    a.plot(0, 0, "r*", ms=12)
    a.set(title="Path", xlabel="x", ylabel="y", xlim=(-lim, lim), ylim=(-lim, lim))

    b.plot(np.linalg.norm(Z[:, :2], axis=1), label="distance")
    b.plot(np.linalg.norm(Z[:, 2:], axis=1), label="speed")
    b.set(title="Distance and speed", xlabel="step"); b.legend()

    c.plot(U)
    c.set(title="Controls", xlabel="step"); c.legend(["$u_x$", "$u_y$"])
    plt.tight_layout()

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{simulate.__name__}.png")
    fig.savefig(path, dpi=150)
    
    print("saved", path)
    plt.close()

def main():
    T=10
    plot_main(simulate=simulate_uncon, T=T)
    plot_main(simulate=simulate_con, T=T)

if __name__ == "__main__":
    main()