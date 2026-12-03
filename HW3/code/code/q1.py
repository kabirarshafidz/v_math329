import numpy as np
def construct_AC(t=1): 
    if not isinstance(t, int) or t < 1:
        raise ValueError("t must be non-negative") 
    id2 = np.identity(2)

    a = np.zeros((2*t, t))
    c = np.zeros((2*t, 2))
    m = id2.copy()

    for i in range(t):
        m[0, 1] = i+1
        c[2*i : 2*(i+1), :] = m

        a[2 * i, : i + 1] = np.arange(i, -1, -1, dtype=float)
        a[2 * i + 1, : i + 1] = 1.0

    a = np.kron(a, id2)
    c = np.kron(c, id2)
    return a, c
