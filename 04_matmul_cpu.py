import numpy as np

SIZE = 4096

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    A = rng.standard_normal((SIZE, SIZE)).astype(np.float32)
    B = rng.standard_normal((SIZE, SIZE)).astype(np.float32)
    print(f"Matrix size: {SIZE}x{SIZE}")

    n = 0
    while True:
        C = A @ B
        A = C / (np.abs(C).max() + 1e-9)
        n += 1
        print(f"Iteration {n} done")
