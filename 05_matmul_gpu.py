import torch

SIZE = 8192

if __name__ == "__main__":
    device = torch.device("cuda")
    A = torch.randn(SIZE, SIZE, device=device)
    B = torch.randn(SIZE, SIZE, device=device)
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print(f"Matrix size: {SIZE}x{SIZE}")

    n = 0
    while True:
        C = A @ B
        A = C / (C.abs().max() + 1e-9)
        torch.cuda.synchronize()
        n += 1
        print(f"Iteration {n} done")
