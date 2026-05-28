import numpy as np
from sklearn.manifold import TSNE


def load_mnist():
    try:
        from tensorflow.keras.datasets import mnist
        (X, y), _ = mnist.load_data()
    except Exception:
        try:
            from torchvision.datasets import MNIST
            import torchvision.transforms as T
            ds = MNIST("/tmp/mnist", train=True, download=True, transform=T.ToTensor())
            X = np.stack([np.array(img).squeeze() for img, _ in ds])
            y = np.array([lbl for _, lbl in ds])
        except Exception:
            print("[MNIST] 未找到，使用随机数据")
            X = np.random.randint(0, 256, (60000, 28, 28), dtype=np.uint8)
            y = np.random.randint(0, 10, 60000)
    return X.reshape(-1, 784).astype(np.float32) / 255.0, y


if __name__ == "__main__":
    X, y = load_mnist()
    print(f"MNIST loaded: {X.shape}")

    n = 0
    while True:
        TSNE(n_components=2, n_iter=1000, n_jobs=-1).fit_transform(X)
        n += 1
        print(f"t-SNE 第 {n} 次完成")
