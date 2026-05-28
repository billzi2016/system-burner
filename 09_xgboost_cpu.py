import multiprocessing
import numpy as np
import xgboost as xgb

N_CORES = multiprocessing.cpu_count()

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
            print("[MNIST] not found, using random data")
            X = np.random.randint(0, 256, (60000, 28, 28), dtype=np.uint8)
            y = np.random.randint(0, 10, 60000)
    return X.reshape(-1, 784).astype(np.float32) / 255.0, y.astype(int)


if __name__ == "__main__":
    X, y = load_mnist()
    dtrain = xgb.DMatrix(X, label=y)
    print(f"MNIST loaded: {X.shape}  cores: {N_CORES}")

    params = {
        "objective": "multi:softmax",
        "num_class": 10,
        "nthread": N_CORES,
        "max_depth": 8,
        "eta": 0.1,
        "subsample": 0.8,
        "tree_method": "hist",
    }

    n = 0
    while True:
        xgb.train(params, dtrain, num_boost_round=100, verbose_eval=False)
        n += 1
        print(f"Round {n} done (100 trees)")
