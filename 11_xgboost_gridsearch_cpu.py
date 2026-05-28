import numpy as np
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier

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


param_grid = {
    "max_depth":        [4, 6, 8],
    "eta":              [0.05, 0.1, 0.3],
    "subsample":        [0.7, 0.9],
    "colsample_bytree": [0.7, 0.9],
    "n_estimators":     [100, 200],
}

if __name__ == "__main__":
    X, y = load_mnist()
    print(f"MNIST loaded: {X.shape}")

    model = XGBClassifier(
        objective="multi:softmax",
        num_class=10,
        n_jobs=1,           # inner: single core per model
        tree_method="hist",
        eval_metric="mlogloss",
        verbosity=0,
    )

    gs = GridSearchCV(model, param_grid, cv=3, n_jobs=-1, verbose=2, refit=False)

    n = 0
    while True:
        gs.fit(X, y)
        n += 1
        print(f"GridSearch round {n} done  best: {gs.best_params_}")
