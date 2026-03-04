import numpy as np
import pandas as pd
import os

def generate_dataset(n_samples=1000):
    np.random.seed(42)
    os.makedirs("data", exist_ok=True)

    L = 1  # box length
    x = np.linspace(0, L, 100)

    data = []
    labels = []

    for _ in range(n_samples):
        n = np.random.choice([1, 2])  # quantum number
        psi = np.sqrt(2/L) * np.sin(n * np.pi * x / L)

        noise = np.random.normal(0, 0.05, psi.shape)
        psi_noisy = psi + noise

        data.append(psi_noisy)
        labels.append(0 if n == 1 else 1)  # 0=ground, 1=excited

    df = pd.DataFrame(data)
    df["label"] = labels
    df.to_csv("data/quantum_states.csv", index=False)

    print("Quantum dataset generated.")

if __name__ == "__main__":
    generate_dataset()