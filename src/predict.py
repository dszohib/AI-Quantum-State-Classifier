import torch
import numpy as np
from src.model import QuantumNet

def predict(sample_wavefunction):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = QuantumNet().to(device)
    model.load_state_dict(torch.load("models/quantum_model.pth"))
    model.eval()

    sample = torch.tensor([sample_wavefunction], dtype=torch.float32).to(device)

    with torch.no_grad():
        output = model(sample)
        _, pred = torch.max(output, 1)

    return "Ground State" if pred.item() == 0 else "Excited State"

if __name__ == "__main__":
    test_sample = np.random.normal(0, 1, 100)
    print(predict(test_sample))