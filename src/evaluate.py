import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from src.model import QuantumNet

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv("data/quantum_states.csv")
    X = df.drop("label", axis=1).values
    y = df["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    X_test = torch.tensor(X_test, dtype=torch.float32).to(device)

    model = QuantumNet().to(device)
    model.load_state_dict(torch.load("models/quantum_model.pth"))
    model.eval()

    with torch.no_grad():
        outputs = model(X_test)
        _, preds = torch.max(outputs, 1)

    print(classification_report(y_test, preds.cpu().numpy()))

if __name__ == "__main__":
    evaluate()