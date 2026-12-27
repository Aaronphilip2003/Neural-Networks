"""Train the network on the cleaned chats and save the best version."""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data import CONTEXT, load_data
from model import NextWordModel

EPOCHS = 5
BATCH_SIZE = 64
LEARNING_RATE = 0.001

MODEL_FILE = Path(__file__).resolve().parent / "model.pt"


def average_cost(model, loader):
    """Cost per example, without any learning."""
    total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            cost = nn.functional.cross_entropy(model(inputs), labels)
            total += cost.item() * len(labels)
    return total / len(loader.dataset)


def main():
    vocab, train_data, test_data = load_data()
    train_loader = DataLoader(TensorDataset(*train_data), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(TensorDataset(*test_data), batch_size=BATCH_SIZE)

    model = NextWordModel(len(vocab), CONTEXT)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("training examples:", len(train_loader.dataset))
    print("test examples:", len(test_loader.dataset))
    print("parameters:", sum(p.numel() for p in model.parameters()))
    print("test cost before training:", round(average_cost(model, test_loader), 3))

    best = float("inf")
    for epoch in range(1, EPOCHS + 1):
        total = 0
        for inputs, labels in train_loader:
            cost = nn.functional.cross_entropy(model(inputs), labels)

            optimizer.zero_grad()
            cost.backward()
            optimizer.step()

            total += cost.item() * len(labels)

        train_cost = total / len(train_loader.dataset)
        test_cost = average_cost(model, test_loader)
        print(f"epoch {epoch}: train cost {train_cost:.3f}, test cost {test_cost:.3f}", end="")

        # Keep the version that does best on messages it has never seen
        if test_cost < best:
            best = test_cost
            torch.save({"settings": model.settings, "vocab": vocab, "weights": model.state_dict()}, MODEL_FILE)
            print("  <- saved", end="")
        print()


if __name__ == "__main__":
    main()
