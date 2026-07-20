import torch.nn as nn
import torch.optim as optim

from src.config import DEVICE, LEARNING_RATE, EPOCHS
from src.dataset import get_dataloaders
from src.model import DigitClassifier
from src.train import train
from src.evaluate import evaluate


def main():
    train_loader, test_loader = get_dataloaders()
    model = DigitClassifier().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    train(model, train_loader, criterion, optimizer, DEVICE, EPOCHS)
    evaluate(model, test_loader, DEVICE)


if __name__ == "__main__":
    main()
