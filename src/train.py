import torch
import os


def train(model, train_loader, criterion, optimizer, device, epochs):
    if os.path.exists("model.pth"):
        print("Pre-trained model found! Loading weights and skipping training...")
        model.load_state_dict(torch.load("model.pth", map_location=device))
        model.to(device)
        return

    print("No pre-trained model found. Starting training...")
    model.train()
    for epoch in range(epochs):
        running_loss = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch {epoch+1}: Loss = {running_loss/len(train_loader):.4f}")

    torch.save(model.state_dict(), "model.pth")
    print("Training complete. Model saved as 'model.pth'.")
