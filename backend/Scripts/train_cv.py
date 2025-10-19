# backend/scripts/train_cv.py
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import os
import json
from pathlib import Path
from ..app.config import CV_MODEL_PATH

def train(data_dir, epochs=5, batch_size=32, lr=1e-3, output_map="class_map.json"):
    data_dir = Path(data_dir)
    transform_train = transforms.Compose([
        transforms.Resize((224,224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    train_ds = datasets.ImageFolder(data_dir, transform=transform_train)
    class_to_idx = train_ds.class_to_idx
    num_classes = len(class_to_idx)
    dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for i, (imgs, labels) in enumerate(dl):
            imgs = imgs.to(device); labels = labels.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            if i % 50 == 0:
                print(f"Epoch {epoch} step {i} loss {loss.item()}")
        print(f"Epoch {epoch} avg loss {running_loss/len(dl)}")
    # Save model state dict and class map
    state = {"state_dict": model.state_dict(), "num_classes": num_classes}
    torch.save(state, CV_MODEL_PATH)
    # invert class_to_idx for mapping
    idx_to_class = {v:k for k,v in class_to_idx.items()}
    with open(output_map, "w") as f:
        json.dump(idx_to_class, f)
    print("Saved model:", CV_MODEL_PATH)
    print("Saved class map:", output_map)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output_map", default="class_map.json")
    args = parser.parse_args()
    train(args.data_dir, args.epochs, args.batch_size, args.lr, args.output_map)
