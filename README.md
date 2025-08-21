# Analysis-of-Video-Action-Recognition-and-Image-Feature-Extraction-in-Sports
The Visual Geometry Group (VGG) network and Inception model work together to leverage the advantages of the Virtual Network Gateway (VNG) network in capturing fine-grained spatial features and the multi-scale convolution ability of the Inception model, thereby generating more informative hierarchical feature representations.
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Step 1: Define a dataset class for video clips
class VideoDataset(Dataset):
    def __init__(self, data_path, transform=None):
        self.data_path = data_path
        self.transform = transform
        # Simulating video data loading (replace with actual data loading logic)
        self.video_clips = np.random.randn(100, 3, 48, 224, 224)  # 100 samples, 3 channels, 48 frames, 224x224 resolution
        self.labels = np.random.randint(0, 51, size=100)  # 51 action categories
    
    def __len__(self):
        return len(self.video_clips)
    
    def __getitem__(self, idx):
        clip = self.video_clips[idx]
        label = self.labels[idx]
        if self.transform:
            clip = self.transform(clip)
        return clip, label

# Step 2: Define the CNN model (simplified VGG-like architecture)
class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv3d(3, 64, kernel_size=(3, 3, 3), padding=1),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(1, 2, 2)),
            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), padding=1),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2, 2, 2)),
            nn.Conv3d(128, 256, kernel_size=(3, 3, 3), padding=1),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=(2, 2, 2)),
        )
        self.fc_layers = nn.Sequential(
            nn.Linear(256 * 6 * 28 * 28, 4096),  # Adjust dimensions based on input
            nn.ReLU(),
            nn.Dropout(0.8),
            nn.Linear(4096, 51)  # 51 action categories
        )
    
    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.fc_layers(x)
        return x

# Step 3: Define training and evaluation functions
def train_model(model, dataloader, criterion, optimizer, device):
    model.train()
    for clips, labels in dataloader:
        clips, labels = clips.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(clips)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

def evaluate_model(model, dataloader, device):
    model.eval()
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for clips, labels in dataloader:
            clips, labels = clips.to(device), labels.to(device)
            outputs = model(clips)
            _, preds = torch.max(outputs, 1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
    return all_labels, all_preds

# Step 4: Main execution
if __name__ == "__main__":
    # Hyperparameters
    batch_size = 16
    learning_rate = 0.01
    num_epochs = 200
    window_size = 48  # Optimal window size from the text
    
    # Set device (GPU if available)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Define transforms and dataset
    transform = transforms.Compose([transforms.ToTensor()])
    dataset = VideoDataset(data_path="", transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize model, loss, and optimizer
    model = CNNModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    
    # Train the model
    for epoch in range(num_epochs):
        train_model(model, dataloader, criterion, optimizer, device)
        print(f"Epoch [{epoch+1}/{num_epochs}] completed.")
    
    # Evaluate the model
    labels, preds = evaluate_model(model, dataloader, device)
    
    # Calculate metrics
    accuracy = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, average='weighted')
    recall = recall_score(labels, preds, average='weighted')
    f1 = f1_score(labels, preds, average='weighted')
    
    # Print results
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
