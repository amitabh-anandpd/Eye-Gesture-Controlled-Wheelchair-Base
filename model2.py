import os
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms, models
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from tqdm import tqdm
import random
import cv2

# Set random seeds for reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True

set_seed()

# Check if GPU is available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Custom Dataset class for eye gaze direction
class EyeGazeDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        """
        Args:
            data_dir (str): Path to the data directory with class subdirectories
            transform (callable, optional): Optional transform to be applied on a sample
        """
        self.data_dir = data_dir
        self.transform = transform
        self.classes = ['close_look', 'forward_look', 'left_look', 'right_look']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        self.samples = []
        
        # Load all image paths and labels
        for class_name in self.classes:
            class_dir = os.path.join(data_dir, class_name)
            if os.path.isdir(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        img_path = os.path.join(class_dir, img_name)
                        self.samples.append((img_path, self.class_to_idx[class_name]))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Open image with PIL
        image = Image.open(img_path).convert('RGB')
        
        # Apply transformations if any
        if self.transform:
            image = self.transform(image)
            
        return image, label

# Define transformations for training and validation
def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

# Define the CNN model architecture
class EyeGazeNet(nn.Module):
    def __init__(self, num_classes=4):
        super(EyeGazeNet, self).__init__()
        
        # Feature extraction layers
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.2)
        
        # Calculate the input features for the classifier
        # After 4 pooling layers (each dividing dimensions by 2), the size is 128/(2^4) = 8
        self.fc1 = nn.Linear(256 * 8 * 8, 512)
        self.dropout_fc = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)
        
    def forward(self, x):
        # Feature extraction
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = self.dropout(x)
        x = self.pool(F.relu(self.bn3(self.conv3(x))))
        x = self.pool(F.relu(self.bn4(self.conv4(x))))
        x = self.dropout(x)
        
        # Flatten the output for the fully connected layer
        x = x.view(x.size(0), -1)
        
        # Classification layers
        x = F.relu(self.fc1(x))
        x = self.dropout_fc(x)
        x = self.fc2(x)
        
        return x

# Alternative: Use a pretrained model with transfer learning
class trainedEyeGazeNet(nn.Module):
    def __init__(self, num_classes=4):
        super(trainedEyeGazeNet, self).__init__()
        
        # Load a pretrained ResNet18 model
        self.model = models.resnet18(pretrained=True)
        
        # Freeze early layers
        for param in list(self.model.parameters())[:-8]:
            param.requires_grad = False
            
        # Replace the final fully connected layer
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Linear(num_ftrs, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.model(x)

# Training function
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs=25, scheduler=None):
    best_acc = 0.0
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        progress_bar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs}')
        for inputs, labels in progress_bar:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # Forward
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # Backward + optimize
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            progress_bar.set_postfix({'loss': loss.item(), 'acc': 100. * correct / total})
        
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = 100. * correct / total
        train_losses.append(epoch_loss)
        train_accs.append(epoch_acc)
        
        print(f'Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.2f}%')
        
        # Validation phase
        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        val_loss = running_loss / len(val_loader.dataset)
        val_acc = 100. * correct / total
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        print(f'Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%')
        
        # Update learning rate if scheduler is provided
        if scheduler:
            scheduler.step(val_loss)
        
        # Save the best model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'best_eye_gaze_model.pth')
            print(f'Model saved with accuracy: {best_acc:.2f}%')
    
    # Load the best model
    model.load_state_dict(torch.load('best_eye_gaze_model.pth'))
    
    return model, train_losses, val_losses, train_accs, val_accs

# Function to evaluate model on test set
def evaluate_model(model, test_loader, classes):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig('confusion_matrix.png')
    plt.close()
    
    # Print classification report
    print("Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=classes))
    
    # Calculate accuracy
    accuracy = 100 * sum(np.array(all_preds) == np.array(all_labels)) / len(all_labels)
    print(f'Test Accuracy: {accuracy:.2f}%')
    
    return accuracy, cm

# Function to plot training history
def plot_history(train_losses, val_losses, train_accs, val_accs):
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label='Train Accuracy')
    plt.plot(val_accs, label='Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.title('Training and Validation Accuracy')
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.close()

# Function to visualize model predictions
def visualize_predictions(model, test_loader, classes, num_images=10):
    model.eval()
    
    # Get a batch of test images
    dataiter = iter(test_loader)
    images, labels = next(dataiter)
    
    # Make predictions
    with torch.no_grad():
        outputs = model(images.to(device))
        _, preds = torch.max(outputs, 1)
    
    # Plot images with predictions
    fig = plt.figure(figsize=(15, 10))
    for i in range(min(num_images, len(images))):
        ax = fig.add_subplot(2, 5, i+1, xticks=[], yticks=[])
        
        # Convert tensor to numpy array for visualization
        img = images[i].permute(1, 2, 0).cpu().numpy()
        
        # Denormalize the image
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = std * img + mean
        img = np.clip(img, 0, 1)
        
        ax.imshow(img)
        
        # Set title with prediction and ground truth
        true_label = classes[labels[i]]
        pred_label = classes[preds[i].item()]
        title_color = 'green' if pred_label == true_label else 'red'
        ax.set_title(f'Pred: {pred_label}\nTrue: {true_label}', color=title_color)
    
    plt.tight_layout()
    plt.savefig('prediction_visualization.png')
    plt.close()

# Function to predict gaze direction on new eye images
def predict_gaze(model, image_path, transform):
    model.eval()
    
    # Open and preprocess the image
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Make prediction
    with torch.no_grad():
        output = model(image_tensor)
        _, pred = torch.max(output, 1)
    
    return pred.item()

# Function to visualize the attention map (activation visualization)
def visualize_attention(model, image_path, transform, classes):
    # Load the image
    img = Image.open(image_path).convert('RGB')
    input_tensor = transform(img).unsqueeze(0).to(device)
    
    # Create a hook to get the feature maps
    activation = {}
    def get_activation(name):
        def hook(model, input, output):
            activation[name] = output.detach()
        return hook
    
    # Register the hook for the last convolutional layer
    # Assuming we're using EyeGazeNet model
    if isinstance(model, EyeGazeNet):
        hook_handle = model.conv4.register_forward_hook(get_activation('conv4'))
    else:  # Assuming it's the pretrained ResNet18
        hook_handle = model.model.layer4.register_forward_hook(get_activation('layer4'))
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        _, pred = torch.max(output, 1)
        pred_class = classes[pred.item()]
    
    # Get the feature map and create a heatmap
    feature_map = activation['conv4' if isinstance(model, EyeGazeNet) else 'layer4'].squeeze(0)
    
    # Sum over all feature maps
    heatmap = torch.mean(feature_map, dim=0).cpu().numpy()
    
    # Normalize heatmap
    heatmap = (heatmap - np.min(heatmap)) / (np.max(heatmap) - np.min(heatmap))
    
    # Convert the image back to numpy array for visualization
    img_np = np.array(img.resize((128, 128)))
    
    # Resize heatmap to match the image size
    heatmap = cv2.resize(heatmap, (img_np.shape[1], img_np.shape[0]))
    
    # Convert heatmap to RGB
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    # Superimpose heatmap on original image
    superimposed_img = cv2.addWeighted(img_np, 0.6, heatmap, 0.4, 0)
    
    # Visualize
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 3, 1)
    plt.imshow(img_np)
    plt.title('Original Image')
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.imshow(heatmap)
    plt.title('Attention Map')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.imshow(superimposed_img)
    plt.title(f'Prediction: {pred_class}')
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('attention_visualization.png')
    plt.close()
    
    # Remove the hook
    hook_handle.remove()
    
    return pred_class

# Main execution
def main():
    # Data directories
    data_dir = "C:/Users/amita/Desktop/DeepLearning/EyeGaze"  # Replace with your dataset path
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    test_dir = os.path.join(data_dir, "test")
    
    # Get transformations
    train_transform, val_transform = get_transforms()
    full_dataset = EyeGazeDataset(data_dir, transform=train_transform)
    
    total_size = len(full_dataset)
    train_size = int(0.7 * total_size)
    val_size = int(0.15 * total_size)
    test_size = total_size - train_size - val_size
    # Create datasets
    
    train_dataset, val_dataset, test_dataset = random_split(full_dataset, [train_size, val_size, test_size])
    
    #train_dataset = EyeGazeDataset(train_dir, transform=train_transform)
    #val_dataset = EyeGazeDataset(val_dir, transform=val_transform)
    #test_dataset = EyeGazeDataset(test_dir, transform=val_transform)
    
    # Create data loaders
    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    # Print dataset sizes
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Testing samples: {len(test_dataset)}")
    
    # Create model (choose one)
    use_pretrained = True  # Set to False to use custom EyeGazeNet
    
    if use_pretrained:
        model = trainedEyeGazeNet(num_classes=4)
        print("Using pretrained ResNet18 model with transfer learning")
    else:
        model = EyeGazeNet(num_classes=4)
        print("Using custom EyeGazeNet model")
    
    model = model.to(device)
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5, verbose=True)
    
    # Train model
    num_epochs = 30
    model, train_losses, val_losses, train_accs, val_accs = train_model(
        model, train_loader, val_loader, criterion, optimizer, num_epochs, scheduler
    )
    
    # Plot training history
    plot_history(train_losses, val_losses, train_accs, val_accs)
    
    # Evaluate on test set
    classes = train_dataset.classes
    test_acc, cm = evaluate_model(model, test_loader, classes)
    
    # Visualize predictions
    visualize_predictions(model, test_loader, classes)
    
    # Example: Visualize attention for a sample image
    sample_img_path = "path/to/sample/eye_image.jpg"  # Replace with an actual image path
    if os.path.exists(sample_img_path):
        pred_class = visualize_attention(model, sample_img_path, val_transform, classes)
        print(f"Predicted gaze direction: {pred_class}")

if __name__ == "__main__":
    main()