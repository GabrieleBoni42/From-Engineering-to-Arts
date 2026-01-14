import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
import os
from tqdm import tqdm
import csv
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix
import seaborn as sns
import cv2

# =========================
# 1. FUNZIONE GLOBALE (Anti-Crash Windows)
# =========================
def to_rgb(image):
    return image.convert("RGB")

# =========================
# 2. FUNZIONE GRAD-CAM 
# =========================
def grad_cam(model, image_tensor, target_class, layer_name="layer4"):
    model.eval()
    feature_maps = None
    gradients = None

    def forward_hook(module, input, output):
        nonlocal feature_maps
        feature_maps = output.detach()

    def backward_hook(module, grad_input, grad_output):
        nonlocal gradients
        gradients = grad_output[0].detach()

    hooks = []
    for name, module in model.named_modules():
        if name == layer_name:
            hooks.append(module.register_forward_hook(forward_hook))
            hooks.append(module.register_full_backward_hook(backward_hook))

    output = model(image_tensor)
    model.zero_grad()
    class_score = output[0, target_class]
    class_score.backward()

    weights = gradients.mean(dim=(2, 3), keepdim=True)
    grad_cam_map = (weights * feature_maps).sum(dim=1).squeeze()
    grad_cam_map = torch.clamp(grad_cam_map, min=0)
    
    if grad_cam_map.max() > 0:
        grad_cam_map = grad_cam_map / grad_cam_map.max()

    grad_cam_map = grad_cam_map.cpu().numpy()
    grad_cam_map = cv2.resize(grad_cam_map, (224, 224))

    for h in hooks:
        h.remove()

    return grad_cam_map

# =========================
# 3. CLASSE WRAPPER
# =========================
class SubsetWrapper(torch.utils.data.Dataset):
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.subset)

# =========================
# 4. FUNZIONE PRINCIPALE
# =========================
def main():
    # === CONFIGURAZIONE LOW-PASS ===
    data_dir = r"C:\Users\gabri\Desktop\ArtBench_LowPass"  # <--- PATH LOWPASS
    save_dir = r"C:\Users\gabri\Desktop\Results_ResNet18_LowPass" # Cartella risultati dedicata
    os.makedirs(save_dir, exist_ok=True)

    batch_size = 32
    lr = 1e-4 
    epochs = 30
    patience = 5
    csv_path = os.path.join(save_dir, "metrics.csv")

    # === DEVICE ===
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔹 Experiment: LOW-PASS DATASET")
    print(f"🔹 Using device: {device}")

    # === TRASFORMAZIONI (Coerenti con Fuzzy) ===
    train_transform = transforms.Compose([
        transforms.Lambda(to_rgb),  
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_test_transform = transforms.Compose([
        transforms.Lambda(to_rgb), 
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # === LOAD DATASET & SPLIT ===
    full_dataset = datasets.ImageFolder(root=data_dir)
    classes = full_dataset.classes
    num_classes = len(classes)
    print("Classi trovate:", classes)

    train_size = int(0.7 * len(full_dataset))
    val_size = int(0.15 * len(full_dataset))
    test_size = len(full_dataset) - train_size - val_size

    train_subset, val_subset, test_subset = random_split(full_dataset, [train_size, val_size, test_size])

    # Applicazione Wrapper
    train_ds = SubsetWrapper(train_subset, transform=train_transform)
    val_ds   = SubsetWrapper(val_subset, transform=val_test_transform)
    test_ds  = SubsetWrapper(test_subset, transform=val_test_transform)

    # === DATALOADERS ===
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # === MODELLO (STRATEGIA COERENTE: LAYER 4 UNFREEZE) ===
    print("🔹 Caricamento Modello Ottimizzato...")
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # 1. Congela tutto
    for param in model.parameters():
        param.requires_grad = False

    # 2. Sblocca Layer 4 (Per imparare le texture specifiche del filtro)
    for param in model.layer4.parameters():
        param.requires_grad = True

    # 3. Nuova testa
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, num_classes)
    )
    model = model.to(device)

    # === OPTIMIZER ===
    params_to_update = [p for p in model.parameters() if p.requires_grad]
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(params_to_update, lr=lr, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    # === CSV ===
    with open(csv_path, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_accuracy"])

    # === TRAINING LOOP ===
    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0
        correct = 0
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]"):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()

        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        val_acc = correct / len(val_ds)

        with open(csv_path, mode='a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch+1, avg_train_loss, avg_val_loss, val_acc])

        print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}, Val Acc={val_acc:.4f}")
        
        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(save_dir, "best_resnet18_lowpass.pth"))
            print("✅ Modello salvato")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print("⏹️ Early stopping")
                break

    # === TEST FINALE & MATRICE DI CONFUSIONE ===
    print("\n🔹 Test Finale...")
    model.load_state_dict(torch.load(os.path.join(save_dir, "best_resnet18_lowpass.pth")))
    model.eval()
    
    all_preds = []
    all_labels = []
    correct = 0

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    test_acc = correct / len(test_ds)
    print(f"📊 Test Accuracy (LowPass): {test_acc:.4f}")

    # Matrice di Confusione
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(f'Confusion Matrix - LowPass (Acc: {test_acc:.2%})')
    plt.ylabel('Reale')
    plt.xlabel('Predetto')
    plt.tight_layout()
    plt.show()

        # =========================
    # VISUALIZZAZIONE GRAD-CAM 
    # =========================
    print("\n🔹 Generazione Grad-CAM su Immagine Specifica...")
    
    target_image_path = r"C:\Users\gabri\Desktop\ArtBench_LowPass\renaissance\2150.png"
    # ---------------------------------------------------------

    try:
        # 1. Verifica esistenza file
        if not os.path.exists(target_image_path):
            raise FileNotFoundError(f"Non trovo l'immagine: {target_image_path}")

        # 2. Tenta di indovinare la classe reale dal nome della cartella
        try:
            parent_folder_name = os.path.basename(os.path.dirname(target_image_path))
            real_label_idx = classes.index(parent_folder_name) # Cerca se il nome cartella è nelle nostre classi
            real_label_name = classes[real_label_idx]
        except ValueError:
            real_label_name = "Sconosciuta (Immagine Esterna)"

        print(f"Caricamento immagine: {os.path.basename(target_image_path)}")
        print(f"Classe Reale (stimata dalla cartella): {real_label_name}")

        # 3. Caricamento e Preprocessing (FONDAMENTALE: convert("RGB"))
        img_pil = Image.open(target_image_path).convert("RGB")
        
        # Usiamo la trasformazione di Val/Test (Resize + CenterCrop), NON quella di training con le distorsioni!
        input_tensor = val_test_transform(img_pil).unsqueeze(0).to(device)

        # 4. Predizione del Modello
        output = model(input_tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        pred_class_idx = output.argmax(dim=1).item()
        pred_confidence = probabilities[0][pred_class_idx].item()
        pred_label_name = classes[pred_class_idx]

        print(f"Predizione Modello: {pred_label_name} (Confidenza: {pred_confidence:.2%})")

        # 5. Generazione Grad-CAM sulla classe PREDETTA
        heatmap = grad_cam(model, input_tensor, target_class=pred_class_idx, layer_name="layer4")

        # 6. Overlay Grafico
        heatmap = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Ridimensioniamo l'immagine originale alla dimensione del crop (224x224) per sovrapporla
        resize_transform = transforms.Resize(256)
        crop_transform = transforms.CenterCrop(224)
        img_pil_cropped = crop_transform(resize_transform(img_pil))
        img_resized_np = np.array(img_pil_cropped)
        
        overlay = img_resized_np * 0.5 + heatmap * 0.5

        # 7. Visualizzazione
        plt.figure(figsize=(8, 8))
        plt.imshow(overlay.astype(np.uint8))
        plt.axis("off")
        
        # Colore del titolo: Verde se ha indovinato (rispetto alla cartella), Rosso se ha sbagliato
        title_color = 'green' if real_label_name == pred_label_name else 'red'
        if real_label_name == "Sconosciuta (Immagine Esterna)": title_color = 'black'

        title_text = f"File: {os.path.basename(target_image_path)}\n" \
                     f"Reale (Cartella): {real_label_name}\n" \
                     f"Predetto: {pred_label_name} ({pred_confidence:.1%})"
        plt.title(title_text, color=title_color, fontweight='bold')
        
        # Salva l'immagine per l'articolo
        save_path = os.path.join(save_dir, f"GradCAM_Specific_{os.path.basename(target_image_path)}.png")
        plt.savefig(save_path)
        print(f"✅ Immagine Grad-CAM salvata in: {save_path}")
        
        plt.show()

    except FileNotFoundError as fe:
        print(f"\n❌ ERRORE: {fe}")
        print("Controlla di aver inserito il percorso esatto tra le virgolette r\"...\"")
    except Exception as e:
        print(f"\n❌ ERRORE GENERICO durante Grad-CAM: {e}")

if __name__ == "__main__":
    main()