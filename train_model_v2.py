# Better-accuracy version. Run in Google Colab with a GPU (Runtime > Change runtime type > T4 GPU).
# First cell:  !pip install kagglehub onnx
# Differences from the first script: bigger model (EfficientNet-B0), 15 epochs, stronger
# augmentation, label smoothing, learning-rate schedule, and the best epoch is kept
# (chosen on a validation split taken from the training folder, not on the test folder).
# The app does not need to change: same 224x224 input, same 4 classes, same output.
import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'kagglehub', 'onnx', 'onnxscript'], check=True)  # installs what is missing
from pathlib import Path
import random
import kagglehub, torch, torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms as T

SEED, EPOCHS, BATCH = 42, 15, 32
random.seed(SEED); torch.manual_seed(SEED)

root = Path(kagglehub.dataset_download("masoudnickparvar/brain-tumor-mri-dataset"))
train_dir = next(root.rglob("Training"))
test_dir = next(root.rglob("Testing"))

train_tf = T.Compose([
    T.Resize((224, 224)),
    T.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(15),
    T.ColorJitter(brightness=0.2, contrast=0.2),
    T.ToTensor(),
])
eval_tf = T.Compose([T.Resize((224, 224)), T.ToTensor()])

full_train = datasets.ImageFolder(train_dir, train_tf)
full_val = datasets.ImageFolder(train_dir, eval_tf)   # same files, no augmentation
test_ds = datasets.ImageFolder(test_dir, eval_tf)
assert full_train.classes == ["glioma", "meningioma", "notumor", "pituitary"], full_train.classes

idx = list(range(len(full_train)))
random.shuffle(idx)
cut = int(0.1 * len(idx))
val_ds = Subset(full_val, idx[:cut])
train_ds = Subset(full_train, idx[cut:])

train_dl = DataLoader(train_ds, BATCH, shuffle=True, num_workers=2)
val_dl = DataLoader(val_ds, 64, num_workers=2)
test_dl = DataLoader(test_ds, 64, num_workers=2)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = models.efficientnet_b0(weights="DEFAULT")
        self.net.classifier[1] = nn.Linear(self.net.classifier[1].in_features, 4)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


device = "cuda" if torch.cuda.is_available() else "cpu"
model = Net().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
use_amp = device == "cuda"
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)


def evaluate(dl):
    model.eval()
    correct, total = torch.zeros(4), torch.zeros(4)
    conf = torch.zeros(4, 4, dtype=torch.long)   # rows = true class, columns = predicted class
    with torch.no_grad():
        for x, y in dl:
            pred = model(x.to(device)).argmax(1).cpu()
            for t_, p_ in zip(y, pred):
                conf[t_, p_] += 1
            for c in range(4):
                total[c] += (y == c).sum()
                correct[c] += ((y == c) & (pred == c)).sum()
    return (correct.sum() / total.sum()).item(), correct / total, conf


best_acc, best_state = 0.0, None
for epoch in range(EPOCHS):
    model.train()
    for x, y in train_dl:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        with torch.autocast(device_type="cuda", enabled=use_amp):
            loss = loss_fn(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    sched.step()
    val_acc, _, _ = evaluate(val_dl)
    print(f"epoch {epoch + 1}/{EPOCHS}  validation accuracy {val_acc:.3f}")
    if val_acc > best_acc:
        best_acc = val_acc
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
acc, per_class, conf = evaluate(test_dl)
print("\nTEST accuracy:", round(acc, 4))
for name, a in zip(full_train.classes, per_class):
    print(f"  {name}: {a.item():.3f}")
print("Confusion matrix (rows = true, columns = predicted; order:", full_train.classes, ")")
print(conf)
print("\nPut these numbers into the app: edit the ACC line near the top of the HTML file.")

export = nn.Sequential(model, nn.Softmax(dim=1)).cpu().eval()
torch.onnx.export(export, torch.rand(1, 3, 224, 224), "brain_mri.onnx",
                  input_names=["image"], output_names=["probs"],
                  opset_version=17, dynamo=False)

from google.colab import files
files.download("brain_mri.onnx")
