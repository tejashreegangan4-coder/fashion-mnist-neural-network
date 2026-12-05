# %% [markdown]
# # Recognising clothes with a neural network (deep learning)
#
# **Task:** look at a 28×28 greyscale picture and say which of 10 clothing types it is (T-shirt, trouser, sneaker…).
#
# **Data:** Zalando's *Fashion-MNIST*: 60,000 training and 10,000 test images (MIT licence), stored in `data/fashion/`.
#
# **Steps:** load and look at the images → normalise → build a multi-layer perceptron (MLP) in PyTorch → train with Adam →
# watch training vs validation loss for **overfitting** → add **dropout** (regularisation) → evaluate → inspect mistakes.

# %%
import gzip
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sns.set_theme(style="white")
torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(4)
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def load_images(path):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)


def load_labels(path):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), np.uint8, offset=8)


X_train = load_images("data/fashion/train-images-idx3-ubyte.gz")
y_train = load_labels("data/fashion/train-labels-idx1-ubyte.gz")
X_test = load_images("data/fashion/t10k-images-idx3-ubyte.gz")
y_test = load_labels("data/fashion/t10k-labels-idx1-ubyte.gz")
print(X_train.shape, X_test.shape, "| classes balanced:", np.bincount(y_train))

# %%
fig, axes = plt.subplots(2, 10, figsize=(14, 3.2))
for c in range(10):
    for r in range(2):
        idx = np.where(y_train == c)[0][r]
        axes[r, c].imshow(X_train[idx], cmap="gray_r")
        axes[r, c].axis("off")
    axes[0, c].set_title(CLASSES[c], fontsize=8)
plt.suptitle("Two examples of each class")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 1. Prepare the data
# - Pixel values 0–255 are scaled to 0–1 and then standardised, which helps gradient descent.
# - Each image is **flattened** into 784 numbers, because an MLP takes a plain list of inputs.
# - 10,000 training images are held back as a **validation set** to watch for overfitting during training.

# %%
mean, std = X_train.mean() / 255, X_train.std() / 255
def to_tensor(X):
    return torch.tensor(((X / 255.0 - mean) / std).reshape(len(X), -1), dtype=torch.float32)

Xt, Xte = to_tensor(X_train), to_tensor(X_test)
yt, yte = torch.tensor(y_train, dtype=torch.long), torch.tensor(y_test, dtype=torch.long)
perm = torch.randperm(len(Xt))
val_idx, tr_idx = perm[:10000], perm[10000:]
train_dl = DataLoader(TensorDataset(Xt[tr_idx], yt[tr_idx]), batch_size=128, shuffle=True)
val_dl = DataLoader(TensorDataset(Xt[val_idx], yt[val_idx]), batch_size=1024)
test_dl = DataLoader(TensorDataset(Xte, yte), batch_size=1024)
print("train", len(tr_idx), "| validation", len(val_idx), "| test", len(Xte))

# %% [markdown]
# ## 2. The model
# Input (784) → hidden 512 → hidden 256 → output 10. **ReLU** activations between layers, and a softmax (inside the loss) turns the
# 10 outputs into probabilities. Training uses **cross-entropy loss** and the **Adam** optimiser; backpropagation computes the gradients.

# %%
def make_mlp(dropout=0.0):
    return nn.Sequential(
        nn.Linear(784, 512), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(512, 256), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(256, 10),
    )


def evaluate(model, dl, loss_fn):
    model.eval()
    total, correct, loss = 0, 0, 0.0
    with torch.no_grad():
        for xb, yb in dl:
            out = model(xb)
            loss += loss_fn(out, yb).item() * len(xb)
            correct += (out.argmax(1) == yb).sum().item()
            total += len(xb)
    return loss / total, correct / total


def train(model, epochs=15, lr=1e-3):
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        tr_loss, tr_acc = evaluate(model, train_dl, loss_fn)
        va_loss, va_acc = evaluate(model, val_dl, loss_fn)
        hist.append({"epoch": ep, "train_loss": tr_loss, "val_loss": va_loss, "train_acc": tr_acc, "val_acc": va_acc})
    return pd.DataFrame(hist).set_index("epoch")


plain = make_mlp(dropout=0.0)
print(plain)
print("Trainable parameters:", sum(p.numel() for p in plain.parameters()))

# %% [markdown]
# ## 3. Train without regularisation

# %%
t0 = time.time()
hist_plain = train(plain)
print(f"trained in {time.time() - t0:.0f}s")
hist_plain.round(4).tail(5)

# %% [markdown]
# ## 4. Train again with dropout
# **Dropout** randomly switches off 30% of hidden neurons on each training step, so the network can't rely on any single neuron.
# It's one of the regularisation methods from class, alongside L1/L2 penalties and early stopping.

# %%
torch.manual_seed(42)
dropped = make_mlp(dropout=0.3)
t0 = time.time()
hist_drop = train(dropped)
print(f"trained in {time.time() - t0:.0f}s")
hist_drop.round(4).tail(5)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for name, h, col in [("no dropout", hist_plain, "tab:red"), ("dropout 0.3", hist_drop, "tab:blue")]:
    axes[0].plot(h.index, h["train_loss"], "--", color=col, label=f"{name}: train")
    axes[0].plot(h.index, h["val_loss"], "-", color=col, label=f"{name}: validation")
    axes[1].plot(h.index, h["val_acc"], "-", color=col, label=name)
axes[0].set(title="Loss: the gap between train and validation is overfitting", xlabel="epoch", ylabel="cross-entropy")
axes[1].set(title="Validation accuracy", xlabel="epoch", ylabel="accuracy")
axes[0].legend(fontsize=8); axes[1].legend()
plt.tight_layout()
plt.show()

gap = pd.DataFrame({
    "final train loss": [hist_plain["train_loss"].iloc[-1], hist_drop["train_loss"].iloc[-1]],
    "final val loss": [hist_plain["val_loss"].iloc[-1], hist_drop["val_loss"].iloc[-1]],
    "best val acc": [hist_plain["val_acc"].max(), hist_drop["val_acc"].max()],
}, index=["no dropout", "dropout 0.3"])
gap["gap (val − train loss)"] = gap["final val loss"] - gap["final train loss"]
gap.round(4)

# %% [markdown]
# ## 5. Final test-set evaluation

# %%
from sklearn.metrics import classification_report, confusion_matrix

loss_fn = nn.CrossEntropyLoss()
for name, m in [("no dropout", plain), ("dropout 0.3", dropped)]:
    print(f"{name:12s} test accuracy: {evaluate(m, test_dl, loss_fn)[1]:.2%}")

dropped.eval()
with torch.no_grad():
    logits = dropped(Xte)
    pred = logits.argmax(1).numpy()
    probs = torch.softmax(logits, 1).numpy()
print(classification_report(y_test, pred, target_names=CLASSES, digits=3))

# %%
cm = confusion_matrix(y_test, pred)
plt.figure(figsize=(8, 6.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES, cbar=False)
plt.xlabel("predicted"); plt.ylabel("actual"); plt.title("Confusion matrix (dropout model)")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Shirts** are the hardest class: they get confused with T-shirts, pullovers and coats, which look alike at 28×28 pixels.
# Trousers, bags, sandals and ankle boots are almost never wrong.
#
# ## 6. Look at some mistakes

# %%
wrong = np.where(pred != y_test)[0][:10]
fig, axes = plt.subplots(1, 10, figsize=(15, 2.4))
for ax, i in zip(axes, wrong):
    ax.imshow(X_test[i], cmap="gray_r"); ax.axis("off")
    ax.set_title(f"true: {CLASSES[y_test[i]]}\npred: {CLASSES[pred[i]]} ({probs[i].max():.0%})", fontsize=7)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Takeaways
# - A two-hidden-layer MLP reaches roughly **88–89%** test accuracy on Fashion-MNIST, far above the 10% you'd get by guessing.
# - Without regularisation the training loss keeps falling while validation loss stops improving and creeps up: the start of **overfitting**.
#   Dropout halved the gap between them (0.23 vs 0.12) for about the same accuracy.
# - The remaining errors are between genuinely similar items (shirt vs T-shirt vs pullover). An MLP sees pixels as a flat list
#   and ignores their 2D arrangement, which is exactly what **convolutional networks** (CNNs) fix. They're the natural next step.
