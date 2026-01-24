# %% [markdown]
# # Dependencies and Device

# %%
import os

# Must be set BEFORE torch/CUDA initializes (restart kernel after changing)
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["PYTHONHASHSEED"] = "1234"

# %%
import glob, zipfile
import torchvision.models as models
import gc
import gdown
from sklearn.model_selection import train_test_split
from pathlib import Path
import random
import torch
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data as data
from sklearn import metrics
from sklearn import decomposition
from sklearn import manifold
import matplotlib.pyplot as plt
from tqdm.notebook import trange, tqdm # for nice-looking progress bars
import numpy as np # for numerical Python
import copy   # deep copies
import random # random numbers
import time   # timing
import platform
import torch
import torchvision.transforms as T
from torchvision import datasets
from torch.utils.data import Dataset, Subset, DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, accuracy_score

# %% [markdown]
# The following code handles the acquisition of the dataset used throughout this notebook. While a detailed description of the data is provided in the next section, it is important to note that a direct Google Drive download is utilized. This choice was made to ensure the notebook remains fully reproducible and accessible, bypassing the common authentication hurdles and API dependencies associated with Kaggle imports.

# %%
# Create the local data folder (no error if it already exists)
os.makedirs("data", exist_ok=True)

# Where we expect the dataset to be extracted
extract_dir = Path("data/NA_Fish_Dataset")

def looks_like_imagefolder_root(root: Path) -> bool:
    """
    Heuristic check: does 'root' look like a torchvision ImageFolder root?
    i.e., root contains multiple class subfolders and those subfolders contain image files.
    """
    exts = {".jpg", ".jpeg", ".png"}  # supported image extensions to look for

    # Must exist and be a directory
    if not root.exists() or not root.is_dir():
        return False

    # Candidate class folders: subdirectories that are not hidden (do not start with '.')
    class_dirs = [d for d in root.iterdir() if d.is_dir() and not d.name.startswith(".")]

    # Need at least 2 class folders to look like a classification dataset
    if len(class_dirs) < 2:
        return False

    # Count how many class folders contain at least one image
    classes_with_imgs = 0

    # Only inspect up to 50 class dirs for speed
    for d in class_dirs[:50]:
        # If this class directory contains at least one image file, count it
        if any(p.is_file() and p.suffix.lower() in exts for p in d.iterdir()):
            classes_with_imgs += 1

        # If at least 2 different classes have images, it's likely a valid ImageFolder root
        if classes_with_imgs >= 2:
            return True

    # Otherwise, it doesn't look like a usable ImageFolder dataset root
    return False

def dataset_already_extracted(extract_dir: Path) -> bool:
    """
    Returns True if the dataset seems already extracted (so we can skip download/unzip).
    Handles two common cases:
      1) The ImageFolder root is exactly 'extract_dir'
      2) The zip extracted an extra nested folder, so the ImageFolder root is inside 'extract_dir'
    """
    # Case 1: dataset is directly under extract_dir
    if looks_like_imagefolder_root(extract_dir):
        return True

    # Case 2: dataset is inside a nested folder (zip added an extra top-level directory)
    for sub in extract_dir.rglob("*"):
        if sub.is_dir() and looks_like_imagefolder_root(sub):
            return True

    # Not found -> not extracted (or not in a recognizable ImageFolder structure)
    return False

# If dataset is already present, skip download and unzip
if dataset_already_extracted(extract_dir):
    print("Dataset already present in:", extract_dir.resolve())
    print("Skip download/unzip.")
else:
    # Try to import gdown; if missing, install it
    try:
        import gdown
    except Exception:
        !pip -q install gdown

    # Download the public Google Drive folder into local "data/"
    !gdown --folder "https://drive.google.com/drive/folders/1yns5ojdCgbhheOOAwkNm1DW7hkX2tBjI" -O "data"

    # Search for the expected zip anywhere under data/ (it may be in a nested folder)
    zip_candidates = glob.glob("data/**/NA_Fish_Dataset.zip", recursive=True)

    # Ensure we actually found the zip; otherwise stop with a clear error message
    assert len(zip_candidates) > 0, "NA_Fish_Dataset.zip not found under data/ (check sharing or download)."

    # Use the first match found
    zip_path = zip_candidates[0]
    print("Found zip:", zip_path)

    # Make sure the extraction directory exists
    extract_dir.mkdir(parents=True, exist_ok=True)

    # Extract the zip into extract_dir
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(str(extract_dir))

    # Print the absolute path of the extraction folder for clarity/debugging
    print("Extracted to:", extract_dir.resolve())

    # Attempt to delete the zip file after successful extraction to save space
    try:
        os.remove(zip_path)
        print("Deleted zip:", zip_path)
    except OSError as e:
        print("Could not delete zip:", zip_path, "|", e)

# %% [markdown]
# To ensure the results in this notebook are reproducible, we fix a seed for Python, NumPy, and PyTorch. We also automatically select the best available compute device: a CUDA-enabled GPU when present, otherwise the CPU.

# %%
import sys, random
import numpy as np
import torch

SEED = 1234

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("PyTorch CUDA build (torch.version.cuda):", torch.version.cuda)
print("cuDNN:", torch.backends.cudnn.version())
print("CUDA available:", torch.cuda.is_available())

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
    print("Capability (SM):", torch.cuda.get_device_capability(0))
    print("Torch arch list:", torch.cuda.get_arch_list())
    try:
        print("Driver version (torch):", torch._C._cuda_getDriverVersion())
        print("Compiled CUDA (torch):", torch._C._cuda_getCompiledVersion())
    except Exception as e:
        print("Torch driver/compiled version query failed:", e)

# %% [markdown]
# # Dataset
# 

# %% [markdown]
# The dataset used in this notebook comes from Kaggle (A Large-Scale Fish Dataset) and contains images of 9 seafood categories collected in a supermarket in Izmir (Turkey). The photos were captured using two different cameras (Kodak Easyshare Z650 and Samsung ST60), so the original image resolutions vary (2832×2128 and 1024×768).
# 
# The next cell ensures the dataset is imported in a consistent, “works anywhere” way (local machine or Google Colab). In particular, it downloads/extracts the data only if it is not already present, and it automatically finds the correct ImageFolder-style root directory so the rest of the notebook can run without manual path fixing.

# %%
DATA_DIR = Path("data/NA_Fish_Dataset")  

def find_imagefolder_root(search_root: Path) -> Path:
    # File extensions we consider as valid images for ImageFolder-style datasets
    exts = {".jpg", ".jpeg", ".png"}

    # Try the provided root first, then scan all nested subfolders recursively
    for candidate in [search_root] + list(search_root.rglob("*")):
        # Skip non-directories
        if not candidate.is_dir():
            continue

        # In an ImageFolder dataset, each class is a subfolder (ignore hidden folders)
        class_dirs = [d for d in candidate.iterdir() if d.is_dir() and not d.name.startswith(".")]

        # We expect at least two classes for a classification dataset
        if len(class_dirs) < 2:
            continue

        # Check a small subset of class folders (up to 10) for speed
        # If at least one of them contains an image file, treat this folder as the dataset root
        for d in class_dirs[:10]:
            if any(p.is_file() and p.suffix.lower() in exts for p in d.iterdir()):
                return candidate

    # If we get here, we didn't find a folder that looks like an ImageFolder root
    raise FileNotFoundError(f"Couldn't find class-folder root under {search_root}")

# Find the correct ImageFolder root (handles cases where the zip adds extra nested folders)
ROOT = find_imagefolder_root(DATA_DIR)

# Print the detected root so it's clear what directory will be used by torchvision.datasets.ImageFolder
print("Using ImageFolder root:", ROOT)

# %% [markdown]
# Here the dataset is loaded using ImageFolder (without transforms). This makes it so the data is already in a standard format that makes the next steps in the notebook straightforward (splits, loaders, training, and analysis).
# Finally, we extract the class names and the per-image numeric labels. 

# %%
base_ds = datasets.ImageFolder(root=str(ROOT), transform=None)  # returns PIL image + label

# Extract the integer class label for each image (ImageFolder stores them in .targets)
targets = np.array(base_ds.targets)  # numeric labels

# Total number of samples (images) in the dataset
n = len(base_ds)

# Quick dataset summary: how many images and how many classes
print("Total images:", n, "Num classes:", len(base_ds.classes))

# Print the class names (folder names) in the order mapped to numeric labels 0..(C-1)
print("Classes:", base_ds.classes)

# %% [markdown]
# A list of all sample indices (0 … n-1) is created and then these indices (not the images themselves) are splitted into three disjoint sets:
# 
# - Test split (20%): train_test_split(..., test_size=0.2, stratify=targets, random_state=SEED) holds out 20% of the full dataset for final evaluation.
# 
# - Validation split (16%): we split the remaining 80% again, taking 20% of that as validation. This yields 64% train, 16% validation, 20% test overall.
# 
# - Stratification (stratify=...) keeps the class proportions similar in each split, which is important for fair training and evaluation on a multi-class dataset.
# 
# - Reproducibility (random_state=SEED) makes the split deterministic.
# 
# 
# Finally, we print the sizes of the three index sets to confirm the split worked as expected.

# %%
# Create an array of all sample indices: [0, 1, 2, ..., n-1]
all_idx = np.arange(n)

# First split: take 20% of the full dataset as the test set.
# - random_state=SEED makes the split reproducible
# - stratify=targets preserves the class distribution across splits
train_idx, test_idx = train_test_split(
    all_idx, test_size=0.2, random_state=SEED, stratify=targets
)

# Second split: from the remaining 80% (train_idx), take 20% as validation.
# This results in: 64% train, 16% validation, 20% test (of the original dataset).
# Stratification is applied again using the labels corresponding to train_idx.
train_idx, val_idx = train_test_split(
    train_idx, test_size=0.2, random_state=SEED, stratify=targets[train_idx]
)

# Print the number of samples in each split: train, validation, test
print(len(train_idx), len(val_idx), len(test_idx))

# %% [markdown]
# The dataset’s per-channel RGB mean and standard deviation are computed.
# 
# A deterministic transform only (Resize(64×64) + ToTensor()) is applied, because data augmentation would distort the true pixel distribution and make the stats unstable.
# 
# The statistics are computed on the training split only (Subset(..., train_idx)) to avoid leaking information from validation/test images into preprocessing.
# 
# compute_mean_std iterates over the training images in batches (with shuffle=False for determinism), flattens each image to pixels per channel, and aggregates mean/std across all images.
# 
# NUM_WORKERS is set to 0 on Windows to avoid common DataLoader multiprocessing issues, and a small number on Linux/macOS to speed up loading.
# Finally, we print the resulting mean and std, which will be reused for normalization during training/evaluation.

# %%
# On Windows notebooks, it's often safer to use 0 workers to avoid DataLoader multiprocessing issues/crashes.
# On Linux/macOS, we can usually use a couple of workers to speed up loading.
NUM_WORKERS = 0 if platform.system() == "Windows" else 2
PIN_MEMORY = (device.type == "cuda")

def compute_mean_std(dataset, batch_size=32, num_workers=0):
    # Create a DataLoader to iterate through the dataset in batches (no shuffle: stats should be deterministic)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # Accumulators for per-channel mean and standard deviation
    mean = 0.0
    std = 0.0
    total = 0  # number of images processed

    # Iterate over the dataset (labels are not needed for mean/std computation)
    for x, _ in loader:              # x: [B, C, H, W]
        b, c, h, w = x.shape

        # Flatten the spatial dimensions so each channel becomes a vector of pixels: [B, C, H*W]
        x = x.view(b, c, -1)

        # Compute mean/std per image and per channel, then sum over the batch
        mean += x.mean(dim=2).sum(dim=0)
        std  += x.std(dim=2).sum(dim=0)

        # Track how many images we've aggregated
        total += b

    # Average across all images to get dataset-level per-channel mean and std
    return mean / total, std / total


# For mean/std estimation we apply ONLY deterministic preprocessing:
# resize to a fixed size and convert to tensor. No data augmentation here.
base_transform = T.Compose([
    T.Resize((64, 64)),
    T.ToTensor(),
])

# Build an ImageFolder dataset with the "stats" transform applied
train_stats_full = datasets.ImageFolder(root=str(ROOT), transform=base_transform)

# Restrict it to the training indices only (avoid leaking val/test info into normalization stats)
train_for_stats = Subset(train_stats_full, train_idx)

# Compute dataset normalization statistics (mean/std per RGB channel) from the training subset
mean, std = compute_mean_std(train_for_stats, num_workers=NUM_WORKERS)

# Print the computed normalization parameters
print("mean:", mean, "std:", std)

# %% [markdown]
# At this stage, the preprocessing pipeline is defined and the train/validation/test DataLoaders are created.
# 
# - Performance settings are configured: PIN_MEMORY is enabled only when CUDA is available (to speed up CPU→GPU transfers), and NUM_WORKERS (set earlier) is used to control background data-loading workers.
# 
# - A training transform (train_pre_tensor) is built with data augmentation (random resized crop, horizontal flip, and optional color jitter) and conversion to tensor. Normalization is not applied here because it is applied after the rotation augmentation.
# 
# - A validation/test transform (eval_transform) is built using deterministic preprocessing (resize + center crop) and Normalize(mean, std) so evaluation is stable and comparable.
# 
# - The training set is expanded 4× using Rot90AugmentedDataset, which returns four rotated variants (0°, 90°, 180°, 270°) for each sample while keeping the label unchanged. Normalization is applied after rotation so all rotated variants are normalized consistently.
# 
# - The index splits are applied via Subset to create train_ds, val_ds, and test_ds, and DataLoaders are configured with shuffle=True only for training.
# 
# Finally, the dataset sizes are printed to confirm that the split and the 4× training augmentation have been applied correctly.

# %%
# ---- (optional) color/light jitter during training ----
# If True, we randomly perturb brightness/contrast/saturation/hue to improve robustness.
USE_COLOR_JITTER = True

# Image size for this pipeline
IMG_SIZE = 64

# 2) Transforms used for actual training / evaluation
# NOTE: we do NOT normalize inside the training transform here,
# because we normalize AFTER applying the 90° rotation augmentation.
train_pre_tensor = T.Compose([
    # Random crop/rescale to IMG_SIZE x IMG_SIZE (data augmentation).
    T.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0), ratio=(0.9, 1.1)),

    # Random horizontal flip (data augmentation).
    T.RandomHorizontalFlip(p=0.5),

    # Apply ColorJitter with probability p=0.6 (only if USE_COLOR_JITTER is True).
    T.RandomApply(
        [T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.04)],
        p=0.6
    ) if USE_COLOR_JITTER else T.Lambda(lambda x: x),

    # Convert PIL image -> float tensor in [0, 1], shape [C, H, W].
    T.ToTensor(),  # -> [0,1]
])

# Evaluation transform: deterministic preprocessing + normalization (no augmentation).
# We resize slightly larger then center-crop, mirroring the common 256->224 pattern.
EVAL_RESIZE = 72

eval_transform = T.Compose([
    T.Resize(EVAL_RESIZE),
    T.CenterCrop(IMG_SIZE),
    T.ToTensor(),            # -> [0,1]
    T.Normalize(mean, std),  # normalize using previously computed train-set stats
])

# Dataset wrapper: repeats each image 4 times with rotations 0/90/180/270 degrees.
# This increases the effective training set size by 4x while preserving labels.
class Rot90AugmentedDataset(Dataset):
    def __init__(self, base_subset, mean, std):
        # base_subset must return (tensor, label), where tensor is already in [0,1]
        self.base_subset = base_subset
        self.mean = mean
        self.std = std

    def __len__(self):
        # Each original sample becomes 4 rotated variants.
        return 4 * len(self.base_subset)

    def __getitem__(self, idx):
        # Map the "expanded" index to:
        # - base_idx: which original sample to use
        # - k: which rotation (0,1,2,3) to apply
        base_idx = idx // 4
        k = idx % 4

        # Fetch the base (unrotated) tensor image and label.
        x, y = self.base_subset[base_idx]  # x: tensor [C,H,W] in [0,1]

        # Rotate the tensor by k * 90 degrees over the (H, W) dimensions.
        x = torch.rot90(x, k=k, dims=(1, 2))

        # Normalize AFTER rotation so all rotated variants are normalized consistently.
        x = T.Normalize(self.mean, self.std)(x)
        return x, y

# 3) Create split datasets (same ROOT, different transforms)
# - Training uses augmentation transform (without Normalize here)
# - Validation/Test use deterministic eval_transform (includes Normalize)
train_full_pre = datasets.ImageFolder(root=str(ROOT), transform=train_pre_tensor)
val_full       = datasets.ImageFolder(root=str(ROOT), transform=eval_transform)
test_full      = datasets.ImageFolder(root=str(ROOT), transform=eval_transform)

# Apply the precomputed index splits to build the actual subsets.
train_subset_pre = Subset(train_full_pre, train_idx)
val_ds           = Subset(val_full, val_idx)
test_ds          = Subset(test_full, test_idx)

# Training dataset is augmented 4x via Rot90 wrapper.
train_ds = Rot90AugmentedDataset(train_subset_pre, mean, std)

# DataLoaders:
# - shuffle=True only for training
# - num_workers set earlier (0 on Windows)
# - pin_memory enabled only on CUDA
train_loader = DataLoader(train_ds, batch_size=128, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
val_loader   = DataLoader(val_ds, batch_size=64, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
test_loader  = DataLoader(test_ds, batch_size=64, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

# Quick sanity check: confirm sizes after augmentation and splits.
print("Train len (augmented):", len(train_ds), "| Val len:", len(val_ds), "| Test len:", len(test_ds))

# %% [markdown]
# At this point, a small batch of images is taken from the training DataLoader and visualized to sanity-check the preprocessing and labels.
# 
# Because the training pipeline outputs normalized tensors, an unnormalize helper is defined using the previously computed mean and std. This converts tensors back to the original pixel scale for correct display.
# A single batch is retrieved from train_loader, and the first 30 samples are selected.
# The images are unnormalized and clamped to [0,1] so they can be plotted safely with Matplotlib.
# A 5×6 grid is created, each tensor is reordered from CHW to HWC, and the corresponding class name is shown as the title.
# Finally, the figure layout is tightened and the grid is displayed, providing a quick visual check that augmentation/normalization and labels look correct.

# %%
# ---- helper: unnormalize for display (since train_loader outputs normalized tensors) ----
mean_t = torch.tensor(mean).view(1, 3, 1, 1)
std_t  = torch.tensor(std).view(1, 3, 1, 1)

def unnormalize(x):
    return (x * std_t) + mean_t

# take a batch big enough
x, y = next(iter(train_loader))  # x: [B,3,64,64]
x = x[:30]
y = y[:30]

# unnormalize + clamp to [0,1] for plotting
x_vis = unnormalize(x).clamp(0, 1)

plt.figure(figsize=(15, 10))
for i in range(30):
    plt.subplot(5, 6, i + 1)
    img = x_vis[i].permute(1, 2, 0)  # CHW -> HWC
    plt.imshow(img)
    plt.title(train_full_pre.classes[int(y[i])], fontsize=8)
    plt.axis("off")

plt.tight_layout()
plt.show()

# %% [markdown]
# # Utility functions
# 

# %% [markdown]
# The following cells are used to define a series of basic functions for the training and evaluation of the various models used in this analyis. 

# %%
def set_all_seeds(seed: int):
    """Set RNG seeds for Python, NumPy, and PyTorch (CPU + CUDA) for repeatability."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# %%
def calculate_accuracy(y_pred, y):
    top_pred = y_pred.argmax(1, keepdim=True)
    correct = top_pred.eq(y.view_as(top_pred)).sum()
    acc = correct.float() / y.shape[0]
    return acc

# %%
def train(model, iterator, optimizer, criterion, device):

    epoch_loss = 0
    epoch_acc = 0

    model.train()
    for (x, y) in tqdm(iterator, desc="Training", leave=False):
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        y_pred, _ = model(x)

        loss = criterion(y_pred, y)

        acc = calculate_accuracy(y_pred, y)

        loss.backward()

        optimizer.step()

        epoch_loss += loss.item()
        epoch_acc += acc.item()

    return epoch_loss / len(iterator), epoch_acc / len(iterator)

# %%
def evaluate(model, iterator, criterion, device):

    epoch_loss = 0
    epoch_acc = 0

    model.eval()

    with torch.no_grad():

        for (x, y) in tqdm(iterator, desc="Evaluating", leave=False):

            x = x.to(device)
            y = y.to(device)

            y_pred, _ = model(x)

            loss = criterion(y_pred, y)

            acc = calculate_accuracy(y_pred, y)

            epoch_loss += loss.item()
            epoch_acc += acc.item()

    return epoch_loss / len(iterator), epoch_acc / len(iterator)

# %%
def epoch_time(start_time, end_time):
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs

# %%
def get_predictions(model, iterator, device):
    # Put the model in evaluation mode:
    # - disables layers like Dropout
    # - uses running statistics for BatchNorm (if present)
    model.eval()

    # Lists to accumulate data from all batches
    images = []  # will store input images (on CPU)
    labels = []  # will store true labels (on CPU)
    probs  = []  # will store predicted class probabilities (on CPU)

    # Disable gradient tracking for faster inference and lower memory usage
    with torch.no_grad():

        # Iterate over the data loader (batches of inputs x and targets y)
        for (x, y) in iterator:

            # Move inputs to the chosen device (GPU/CPU)
            x = x.to(device)

            # Forward pass through the model
            # Assumes the model returns (logits, features_or_aux)
            y_pred, _ = model(x)

            # Convert logits to probabilities over classes
            y_prob = F.softmax(y_pred, dim=-1)

            # Move batch results to CPU and store them
            images.append(x.cpu())
            labels.append(y.cpu())
            probs.append(y_prob.cpu())

    # Concatenate all batches into single tensors
    images = torch.cat(images, dim=0)
    labels = torch.cat(labels, dim=0)
    probs  = torch.cat(probs, dim=0)

    # Return:
    # - images: all input images (CPU tensor)
    # - labels: all true labels (CPU tensor)
    # - probs:  all predicted probabilities (CPU tensor)
    return images, labels, probs

# %%
def get_representations(model, iterator):

    model.eval()

    outputs = []
    labels = []

    with torch.no_grad():

        for (x, y) in tqdm(iterator):

            x = x.to(device)

            y_pred, _ = model(x)

            outputs.append(y_pred.cpu())
            labels.append(y)

    outputs = torch.cat(outputs, dim=0)
    labels = torch.cat(labels, dim=0)

    return outputs, labels

# %%
def get_pca(data, n_components=2):
    pca = decomposition.PCA()
    pca.n_components = n_components
    pca_data = pca.fit_transform(data)
    return pca_data

# %%
def plot_representations(data, labels, classes, n_images=None):

    if n_images is not None:
        data = data[:n_images]
        labels = labels[:n_images]

    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111)
    scatter = ax.scatter(data[:, 0], data[:, 1], c=labels, cmap='tab10')
    handles, labels = scatter.legend_elements()
    ax.legend(handles=handles, labels=classes)

# %%
def get_tsne(data, n_components=2, n_images=None):

    if n_images is not None:
        data = data[:n_images]

    tsne = manifold.TSNE(n_components=n_components, random_state=0)
    tsne_data = tsne.fit_transform(data)
    return tsne_data

# %% [markdown]
# # MLP
# 

# %% [markdown]
# A Multi-Layer Perceptron (MLP) is a fundamental class of feedforward artificial neural networks consisting of an input layer, one or more hidden layers, and an output layer, where every neuron in one layer is fully connected to every neuron in the following layer.
# 
#  Despite its historical significance, the MLP architecture is generally considered ill-suited for the complex task of classifying high-resolution images, such as the nine seafood categories (e.g., 'Sea Bass', 'Trout', 'Shrimp') featured in this dataset.
#  
#  The primary disadvantage of utilizing an MLP for this project stems from the high dimensionality of the input data. To process the $64 \times 64$ RGB images, the network must flatten them into a single 1D vector of 12,288 features.
#  In the following code the number of parameters of the model is analyzed, given by:
# 
# - fc1 = LazyLinear(250)
# 
#     Weights: 12,288 × 250 = 3,072,000 
#     Bias: 250
#     Total fc1 parameters: 3,072,000 + 250 = 3,072,250
# 
# The remaining layers contribute relatively few parameters:
# 
# - fc2 (250 → 100)
# 
#     Weights: 250 × 100 = 25,000
#     Bias: 100
#     Total:  25,100
# 
# - fc3 (100 → 9 classes)
# 
#     Weights: 100 × 9 = 900
#     Bias: 9
#     Total:  909
# 
# - Summing all layers: 3,072,250 + 25,100 + 909 = 3,098,259
# 
# This calculation highlights the primary inefficiency of using an MLP for image data: a huge fraction of the model's capacity is dedicated to the very first layer, resulting in a dense, high-variance model that is difficult to train effectively without massive amounts of data.
# Furthermore, this process inherently discards the spatial hierarchy and local correlations between neighboring pixels—structural information that is essential for identifying the scales, fins, and body shapes of different fish species. Also, because every input pixel is connected to every neuron in the first hidden layer, the number of trainable parameters grows rapidly. This leads to a significant risk of overfitting, especially considering that the model must generalize from a limited training set of 1,100 augmented samples. Finally, MLPs lack translation invariance; the network is unable to recognize a feature if its position shifts slightly within the frame, as it treats each pixel coordinate as an independent variable rather than part of a cohesive object.

# %%
# Number of classes (labels) inferred from the dataset
OUTPUT_DIM = len(train_full_pre.classes)
print("OUTPUT_DIM:", OUTPUT_DIM, "| classes:", train_full_pre.classes)

# Define an MLP model for images with shape [B, 3, 64, 64]
# (We flatten the image into a 1D vector, so this is a fully-connected network.)
class MLP(nn.Module):
    def __init__(self, output_dim, dropout=0.3):
        super().__init__()

        # LazyLinear infers the input feature size on the first forward pass
        # (here it will become 3*64*64 once we flatten).
        self.fc1 = nn.LazyLinear(250)

        # Standard fully-connected layers
        self.fc2 = nn.Linear(250, 100)
        self.fc3 = nn.Linear(100, output_dim)

        # Dropout for regularization (helps reduce overfitting)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        # Flatten image tensor: [B, 3, 64, 64] -> [B, 3*64*64]
        x = x.view(x.size(0), -1)

        # Hidden layer 1: Linear -> ReLU -> Dropout
        h1 = self.drop(F.relu(self.fc1(x)))

        # Hidden layer 2: Linear -> ReLU -> Dropout
        h2 = self.drop(F.relu(self.fc2(h1)))

        # Output layer: produces class logits (unnormalized scores)
        logits = self.fc3(h2)  # [B, output_dim]

        # Return logits + a feature representation (h2) you might reuse later
        return logits, h2

# Instantiate the model and move it to the selected device (CPU or GPU)
model = MLP(OUTPUT_DIM).to(device)

# Take one batch from the training DataLoader
x, y = next(iter(train_loader))

# Move batch to device
x, y = x.to(device), y.to(device)

# Forward pass (get logits and intermediate features)
logits, features = model(x)

# Print sanity-check info: shapes, dtypes, and a few predictions vs ground-truth labels
print("x:", x.shape, x.dtype)
print("logits:", logits.shape)
print("features:", features.shape)
print("y:", y.shape, y.dtype)
print("pred (first 10):", logits.argmax(dim=1)[:10].detach().cpu().tolist())
print("true (first 10):", y[:10].detach().cpu().tolist())

# Utility function to count trainable parameters
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f'The model has {count_parameters(model):,} trainable parameters')

# %% [markdown]
# The `optim.Adam` algorithm is employed to update the model's weights. **Adam (Adaptive Moment Estimation)** is an extension of stochastic gradient descent that has gained widespread popularity in deep learning due to its efficiency and low memory requirements.
# 
# * **Adaptive Learning Rates:** Unlike standard SGD, Adam maintains a separate learning rate for each network parameter, which is automatically adjusted based on the first and second moments of the gradients.
# * **Momentum:** It incorporates the concept of "momentum" by using a moving average of the gradients, which helps the optimization process navigate through noisy gradients and accelerate convergence in the right direction.
# 
# The `nn.CrossEntropyLoss()` is defined as the criterion for measuring the performance of the model. This loss function is the standard choice for multi-class classification problems, such as distinguishing between 9 different fish species.
# 
# * **Log-Softmax and NLLLoss:** In PyTorch, this criterion combines `LogSoftmax` and `NLLLoss` (Negative Log Likelihood Loss) into a single class. It applies a softmax activation to the model's raw output (logits) to produce a probability distribution and then penalizes the model based on the distance between the predicted distribution and the actual ground-truth label.
# * **Logarithmic Penalty:** It provides a heavy penalty for predictions that are confident but incorrect, ensuring that the model prioritizes high-confidence correct classifications.
# 

# %%
optimizer = optim.Adam(model.parameters())
criterion = nn.CrossEntropyLoss()
model = model.to(device)
criterion = criterion.to(device)

# %% [markdown]
# To ensure computational consistency, the following diagnostic verifies that both the model weights and the input data batches reside on the same hardware. Transferring the tensors xb (images) and yb (labels) to the GPU is a prerequisite for executing the forward and backward passes. Any mismatch in device allocation between the model parameters and the data tensors would result in a runtime execution error.

# %%
print("Model param device:", next(model.parameters()).device)
xb, yb = next(iter(train_loader))
xb, yb = xb.to(device), yb.to(device)
print("xb device:", xb.device, "| yb device:", yb.device)

# %% [markdown]
# This implementation performs an automated hyperparameter optimization using a two-stage **successive halving** strategy to identify the most effective configuration for the MLP model.. By systematically exploring discrete candidates for learning rate, weight decay, and dropout, the script navigates the high-dimensional search space more efficiently than a standard exhaustive grid search. The process begins with a rapid screening phase (Stage 1), where 24 random configurations are evaluated over a minimal number of epochs to quickly filter out poor performers. The top-performing candidates then proceed to a refinement phase (Stage 2), where they are trained for a longer duration with early stopping to prevent overfitting. This hierarchical approach is particularly useful because it concentrates computational resources on the most promising models, ensuring that the final selection is optimized for both accuracy and generalization. The best combination of parameters found is then used for another training session on more epochs (with the same early stopping and patience logic implemented) to explicitely visualize the training and validation loss behaviour, so that overfitting or a possible improve over performances can be detected. Furthermore, the inclusion of rigorous seed management ensures the reproducibility of results, while explicit memory management prevents hardware exhaustion during the extensive trial iterations.

# %%
# -------------------------
# Utilities: reproducibility
# -------------------------
def set_all_seeds(seed: int):
    """Set RNG seeds for Python, NumPy, and PyTorch (CPU + CUDA) for repeatability."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ---------------------------------------
# Train/eval a single hyperparameter trial
# ---------------------------------------
def run_one_cfg(cfg, max_epochs, patience, seed):
    """
    Train one configuration with early stopping (based on validation loss).

    Args:
        cfg (dict): Hyperparameters for this trial:
            - "lr" (float): learning rate
            - "weight_decay" (float): weight decay (L2 regularization)
            - "dropout" (float): dropout probability in the MLP
        max_epochs (int): Maximum number of epochs to train.
        patience (int): Early stopping patience:
            stop if val_loss does not improve for 'patience' consecutive epochs.
        seed (int): Seed used to make this run as repeatable as possible.

    Returns:
        best_val_loss (float): Best validation loss reached during training.
        best_state (dict): Model state_dict corresponding to best_val_loss.
    """
    # Make the run as reproducible as possible
    set_all_seeds(seed)

    # Build model + optimizer + loss for this specific config
    model = MLP(OUTPUT_DIM, dropout=cfg["dropout"]).to(device)

    # AdamW is typically preferred when using weight_decay (decoupled weight decay)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"]
    )

    # Cross-entropy for multi-class classification
    criterion = nn.CrossEntropyLoss().to(device)

    # Track the best validation loss and checkpoint for this trial
    best_val_loss = float("inf")
    best_state = None
    bad = 0  # number of consecutive "non-improving" epochs

    # Train loop (with early stopping)
    for epoch in range(max_epochs):
        # One training epoch
        train_loss, train_acc = train(model, train_loader, optimizer, criterion, device)

        # Evaluate on validation set
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        # Keep best model according to validation loss (the objective to minimize)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                # Stop early if we have not improved for 'patience' epochs
                break

    # Free GPU memory between trials (important when running many configs)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return best_val_loss, best_state

# ------------------------
# Time budget (1000 minutes)
# ------------------------
TIME_BUDGET_SEC = 1000 * 60
t0 = time.time()

# ---------------------------------------------------------
# Hyperparameter candidates (discrete sets we sample from)
# ---------------------------------------------------------
# Learning rate: best searched on a log scale (orders of magnitude)
LR_CANDIDATES = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5]

# Weight decay: also log-ish scale (including 0)
WD_CANDIDATES = [0.0, 1e-6, 1e-5, 1e-4, 1e-3]

# Dropout values to try
DROPOUT_CANDIDATES = [0.0, 0.1, 0.3, 0.5]

def sample_cfg(rng):
    """
    Randomly sample one hyperparameter configuration.
    Note: sampling is with replacement, so duplicates are possible.
    """
    return {
        "lr": float(rng.choice(LR_CANDIDATES)),
        "weight_decay": float(rng.choice(WD_CANDIDATES)),
        "dropout": float(rng.choice(DROPOUT_CANDIDATES)),
    }

# ---------------------------------------------------------
# Successive halving setup (2-stage search within 45 minutes)
# ---------------------------------------------------------
# Stage 1: quick screening with tiny training budget per config
SEED_STAGE1 = 1234
N_TRIALS_STAGE1 = 24      # number of random configs to test
EPOCHS_STAGE1 = 2         # very small training budget
PATIENCE_STAGE1 = 1       # stop quickly if not improving

# Stage 2: take best configs from stage 1 and train longer
SEED_STAGE2 = 1234
TOPK = 6                  # number of survivors from stage 1
EPOCHS_STAGE2 = 15        # larger training budget
PATIENCE_STAGE2 = 3       # more realistic early stopping

# RNG used for sampling configs (fixed seed -> repeatable sampling)
rng = np.random.default_rng(1234)

# --------------------------
# Stage 1: cheap screening
# --------------------------
stage1 = []  # list of tuples: (val_loss, cfg)

print(f"Stage1: {N_TRIALS_STAGE1} trials x {EPOCHS_STAGE1} epochs (max).")

for i in range(1, N_TRIALS_STAGE1 + 1):
    # Stop if we exceeded the global time budget
    if time.time() - t0 > TIME_BUDGET_SEC:
        print("Time budget reached during Stage1.")
        break

    # Sample a random configuration and evaluate it quickly
    cfg = sample_cfg(rng)
    val_loss, _ = run_one_cfg(
        cfg,
        max_epochs=EPOCHS_STAGE1,
        patience=PATIENCE_STAGE1,
        seed=SEED_STAGE1
    )

    stage1.append((val_loss, cfg))
    print(f"[S1 {i:02}/{N_TRIALS_STAGE1}] val_loss={val_loss:.4f} cfg={cfg}")

# Sort configs by validation loss (ascending = better)
stage1_sorted = sorted(stage1, key=lambda x: x[0])

# Keep the best TOPK configurations to refine in stage 2
survivors = [cfg for (_, cfg) in stage1_sorted[:min(TOPK, len(stage1_sorted))]]

print("\nStage1 top configs:")
for j, (vl, cfg) in enumerate(stage1_sorted[:min(TOPK, len(stage1_sorted))], start=1):
    print(f"{j}) val_loss={vl:.4f} cfg={cfg}")

# ------------------------------
# Stage 2: confirm best configs
# ------------------------------
best = {"val_loss": float("inf"), "cfg": None, "state_dict": None}

print(f"\nStage2: {len(survivors)} configs x {EPOCHS_STAGE2} epochs (max) with early stopping.")

for k, cfg in enumerate(survivors, start=1):
    # Stop if we exceeded the global time budget
    if time.time() - t0 > TIME_BUDGET_SEC:
        print("Time budget reached during Stage2.")
        break

    # Train longer and keep best checkpoint per config
    val_loss, state = run_one_cfg(
        cfg,
        max_epochs=EPOCHS_STAGE2,
        patience=PATIENCE_STAGE2,
        seed=SEED_STAGE2
    )

    print(f"[S2 {k:02}/{len(survivors)}] val_loss={val_loss:.4f} cfg={cfg}")

    # Update the global best configuration by validation loss
    if val_loss < best["val_loss"]:
        best["val_loss"] = val_loss
        best["cfg"] = cfg
        best["state_dict"] = state

print("\nBEST CFG (min val_loss):", best["cfg"], "| val_loss:", best["val_loss"])

# ------------------------------------------------------
# Recreate model/optimizer/criterion using the best config
# ------------------------------------------------------
model = MLP(OUTPUT_DIM, dropout=best["cfg"]["dropout"]).to(device)
model.load_state_dict(best["state_dict"])

optimizer = optim.AdamW(
    model.parameters(),
    lr=best["cfg"]["lr"],
    weight_decay=best["cfg"]["weight_decay"]
)

criterion = nn.CrossEntropyLoss().to(device)

# Save the best configuration + weights (so you can reload later)
torch.save({"cfg": best["cfg"], "state_dict": best["state_dict"]}, "mlp-grid-best.pt")

print("\nReady: model/optimizer/criterion set with BEST CFG.")
print("Total search time (min):", (time.time() - t0) / 60)

# %%
USE_REFERENCE_GRID = True   # False = use local "mlp-grid-best.pt"
LOCAL_GRID_PATH = "mlp-grid-best.pt"

# This must be the *file id* of the uploaded mlp-grid-best.pt (not the folder id, not the full URL)
REFERENCE_GRID_FILE_ID = "1Bt8ylOSLfQiXLNm0loqjuEtEwyfiweiS"
REFERENCE_GRID_LOCAL_PATH = "mlp-grid-best-reference.pt"

grid_path = LOCAL_GRID_PATH

if USE_REFERENCE_GRID:
    if not os.path.exists(REFERENCE_GRID_LOCAL_PATH):
        gdown.download(id=REFERENCE_GRID_FILE_ID, output=REFERENCE_GRID_LOCAL_PATH, quiet=False)
    grid_path = REFERENCE_GRID_LOCAL_PATH

ckpt = torch.load(grid_path, map_location=device)
best_cfg = ckpt["cfg"]
print("Loaded best cfg:", best_cfg)

# (Optional) fix seed for the final training run (reproducibility)
set_all_seeds(1234)

# Re-initialize model FROM SCRATCH using best hyperparameters
model = MLP(OUTPUT_DIM, dropout=best_cfg["dropout"]).to(device)

# Use the same optimizer family used during search (AdamW)
optimizer = optim.AdamW(
    model.parameters(),
    lr=best_cfg["lr"],
    weight_decay=best_cfg["weight_decay"],
)

criterion = nn.CrossEntropyLoss().to(device)

# Early stopping settings (bigger epoch budget + patience)
MAX_EPOCHS = 50
PATIENCE = 5

best_valid_loss = float("inf")
best_state = None
bad_epochs = 0

train_losses, val_losses = [], []
train_accs, val_accs = [], []

for epoch in trange(MAX_EPOCHS):
    start_time = time.monotonic()

    train_loss, train_acc = train(model, train_loader, optimizer, criterion, device)
    valid_loss, valid_acc = evaluate(model, val_loader, criterion, device)

    train_losses.append(train_loss)
    val_losses.append(valid_loss)
    train_accs.append(train_acc)
    val_accs.append(valid_acc)

    if valid_loss < best_valid_loss:
        best_valid_loss = valid_loss
        best_state = copy.deepcopy(model.state_dict())
        torch.save(best_state, "mlp-model.pt")   # save best FINAL model
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1} (no val_loss improvement for {PATIENCE} epochs).")
            break

    end_time = time.monotonic()
    epoch_mins, epoch_secs = epoch_time(start_time, end_time)

    print(f"Epoch: {epoch+1:02} | Time: {epoch_mins}m {epoch_secs}s")
    print(f"\tTrain Loss: {train_loss:.3f} | Train Acc: {train_acc*100:.2f}%")
    print(f"\t Val. Loss: {valid_loss:.3f} |  Val. Acc: {valid_acc*100:.2f}%")

print("Done. Best val_loss:", best_valid_loss)

# Reload best final weights (optional, but nice before test evaluation)
model.load_state_dict(best_state)

# Plot curves
epochs = range(1, len(train_losses) + 1)
plt.figure(figsize=(7, 4))
plt.plot(epochs, train_losses, label="Train loss")
plt.plot(epochs, val_losses, label="Val loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("MLP Training vs Validation Loss (final run)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# The following code evaluates the final performance of the trained model on the unseen test dataset by performing inference and generating comprehensive diagnostic metrics. The `get_predictions` function ensures the model is in evaluation mode and disables gradient tracking to efficiently extract predicted probabilities and true labels. These outputs are subsequently utilized to calculate the overall accuracy and produce a detailed classification report, which provides a per-class breakdown of precision, recall, and F1-scores. To conclude the analysis, a confusion matrix is plotted to visualize specific patterns of misclassification, providing a clear representation of which fish species the model successfully distinguishes and which ones are frequently confused.

# %%
USE_REFERENCE_MODEL = True  # True = download/load our model, False = use local "mlp-model.pt"

LOCAL_CKPT_PATH = "mlp-model.pt"

# put your shared DRIVE FILE ID here (not folder id)
REFERENCE_FILE_ID = "1faYOcmizkvEZI1dWRMG5SXWuWUDrX2RR"
REFERENCE_LOCAL_PATH = "mlp-model-reference.pt"

ckpt_path = LOCAL_CKPT_PATH

if USE_REFERENCE_MODEL:
    if not os.path.exists(REFERENCE_LOCAL_PATH):
        gdown.download(id=REFERENCE_FILE_ID, output=REFERENCE_LOCAL_PATH, quiet=False)
    ckpt_path = REFERENCE_LOCAL_PATH

model = MLP(OUTPUT_DIM, dropout=0.5).to(device)
model.load_state_dict(torch.load(ckpt_path, map_location=device))
images, labels, probs = get_predictions(model, test_loader, device)

# 2) Convert tensors to NumPy arrays for use with scikit-learn
# labels: true class indices
# probs:  predicted probabilities for each class
y_true = labels.numpy()
y_pred = probs.argmax(dim=1).numpy()  # predicted class = argmax over probabilities

# 3) Compute metrics
# - confusion matrix counts how many samples of each true class were predicted as each class
# - accuracy is the overall fraction of correct predictions
# - classification report includes precision/recall/F1 per class
cm = confusion_matrix(y_true, y_pred)
print("Accuracy:", accuracy_score(y_true, y_pred))
print(
    "\nClassification report:\n",
    classification_report(y_true, y_pred, target_names=train_full_pre.classes)
)

# 4) Plot the confusion matrix
# display_labels uses the class names from the dataset
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=train_full_pre.classes)
plt.figure(figsize=(10, 10))
disp.plot(cmap="Blues", values_format="d", xticks_rotation=45)  # values_format="d" shows integer counts
plt.title("Confusion Matrix (Test)")
plt.show()

# %% [markdown]
# # LeNet5

# %%
# LeNet adattata al tuo caso: input RGB [B,3,224,224] e output = num classi
# Funziona con i tuoi train_loader/val_loader/test_loader e con le funzioni train/evaluate (che si aspettano: logits, features)

class LeNet(nn.Module):
    def __init__(self, output_dim):
        super().__init__()

        # RGB invece di grayscale
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=5)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)

        # porta qualsiasi size finale a 4x4 così la parte fully-connected resta "LeNet-like"
        self.adapt_pool = nn.AdaptiveAvgPool2d((4, 4))

        self.fc_1 = nn.Linear(16 * 4 * 4, 120)
        self.fc_2 = nn.Linear(120, 84)
        self.fc_3 = nn.Linear(84, output_dim)

    def forward(self, x):
        # x: [B, 3, H, W] (nel tuo notebook H=W=224)
        x = F.relu(F.max_pool2d(self.conv1(x), kernel_size=2))
        x = F.relu(F.max_pool2d(self.conv2(x), kernel_size=2))

        x = self.adapt_pool(x)            # -> [B,16,4,4]
        x = x.flatten(1)                  # -> [B,256]
        h = x                             # features

        x = F.relu(self.fc_1(x))
        x = F.relu(self.fc_2(x))
        logits = self.fc_3(x)             # -> [B, output_dim]

        return logits, h

# uso
OUTPUT_DIM = len(train_full_pre.classes)
model = LeNet(OUTPUT_DIM).to(device)

# sanity check rapido
xb, yb = next(iter(train_loader))
xb, yb = xb.to(device), yb.to(device)
logits, feats = model(xb)
print("xb:", xb.shape, "logits:", logits.shape, "feats:", feats.shape)
print(f'The model has {count_parameters(model):,} trainable parameters')

# %%
optimizer = optim.Adam(model.parameters())
criterion = nn.CrossEntropyLoss()
model = model.to(device)
criterion = criterion.to(device)

# %%
import itertools
import copy

def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# ---- GRID SEARCH SPACE (LeNet) ----
LR_LIST = [1e-3, 3e-4, 1e-4]
WD_LIST = [0.0, 1e-4, 1e-3]

EPOCHS_PER_TRIAL = 3
all_cfgs = list(itertools.product(LR_LIST, WD_LIST))
print("Num trials:", len(all_cfgs))

best = {
    "val_loss": float("inf"),
    "val_acc": 0.0,
    "cfg": None,
    "state_dict": None,
}

results = []

for trial_id, (lr, wd) in enumerate(all_cfgs, start=1):
    cfg = {"lr": lr, "weight_decay": wd}

    # Use a fixed seed for fair comparisons across configs
    set_all_seeds(SEED)

    model = LeNet(OUTPUT_DIM).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    criterion = nn.CrossEntropyLoss().to(device)

    best_trial_loss = float("inf")
    best_trial_acc = 0.0
    best_trial_state = None

    for epoch in range(EPOCHS_PER_TRIAL):
        train_loss, train_acc = train(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        if val_loss < best_trial_loss:
            best_trial_loss = val_loss
            best_trial_acc = val_acc
            best_trial_state = copy.deepcopy(model.state_dict())

    results.append((best_trial_loss, best_trial_acc, cfg))
    print(f"[{trial_id:02}/{len(all_cfgs)}] cfg={cfg} -> best_val_loss={best_trial_loss:.4f} best_val_acc={best_trial_acc*100:.2f}%")

    if best_trial_loss < best["val_loss"]:
        best["val_loss"] = best_trial_loss
        best["val_acc"] = best_trial_acc
        best["cfg"] = cfg
        best["state_dict"] = best_trial_state

    # optional: free VRAM between trials
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

print("\nBEST CFG:", best["cfg"], "| val_loss:", best["val_loss"], "| val_acc:", best["val_acc"])

# top-5
results_sorted = sorted(results, key=lambda x: x[0])
print("\nTop-5 by val_loss:")
for i, (vl, va, cfg) in enumerate(results_sorted[:5], start=1):
    print(f"{i}) val_loss={vl:.4f} val_acc={va*100:.2f}% cfg={cfg}")

# prepare model/optimizer/criterion with best config
model = LeNet(OUTPUT_DIM).to(device)
model.load_state_dict(best["state_dict"])
optimizer = optim.Adam(model.parameters(), lr=best["cfg"]["lr"], weight_decay=best["cfg"]["weight_decay"])
criterion = nn.CrossEntropyLoss().to(device)

torch.save({"cfg": best["cfg"], "state_dict": best["state_dict"]}, "lenet-grid-best.pt")
print("\nReady: model/optimizer/criterion set with BEST CFG (LeNet).")

# %%
# 1) Load the best model found by the LeNet grid search
ckpt = torch.load("lenet-grid-best.pt", map_location=device)
best_cfg = ckpt["cfg"]
print("Loaded best cfg (LeNet):", best_cfg)

# 2) Recreate LeNet + load the best weights
model = LeNet(OUTPUT_DIM).to(device)
model.load_state_dict(ckpt["state_dict"])

# 3) Recreate the optimizer consistent with the best config
optimizer = optim.Adam(
    model.parameters(),
    lr=best_cfg["lr"],
    weight_decay=best_cfg["weight_decay"]
)
criterion = nn.CrossEntropyLoss().to(device)

# 4) (Recommended) compute the starting validation loss/accuracy
best_valid_loss, best_valid_acc = evaluate(model, val_loader, criterion, device)
print(f"Start val_loss={best_valid_loss:.4f} val_acc={best_valid_acc*100:.2f}%")

EPOCHS = 20

for epoch in trange(EPOCHS):
    start_time = time.monotonic()

    train_loss, train_acc = train(model, train_loader, optimizer, criterion, device)
    valid_loss, valid_acc = evaluate(model, val_loader, criterion, device)

    # Save the best checkpoint on validation loss during these 10 epochs
    if valid_loss < best_valid_loss:
        best_valid_loss = valid_loss
        torch.save(model.state_dict(), "lenet-model.pt")

    end_time = time.monotonic()
    epoch_mins, epoch_secs = epoch_time(start_time, end_time)

    print(f"Epoch: {epoch+1:02} | Time: {epoch_mins}m {epoch_secs}s")
    print(f"\tTrain Loss: {train_loss:.3f} | Train Acc: {train_acc*100:.2f}%")
    print(f"\t Val. Loss: {valid_loss:.3f} |  Val. Acc: {valid_acc*100:.2f}%")

print("Done. Best val_loss during these 10 epochs:", best_valid_loss)

# %%
# 1) prendi predizioni (scegli test_loader o val_loader)
images, labels, probs = get_predictions(model, test_loader, device)

# 2) converti in numpy
y_true = labels.numpy()
y_pred = probs.argmax(dim=1).numpy()

# 3) confusion matrix
cm = confusion_matrix(y_true, y_pred)
print("Accuracy:", accuracy_score(y_true, y_pred))
print("\nClassification report:\n", classification_report(y_true, y_pred, target_names=train_full_pre.classes))

# 4) plot confusion matrix (normalizzata opzionale)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=train_full_pre.classes)
plt.figure(figsize=(12, 12))
disp.plot(cmap="Blues", values_format="d", xticks_rotation=45)
plt.title("Confusion Matrix (Test)")
plt.show()

# %% [markdown]
# # VGG

# %%
# MINI VGG
# Number of classes (labels) inferred from the dataset
OUTPUT_DIM = len(train_full_pre.classes)
print("OUTPUT_DIM:", OUTPUT_DIM, "| classes:", train_full_pre.classes)

# ---------------------------------------
# Mini-VGG with SAME constructor signature
# ---------------------------------------
# Compatible with: VGG(name, output_dim, batch_norm=False, dropout=0.5)

# Keep the same dict name + keys so "name" works exactly like before
VGG_CFGS = {
    # Much smaller than standard VGG:
    # - fewer channels
    # - fewer conv layers per stage
    "vgg11": [32, "M", 64, "M", 128, 128, "M", 256, 256, "M", 256, 256, "M"],
    "vgg13": [32, 32, "M", 64, 64, "M", 128, 128, "M", 256, 256, "M", 256, 256, "M"],
    "vgg16": [32, 32, "M", 64, 64, "M", 128, 128, 128, "M", 256, 256, 256, "M", 256, 256, 256, "M"],
    "vgg19": [32, 32, "M", 64, 64, "M", 128, 128, 128, 128, "M", 256, 256, 256, 256, "M", 256, 256, 256, 256, "M"],
}

def make_vgg_features(cfg, batch_norm: bool = False) -> nn.Sequential:
    layers = []
    in_channels = 3

    for v in cfg:
        if v == "M":
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        else:
            conv = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            if batch_norm:
                layers += [conv, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
            else:
                layers += [conv, nn.ReLU(inplace=True)]
            in_channels = v

    return nn.Sequential(*layers)

class VGG(nn.Module):
    """
    Mini-VGG drop-in replacement:
    - SAME constructor args as your old VGG:
        VGG(name, output_dim, batch_norm=False, dropout=0.5)
    - SAME forward contract:
        returns (logits, features)
    """
    def __init__(self, name: str, output_dim: int, batch_norm: bool = False, dropout: float = 0.5):
        super().__init__()

        name = name.lower()
        if name not in VGG_CFGS:
            raise ValueError(f"Unknown VGG variant '{name}'. Choose from: {list(VGG_CFGS.keys())}")

        self.features = make_vgg_features(VGG_CFGS[name], batch_norm=batch_norm)

        # Use 1x1 pooling to shrink the head and save memory
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Infer final channel count from the config (last int)
        last_channels = [v for v in VGG_CFGS[name] if isinstance(v, int)][-1]
        in_dim = last_channels * 1 * 1

        # Small classifier (much lighter than 4096-4096)
        hidden_dim = 256
        self.classifier = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)

        # Feature representation (consistent with your pipeline)
        h = torch.flatten(x, 1)  # [B, last_channels]

        logits = self.classifier(h)  # [B, output_dim]
        return logits, h

# ----------------------------
# Instantiate (same as before)
# ----------------------------
VGG_NAME = "vgg11"      # "vgg11" | "vgg13" | "vgg16" | "vgg19"
USE_BN = False
DROPOUT = 0.5

model = VGG(VGG_NAME, OUTPUT_DIM, batch_norm=USE_BN, dropout=DROPOUT).to(device)

# Sanity check (same style)
x, y = next(iter(train_loader))
x, y = x.to(device), y.to(device)
logits, features = model(x)

print("x:", x.shape, x.dtype)
print("logits:", logits.shape)
print("features:", features.shape)
print("y:", y.shape, y.dtype)
print("pred (first 10):", logits.argmax(dim=1)[:10].detach().cpu().tolist())
print("true (first 10):", y[:10].detach().cpu().tolist())

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f'The model has {count_parameters(model):,} trainable parameters')


# %%

# ---------------------------------------
# Train/eval a single hyperparameter trial
# ---------------------------------------
def run_one_cfg(cfg, max_epochs, patience, seed):
    """
    Train one configuration with early stopping (based on validation loss).

    Args:
        cfg (dict): Hyperparameters for this trial:
            - "lr" (float): learning rate
            - "weight_decay" (float): weight decay (L2 regularization)
            - "dropout" (float): dropout probability in the classifier
            - "vgg_name" (str): VGG variant (e.g., "vgg11", "vgg13", "vgg16", "vgg19")
            - "batch_norm" (bool): whether to use BatchNorm in VGG blocks
        max_epochs (int): Maximum number of epochs to train.
        patience (int): Early stopping patience:
            stop if val_loss does not improve for 'patience' consecutive epochs.
        seed (int): Seed used to make this run as repeatable as possible.

    Returns:
        best_val_loss (float): Best validation loss reached during training.
        best_state (dict): Model state_dict corresponding to best_val_loss.
    """
    # Make the run as reproducible as possible
    set_all_seeds(seed)

    # Build model + optimizer + loss for this specific config
    model = VGG(
        name=cfg["vgg_name"],
        output_dim=OUTPUT_DIM,
        batch_norm=cfg["batch_norm"],
        dropout=cfg["dropout"],
    ).to(device)

    # AdamW is typically preferred when using weight_decay (decoupled weight decay)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"]
    )

    # Cross-entropy for multi-class classification
    criterion = nn.CrossEntropyLoss().to(device)

    # Track the best validation loss and checkpoint for this trial
    best_val_loss = float("inf")
    best_state = None
    bad = 0  # number of consecutive "non-improving" epochs

    # Train loop (with early stopping)
    for epoch in range(max_epochs):
        # One training epoch
        train_loss, train_acc = train(model, train_loader, optimizer, criterion, device)

        # Evaluate on validation set
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        # Keep best model according to validation loss (the objective to minimize)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                # Stop early if we have not improved for 'patience' epochs
                break

    # Clean cache
    if optimizer is not None:
        del optimizer
    if criterion is not None:
        del criterion
    if model is not None:
        del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return best_val_loss, best_state

# ------------------------
# Time budget (1000 minutes)
# ------------------------
TIME_BUDGET_SEC = 1000 * 60
t0 = time.time()

# ---------------------------------------------------------
# Hyperparameter candidates (discrete sets we sample from)
# ---------------------------------------------------------
# Learning rate: best searched on a log scale (orders of magnitude)
LR_CANDIDATES = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5]

# Weight decay: also log-ish scale (including 0)
WD_CANDIDATES = [0.0, 1e-6, 1e-5, 1e-4, 1e-3]

# Dropout values to try (now used in VGG classifier)
DROPOUT_CANDIDATES = [0.0, 0.1, 0.3, 0.5]

# VGG variants to try (you can restrict to only "vgg16" if you prefer)
VGG_NAME_CANDIDATES = ["vgg11"] # ["vgg13", "vgg16", "vgg19"]

# BatchNorm toggle
BN_CANDIDATES = [False, True]

def sample_cfg(rng):
    """
    Randomly sample one hyperparameter configuration.
    Note: sampling is with replacement, so duplicates are possible.
    """
    return {
        "lr": float(rng.choice(LR_CANDIDATES)),
        "weight_decay": float(rng.choice(WD_CANDIDATES)),
        "dropout": float(rng.choice(DROPOUT_CANDIDATES)),
        "vgg_name": str(rng.choice(VGG_NAME_CANDIDATES)),
        "batch_norm": bool(rng.choice(BN_CANDIDATES)),
    }

# ---------------------------------------------------------
# Successive halving setup (2-stage search within 45 minutes)
# ---------------------------------------------------------
# Stage 1: quick screening with tiny training budget per config
SEED_STAGE1 = 1234
N_TRIALS_STAGE1 = 24      # number of random configs to test
EPOCHS_STAGE1 = 2         # very small training budget
PATIENCE_STAGE1 = 1       # stop quickly if not improving

# Stage 2: take best configs from stage 1 and train longer
SEED_STAGE2 = 1234
TOPK = 6                  # number of survivors from stage 1
EPOCHS_STAGE2 = 15        # larger training budget
PATIENCE_STAGE2 = 3       # more realistic early stopping

# RNG used for sampling configs (fixed seed -> repeatable sampling)
rng = np.random.default_rng(1234)

# --------------------------
# Stage 1: cheap screening
# --------------------------
stage1 = []  # list of tuples: (val_loss, cfg)

print(f"Stage1: {N_TRIALS_STAGE1} trials x {EPOCHS_STAGE1} epochs (max).")

for i in range(1, N_TRIALS_STAGE1 + 1):
    # Stop if we exceeded the global time budget
    if time.time() - t0 > TIME_BUDGET_SEC:
        print("Time budget reached during Stage1.")
        break

    # Sample a random configuration and evaluate it quickly
    cfg = sample_cfg(rng)
    val_loss, _ = run_one_cfg(
        cfg,
        max_epochs=EPOCHS_STAGE1,
        patience=PATIENCE_STAGE1,
        seed=SEED_STAGE1
    )

    stage1.append((val_loss, cfg))
    print(f"[S1 {i:02}/{N_TRIALS_STAGE1}] val_loss={val_loss:.4f} cfg={cfg}")

# Sort configs by validation loss (ascending = better)
stage1_sorted = sorted(stage1, key=lambda x: x[0])

# Keep the best TOPK configurations to refine in stage 2
survivors = [cfg for (_, cfg) in stage1_sorted[:min(TOPK, len(stage1_sorted))]]

print("\nStage1 top configs:")
for j, (vl, cfg) in enumerate(stage1_sorted[:min(TOPK, len(stage1_sorted))], start=1):
    print(f"{j}) val_loss={vl:.4f} cfg={cfg}")

# ------------------------------
# Stage 2: confirm best configs
# ------------------------------
best = {"val_loss": float("inf"), "cfg": None, "state_dict": None}

print(f"\nStage2: {len(survivors)} configs x {EPOCHS_STAGE2} epochs (max) with early stopping.")

for k, cfg in enumerate(survivors, start=1):
    # Stop if we exceeded the global time budget
    if time.time() - t0 > TIME_BUDGET_SEC:
        print("Time budget reached during Stage2.")
        break

    # Train longer and keep best checkpoint per config
    val_loss, state = run_one_cfg(
        cfg,
        max_epochs=EPOCHS_STAGE2,
        patience=PATIENCE_STAGE2,
        seed=SEED_STAGE2
    )

    print(f"[S2 {k:02}/{len(survivors)}] val_loss={val_loss:.4f} cfg={cfg}")

    # Update the global best configuration by validation loss
    if val_loss < best["val_loss"]:
        best["val_loss"] = val_loss
        best["cfg"] = cfg
        best["state_dict"] = state

print("\nBEST CFG (min val_loss):", best["cfg"], "| val_loss:", best["val_loss"])

# ------------------------------------------------------
# Recreate model/optimizer/criterion using the best config
# ------------------------------------------------------
model = VGG(
    name=best["cfg"]["vgg_name"],
    output_dim=OUTPUT_DIM,
    batch_norm=best["cfg"]["batch_norm"],
    dropout=best["cfg"]["dropout"],
).to(device)
model.load_state_dict(best["state_dict"])

optimizer = optim.AdamW(
    model.parameters(),
    lr=best["cfg"]["lr"],
    weight_decay=best["cfg"]["weight_decay"]
)

criterion = nn.CrossEntropyLoss().to(device)

# Save the best configuration + weights (so you can reload later)
torch.save(
    {"cfg": best["cfg"], "state_dict": best["state_dict"]},
    "vgg-grid-best.pt"
)

print("\nReady: model/optimizer/criterion set with BEST CFG.")
print("Total search time (min):", (time.time() - t0) / 60)


# %%
USE_REFERENCE_GRID = True  # True = download shared vgg-grid-best.pt, False = use local file

LOCAL_GRID_PATH = "vgg-grid-best.pt"

# must be the *file id* of vgg-grid-best.pt (NOT the folder id, NOT the full URL)
REFERENCE_GRID_FILE_ID = "1VzHxq_D7Vw28RQ4hB6Fch0-kmyLjqpKR"
REFERENCE_GRID_LOCAL_PATH = "vgg-grid-best-reference.pt"

grid_path = LOCAL_GRID_PATH

if USE_REFERENCE_GRID:
    if not os.path.exists(REFERENCE_GRID_LOCAL_PATH):
        gdown.download(id=REFERENCE_GRID_FILE_ID, output=REFERENCE_GRID_LOCAL_PATH, quiet=False)
    grid_path = REFERENCE_GRID_LOCAL_PATH

ckpt = torch.load(grid_path, map_location=device)
best_cfg = ckpt["cfg"]
print("Loaded best cfg:", best_cfg)

# (Optional) fix seed for the final training run (reproducibility)
set_all_seeds(1234)

# -------------------------------------------------------------------
# Re-initialize model FROM SCRATCH using best hyperparameters (VGG)
# -------------------------------------------------------------------
model = VGG(
    name=best_cfg["vgg_name"],
    output_dim=OUTPUT_DIM,
    batch_norm=best_cfg["batch_norm"],
    dropout=best_cfg["dropout"],
).to(device)

# Use the same optimizer family used during search (AdamW)
optimizer = optim.AdamW(
    model.parameters(),
    lr=best_cfg["lr"],
    weight_decay=best_cfg["weight_decay"],
)

criterion = nn.CrossEntropyLoss().to(device)

# Early stopping settings (bigger epoch budget + patience)
MAX_EPOCHS = 50
PATIENCE = 5

best_valid_loss = float("inf")
best_state = None
bad_epochs = 0

train_losses, val_losses = [], []
train_accs, val_accs = [], []

for epoch in trange(MAX_EPOCHS):
    start_time = time.monotonic()

    train_loss, train_acc = train(model, train_loader, optimizer, criterion, device)
    valid_loss, valid_acc = evaluate(model, val_loader, criterion, device)

    train_losses.append(train_loss)
    val_losses.append(valid_loss)
    train_accs.append(train_acc)
    val_accs.append(valid_acc)

    if valid_loss < best_valid_loss:
        best_valid_loss = valid_loss
        best_state = copy.deepcopy(model.state_dict())
        torch.save({"cfg": best_cfg, "state_dict": best_state}, "vgg-model2.pt") # save best FINAL model
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1} (no val_loss improvement for {PATIENCE} epochs).")
            break

    end_time = time.monotonic()
    epoch_mins, epoch_secs = epoch_time(start_time, end_time)

    print(f"Epoch: {epoch+1:02} | Time: {epoch_mins}m {epoch_secs}s")
    print(f"\tTrain Loss: {train_loss:.3f} | Train Acc: {train_acc*100:.2f}%")
    print(f"\t Val. Loss: {valid_loss:.3f} |  Val. Acc: {valid_acc*100:.2f}%")

print("Done. Best val_loss:", best_valid_loss)

# Reload best final weights (optional, but nice before test evaluation)
model.load_state_dict(best_state)

# Plot curves
epochs = range(1, len(train_losses) + 1)
plt.figure(figsize=(7, 4))
plt.plot(epochs, train_losses, label="Train loss")
plt.plot(epochs, val_losses, label="Val loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("VGG Training vs Validation Loss (final run)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# %%
USE_REFERENCE_MODEL = False  # True = download shared vgg-model.pt, False = use local file

LOCAL_CKPT_PATH = "vgg-model2.pt"

# must be the *file id* of vgg-model.pt (NOT folder id, NOT full URL)
REFERENCE_MODEL_FILE_ID = "1VjFc3jpaOBd07AP6kRd8Zek5Qhs3fzeh" 
REFERENCE_MODEL_LOCAL_PATH = "vgg-model-reference2.pt"

ckpt_path = LOCAL_CKPT_PATH

if USE_REFERENCE_MODEL:
    if not os.path.exists(REFERENCE_MODEL_LOCAL_PATH):
        gdown.download(id=REFERENCE_MODEL_FILE_ID, output=REFERENCE_MODEL_LOCAL_PATH, quiet=False)
    ckpt_path = REFERENCE_MODEL_LOCAL_PATH

ckpt = torch.load(ckpt_path, map_location=device)

best_cfg = ckpt["cfg"]
state_dict = ckpt["state_dict"]

OUTPUT_DIM = len(train_full_pre.classes)

model = VGG(
    name=best_cfg["vgg_name"],
    output_dim=OUTPUT_DIM,
    batch_norm=best_cfg["batch_norm"],
    dropout=best_cfg["dropout"],
).to(device)

model.load_state_dict(state_dict)
images, labels, probs = get_predictions(model, test_loader, device)

# 2) Convert tensors to NumPy arrays for use with scikit-learn
# labels: true class indices
# probs:  predicted probabilities for each class
y_true = labels.numpy()
y_pred = probs.argmax(dim=1).numpy()  # predicted class = argmax over probabilities

# 3) Compute metrics
# - confusion matrix counts how many samples of each true class were predicted as each class
# - accuracy is the overall fraction of correct predictions
# - classification report includes precision/recall/F1 per class
cm = confusion_matrix(y_true, y_pred)
print("Accuracy:", accuracy_score(y_true, y_pred))
print(
    "\nClassification report:\n",
    classification_report(y_true, y_pred, target_names=train_full_pre.classes)
)

# 4) Plot the confusion matrix
# display_labels uses the class names from the dataset
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=train_full_pre.classes
)

plt.figure(figsize=(12, 12))
disp.plot(cmap="Blues", values_format="d", xticks_rotation=45)
plt.title("Confusion Matrix (VGG – Test)")
plt.show()


# %%
# Class names from your dataset
classes = train_full_pre.classes

# Predicted class indices (torch tensor)
y_pred_t = probs.argmax(dim=1)          # [N]
y_true_t = labels                       # [N]

# Correct/incorrect mask (torch bool tensor)
corrects = y_pred_t.eq(y_true_t)

# Collect incorrect examples
incorrect_examples = []
for image, label, prob, correct in zip(images, labels, probs, corrects):
    if not bool(correct.item()):
        incorrect_examples.append((image, label, prob))

# Sort by model confidence on the (wrong) prediction
incorrect_examples.sort(
    key=lambda x: x[2].max().item(),
    reverse=True
)

def plot_most_incorrect(incorrect, classes, n_images=36):
    n_images = min(n_images, len(incorrect))
    if n_images == 0:
        print("No incorrect examples to plot.")
        return

    cols = int(np.ceil(np.sqrt(n_images)))
    rows = int(np.ceil(n_images / cols))

    fig = plt.figure(figsize=(4 * cols, 4 * rows))

    for i in range(n_images):
        ax = fig.add_subplot(rows, cols, i + 1)

        image, true_label, prob_vec = incorrect[i]

        # unnormalize for display (your test_loader images are normalized)
        if "unnormalize" in globals():
            image = unnormalize(image.unsqueeze(0)).squeeze(0).clamp(0, 1)
        else:
            image = image.clamp(0, 1)

        image = image.permute(1, 2, 0)  # CHW -> HWC

        true_label = int(true_label.item())
        true_prob = float(prob_vec[true_label].item())

        pred_prob, pred_label = prob_vec.max(dim=0)
        pred_label = int(pred_label.item())
        pred_prob = float(pred_prob.item())

        ax.imshow(image.cpu().numpy())
        ax.set_title(
            f"true: {classes[true_label]} ({true_prob:.3f})\n"
            f"pred: {classes[pred_label]} ({pred_prob:.3f})"
        )
        ax.axis("off")

    plt.tight_layout()
    plt.show()

plot_most_incorrect(incorrect_examples, classes, n_images=36)

# %%
outputs, labels = get_representations(model, train_loader)
output_pca_data = get_pca(outputs)
plot_representations(output_pca_data, labels, classes)

# %%
N_IMAGES = 5_000

output_tsne_data = get_tsne(outputs, n_images=N_IMAGES)
plot_representations(output_tsne_data, labels, classes, n_images=N_IMAGES)

# %%
def _minmax01(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x - x.min()
    return x / (x.max() + eps)

def _to_display_rgb(x: torch.Tensor) -> torch.Tensor:
    # x: [3,H,W] (your datasets are normalized)
    if "unnormalize" in globals():
        x = unnormalize(x.unsqueeze(0)).squeeze(0)
    return x.clamp(0, 1)

def plot_filtered_images(images, filters, n_filters=None):
    """
    images: list of tensors [3,H,W]
    filters: conv weight tensor [out_ch, in_ch, kH, kW]
    """
    images = torch.stack([img.cpu() for img in images], dim=0)          # [B,3,H,W]
    filters = filters.detach().cpu()

    if n_filters is not None:
        filters = filters[:n_filters]

    n_images = images.shape[0]
    n_filters = filters.shape[0]

    # Convolve: output [B, out_ch, H-kH+1, W-kW+1]
    filtered_images = F.conv2d(images, filters)

    fig = plt.figure(figsize=(4 * (n_filters + 1), 4 * n_images))

    for i in range(n_images):
        # Original image (RGB)
        orig = _to_display_rgb(images[i])
        ax = fig.add_subplot(n_images, n_filters + 1, i * (n_filters + 1) + 1)
        ax.imshow(orig.permute(1, 2, 0).numpy())
        ax.set_title("Original")
        ax.axis("off")

        # Filter responses (grayscale)
        for j in range(n_filters):
            fmap = filtered_images[i, j]          # [H',W']
            fmap = _minmax01(fmap)                # scale for display

            ax = fig.add_subplot(n_images, n_filters + 1, i * (n_filters + 1) + (j + 2))
            ax.imshow(fmap.numpy(), cmap="bone")
            ax.set_title(f"Filter {j+1}")
            ax.axis("off")

    plt.tight_layout()
    plt.show()

N_IMAGES = 5
N_FILTERS = 7

# Use YOUR existing dataset variable (defined earlier)
images = [test_ds[i][0] for i in range(N_IMAGES)]

# First conv layer filters from your VGG/Mini-VGG
filters = model.features[0].weight

plot_filtered_images(images, filters, n_filters=N_FILTERS)

# %%
def plot_filters(filters, n_filters=None):
    """
    filters: conv weight tensor [out_ch, in_ch, kH, kW]
    """
    w = filters.detach().cpu()

    if n_filters is not None:
        w = w[:n_filters]

    n = w.shape[0]
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))

    fig = plt.figure(figsize=(3 * cols, 3 * rows))

    for i in range(n):
        f = w[i]  # [in_ch, kH, kW]

        # If it's RGB-like (in_ch==3), show as color; otherwise show mean as grayscale
        if f.shape[0] >= 3:
            img = f[:3]  # [3,kH,kW]
            img = _minmax01(img)
            img = img.permute(1, 2, 0)  # -> [kH,kW,3]
            ax = fig.add_subplot(rows, cols, i + 1)
            ax.imshow(img.numpy())
        else:
            img = f.mean(dim=0)         # -> [kH,kW]
            img = _minmax01(img)
            ax = fig.add_subplot(rows, cols, i + 1)
            ax.imshow(img.numpy(), cmap="bone")

        ax.axis("off")

    plt.tight_layout()
    plt.show()

# Example with your existing variables:
filters = model.features[0].weight
plot_filters(filters, n_filters=36)

# %%
def _get_vgg_features(m):
    if hasattr(m, "features"):
        return m.features
    if hasattr(m, "backbone") and hasattr(m.backbone, "features"):
        return m.backbone.features
    raise ValueError("Expected a VGG-like model with .features or .backbone.features")

def _last_conv2d(seq):
    return next(layer for layer in reversed(list(seq.modules()))
                if isinstance(layer, torch.nn.Conv2d))

def _label(i):
    return classes[i] if ("classes" in globals() and 0 <= i < len(classes)) else str(i)

def gradcam_vgg(model, x, class_idx=None):
    feats = _get_vgg_features(model)
    target = _last_conv2d(feats)

    acts = None
    grads = None

    def fwd_hook(_, __, out):
        nonlocal acts
        acts = out

    def bwd_hook(_, __, grad_out):
        nonlocal grads
        grads = grad_out[0]

    h1 = target.register_forward_hook(fwd_hook)
    try:
        h2 = target.register_full_backward_hook(bwd_hook)
    except Exception:
        h2 = target.register_backward_hook(bwd_hook)

    model.eval()
    with torch.enable_grad():
        out = model(x)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        probs = logits.softmax(dim=1)

        pred = int(probs.argmax(dim=1).item())
        cls = pred if class_idx is None else int(class_idx)

        model.zero_grad(set_to_none=True)
        logits[:, cls].sum().backward()

        w = grads.mean(dim=(2, 3), keepdim=True)                 # [1,C,1,1]
        cam = (w * acts).sum(dim=1, keepdim=True).relu()         # [1,1,h,w]
        cam = F.interpolate(cam, x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

    h1.remove(); h2.remove()
    return cam.detach().cpu(), pred, probs[0].detach().cpu()

idx = torch.randint(0, X.size(0), (1,)).item()
X, y = next(iter(test_loader))
x0 = X[idx:idx+1].to(device)
y0 = int(y[idx].item())

cam, pred, probs = gradcam_vgg(model, x0, class_idx=None)  # class_idx=y0 to force 'true-class' CAM

# ---- plot original + CAM ----
assert "unnormalize" in globals(), "Expected unnormalize(x) to exist."
img = unnormalize(x0.detach().cpu())[0].clamp(0, 1).permute(1, 2, 0)

print(f"True: {_label(y0)} | Pred: {_label(pred)} | p={probs[pred]:.3f}")

plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1); plt.title("Input");   plt.imshow(img); plt.axis("off")
plt.subplot(1, 2, 2); plt.title("Grad-CAM"); plt.imshow(cam, cmap="jet"); plt.axis("off")
plt.tight_layout()
plt.show()

# %% [markdown]
# # VGG Pretrained

# %%
# --------------------------------------------
# Pretrained VGG (torchvision)
# --------------------------------------------

# Number of classes (labels) inferred from the dataset
OUTPUT_DIM = len(train_full_pre.classes)
print("OUTPUT_DIM:", OUTPUT_DIM, "| classes:", train_full_pre.classes)


def _load_vgg_torchvision(name: str, batch_norm: bool):
    name = name.lower()
    if name not in ["vgg11", "vgg13", "vgg16", "vgg19"]:
        raise ValueError(f"Unknown VGG variant '{name}'. Choose from: ['vgg11','vgg13','vgg16','vgg19']")

    fn_name = f"{name}_bn" if batch_norm else name
    fn = getattr(models, fn_name)

    try:
        weights_enum_name = f"{name.upper()}_BN_Weights" if batch_norm else f"{name.upper()}_Weights"
        weights_enum = getattr(models, weights_enum_name)
        backbone = fn(weights=weights_enum.DEFAULT)
    except Exception:
        backbone = fn(pretrained=True)

    return backbone

class VGG(nn.Module):
    def __init__(self, name: str, output_dim: int, batch_norm: bool = False, dropout: float = 0.5):
        super().__init__()

        self.backbone = _load_vgg_torchvision(name=name, batch_norm=batch_norm)

        in_features = self.backbone.classifier[-1].in_features
        self.backbone.classifier[-1] = nn.Linear(in_features, output_dim)

        for m in self.backbone.classifier.modules():
            if isinstance(m, nn.Dropout):
                m.p = dropout

    def forward(self, x):
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)

        h = torch.flatten(x, 1)
        logits = self.backbone.classifier(h)

        return logits, h

# ----------------------------
# Instantiate
# ----------------------------
VGG_NAME = "vgg11"   # "vgg11" | "vgg13" | "vgg16" | "vgg19"
USE_BN = True
DROPOUT = 0.5

model = VGG(VGG_NAME, OUTPUT_DIM, batch_norm=USE_BN, dropout=DROPOUT).to(device)

# Sanity check
x, y = next(iter(train_loader))
x, y = x.to(device), y.to(device)
logits, features = model(x)

print("x:", x.shape, x.dtype)
print("logits:", logits.shape)
print("features:", features.shape)
print("y:", y.shape, y.dtype)
print("pred (first 10):", logits.argmax(dim=1)[:10].detach().cpu().tolist())
print("true (first 10):", y[:10].detach().cpu().tolist())

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f'The model has {count_parameters(model):,} trainable parameters')


# %%
# ---------------------------------------
# Train/eval a single hyperparameter trial
# ---------------------------------------
def run_one_cfg(cfg, max_epochs, patience, seed):
    set_all_seeds(seed)

    model = VGG(
        name=cfg["vgg_name"],
        output_dim=OUTPUT_DIM,
        batch_norm=cfg["batch_norm"],
        dropout=cfg["dropout"],
    ).to(device)

    # Freeze features (pretrained transfer learning default)
    for p in model.backbone.features.parameters():
        p.requires_grad = False

    # Train only classifier
    for p in model.backbone.classifier.parameters():
        p.requires_grad = True

    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"]
    )

    criterion = nn.CrossEntropyLoss().to(device)

    best_val_loss = float("inf")
    best_state = None
    bad = 0

    for epoch in range(max_epochs):
        train_loss, train_acc = train(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if optimizer is not None:
        del optimizer
    if criterion is not None:
        del criterion
    if model is not None:
        del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return best_val_loss, best_state

# ------------------------
# Time budget (1000 minutes)
# ------------------------
TIME_BUDGET_SEC = 1000 * 60
t0 = time.time()

# ---------------------------------------------------------
# Hyperparameter candidates (discrete sets we sample from)
# ---------------------------------------------------------
LR_CANDIDATES = [3e-3, 1e-3, 3e-4, 1e-4, 3e-5]
WD_CANDIDATES = [0.0, 1e-6, 1e-5, 1e-4]
DROPOUT_CANDIDATES = [0.0, 0.1, 0.3, 0.5]

VGG_NAME_CANDIDATES = ["vgg11"]  # keep small
BN_CANDIDATES = [False, True]

def sample_cfg(rng):
    return {
        "lr": float(rng.choice(LR_CANDIDATES)),
        "weight_decay": float(rng.choice(WD_CANDIDATES)),
        "dropout": float(rng.choice(DROPOUT_CANDIDATES)),
        "vgg_name": str(rng.choice(VGG_NAME_CANDIDATES)),
        "batch_norm": bool(rng.choice(BN_CANDIDATES)),
    }

# ---------------------------------------------------------
# Successive halving setup
# ---------------------------------------------------------
SEED_STAGE1 = 1234
N_TRIALS_STAGE1 = 24
EPOCHS_STAGE1 = 2
PATIENCE_STAGE1 = 1

SEED_STAGE2 = 1234
TOPK = 4
EPOCHS_STAGE2 = 10
PATIENCE_STAGE2 = 3

rng = np.random.default_rng(1234)

# --------------------------
# Stage 1: cheap screening
# --------------------------
stage1 = []

print(f"Stage1: {N_TRIALS_STAGE1} trials x {EPOCHS_STAGE1} epochs (max).")

for i in range(1, N_TRIALS_STAGE1 + 1):
    if time.time() - t0 > TIME_BUDGET_SEC:
        print("Time budget reached during Stage1.")
        break

    cfg = sample_cfg(rng)
    val_loss, _ = run_one_cfg(
        cfg,
        max_epochs=EPOCHS_STAGE1,
        patience=PATIENCE_STAGE1,
        seed=SEED_STAGE1
    )

    stage1.append((val_loss, cfg))
    print(f"[S1 {i:02}/{N_TRIALS_STAGE1}] val_loss={val_loss:.4f} cfg={cfg}")

stage1_sorted = sorted(stage1, key=lambda x: x[0])
survivors = [cfg for (_, cfg) in stage1_sorted[:min(TOPK, len(stage1_sorted))]]

print("\nStage1 top configs:")
for j, (vl, cfg) in enumerate(stage1_sorted[:min(TOPK, len(stage1_sorted))], start=1):
    print(f"{j}) val_loss={vl:.4f} cfg={cfg}")

# ------------------------------
# Stage 2: confirm best configs
# ------------------------------
best = {"val_loss": float("inf"), "cfg": None, "state_dict": None}

print(f"\nStage2: {len(survivors)} configs x {EPOCHS_STAGE2} epochs (max) with early stopping.")

for k, cfg in enumerate(survivors, start=1):
    if time.time() - t0 > TIME_BUDGET_SEC:
        print("Time budget reached during Stage2.")
        break

    val_loss, state = run_one_cfg(
        cfg,
        max_epochs=EPOCHS_STAGE2,
        patience=PATIENCE_STAGE2,
        seed=SEED_STAGE2
    )

    print(f"[S2 {k:02}/{len(survivors)}] val_loss={val_loss:.4f} cfg={cfg}")

    if val_loss < best["val_loss"]:
        best["val_loss"] = val_loss
        best["cfg"] = cfg
        best["state_dict"] = state

print("\nBEST CFG (min val_loss):", best["cfg"], "| val_loss:", best["val_loss"])

# ------------------------------------------------------
# Recreate model/optimizer/criterion using the best config
# ------------------------------------------------------
model = VGG(
    name=best["cfg"]["vgg_name"],
    output_dim=OUTPUT_DIM,
    batch_norm=best["cfg"]["batch_norm"],
    dropout=best["cfg"]["dropout"],
).to(device)

model.load_state_dict(best["state_dict"])

for p in model.backbone.features.parameters():
    p.requires_grad = False
for p in model.backbone.classifier.parameters():
    p.requires_grad = True

optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=best["cfg"]["lr"],
    weight_decay=best["cfg"]["weight_decay"]
)

criterion = nn.CrossEntropyLoss().to(device)

torch.save(
    {"cfg": best["cfg"], "state_dict": best["state_dict"]},
    "vgg-pretrained-grid-best.pt"
)

print("\nReady: model/optimizer/criterion set with BEST CFG (pretrained).")
print("Total search time (min):", (time.time() - t0) / 60)


# %%
USE_REFERENCE_GRID = True  # True = download shared vgg-pretrained-grid-best.pt, False = use local file
LOCAL_GRID_PATH = "vgg-pretrained-grid-best.pt"

# file id of vgg-pretrained-grid-best.pt (not folder id, not full URL)
REFERENCE_GRID_FILE_ID = "1vk8_4iwCX6N7xojc7sVnp1Or_8bBhC2e"
REFERENCE_GRID_LOCAL_PATH = "vgg-pretrained-grid-best-reference.pt"

grid_path = LOCAL_GRID_PATH

if USE_REFERENCE_GRID:
    if not os.path.exists(REFERENCE_GRID_LOCAL_PATH):
        gdown.download(id=REFERENCE_GRID_FILE_ID, output=REFERENCE_GRID_LOCAL_PATH, quiet=False)
    grid_path = REFERENCE_GRID_LOCAL_PATH

ckpt = torch.load(grid_path, map_location=device)
best_cfg = ckpt["cfg"]
print("Loaded best cfg:", best_cfg)

# (Optional) fix seed for the final training run (reproducibility)
set_all_seeds(1234)


# -------------------------------------------------------------------
# Initialize pretrained model using best hyperparameters (VGG)
# -------------------------------------------------------------------
model = VGG(
    name=best_cfg["vgg_name"],
    output_dim=OUTPUT_DIM,
    batch_norm=best_cfg["batch_norm"],
    dropout=best_cfg["dropout"],
).to(device)

# Freeze features and train only classifier (same setup as search)
for p in model.backbone.features.parameters():
    p.requires_grad = False
for p in model.backbone.classifier.parameters():
    p.requires_grad = True

optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=best_cfg["lr"],
    weight_decay=best_cfg["weight_decay"],
)

criterion = nn.CrossEntropyLoss().to(device)

# Early stopping settings (bigger epoch budget + patience)
MAX_EPOCHS = 50
PATIENCE = 5

best_valid_loss = float("inf")
best_state = None
bad_epochs = 0

train_losses, val_losses = [], []
train_accs, val_accs = [], []

for epoch in trange(MAX_EPOCHS):
    start_time = time.monotonic()

    train_loss, train_acc = train(model, train_loader, optimizer, criterion, device)
    valid_loss, valid_acc = evaluate(model, val_loader, criterion, device)

    train_losses.append(train_loss)
    val_losses.append(valid_loss)
    train_accs.append(train_acc)
    val_accs.append(valid_acc)

    if valid_loss < best_valid_loss:
        best_valid_loss = valid_loss
        best_state = copy.deepcopy(model.state_dict())
        torch.save({"cfg": best_cfg, "state_dict": best_state}, "vgg-pretrained-model.pt")  # save best FINAL model
        bad_epochs = 0
    else:
        bad_epochs += 1
        if bad_epochs >= PATIENCE:
            print(f"Early stopping at epoch {epoch+1} (no val_loss improvement for {PATIENCE} epochs).")
            break

    end_time = time.monotonic()
    epoch_mins, epoch_secs = epoch_time(start_time, end_time)

    print(f"Epoch: {epoch+1:02} | Time: {epoch_mins}m {epoch_secs}s")
    print(f"\tTrain Loss: {train_loss:.3f} | Train Acc: {train_acc*100:.2f}%")
    print(f"\t Val. Loss: {valid_loss:.3f} |  Val. Acc: {valid_acc*100:.2f}%")

print("Done. Best val_loss:", best_valid_loss)

# Reload best final weights (optional, but nice before test evaluation)
model.load_state_dict(best_state)

# Plot curves
epochs = range(1, len(train_losses) + 1)
plt.figure(figsize=(7, 4))
plt.plot(epochs, train_losses, label="Train loss")
plt.plot(epochs, val_losses, label="Val loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Pretrained VGG Training vs Validation Loss (final run)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# %%
USE_REFERENCE_MODEL = True  # True = download from Drive, False = use local file

LOCAL_CKPT_PATH = "vgg-pretrained-model.pt"

# Drive FILE id for vgg-pretrained-model.pt (not folder id, not full URL)
REFERENCE_MODEL_FILE_ID = "1emX1jcpWbkbeR1fTatGL57-Tz7QlH695"
REFERENCE_MODEL_LOCAL_PATH = "vgg-pretrained-model-reference.pt"

ckpt_path = LOCAL_CKPT_PATH

if USE_REFERENCE_MODEL:
    if not os.path.exists(REFERENCE_MODEL_LOCAL_PATH):
        gdown.download(id=REFERENCE_MODEL_FILE_ID, output=REFERENCE_MODEL_LOCAL_PATH, quiet=False)
    ckpt_path = REFERENCE_MODEL_LOCAL_PATH

ckpt = torch.load(ckpt_path, map_location=device)
best_cfg = ckpt["cfg"]

OUTPUT_DIM = len(train_full_pre.classes)

# rebuild the correct pretrained VGG from cfg (no guessing)
model = VGG(
    name=best_cfg["vgg_name"],
    output_dim=OUTPUT_DIM,
    batch_norm=best_cfg["batch_norm"],
    dropout=best_cfg["dropout"],
).to(device)

# (optional but consistent with your pretrained setup)
for p in model.backbone.features.parameters():
    p.requires_grad = False
for p in model.backbone.classifier.parameters():
    p.requires_grad = True

model.load_state_dict(ckpt["state_dict"])
images, labels, probs = get_predictions(model, test_loader, device)

# 2) Convert tensors to NumPy arrays for use with scikit-learn
y_true = labels.numpy()
y_pred = probs.argmax(dim=1).numpy()

# 3) Compute metrics
cm = confusion_matrix(y_true, y_pred)
print("Accuracy:", accuracy_score(y_true, y_pred))
print(
    "\nClassification report:\n",
    classification_report(y_true, y_pred, target_names=train_full_pre.classes)
)

# 4) Plot the confusion matrix
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=train_full_pre.classes
)

plt.figure(figsize=(12, 12))
disp.plot(cmap="Blues", values_format="d", xticks_rotation=45)
plt.title("Confusion Matrix (Pretrained VGG – Test)")
plt.show()


# %%
# Class names from your dataset
classes = train_full_pre.classes

# Predicted class indices (torch tensor)
y_pred_t = probs.argmax(dim=1)          # [N]
y_true_t = labels                       # [N]

# Correct/incorrect mask (torch bool tensor)
corrects = y_pred_t.eq(y_true_t)

# Collect incorrect examples
incorrect_examples = []
for image, label, prob, correct in zip(images, labels, probs, corrects):
    if not bool(correct.item()):
        incorrect_examples.append((image, label, prob))

# Sort by model confidence on the (wrong) prediction
incorrect_examples.sort(
    key=lambda x: x[2].max().item(),
    reverse=True
)

def plot_most_incorrect(incorrect, classes, n_images=36):
    n_images = min(n_images, len(incorrect))
    if n_images == 0:
        print("No incorrect examples to plot.")
        return

    cols = int(np.ceil(np.sqrt(n_images)))
    rows = int(np.ceil(n_images / cols))

    fig = plt.figure(figsize=(4 * cols, 4 * rows))

    for i in range(n_images):
        ax = fig.add_subplot(rows, cols, i + 1)

        image, true_label, prob_vec = incorrect[i]

        # unnormalize for display (your test_loader images are normalized)
        if "unnormalize" in globals():
            image = unnormalize(image.unsqueeze(0)).squeeze(0).clamp(0, 1)
        else:
            image = image.clamp(0, 1)

        image = image.permute(1, 2, 0)  # CHW -> HWC

        true_label = int(true_label.item())
        true_prob = float(prob_vec[true_label].item())

        pred_prob, pred_label = prob_vec.max(dim=0)
        pred_label = int(pred_label.item())
        pred_prob = float(pred_prob.item())

        ax.imshow(image.cpu().numpy())
        ax.set_title(
            f"true: {classes[true_label]} ({true_prob:.3f})\n"
            f"pred: {classes[pred_label]} ({pred_prob:.3f})"
        )
        ax.axis("off")

    plt.tight_layout()
    plt.show()

plot_most_incorrect(incorrect_examples, classes, n_images=36)

# %%
outputs, labels = get_representations(model, train_loader)
output_pca_data = get_pca(outputs)
plot_representations(output_pca_data, labels, classes)

# %%
N_IMAGES = 5_000

output_tsne_data = get_tsne(outputs, n_images=N_IMAGES)
plot_representations(output_tsne_data, labels, classes, n_images=N_IMAGES)

# %%
def _minmax01(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x - x.min()
    return x / (x.max() + eps)

def _to_display_rgb(x: torch.Tensor) -> torch.Tensor:
    # x: [3,H,W] (your datasets are normalized)
    if "unnormalize" in globals():
        x = unnormalize(x.unsqueeze(0)).squeeze(0)
    return x.clamp(0, 1)

def plot_filtered_images(images, filters, n_filters=None):
    """
    images: list of tensors [3,H,W]
    filters: conv weight tensor [out_ch, in_ch, kH, kW]
    """
    images = torch.stack([img.cpu() for img in images], dim=0)          # [B,3,H,W]
    filters = filters.detach().cpu()

    if n_filters is not None:
        filters = filters[:n_filters]

    n_images = images.shape[0]
    n_filters = filters.shape[0]

    # Convolve: output [B, out_ch, H-kH+1, W-kW+1]
    filtered_images = F.conv2d(images, filters)

    fig = plt.figure(figsize=(4 * (n_filters + 1), 4 * n_images))

    for i in range(n_images):
        # Original image (RGB)
        orig = _to_display_rgb(images[i])
        ax = fig.add_subplot(n_images, n_filters + 1, i * (n_filters + 1) + 1)
        ax.imshow(orig.permute(1, 2, 0).numpy())
        ax.set_title("Original")
        ax.axis("off")

        # Filter responses (grayscale)
        for j in range(n_filters):
            fmap = filtered_images[i, j]          # [H',W']
            fmap = _minmax01(fmap)                # scale for display

            ax = fig.add_subplot(n_images, n_filters + 1, i * (n_filters + 1) + (j + 2))
            ax.imshow(fmap.numpy(), cmap="bone")
            ax.set_title(f"Filter {j+1}")
            ax.axis("off")

    plt.tight_layout()
    plt.show()

N_IMAGES = 5
N_FILTERS = 7

# Use YOUR existing dataset variable (defined earlier)
images = [test_ds[i][0] for i in range(N_IMAGES)]

# First conv layer filters from your VGG/Mini-VGG
filters = model.backbone.features[0].weight

plot_filtered_images(images, filters, n_filters=N_FILTERS)

# %%
def plot_filters(filters, n_filters=None):
    """
    filters: conv weight tensor [out_ch, in_ch, kH, kW]
    """
    w = filters.detach().cpu()

    if n_filters is not None:
        w = w[:n_filters]

    n = w.shape[0]
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))

    fig = plt.figure(figsize=(3 * cols, 3 * rows))

    for i in range(n):
        f = w[i]  # [in_ch, kH, kW]

        # If it's RGB-like (in_ch==3), show as color; otherwise show mean as grayscale
        if f.shape[0] >= 3:
            img = f[:3]  # [3,kH,kW]
            img = _minmax01(img)
            img = img.permute(1, 2, 0)  # -> [kH,kW,3]
            ax = fig.add_subplot(rows, cols, i + 1)
            ax.imshow(img.numpy())
        else:
            img = f.mean(dim=0)         # -> [kH,kW]
            img = _minmax01(img)
            ax = fig.add_subplot(rows, cols, i + 1)
            ax.imshow(img.numpy(), cmap="bone")

        ax.axis("off")

    plt.tight_layout()
    plt.show()

# Example with your existing variables:
filters = model.backbone.features[0].weight
plot_filters(filters, n_filters=36)


