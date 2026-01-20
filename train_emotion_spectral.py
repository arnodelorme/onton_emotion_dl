"""EEG Emotion Classification with Spectral Features
====================================================

Binary classification (positive vs negative emotions) using Welch PSD features.
"""

from pathlib import Path

import mne
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import welch
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Dataset

from braindecode.preprocessing import Preprocessor, preprocess
from eegdash.dataset import DS003004

# Constants
N_CHANNELS = 12
N_CLASSES = 2  # Binary: positive vs negative
SFREQ = 100  # Target sampling rate
N_FREQS = 50  # 1-50 Hz with 1 Hz resolution

# 12 common channels
CHANNELS = [
    "B17", "E18", "C9", "H13", "F26", "D2", "C32",
    "F7", "B3", "F29", "H11", "B6"
]

# Emotion categories
# Negative: anger, fear, frustration, jealousy, disgust, sad, grief
# Positive: excite, joy, happy, content, relief, love, compassion, awe
NEGATIVE_EMOTIONS = ["anger", "fear", "frustration", "jealousy", "disgust", "sad", "grief"]
POSITIVE_EMOTIONS = ["excite", "joy", "happy", "content", "relief", "love", "compassion", "awe"]
ALL_EMOTIONS = NEGATIVE_EMOTIONS + POSITIVE_EMOTIONS

# Subjects to exclude (corrupted/truncated data)
EXCLUDED_SUBJECTS = ["sub-24"]


class SpectralDataset(Dataset):
    """PyTorch dataset for spectral features."""

    def __init__(self, features, labels):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


class SpectralClassifier(nn.Module):
    """Simple classifier for spectral features (N_FREQS x N_CHANNELS)."""

    def __init__(self, n_freqs=N_FREQS, n_channels=N_CHANNELS, n_classes=N_CLASSES):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(n_freqs * n_channels, 128)
        self.dropout1 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 64)
        self.dropout2 = nn.Dropout(0.5)
        self.fc3 = nn.Linear(64, n_classes)

    def forward(self, x):
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        return self.fc3(x)


def compute_welch_psd(data, sfreq, n_freqs=N_FREQS):
    """Compute Welch PSD with 1 Hz resolution.

    Parameters
    ----------
    data : array (n_channels, n_samples)
    sfreq : float
    n_freqs : int
        Number of frequency bins (1 to n_freqs Hz)

    Returns
    -------
    log_psd : array (n_freqs, n_channels)
        Log power spectral density
    """
    n_channels = data.shape[0]
    nperseg = int(sfreq)  # 1 second windows for 1 Hz resolution

    psd_all = []
    for ch in range(n_channels):
        freqs, psd = welch(data[ch], fs=sfreq, nperseg=nperseg)
        # Select frequencies 1-50 Hz (indices 1 to n_freqs+1)
        freq_mask = (freqs >= 1) & (freqs <= n_freqs)
        psd_selected = psd[freq_mask][:n_freqs]
        psd_all.append(psd_selected)

    psd_array = np.array(psd_all).T  # (n_freqs, n_channels)
    log_psd = np.log10(psd_array + 1e-10)  # Log transform
    return log_psd


def get_emotion_intervals(events_path):
    """Get emotion intervals from events file.

    Returns list of (onset, duration, emotion, label) tuples.
    """
    events_df = pd.read_csv(events_path, sep="\t")
    emotion_events = events_df[events_df["value"].isin(ALL_EMOTIONS)].sort_values("onset")

    intervals = []
    onsets = emotion_events["onset"].values
    emotions = emotion_events["value"].values

    for i, (onset, emotion) in enumerate(zip(onsets, emotions)):
        # Duration is time until next emotion (or use max 240s)
        if i < len(onsets) - 1:
            duration = min(onsets[i + 1] - onset, 240)
        else:
            duration = 240  # Last emotion: use 4 minutes

        # Skip first second (transition), use rest of interval
        onset_adjusted = onset + 1.0
        duration_adjusted = duration - 1.0

        if duration_adjusted < 10:  # Need at least 10 seconds
            continue

        # Assign binary label
        label = 1 if emotion in POSITIVE_EMOTIONS else 0
        intervals.append((onset_adjusted, duration_adjusted, emotion, label))

    return intervals


def add_emotion_events(ds):
    """Check if dataset is valid and return events path."""
    bids_path = Path(ds.bidspath)

    # Check for excluded subjects
    for excl in EXCLUDED_SUBJECTS:
        if excl in str(bids_path):
            print(f"  Skipping {bids_path.name}: excluded (truncated data)")
            return None

    # Access raw to trigger download
    _ = ds.raw

    # Get events file path
    base_name = bids_path.name.replace("_eeg.set", "").replace("_eeg", "")
    events_path = bids_path.parent / f"{base_name}_events.tsv"

    if not events_path.exists():
        print(f"  No events file: {events_path}")
        return None

    return events_path


# Load data via EEGDash
print("Loading DS003004 dataset...")
dataset = DS003004(cache_dir="./data")

# Process each recording and collect valid ones with events paths
print(f"Processing {len(dataset.datasets)} recordings...")
valid_data = []  # List of (ds, events_path)
for i, ds in enumerate(dataset.datasets):
    print(f"  [{i+1}/{len(dataset.datasets)}] {Path(ds.bidspath).name}")
    events_path = add_emotion_events(ds)
    if events_path:
        valid_data.append((ds, events_path))

print(f"Found {len(valid_data)} valid recordings")

# Filter datasets with all required channels
print("Filtering datasets with required channels...")
filtered_data = []
for ds, events_path in valid_data:
    raw_channels = set(ds.raw.ch_names)
    if all(ch in raw_channels for ch in CHANNELS):
        filtered_data.append((ds, events_path))
    else:
        missing = [ch for ch in CHANNELS if ch not in raw_channels]
        print(f"  Skipping {Path(ds.bidspath).name}: missing {missing}")

print(f"Datasets with all channels: {len(filtered_data)}")

# Extract spectral features for all emotion intervals
print("\nExtracting spectral features...")
all_features = []
all_labels = []

for ds, events_path in filtered_data:
    # Preprocess raw data
    raw = ds.raw.copy()
    raw.load_data()  # Load data into memory
    raw.pick_channels(CHANNELS, ordered=True)
    raw.filter(l_freq=1, h_freq=None, verbose=False)
    raw.resample(SFREQ, verbose=False)

    # Get emotion intervals
    intervals = get_emotion_intervals(events_path)

    for onset, duration, emotion, label in intervals:
        # Extract data segment
        start_sample = int(onset * SFREQ)
        end_sample = int((onset + duration) * SFREQ)

        if end_sample > raw.n_times:
            continue

        data = raw.get_data(start=start_sample, stop=end_sample)

        # Compute spectral features
        log_psd = compute_welch_psd(data, SFREQ)

        all_features.append(log_psd)
        all_labels.append(label)

all_features = np.array(all_features)
all_labels = np.array(all_labels)

print(f"Total samples: {len(all_labels)}")
print(f"  Negative: {(all_labels == 0).sum()}")
print(f"  Positive: {(all_labels == 1).sum()}")
print(f"Feature shape: {all_features.shape} (samples, {N_FREQS} freqs, {N_CHANNELS} channels)")

# Create dataset
spectral_dataset = SpectralDataset(all_features, all_labels)

# Cross-validation
print("\n=== Training ===")
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
fold_accuracies = []

for fold, (train_idx, test_idx) in enumerate(kfold.split(range(len(spectral_dataset)))):
    print(f"\n--- Fold {fold + 1}/5 ---")

    train_features = all_features[train_idx]
    train_labels = all_labels[train_idx]
    test_features = all_features[test_idx]
    test_labels = all_labels[test_idx]

    train_ds = SpectralDataset(train_features, train_labels)
    test_ds = SpectralDataset(test_features, test_labels)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32)

    # Create model
    model = SpectralClassifier()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Train for 5 epochs
    model.train()
    for epoch in range(5):
        epoch_loss = 0.0
        for X, y in train_loader:
            optimizer.zero_grad()
            output = model(X)
            loss = F.cross_entropy(output, y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"  Epoch {epoch + 1}/5 - Loss: {epoch_loss / len(train_loader):.4f}")

    # Evaluate
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X, y in test_loader:
            output = model(X)
            pred = output.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    accuracy = correct / total
    fold_accuracies.append(accuracy)
    print(f"Test accuracy: {accuracy:.2%}")

# Summary
print(f"\n=== Cross-validation Results ===")
print(f"Fold accuracies: {[f'{a:.2%}' for a in fold_accuracies]}")
print(f"Mean accuracy: {sum(fold_accuracies)/len(fold_accuracies):.2%}")
print(f"(Chance level: 50%)")
