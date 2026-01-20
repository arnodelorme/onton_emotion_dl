"""Minimal EEG Emotion Classification
=====================================

EEG emotion classification using EEGDash DS003004 + Braindecode.
Based on: https://github.com/eegdash/EEGDash/blob/develop/examples/core/tutorial_minimal.py
"""

from pathlib import Path

import mne
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, Subset

from braindecode.models import SincShallowNet
from braindecode.preprocessing import (
    Preprocessor,
    create_windows_from_events,
    preprocess,
)
from eegdash.dataset import DS003004

# Constants
N_CHANNELS = 12
N_CLASSES = 15
SFREQ = 100  # Target sampling rate
TMIN, TMAX = -1, 7  # Epoch window in seconds (8s total)

# 15 common channels (from farthest-point sampling analysis)
CHANNELS = [
    "B17", "E18", "C9", "H13", "F26", "D2", "C32",
    "F7", "B3", "F29", "H11", "B6"
]

# 15 emotion labels with integer mapping
EMOTIONS = [
    "anger", "awe", "compassion", "content", "disgust", "excite", "fear",
    "frustration", "grief", "happy", "jealousy", "joy", "love", "relief", "sad",
]
EMOTION_TO_ID = {e: i for i, e in enumerate(EMOTIONS)}


# Subjects to exclude (corrupted/truncated data)
EXCLUDED_SUBJECTS = ["sub-24"]


def add_emotion_events(ds):
    """Load emotion events from BIDS events.tsv and add as raw annotations."""
    # Check for excluded subjects
    bids_path = Path(ds.bidspath)
    for excl in EXCLUDED_SUBJECTS:
        if excl in str(bids_path):
            print(f"  Skipping {bids_path.name}: excluded (truncated data)")
            return False

    # Access raw first to trigger download if needed
    raw = ds.raw

    # Now check for events file
    bids_path = Path(ds.bidspath)
    # Handle both with and without extension
    base_name = bids_path.name.replace("_eeg.set", "").replace("_eeg", "")
    events_path = bids_path.parent / f"{base_name}_events.tsv"
    if not events_path.exists():
        print(f"  No events file: {events_path}")
        return False

    events_df = pd.read_csv(events_path, sep="\t")
    emotion_events = events_df[events_df["value"].isin(EMOTIONS)]
    if len(emotion_events) == 0:
        print(f"  No emotion events in: {events_path}")
        return False

    # Add annotations to raw
    onsets = emotion_events["onset"].values
    durations = [0.0] * len(onsets)
    descriptions = emotion_events["value"].values
    annotations = mne.Annotations(onsets, durations, descriptions)
    raw.set_annotations(annotations)
    return True


# Load data via EEGDash
print("Loading DS003004 dataset...")
dataset = DS003004(cache_dir="./data")

# Filter to keep only EEG files and add events (will download on demand)
print(f"Processing {len(dataset.datasets)} recordings (downloading as needed)...")
valid_datasets = []
for i, ds in enumerate(dataset.datasets):
    print(f"  [{i+1}/{len(dataset.datasets)}] {Path(ds.bidspath).name}")
    if add_emotion_events(ds):
        valid_datasets.append(ds)

dataset.datasets = valid_datasets
print(f"Found {len(dataset.datasets)} recordings with emotion events")

# Filter datasets to only those with all required channels
print("Filtering datasets with required channels...")
filtered_datasets = []
for ds in dataset.datasets:
    raw_channels = set(ds.raw.ch_names)
    if all(ch in raw_channels for ch in CHANNELS):
        filtered_datasets.append(ds)
    else:
        missing = [ch for ch in CHANNELS if ch not in raw_channels]
        print(f"  Skipping {Path(ds.bidspath).name}: missing {missing}")

dataset.datasets = filtered_datasets
print(f"Datasets with all channels: {len(dataset.datasets)}")

# Preprocess: pick channels, high-pass filter, resample
print("Preprocessing...")
preprocess(
    dataset,
    [
        Preprocessor("pick_channels", ch_names=CHANNELS, ordered=True),
        Preprocessor("filter", l_freq=1, h_freq=None),  # High-pass 1 Hz
        Preprocessor("resample", sfreq=SFREQ),
    ],
)

# Create windows from emotion events
print("Creating epochs...")
n_times = int((TMAX - TMIN) * SFREQ)  # 800 samples
windows_ds = create_windows_from_events(
    dataset,
    trial_start_offset_samples=int(TMIN * SFREQ),
    trial_stop_offset_samples=int(TMAX * SFREQ),
    preload=True,
    drop_bad_windows=True,
    mapping=EMOTION_TO_ID,  # Map emotion names to integer labels
)
print(f"Created {len(windows_ds)} epochs")

# Cross-validation setup
kfold = KFold(n_splits=5, shuffle=True, random_state=42)
fold_accuracies = []

for fold, (train_idx, test_idx) in enumerate(kfold.split(range(len(windows_ds)))):
    print(f"\n--- Fold {fold + 1}/5 ---")

    train_ds = Subset(windows_ds, train_idx)
    test_ds = Subset(windows_ds, test_idx)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32)

    # Create model
    model = SincShallowNet(
        n_chans=N_CHANNELS,
        n_outputs=N_CLASSES,
        n_times=n_times,
        sfreq=SFREQ,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # Train for 5 epochs
    model.train()
    for epoch in range(1):
        epoch_loss = 0.0
        for batch in train_loader:
            X, y, _ = batch
            optimizer.zero_grad()
            output = model(X.float())
            loss = F.cross_entropy(output, y.long())
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"  Epoch {epoch + 1}/5 - Loss: {epoch_loss / len(train_loader):.4f}")

    # Evaluate
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for batch in test_loader:
            X, y, _ = batch
            output = model(X.float())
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
