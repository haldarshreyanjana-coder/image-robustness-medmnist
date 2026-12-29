# PneumoniaMNIST resolution study: dataset stage

This folder contains the dataset-loading stage for the research project. It uses
the official MedMNIST `PneumoniaMNIST` class and its native 28, 64, and 128 pixel
files. The loader never enlarges a 28x28 image to create a higher-resolution set.

## Data handling

Each official train, validation, and test split is loaded separately. Images are
kept grayscale with one channel. `ToTensor` converts pixel values from unsigned
8-bit integers in `[0, 255]` to `float32` values in `[0, 1]`; this scale-only
normalization is the same for all three resolutions. Labels are returned as
provided by MedMNIST. There is no augmentation or corruption in this stage.

The default batch size is 32, workers are set to 0 for reliable Windows use, and
the training loader shuffles samples with seed 42. Validation and test loaders
do not shuffle. The last batch is retained in every split.

## Verify the data

In PowerShell, from the project directory, run:

```powershell
..\MedMNIST-main\venv313\Scripts\python.exe .\src\verify_dataset.py
```

The first run may download missing official size-specific files through
MedMNIST. A successful check reports split counts, image and label batch shapes,
pixel range, and classes found in each split. Expected counts are 4,708 train,
524 validation, and 624 test images at every resolution.

The loader API is `make_dataloaders(resolution, batch_size=32, num_workers=0,
random_seed=42)` in `src/data.py`; it returns `(train_loader, val_loader,
test_loader)`.

## Clean-image training

The baseline settings are in `configs/baseline.yaml`. The file uses JSON
syntax, which is valid YAML, so it can be read with Python's standard library
without installing a YAML package. It sets 10 epochs, batch size 32, seed 42,
Adam, CrossEntropyLoss, no weight decay, and model-specific learning rates of
0.001 for Custom CNN and 0.0005 for MobileNetV3-Small. Checkpoints are selected
by validation balanced accuracy, with validation loss breaking ties. These are starting
settings, not claims of optimality.

Train one experiment from the project folder with:

```powershell
..\MedMNIST-main\venv313\Scripts\python.exe .\scripts\train_model.py --model custom_cnn --size 28
```

Choose `--model mobilenet` or `--size 64` / `--size 128` for the other settings.
Options such as `--epochs`, `--batch-size`, `--learning-rate`, `--seed`, and
`--run-label` can override the config. To run all six experiments sequentially,
use `..\MedMNIST-main\venv313\Scripts\python.exe .\scripts\train_all.py`.

Each run writes its best validation-selected checkpoint under
`checkpoints/<run-label>/<model>/`, per-epoch CSV history under
`results/training_history/<run-label>/<model>/`, and a text log under
`results/logs/<run-label>/`. Existing output files are protected from accidental
overwrite; choose a new `--run-label` to start a separate run. Training loads
only the official train and validation splits. It does not load or iterate the
test split. Software versions, host information, effective settings, and the
official resolution archive's SHA-256 checksum are saved under
`results/metadata/<run-label>/<model>/` and included in the checkpoint.

