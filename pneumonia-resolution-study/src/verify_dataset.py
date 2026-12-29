"""Download if needed and verify all official PneumoniaMNIST resolutions."""

from __future__ import annotations

try:
    from .data import (
        EXPECTED_SPLIT_COUNTS,
        SUPPORTED_RESOLUTIONS,
        make_dataloaders,
    )
except ImportError:
    # Also support: python src/verify_dataset.py from the project directory.
    from data import EXPECTED_SPLIT_COUNTS, SUPPORTED_RESOLUTIONS, make_dataloaders


def class_values(loader) -> list[int]:
    """Read class IDs from the preserved labels in one complete split."""
    values = set()
    for _, labels in loader:
        values.update(int(value) for value in labels.reshape(-1).tolist())
    return sorted(values)


def main() -> None:
    all_passed = True
    for resolution in SUPPORTED_RESOLUTIONS:
        print(f"\nChecking official {resolution}x{resolution} PneumoniaMNIST")
        try:
            train_loader, val_loader, test_loader = make_dataloaders(
                resolution=resolution
            )
            loaders = {
                "train": train_loader,
                "val": val_loader,
                "test": test_loader,
            }
            first_images, first_labels = next(iter(train_loader))
            print(f"Resolution: {resolution} x {resolution}")
            print(f"Training images: {len(train_loader.dataset)}")
            print(f"Validation images: {len(val_loader.dataset)}")
            print(f"Test images: {len(test_loader.dataset)}")
            print(f"One training image batch shape: {tuple(first_images.shape)}")
            print(f"Corresponding label batch shape: {tuple(first_labels.shape)}")
            print(
                "Image tensor minimum / maximum: "
                f"{first_images.min().item():.4f} / {first_images.max().item():.4f}"
            )

            for split, loader in loaders.items():
                found_classes = class_values(loader)
                count_ok = len(loader.dataset) == EXPECTED_SPLIT_COUNTS[split]
                classes_ok = found_classes == [0, 1]
                expected_image_shape = (1, resolution, resolution)
                shape_ok = tuple(first_images.shape[1:]) == expected_image_shape
                print(
                    f"{split} classes present: {found_classes} "
                    f"({'PASS' if classes_ok else 'FAIL'})"
                )
                all_passed = all_passed and count_ok and classes_ok
            all_passed = all_passed and shape_ok
        except Exception as exc:
            all_passed = False
            print(f"ERROR at {resolution}x{resolution}: {type(exc).__name__}: {exc}")

    print("\nOverall verification:", "PASS" if all_passed else "FAIL")
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

