
import importlib.util
import subprocess
import sys

packages = [
    "numpy",
    "pandas",
    "scikit-learn",
    "scikit-image",
    "tqdm",
    "Pillow",
    "fire",
    "torch",
    "torchvision"
]

for package in packages:

    # Convert package name to import name
    import_name = package.replace("-", "_")

    if package == "scikit-learn":
        import_name = "sklearn"
    elif package == "scikit-image":
        import_name = "skimage"
    elif package == "Pillow":
        import_name = "PIL"

    # Check whether package is installed
    if importlib.util.find_spec(import_name) is not None:
        print(package, "is already installed.")
    else:
        print(package, "is not installed.")
        print("Installing", package, "...")

        subprocess.check_call([
            sys.executable, "-m", "pip", "install", package
        ])

        print(package, "installed successfully.")

print("\nPackage checking completed!")
