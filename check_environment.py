import sys

import accelerate
import datasets
import joblib
import matplotlib
import numpy as np
import pandas as pd
import pytest
import seaborn
import sklearn
import streamlit
import torch
import transformers


def main():
    print("=" * 50)
    print("BotDetector — проверка окружения")
    print("=" * 50)

    print(f"Python:       {sys.version.split()[0]}")
    print(f"Pandas:       {pd.__version__}")
    print(f"NumPy:        {np.__version__}")
    print(f"Scikit-learn: {sklearn.__version__}")
    print(f"PyTorch:      {torch.__version__}")
    print(f"Transformers: {transformers.__version__}")
    print(f"Matplotlib:   {matplotlib.__version__}")
    print(f"Seaborn:      {seaborn.__version__}")
    print(f"Streamlit:    {streamlit.__version__}")
    print(f"Datasets:     {datasets.__version__}")
    print(f"Accelerate:   {accelerate.__version__}")
    print(f"Joblib:       {joblib.__version__}")
    print(f"Pytest:       {pytest.__version__}")

    print("-" * 50)
    print(f"CUDA available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Device: CPU")

    print("=" * 50)
    print("Все библиотеки успешно импортированы!")
    print("=" * 50)


if __name__ == "__main__":
    main()
