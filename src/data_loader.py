from pathlib import Path
import pandas as pd

def load_data():
    base_path = Path(__file__).resolve().parents[1]
    data_path = base_path / "data" / "Covid Data.csv"

    return pd.read_csv(data_path)
