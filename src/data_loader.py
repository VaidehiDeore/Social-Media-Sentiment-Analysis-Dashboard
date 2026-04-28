import pandas as pd

def load_dataset(path):
    """
    Loads CSV dataset.
    """

    try:
        df = pd.read_csv(path)
        print("Dataset loaded successfully!")
        print("Shape:", df.shape)
        return df

    except FileNotFoundError:
        print("Dataset not found. Please check the file path.")
        return None