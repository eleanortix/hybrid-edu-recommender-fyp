import os

def ensure_dir(file_path):
    """
    Ensures that the directory for the given file path exists.
    """
    directory = os.path.dirname(file_path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory)

def save_to_csv(df, file_path, index=False):
    """
    Saves a DataFrame to a CSV file, ensuring the directory exists.
    """
    ensure_dir(file_path)
    df.to_csv(file_path, index=index)
    print(f"Saved: {file_path}")
