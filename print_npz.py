import sys
import numpy as np

def print_npz(filepath):
    try:
        data = np.load(filepath, allow_pickle=True)
        print(f"Contents of {filepath}:")
        for key in data.files:
            val = data[key]
            print(f"\n--- {key} ---")
            if isinstance(val, np.ndarray):
                print(f"Type: {type(val)}, Shape: {val.shape}, dtype: {val.dtype}")
                if val.size < 20:
                    print(val)
                else:
                    print(f"First few elements: {val.flatten()[:10]} ...")
            else:
                print(f"Type: {type(val)}")
                print(val)
    except Exception as e:
        print(f"Error loading {filepath}: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        print_npz(sys.argv[1])
    else:
        print("Please provide the path to the npz file.")
