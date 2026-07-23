import pickle
import sys

def print_structure(data, indent=0):
    if isinstance(data, dict):
        for k, v in data.items():
            print("  " * indent + str(k))
            if isinstance(v, (dict, list, tuple)) and not (isinstance(v, list) and len(v) > 0 and isinstance(v[0], (int, float))):
                print_structure(v, indent + 1)
            elif hasattr(v, 'shape'):
                print("  " * (indent + 1) + f"Array shape: {v.shape}")
            else:
                pass

with open(sys.argv[1], 'rb') as f:
    data = pickle.load(f)

print_structure(data)
