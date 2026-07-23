import pickle
import sys

def inspect_pkl(file_path):
    with open(file_path, 'rb') as f:
        data = pickle.load(f)
    
    print(f"Shape of images: {data['images'].shape}")
    print(f"Type of images: {data['images'].dtype}")

if __name__ == '__main__':
    inspect_pkl(sys.argv[1])
