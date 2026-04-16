import pickle, json

class DummyObj:
    def __init__(self, *args, **kwargs): pass
    def __setitem__(self, *args, **kwargs): pass
    def __setattr__(self, *args, **kwargs): pass
    def __setstate__(self, *args, **kwargs): pass
    def __call__(self, *args, **kwargs): return DummyObj()

class CustomUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if 'numpy' in module or 'torch' in module:
            return DummyObj
        return super().find_class(module, name)

def main():
    with open('outputs/YCB_0011/scene/scene.pkl', 'rb') as f:
        d = CustomUnpickler(f).load()

    result = {}
    objects = d.get('info', {}).get('objects', {})
    for oid, obj in objects.items():
        result[f"{oid}_{obj.get('name', 'unknown')}"] = {
            'object_min': obj.get('object_min'),
            'object_max': obj.get('object_max'),
            'object_center': obj.get('object_center'),
        }

    with open('object_bounds.txt', 'w') as f:
        json.dump(result, f, indent=2)

    print("Success")

if __name__ == '__main__':
    main()
