def check_tensor(tensor, shape=None, dtype=None, device=None, throw=True):
    if shape is not None:
        if tensor.dim() != len(shape) or any(s is not None and s != t for s, t in zip(shape, tensor.shape)):
            if throw:
                raise ValueError(f"tensor shape {tuple(tensor.shape)} != {shape}")
            return False
    return True
