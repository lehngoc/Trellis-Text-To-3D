# Stub: rembg is imported by TRELLIS's image-to-3D pipeline only. Text-to-3D never calls it.
def new_session(*args, **kwargs):
    raise RuntimeError("rembg stub: background removal is not available in this environment")


def remove(*args, **kwargs):
    raise RuntimeError("rembg stub: background removal is not available in this environment")
