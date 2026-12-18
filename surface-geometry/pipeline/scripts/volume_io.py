"""In-memory adapter for stos inference on a pre-assembled CT block.

volume = InMemoryVolume(block_zyx_uint8, origin_zyx); bboxes are absolute level-0 (z0, y0, x0, z1, y1, x1);
voxels outside the block are filled with fill_value (0 = outside-scan for stos' tile validity).
"""
import numpy as np


class InMemoryVolume:
    def __init__(self, arr, origin):
        self.arr = arr
        self.origin = np.asarray(origin, dtype=np.int64)
        self.dtype = arr.dtype
        self.shape = arr.shape


def open_volume(*args, **kwargs):
    raise NotImplementedError('stub: use InMemoryVolume')


def read_bbox_with_padding(volume, bbox, fill_value=0):
    z0, y0, x0, z1, y1, x1 = (int(v) for v in bbox)
    out = np.full((z1 - z0, y1 - y0, x1 - x0), fill_value, dtype=volume.arr.dtype)
    lo = np.array([z0, y0, x0]) - volume.origin
    hi = np.array([z1, y1, x1]) - volume.origin
    slo = np.maximum(lo, 0)
    shi = np.minimum(hi, np.array(volume.arr.shape))
    if (shi > slo).all():
        out[tuple(slice(slo[k] - lo[k], shi[k] - lo[k]) for k in range(3))] = volume.arr[tuple(slice(slo[k], shi[k]) for k in range(3))]
    return out, None


def read_bboxes_with_padding(volume, bboxes, fill_value=0):
    return [read_bbox_with_padding(volume, b, fill_value) for b in bboxes]
