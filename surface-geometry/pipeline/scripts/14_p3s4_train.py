"""Fine-tune stos with the same wrapper for UF, S9 and S9b.

This process calls villa train.main at f761247. It requests weights_only=True
when loading the checkpoint and uses float32 unit spacing when spacing_V is
absent on MPS. Spawned workers also need the import paths below.

Usage: python -I 14_p3s4_train.py <pkg_dir> <pyarrow_dir> <train.py arguments ...>
The DataLoader workers (spawn) re-import this file as __mp_main__, so the sys.path lines below run there too.
"""
import sys

PKG, PYARROW = sys.argv[1], sys.argv[2]
sys.path.insert(0, PKG)
sys.path.insert(1, PYARROW)

import torch  # noqa: E402
from vesuvius.ink_detection.stos import model as M  # noqa: E402
from vesuvius.ink_detection.stos import train as T  # noqa: E402


def safe_load_checkpoint(path, *, weights='teacher', device='cpu'):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if 'settings' not in checkpoint:
        raise ValueError(f'checkpoint {path} is missing settings')
    if weights not in checkpoint:
        raise ValueError(f'checkpoint {path} has no {weights} state dict')
    model = M.stos(M.config_from_settings(checkpoint['settings']))
    state = {k.removeprefix('_orig_mod.'): v for k, v in checkpoint[weights].items()}
    model.load_state_dict(state, strict=True)
    return model.to(device), checkpoint


_orig_forward = M.stos.forward


def _forward_f32_spacing(self, ct_VDHW, valid_VDHW, spacing_V=None):
    if spacing_V is None:
        spacing_V = torch.ones(ct_VDHW.shape[0], dtype=torch.float32, device=ct_VDHW.device)
    return _orig_forward(self, ct_VDHW, valid_VDHW, spacing_V)


M.stos.forward = _forward_f32_spacing
T.load_checkpoint = safe_load_checkpoint

if __name__ == '__main__':
    T.main(sys.argv[3:])
