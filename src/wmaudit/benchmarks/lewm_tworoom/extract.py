"""Make recording.npz from tworoom.h5 (12.8 GB): `python extract.py tworoom.h5`. Needs h5py."""

import sys
from pathlib import Path

import h5py
import numpy as np

if __name__ == "__main__":
    with h5py.File(sys.argv[1]) as data:
        actions, positions, first, lengths = (data[name][:] for name in ("action", "proprio", "ep_offset", "ep_len"))
    actions = np.delete(actions, first + lengths - 1, 0)  # No action follows the last frame of an episode.
    out = Path(__file__).with_name("recording.npz")
    np.savez_compressed(out, actions=actions, starts=positions[first], lengths=lengths.astype(np.uint8))
    print(f"{out}: {len(lengths):,} episodes, {lengths.sum():,} frames")
