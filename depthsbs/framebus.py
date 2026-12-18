"""Hands the half-size desktop copy from the drawing process to the analysis process
through shared memory (two slots, so the reader never sees a frame being written).
Replaces the analysis process's own screen capture, which cost a full-size GPU->CPU copy
20 times a second and slowed AI depth to 2-4 updates per second."""
import numpy as np
from multiprocessing import shared_memory

HEADER = 64


class FrameBus:
    def __init__(self, shape, name=None):
        self.shape = tuple(shape)
        self.nbytes = int(np.prod(self.shape))
        create = name is None
        self.shm = shared_memory.SharedMemory(name=name, create=create, size=HEADER + 2 * self.nbytes)
        self.name = self.shm.name
        self.seq = np.ndarray((1,), np.int64, self.shm.buf, 0)
        self.slots = [np.ndarray(self.shape, np.uint8, self.shm.buf, HEADER + i * self.nbytes) for i in (0, 1)]
        if create:
            self.seq[0] = 0
        self.last_read = 0

    def write(self, img):
        n = int(self.seq[0]) + 1
        self.slots[n % 2][...] = img
        self.seq[0] = n

    def read(self):
        """Newest frame as a private copy, or None if nothing new since the last read."""
        n = int(self.seq[0])
        if n == 0 or n == self.last_read:
            return None
        img = self.slots[n % 2].copy()
        self.last_read = n
        return img

    def close(self, unlink=False):
        self.seq = None
        self.slots = None
        try:
            self.shm.close()
            if unlink:
                self.shm.unlink()
        except Exception:
            pass
