"""Sized Dict.

This module provides a utility for tracking the memory size of dictionary-like objects.

Classes:
    SizedDict: A mutable mapping that tracks the approximate memory size of its
    contents.
        - Supports both standard and multiprocessing-shared dictionaries.
        - Updates the tracked size on item insertion, update, and deletion.

Functions:
    get_size(obj, seen=None): Recursively computes the memory size of an object,
    including nested containers.
        - Handles self-referential objects gracefully to avoid infinite recursion.
        - Supports dicts, lists, sets, tuples, and objects with __dict__ attributes.
"""

import collections
import sys

from torch import multiprocessing


def get_size(obj, seen=None):
    """Recursively finds size of objects

    Taken from https://github.com/bosswissam/pysize

    """

    size = sys.getsizeof(obj)
    if seen is None:
        seen = set()

    obj_id = id(obj)
    if obj_id in seen:
        return 0

    # Important mark as seen *before* entering recursion to gracefully handle
    # self-referential objects
    seen.add(obj_id)

    if isinstance(obj, dict):
        size += sum([get_size(v, seen) for v in obj.values()])
        size += sum([get_size(k, seen) for k in obj.keys()])
    elif hasattr(obj, "__dict__"):
        size += get_size(obj.__dict__, seen)
    elif isinstance(obj, (list, set, tuple)):
        size += sum([get_size(i, seen) for i in obj])

    return size


class SizedDict(collections.abc.MutableMapping):
    def __init__(self, shared: bool = False, data: dict = None):
        if data is None:
            data = {}

        if shared:
            # NOTE(kamo): Don't set manager as a field because Manager, which includes
            # weakref object, causes following error with method="spawn",
            # "TypeError: can't pickle weakref objects"
            manager = multiprocessing.Manager()
            self.cache = manager.dict()
            self.sizes = manager.dict()
        else:
            self.manager = None
            self.cache = {}
            self.sizes = {}
        self.size = 0
        # Insert through __setitem__ so that the tracked size includes
        # the initial contents, not just later insertions.  Without
        # this, size stayed 0 for a dict built from data and deleting
        # one of the initial items drove it negative.
        for key, value in data.items():
            self[key] = value

    def __setitem__(self, key, value):
        # The amount charged for a key is recorded here and reused on overwrite
        # and on deletion.  Measuring the stored value again would be wrong with
        # shared=True: the cache returns a copy that went through the Manager's
        # serialization, whose size can differ from the size charged for the
        # value that was inserted (a NumPy view is the simplest example).
        charged = sys.getsizeof(key) + get_size(value)
        if key in self.sizes:
            self.size -= self.sizes[key]
        self.size += charged
        self.sizes[key] = charged
        self.cache[key] = value

    def __getitem__(self, key):
        return self.cache[key]

    def __delitem__(self, key):
        self.size -= self.sizes.pop(key)
        del self.cache[key]

    def __iter__(self):
        return iter(self.cache)

    def __contains__(self, key):
        return key in self.cache

    def __len__(self):
        return len(self.cache)
