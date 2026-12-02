"""Asynchronous method decorator helpers.

Per-instance wrappers share one in-flight :class:`asyncio.Task` per
cache key, using the same single-flight semantics as
:mod:`cachetools._acached`.

"""

# pyright: reportArgumentType=false, reportAttributeAccessIssue=false

__all__ = ()

import asyncio
import functools
import types

from ._descriptor import _MethodDescriptor


class _AsyncMethodWrapper:
    def __init__(self, obj, descriptor, method, cache, key):
        functools.update_wrapper(self, method)
        self.__obj = obj
        self.__descriptor = descriptor
        self.__cache = cache
        self.cache_key = functools.partial(key, obj)
        self.__func = types.MethodType(method, obj)
        self.__pending = {}  # maps keys to the shared asyncio.Task

    def __reduce__(self):
        # Rebuild via the descriptor instead of pickling the wrapper
        # and its pending tasks.
        return (self.__descriptor.__get__, (self.__obj,))

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __repr__(self):
        wrapped = self.__wrapped__
        return f"<acachedmethod {wrapped!r} of {object.__repr__(self.__obj)}>"

    @property
    def cache(self):
        return self.__cache(self.__obj)

    async def __call__(self, /, *args, **kwargs):
        cache = self.cache
        key = self.cache_key(*args, **kwargs)

        try:
            return cache[key]
        except KeyError:
            pass  # key not found

        pending = self.__pending
        current = asyncio.current_task()
        task = pending.get(key)
        if task is None:
            task = asyncio.create_task(self.__run(key, cache, args, kwargs))
            pending[key] = task
        elif task is current:
            # A recursive call from within the shared task runs the
            # bound method again without joining the pending task.
            return await self.__func(*args, **kwargs)

        return await asyncio.shield(task)

    async def __run(self, key, cache, args, kwargs):
        try:
            value = await self.__func(*args, **kwargs)
            try:
                cache[key] = value
            except ValueError:
                pass  # value too large
            return value
        finally:
            self.__pending.pop(key, None)

    def cache_clear(self):
        self.cache.clear()


class _AsyncInfoMethodWrapper:
    def __init__(self, obj, descriptor, method, cache, key, info):
        functools.update_wrapper(self, method)
        self.__obj = obj
        self.__descriptor = descriptor
        self.__cache = cache
        self.cache_key = functools.partial(key, obj)
        self.__func = types.MethodType(method, obj)
        self.__info = info
        self.__hits = self.__misses = 0
        self.__pending = {}  # maps keys to the shared asyncio.Task

    def __reduce__(self):
        return (self.__descriptor.__get__, (self.__obj,))

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __repr__(self):
        wrapped = self.__wrapped__
        return f"<acachedmethod {wrapped!r} of {object.__repr__(self.__obj)}>"

    @property
    def cache(self):
        return self.__cache(self.__obj)

    async def __call__(self, /, *args, **kwargs):
        cache = self.cache
        key = self.cache_key(*args, **kwargs)

        try:
            result = cache[key]
            self.__hits += 1
            return result
        except KeyError:
            pass  # key not found

        pending = self.__pending
        current = asyncio.current_task()
        task = pending.get(key)
        if task is None:
            self.__misses += 1
            task = asyncio.create_task(self.__run(key, cache, args, kwargs))
            pending[key] = task
            return await asyncio.shield(task)
        elif task is current:
            self.__misses += 1
            return await self.__func(*args, **kwargs)

        result = await asyncio.shield(task)
        self.__hits += 1
        return result

    async def __run(self, key, cache, args, kwargs):
        try:
            value = await self.__func(*args, **kwargs)
            try:
                cache[key] = value
            except ValueError:
                pass  # value too large
            return value
        finally:
            self.__pending.pop(key, None)

    def cache_clear(self):
        self.cache.clear()
        self.__hits = self.__misses = 0

    def cache_info(self):
        return self.__info(self.cache, self.__hits, self.__misses)


def _wrapper(method, cache, key, info=None):
    if info is not None:
        wrapper = lambda obj, descriptor: _AsyncInfoMethodWrapper(
            obj, descriptor, method, cache, key, info
        )
    else:
        wrapper = lambda obj, descriptor: _AsyncMethodWrapper(
            obj, descriptor, method, cache, key
        )
    descriptor = _MethodDescriptor(wrapper)
    return functools.update_wrapper(descriptor, method)
