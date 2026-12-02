"""Asynchronous function decorator helpers.

Concurrent calls with the same cache key share a single
:class:`asyncio.Task` running the wrapped coroutine.  The result is
written to the cache only after the shared task completes
successfully, and exceptions are never cached.  Every caller awaits
the shared task through :func:`asyncio.shield`, so cancelling one
waiting call leaves the shared task and its result untouched.

"""

# pyright: reportAttributeAccessIssue=false

__all__ = ()

import asyncio
import functools


class _AsyncWrapper:
    def __init__(self, func, cache, key):
        # Update first, so func.__dict__ cannot override wrapper state,
        # e.g. when stacking decorators.
        functools.update_wrapper(self, func)
        self.cache = cache
        self.cache_key = key
        self.__func = func
        self.__pending = {}  # maps keys to the shared asyncio.Task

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
            # This call starts the shared task for the key and all
            # concurrent calls join it instead of running the function.
            task = asyncio.create_task(self.__run(key, cache, args, kwargs))
            pending[key] = task
        elif task is current:
            # A recursive call from within the shared task would wait
            # for itself forever, so it runs the wrapped function
            # again without joining the pending task.
            return await self.__func(*args, **kwargs)

        # Shield the shared task: cancelling this waiting call cancels
        # only the shield, not the task shared by all callers.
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

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __repr__(self):
        return f"<acached {self.__wrapped__!r}>"


class _AsyncInfoWrapper:
    def __init__(self, func, cache, key, info):
        functools.update_wrapper(self, func)
        self.cache = cache
        self.cache_key = key
        self.__func = func
        self.__info = info
        self.__hits = self.__misses = 0
        self.__pending = {}  # maps keys to the shared asyncio.Task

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
            # A recursive call counts as a miss and runs uncached.
            self.__misses += 1
            return await self.__func(*args, **kwargs)

        # A concurrent call shares the in-flight task and is counted
        # as a hit once the shared result is available.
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

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __repr__(self):
        return f"<acached {self.__wrapped__!r}>"


def _wrapper(func, cache, key, info=None):
    if info is not None:
        return _AsyncInfoWrapper(func, cache, key, info)
    return _AsyncWrapper(func, cache, key)
