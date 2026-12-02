"""Asynchronous memoizing decorators.

This module provides acached and acachedmethod, the asynchronous
counterparts of cachetools.cached and cachetools.cachedmethod for
coroutine functions and methods.

Concurrent calls with the same key share a single in-flight task:
the wrapped coroutine is executed once, its result is stored in the
cache after completion, and exceptions are not cached.  Cancelling
one of the waiting calls does not cancel the shared task.

"""

__all__ = ("acached", "acachedmethod")

from . import keys


def acached(cache, key=keys.hashkey, *, info=False):
    """Decorator to wrap a coroutine function with a memoizing
    callable that saves results in `cache`.

    `cache` must be a mutable mapping as for cachetools.cached.
    `key` is called with the same arguments as the wrapped function
    and must return a hashable cache key, defaulting to
    cachetools.keys.hashkey.

    While the wrapped coroutine for a key is running, concurrent
    calls with the same key await the same shared task instead of
    executing the function again.  The result is inserted into the
    cache only after the task completes successfully; if the
    coroutine raises, the exception propagates to all waiting calls
    and nothing is cached.  Cancelling a single waiting call does not
    cancel the shared task, which still completes and stores its
    result.

    If `info` is true, the wrapper provides a cache_info function
    returning a CacheInfo instance.

    """
    from . import CacheInfo
    from ._acached import _wrapper

    if cache is None:  # unsupported since v8.0.0
        raise TypeError("cache must not be None")

    def decorator(func):
        make_info = CacheInfo._make_info if info else None
        return _wrapper(func, cache, key, make_info)

    return decorator


def acachedmethod(cache, key=keys.methodkey, *, info=False):
    """Decorator to wrap an asynchronous method with a memoizing
    callable that saves results in a per-instance cache.

    As with cachetools.cachedmethod, `cache` is a callable
    that is called with the instance as its sole argument and must
    return the cache mapping for that instance.  `key` defaults to
    cachetools.keys.methodkey, which ignores the implicit
    `self` argument.

    Concurrent calls on the same instance with the same key share a
    single in-flight task, with the same coalescing, exception and
    cancellation semantics as :func:`acached`.

    """
    from . import CacheInfo
    from ._acachedmethod import _wrapper

    if not callable(cache):
        raise TypeError("cache must be callable")

    def decorator(method):
        if not callable(method):
            raise TypeError(
                f"Cannot decorate {type(method).__name__!r} object with "
                "@acachedmethod: decorating class methods or properties is "
                "not supported"
            )
        make_info = CacheInfo._make_info if info else None
        return _wrapper(method, cache, key, make_info)

    return decorator
