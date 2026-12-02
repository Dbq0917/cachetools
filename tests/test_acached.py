import asyncio
import unittest

import cachetools
import cachetools.aio
import cachetools.keys

from . import SimplifiedTestCaseProtocol


class AsyncDecoratorTestMixin(SimplifiedTestCaseProtocol):
    def cache(self, maxsize):
        raise NotImplementedError

    async def func(self, *args, **kwargs):
        if hasattr(self, "count"):
            self.count += 1
        else:
            self.count = 0
        return self.count

    async def error_func(self, *args, **kwargs):
        raise ValueError("test error")

    async def test_decorator(self):
        cache = self.cache(2)
        wrapper = cachetools.aio.acached(cache)(self.func)

        self.assertEqual(len(cache), 0)
        self.assertEqual(await wrapper(0), 0)
        self.assertEqual(len(cache), 1)
        self.assertIn(cachetools.keys.hashkey(0), cache)
        self.assertNotIn(cachetools.keys.hashkey(1), cache)
        self.assertNotIn(cachetools.keys.hashkey(1.0), cache)

        self.assertEqual(await wrapper(1), 1)
        self.assertEqual(len(cache), 2)
        self.assertIn(cachetools.keys.hashkey(0), cache)
        self.assertIn(cachetools.keys.hashkey(1), cache)
        self.assertIn(cachetools.keys.hashkey(1.0), cache)

        self.assertEqual(await wrapper(1), 1)
        self.assertEqual(len(cache), 2)

        self.assertEqual(await wrapper(1.0), 1)
        self.assertEqual(len(cache), 2)

        self.assertEqual(await wrapper(1.0), 1)
        self.assertEqual(len(cache), 2)

    async def test_decorator_typed(self):
        cache = self.cache(3)
        key = cachetools.keys.typedkey
        wrapper = cachetools.aio.acached(cache, key=key)(self.func)

        self.assertEqual(len(cache), 0)
        self.assertEqual(await wrapper(0), 0)
        self.assertEqual(len(cache), 1)
        self.assertIn(cachetools.keys.typedkey(0), cache)
        self.assertNotIn(cachetools.keys.typedkey(1), cache)
        self.assertNotIn(cachetools.keys.typedkey(1.0), cache)

        self.assertEqual(await wrapper(1), 1)
        self.assertEqual(len(cache), 2)
        self.assertIn(cachetools.keys.typedkey(0), cache)
        self.assertIn(cachetools.keys.typedkey(1), cache)
        self.assertNotIn(cachetools.keys.typedkey(1.0), cache)

        self.assertEqual(await wrapper(1), 1)
        self.assertEqual(len(cache), 2)

        self.assertEqual(await wrapper(1.0), 2)
        self.assertEqual(len(cache), 3)
        self.assertIn(cachetools.keys.typedkey(0), cache)
        self.assertIn(cachetools.keys.typedkey(1), cache)
        self.assertIn(cachetools.keys.typedkey(1.0), cache)

        self.assertEqual(await wrapper(1.0), 2)
        self.assertEqual(len(cache), 3)

    async def test_decorator_wrapped(self):
        cache = self.cache(2)
        wrapper = cachetools.aio.acached(cache)(self.func)

        self.assertEqual(wrapper.__wrapped__, self.func)

        self.assertEqual(len(cache), 0)
        self.assertEqual(await wrapper.__wrapped__(0), 0)
        self.assertEqual(len(cache), 0)
        self.assertEqual(await wrapper(0), 1)
        self.assertEqual(len(cache), 1)
        self.assertEqual(await wrapper(0), 1)
        self.assertEqual(len(cache), 1)

    async def test_decorator_attributes(self):
        cache = self.cache(2)
        wrapper = cachetools.aio.acached(cache)(self.func)

        self.assertIs(wrapper.cache, cache)
        self.assertIs(wrapper.cache_key, cachetools.keys.hashkey)
        self.assertFalse(hasattr(wrapper, "cache_info"))

    async def test_decorator_clear(self):
        cache = self.cache(2)
        wrapper = cachetools.aio.acached(cache)(self.func)
        self.assertEqual(await wrapper(0), 0)
        self.assertEqual(len(cache), 1)
        wrapper.cache_clear()
        self.assertEqual(len(cache), 0)
        self.assertEqual(await wrapper(0), 1)

    async def test_decorator_info(self):
        cache = self.cache(2)
        wrapper = cachetools.aio.acached(cache, info=True)(self.func)
        self.assertEqual(wrapper.cache_info().hits, 0)
        self.assertEqual(wrapper.cache_info().misses, 0)
        self.assertEqual(wrapper.cache_info().currsize, 0)
        self.assertEqual(await wrapper(0), 0)
        self.assertEqual(wrapper.cache_info(), (0, 1, wrapper.cache_info().maxsize, 1))
        self.assertEqual(await wrapper(1), 1)
        self.assertEqual(wrapper.cache_info().misses, 2)
        self.assertEqual(wrapper.cache_info().currsize, 2)
        self.assertEqual(await wrapper(0), 0)
        self.assertEqual(wrapper.cache_info().hits, 1)
        self.assertEqual(wrapper.cache_info().misses, 2)
        wrapper.cache_clear()
        self.assertEqual(len(cache), 0)
        self.assertEqual(wrapper.cache_info().hits, 0)
        self.assertEqual(wrapper.cache_info().misses, 0)

    async def test_concurrent_merge_and_exception_not_cached(self):
        """Three simultaneous misses run the function once, and a
        raised exception is neither cached nor shared across retries.

        """
        cache = self.cache(8)
        calls = 0
        started = asyncio.Event()
        release = asyncio.Event()
        value = {"order": 42}

        @cachetools.aio.acached(cache)
        async def get_order(order_id):
            nonlocal calls
            calls += 1
            started.set()
            await release.wait()
            return value

        async def call():
            return await get_order("order")

        waiters = [asyncio.create_task(call()) for _ in range(3)]
        await started.wait()
        # Let all joining waiters register on the shared task.
        await asyncio.sleep(0)
        self.assertEqual(calls, 1)

        release.set()
        results = await asyncio.gather(*waiters)

        self.assertEqual(calls, 1)
        self.assertEqual(results, [value, value, value])
        # Every waiter receives the exact same result object.
        self.assertIs(results[0], results[1])
        self.assertIs(results[1], results[2])
        self.assertEqual(len(cache), 1)
        self.assertIn(cachetools.keys.hashkey("order"), cache)
        # A later call is served from the cache without running again.
        self.assertIs(await get_order("order"), value)
        self.assertEqual(calls, 1)

        failures = 0

        @cachetools.aio.acached(cache)
        async def get_missing(order_id):
            nonlocal failures
            failures += 1
            raise LookupError("order %r not found" % (order_id,))

        for _ in range(2):
            with self.assertRaises(LookupError):
                await get_missing("missing")

        self.assertEqual(failures, 2)
        self.assertNotIn(cachetools.keys.hashkey("missing"), cache)
        self.assertEqual(len(cache), 1)

    async def test_concurrent_failure_runs_once(self):
        cache = self.cache(8)
        calls = 0

        @cachetools.aio.acached(cache)
        async def fail(key):
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.02)
            raise RuntimeError("shared failure")

        outcomes = await asyncio.gather(
            *(fail(1) for _ in range(3)), return_exceptions=True
        )

        self.assertEqual(calls, 1)
        self.assertEqual([type(outcome) for outcome in outcomes], [RuntimeError] * 3)
        self.assertEqual([str(outcome) for outcome in outcomes], ["shared failure"] * 3)
        self.assertEqual(len(cache), 0)
        # The failed key can be retried and is executed again.
        with self.assertRaises(RuntimeError):
            await fail(1)
        self.assertEqual(calls, 2)
        self.assertEqual(len(cache), 0)

    async def test_cancel_one_waiter_keeps_shared_task(self):
        cache = self.cache(8)
        calls = 0
        started = asyncio.Event()
        release = asyncio.Event()

        @cachetools.aio.acached(cache)
        async def slow(key):
            nonlocal calls
            calls += 1
            started.set()
            await release.wait()
            return "done"

        async def first_call():
            return await slow(1)

        async def second_call():
            return await slow(1)

        first = asyncio.create_task(first_call())
        await started.wait()
        second = asyncio.create_task(second_call())
        await asyncio.sleep(0)

        second.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await second

        # The shared execution is still running despite the cancelled waiter.
        await asyncio.sleep(0)
        self.assertFalse(first.done())
        self.assertEqual(calls, 1)

        release.set()
        self.assertEqual(await first, "done")
        self.assertEqual(calls, 1)
        self.assertEqual(await slow(1), "done")
        self.assertEqual(calls, 1)
        self.assertIn(cachetools.keys.hashkey(1), cache)

    async def test_recursive_call_runs_uncached(self):
        cache = self.cache(4)
        depth = 0

        @cachetools.aio.acached(cache)
        async def recursive(n):
            nonlocal depth
            depth += 1
            if depth == 1:
                # Re-entering with the same key from the shared task
                # must not wait for the task itself.
                return await recursive(n)
            return n * 2

        self.assertEqual(await recursive(1), 2)
        self.assertEqual(depth, 2)
        self.assertEqual(await recursive(1), 2)
        self.assertEqual(depth, 2)

    async def test_decorator_info_concurrent(self):
        cache = self.cache(4)
        started = asyncio.Event()
        release = asyncio.Event()

        @cachetools.aio.acached(cache, info=True)
        async def get_value(key):
            started.set()
            await release.wait()
            return key

        async def call():
            return await get_value(1)

        tasks = [asyncio.create_task(call()) for _ in range(3)]
        await started.wait()
        await asyncio.sleep(0)
        release.set()
        results = await asyncio.gather(*tasks)

        self.assertEqual(results, [1, 1, 1])
        info = get_value.cache_info()
        self.assertEqual(info.hits, 2)
        self.assertEqual(info.misses, 1)

    async def test_info_recursive_call(self):
        cache = self.cache(4)
        depth = 0

        @cachetools.aio.acached(cache, info=True)
        async def recursive(n):
            nonlocal depth
            depth += 1
            if depth == 1:
                return await recursive(n)
            return n * 2

        self.assertEqual(await recursive(1), 2)
        self.assertEqual(depth, 2)
        info = recursive.cache_info()
        self.assertEqual(info.misses, 2)
        self.assertEqual(info.hits, 0)


class AsyncCacheTest(unittest.IsolatedAsyncioTestCase, AsyncDecoratorTestMixin):
    def cache(self, maxsize, **kwargs):
        return cachetools.Cache(maxsize, **kwargs)

    async def test_zero_size_cache(self):
        cache = self.cache(0)
        wrapper = cachetools.aio.acached(cache)(self.func)
        self.assertEqual(len(cache), 0)
        self.assertEqual(await wrapper(0), 0)
        self.assertEqual(len(cache), 0)

    async def test_zero_size_cache_info(self):
        cache = self.cache(0)
        wrapper = cachetools.aio.acached(cache, info=True)(self.func)
        self.assertEqual(wrapper.cache_info(), (0, 0, 0, 0))
        self.assertEqual(await wrapper(0), 0)
        self.assertEqual(wrapper.cache_info(), (0, 1, 0, 0))


class AsyncLRUTest(unittest.IsolatedAsyncioTestCase, AsyncDecoratorTestMixin):
    def cache(self, maxsize, **kwargs):
        return cachetools.LRUCache(maxsize, **kwargs)


class AsyncDictTest(unittest.IsolatedAsyncioTestCase, AsyncDecoratorTestMixin):
    def cache(self, maxsize, **kwargs):
        return {}

    async def test_custom_mapping_info(self):
        class CustomCache:
            """Duck-typed cache that is not a MutableMapping instance."""

            def __init__(self):
                self.__data = {}

            def __contains__(self, key):
                return key in self.__data

            def __getitem__(self, key):
                return self.__data[key]

            def __setitem__(self, key, value):
                self.__data[key] = value

            def __len__(self):
                return len(self.__data)

            def clear(self):
                self.__data.clear()

        cache = CustomCache()
        wrapper = cachetools.aio.acached(cache, info=True)(self.func)  # type: ignore[arg-type]
        self.assertEqual(wrapper.cache_info(), (0, 0, None, 0))
        self.assertEqual(await wrapper(0), 0)
        self.assertEqual(wrapper.cache_info(), (0, 1, None, 1))
        self.assertEqual(await wrapper(0), 0)
        self.assertEqual(wrapper.cache_info(), (1, 1, None, 1))
        wrapper.cache_clear()
        self.assertEqual(len(cache), 0)
        self.assertEqual(wrapper.cache_info(), (0, 0, None, 0))


class AsyncInvalidCacheTest(unittest.IsolatedAsyncioTestCase):
    async def func(self, *args, **kwargs):
        return args + tuple(kwargs.items())

    async def test_cache_none(self):
        with self.assertRaisesRegex(TypeError, "None"):
            cachetools.aio.acached(None)  # type: ignore[arg-type]

    async def test_cache_none_info(self):
        with self.assertRaisesRegex(TypeError, "None"):
            cachetools.aio.acached(None, info=True)  # type: ignore[arg-type]

    async def test_top_level_export(self):
        self.assertIs(cachetools.acached, cachetools.aio.acached)
        self.assertIs(cachetools.acachedmethod, cachetools.aio.acachedmethod)


class AsyncStubTypeTest(unittest.IsolatedAsyncioTestCase):
    async def test_acached_typed(self):
        cache: cachetools.LRUCache[int, int] = cachetools.LRUCache(maxsize=2)

        @cachetools.aio.acached(cache)
        async def get(n: int) -> int:
            return n

        result: int = await get(1)
        self.assertEqual(result, 1)
        get.cache_clear()

    async def test_acached_info_typed(self):
        cache: cachetools.Cache[int, int] = cachetools.Cache(maxsize=2)

        @cachetools.aio.acached(cache, info=True)
        async def get(n: int) -> int:
            return n

        result: int = await get(1)
        info: cachetools.CacheInfo = get.cache_info()
        self.assertEqual(result, 1)
        self.assertEqual(info, (0, 1, 2, 1))

    async def test_top_level_acached_typed(self):
        @cachetools.acached(cachetools.LRUCache(maxsize=2))
        async def get(n: int) -> str:
            return str(n)

        result: str = await get(1)
        self.assertEqual(result, "1")


class AsyncWrapperHelpersTest(unittest.IsolatedAsyncioTestCase):
    async def test_copy_deepcopy_and_repr(self):
        import copy

        cache = cachetools.Cache(maxsize=2)

        @cachetools.aio.acached(cache)
        async def get(n):
            return n

        self.assertIs(copy.copy(get), get)
        self.assertIs(copy.deepcopy(get), get)
        self.assertIn("acached", repr(get))
        self.assertEqual(get.__wrapped__.__name__, "get")

        @cachetools.aio.acached(cache, info=True)
        async def get_info(n):
            return n

        self.assertIs(copy.copy(get_info), get_info)
        self.assertIs(copy.deepcopy(get_info), get_info)
        self.assertIn("acached", repr(get_info))
        self.assertEqual(get_info.cache_info().misses, 0)


if __name__ == "__main__":
    unittest.main()
