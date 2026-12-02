import asyncio
import copy
import pickle
import unittest

import cachetools
from cachetools import Cache, keys
from cachetools.aio import acachedmethod

from . import SimplifiedTestCaseProtocol


class Service:
    def __init__(self, cache, count=0):
        self.cache = cache
        self.count = count
        self.concurrent = 0

    async def _load(self, value):
        result = self.count
        self.count += 1
        return result

    @acachedmethod(lambda self: self.cache)
    async def get(self, value):
        """Return a cached value."""
        return await self._load(value)

    @acachedmethod(lambda self: self.cache, key=keys.typedmethodkey)
    async def get_typed(self, value):
        return await self._load(value)

    @acachedmethod(lambda self: self.cache, info=True)
    async def get_info(self, value):
        return await self._load(value)

    @acachedmethod(lambda self: self.cache)
    async def get_order(self, order_id):
        self.concurrent += 1
        await asyncio.sleep(0.02)
        self.concurrent -= 1
        return {"id": order_id}

    @acachedmethod(lambda self: self.cache)
    async def fail(self, value):
        self.count += 1
        raise ValueError("method failure %r" % (value,))


class UnhashableService(Service):
    def __hash__(self):
        raise TypeError("unhashable type")


class AsyncMethodDecoratorTestMixin(SimplifiedTestCaseProtocol):
    def cache(self, maxsize):
        raise NotImplementedError

    async def test_decorator(self):
        service = Service(self.cache(2))

        self.assertEqual(await service.get(0), 0)
        self.assertEqual(await service.get(1), 1)
        self.assertEqual(await service.get(1), 1)
        self.assertEqual(await service.get(1.0), 1)
        self.assertEqual(await service.get(1.0), 1)

        service.cache.clear()
        self.assertEqual(await service.get(1), 2)

    async def test_decorator_typed(self):
        service = Service(self.cache(3))

        self.assertEqual(await service.get_typed(0), 0)
        self.assertEqual(await service.get_typed(1), 1)
        self.assertEqual(await service.get_typed(1), 1)
        self.assertEqual(await service.get_typed(1.0), 2)
        self.assertEqual(await service.get_typed(1.0), 2)
        self.assertEqual(await service.get_typed(0.0), 3)

    async def test_decorator_unhashable_instance(self):
        service = UnhashableService(self.cache(2))

        self.assertEqual(await service.get(0), 0)
        self.assertEqual(await service.get(1), 1)
        self.assertEqual(await service.get(1), 1)
        service.cache.clear()
        self.assertEqual(await service.get(1), 2)

    async def test_decorator_info(self):
        cache = self.cache(2)
        service = Service(cache)
        wrapper = service.get_info

        maxsize = cache.maxsize if isinstance(cache, Cache) else None

        self.assertEqual(wrapper.cache_info(), (0, 0, maxsize, 0))
        self.assertEqual(await wrapper(0), 0)
        self.assertEqual(wrapper.cache_info(), (0, 1, maxsize, 1))
        self.assertEqual(await wrapper(1), 1)
        self.assertEqual(wrapper.cache_info(), (0, 2, maxsize, 2))
        self.assertEqual(await wrapper(0), 0)
        self.assertEqual(wrapper.cache_info(), (1, 2, maxsize, 2))
        wrapper.cache_clear()
        self.assertEqual(len(cache), 0)
        self.assertEqual(wrapper.cache_info(), (0, 0, maxsize, 0))
        self.assertEqual(await wrapper(0), 2)
        self.assertEqual(wrapper.cache_info(), (0, 1, maxsize, 1))
        self.assertEqual(await wrapper(0), 2)
        self.assertEqual(wrapper.cache_info(), (1, 1, maxsize, 1))

        other = Service(self.cache(2))
        self.assertEqual(await other.get_info(0), 0)
        self.assertEqual(other.get_info.cache_info(), (0, 1, maxsize, 1))

    async def test_decorator_wrapped_attributes(self):
        service = Service(self.cache(2))
        self.assertEqual(service.get.__name__, "get")
        self.assertEqual((service.get.__doc__ or "").strip(), "Return a cached value.")
        self.assertIs(service.get.cache, service.cache)
        self.assertIsNot(service.get.cache_key, None)

    async def test_wrapper_copy_deepcopy_repr_and_clear(self):
        service = Service(self.cache(2))
        wrapper = service.get
        info_wrapper = service.get_info

        self.assertEqual(await wrapper(0), 0)
        self.assertIs(copy.copy(wrapper), wrapper)
        self.assertIs(copy.deepcopy(wrapper), wrapper)
        self.assertIn("acachedmethod", repr(wrapper))

        self.assertIs(copy.copy(info_wrapper), info_wrapper)
        self.assertIs(copy.deepcopy(info_wrapper), info_wrapper)
        self.assertIn("acachedmethod", repr(info_wrapper))

        wrapper.cache_clear()
        self.assertEqual(len(service.cache), 0)
        self.assertEqual(await wrapper(0), 1)

        info_wrapper.cache_clear()
        self.assertEqual(info_wrapper.cache_info().hits, 0)
        self.assertEqual(info_wrapper.cache_info().misses, 0)

    async def test_coalescing_info_and_recursion(self):
        cache = self.cache(4)
        started = asyncio.Event()
        release = asyncio.Event()
        depth = 0

        class CoalesceService:
            def __init__(self):
                self.cache = cache

            @acachedmethod(lambda self: self.cache, info=True)
            async def get(self, key):
                started.set()
                await release.wait()
                return key

            @acachedmethod(lambda self: self.cache)
            async def recursive(self, n):
                nonlocal depth
                depth += 1
                if depth == 1:
                    return await self.recursive(n)
                return n * 2

            @acachedmethod(lambda self: self.cache, info=True)
            async def info_recursive(self, n):
                nonlocal depth
                depth += 1
                if depth == 3:
                    return await self.info_recursive(n)
                return n * 3

        service = CoalesceService()

        async def call():
            return await service.get(1)

        tasks = [asyncio.create_task(call()) for _ in range(3)]
        await started.wait()
        await asyncio.sleep(0)
        release.set()
        results = await asyncio.gather(*tasks)
        self.assertEqual(results, [1, 1, 1])
        info = service.get.cache_info()
        self.assertEqual(info.hits, 2)
        self.assertEqual(info.misses, 1)

        self.assertEqual(await service.recursive(2), 4)
        self.assertEqual(depth, 2)
        self.assertEqual(await service.recursive(2), 4)
        self.assertEqual(depth, 2)

        self.assertEqual(await service.info_recursive(3), 9)
        self.assertEqual(depth, 4)
        info_recursive = service.info_recursive.cache_info()
        self.assertEqual(info_recursive.misses, 2)

    async def test_class_access(self):
        service = Service(self.cache(2))
        self.assertEqual(await Service.get(service, 1), 0)
        self.assertEqual(await Service.get(service, 1), 0)
        self.assertEqual(service.count, 1)

    async def test_concurrent_merge(self):
        service = Service(self.cache(8))

        results = await asyncio.gather(
            service.get_order(9),
            service.get_order(9),
            service.get_order(9),
        )

        self.assertEqual(results, [{"id": 9}] * 3)
        self.assertIs(results[0], results[1])
        self.assertEqual(service.count, 0)  # get_order does not use _load
        self.assertEqual(service.concurrent, 0)
        self.assertEqual(len(service.cache), 1)

        self.assertEqual(await service.get_order(9), {"id": 9})

    async def test_exception_not_cached(self):
        service = Service(self.cache(4))

        for _ in range(2):
            with self.assertRaises(ValueError):
                await service.fail(1)

        self.assertEqual(service.count, 2)
        self.assertNotIn(keys.methodkey(None, 1), service.cache)
        self.assertEqual(len(service.cache), 0)

    async def test_cancel_one_waiter(self):
        started = asyncio.Event()
        release = asyncio.Event()
        calls = 0

        cache = self.cache(8)

        class SlowService:
            def __init__(self):
                self.cache = cache

            @acachedmethod(lambda self: self.cache)
            async def slow(self, key):
                nonlocal calls
                calls += 1
                started.set()
                await release.wait()
                return key

        service = SlowService()

        async def first_call():
            return await service.slow(1)

        async def second_call():
            return await service.slow(1)

        first = asyncio.create_task(first_call())
        await started.wait()
        second = asyncio.create_task(second_call())
        await asyncio.sleep(0)

        second.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await second

        self.assertFalse(first.done())
        self.assertEqual(calls, 1)
        release.set()
        self.assertEqual(await first, 1)
        self.assertEqual(calls, 1)
        self.assertEqual(await service.slow(1), 1)
        self.assertEqual(calls, 1)

    async def test_per_instance_cache_isolation(self):
        first = Service(self.cache(2))
        second = Service(self.cache(2))

        self.assertEqual(await first.get(0), 0)
        self.assertEqual(await second.get(0), 0)
        self.assertEqual(first.count, 1)
        self.assertEqual(second.count, 1)
        self.assertIsNot(first.cache, second.cache)

    async def test_pickle_and_copy(self):
        service = Service(cachetools.LRUCache(maxsize=4))
        self.assertEqual(await service.get(0), 0)
        self.assertEqual(await service.get(1), 1)

        restored = pickle.loads(pickle.dumps(service, protocol=2))
        # The used cache is pickled along with the instance, so the
        # cached results are still served after restoring.
        self.assertEqual(await restored.get(0), 0)
        self.assertEqual(await restored.get(2), 2)

        copied = copy.copy(service)
        self.assertEqual(await copied.get(0), 0)

        info_service = Service(cachetools.LRUCache(maxsize=4))
        self.assertEqual(await info_service.get_info(0), 0)
        info_restored = pickle.loads(pickle.dumps(info_service, protocol=2))
        self.assertEqual(await info_restored.get_info(0), 0)


class AsyncMethodZeroSizeTest(unittest.IsolatedAsyncioTestCase):
    async def test_value_too_large(self):
        class ZeroSizeService:
            def __init__(self):
                self.cache = cachetools.Cache(maxsize=0)

            @acachedmethod(lambda self: self.cache)
            async def get(self, n):
                return n

            @acachedmethod(lambda self: self.cache, info=True)
            async def get_info(self, n):
                return n

        service = ZeroSizeService()
        self.assertEqual(await service.get(1), 1)
        self.assertEqual(len(service.cache), 0)
        self.assertEqual(await service.get_info(1), 1)
        self.assertEqual(len(service.cache), 0)
        self.assertEqual(service.get_info.cache_info().misses, 1)


class AsyncMethodCacheTest(
    unittest.IsolatedAsyncioTestCase, AsyncMethodDecoratorTestMixin
):
    def cache(self, maxsize, **kwargs):
        return Cache(maxsize, **kwargs)


class AsyncMethodLRUTest(
    unittest.IsolatedAsyncioTestCase, AsyncMethodDecoratorTestMixin
):
    def cache(self, maxsize, **kwargs):
        return cachetools.LRUCache(maxsize, **kwargs)


class AsyncMethodDictTest(
    unittest.IsolatedAsyncioTestCase, AsyncMethodDecoratorTestMixin
):
    def cache(self, maxsize, **kwargs):
        return {}


class AsyncMethodInvalidDecoratorTest(unittest.IsolatedAsyncioTestCase):
    async def test_cache_not_callable(self):
        with self.assertRaises(TypeError):
            acachedmethod({})  # type: ignore[arg-type]

    async def test_non_callable_method(self):
        with self.assertRaises(TypeError):
            acachedmethod(lambda self: {})("not a method")  # type: ignore[arg-type]


class AsyncMethodStubTypeTest(unittest.IsolatedAsyncioTestCase):
    async def test_acachedmethod_typed(self):
        class TypedService:
            def __init__(self):
                self.cache: cachetools.LRUCache[int, int] = cachetools.LRUCache(
                    maxsize=2
                )

            @acachedmethod(lambda self: self.cache)
            async def get(self, n: int) -> int:
                return n

        service = TypedService()
        result: int = await service.get(1)
        self.assertEqual(result, 1)
        class_result: int = await TypedService.get(service, 1)
        self.assertEqual(class_result, 1)
        service.get.cache_clear()

    async def test_acachedmethod_info_typed(self):
        class TypedInfoService:
            def __init__(self):
                self.cache: cachetools.Cache[int, int] = cachetools.Cache(maxsize=2)

            @acachedmethod(lambda self: self.cache, info=True)
            async def get(self, n: int) -> int:
                return n

        service = TypedInfoService()
        result: int = await service.get(1)
        info: cachetools.CacheInfo = service.get.cache_info()
        self.assertEqual(result, 1)
        self.assertEqual(info, (0, 1, 2, 1))


if __name__ == "__main__":
    unittest.main()
