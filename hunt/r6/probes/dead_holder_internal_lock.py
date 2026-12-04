"""A worker SIGKILLed while holding the shared internal_lock wedges every other worker.

    python hunt/r6/probes/dead_holder_internal_lock.py   (Linux; what gunicorn does)

The parent plays the gunicorn master: initialize_share_data(workers=2), then
forks two workers. Worker A takes a lock and is SIGKILLed while holding it.
Worker B then calls what every file-backed commit and /documents/pipeline_status
call. Done twice: with get_internal_lock() (a plain Manager lock) and, as the
control, with a namespace lock (holder-record lease with dead-owner reclaim).
"""
import asyncio
import multiprocessing as mp
import os
import signal
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", ".."))
from lightrag.kg import shared_storage as ss  # noqa: E402


def worker_a(kind, ready):
    async def run():
        if kind == "internal":
            lock = ss.get_internal_lock()
        elif kind == "data_init":
            lock = ss.get_data_init_lock()
        else:
            lock = ss.get_namespace_lock("pipeline_status", workspace="w")
        await lock.__aenter__()
        ready.set()
        await asyncio.sleep(3600)

    asyncio.run(run())


def worker_b(kind, out):
    async def run():
        t0 = time.time()
        try:
            if kind == "internal":
                # what every JSON/NetworkX/Nano commit calls (set_all_update_flags)
                # and what GET /documents/pipeline_status calls
                await asyncio.wait_for(ss.get_all_update_flags_status(workspace="w"), 20)
            elif kind == "data_init":
                # what JsonKV/JsonDocStatus/PG storages' initialize() take
                async def init():
                    async with ss.get_data_init_lock():
                        pass
                await asyncio.wait_for(init(), 20)
            else:
                async def take():
                    async with ss.get_namespace_lock("pipeline_status", workspace="w"):
                        pass
                await asyncio.wait_for(take(), 20)
            out.put(("acquired", round(time.time() - t0, 2)))
        except asyncio.TimeoutError:
            out.put(("TIMEOUT after 20s (still blocked)", round(time.time() - t0, 2)))
        out.close(); out.join_thread()  # flush before the hard exit
        os._exit(0)  # the executor thread is parked on the dead lock forever

    asyncio.run(run())


def trial(kind):
    ready, out = mp.Event(), mp.Queue()
    a = mp.Process(target=worker_a, args=(kind, ready))
    a.start()
    ready.wait(30)
    os.kill(a.pid, signal.SIGKILL)
    a.join()
    b = mp.Process(target=worker_b, args=(kind, out))
    b.start()
    res = out.get(timeout=60)
    b.join(5)
    if b.is_alive():
        b.kill()
    print(f"{kind:9s} lock, holder SIGKILLed -> other worker: {res[0]} ({res[1]}s)", flush=True)


if __name__ == "__main__":
    mp.set_start_method("fork")
    ss.initialize_share_data(workers=2)
    print("multiprocess:", ss._is_multiprocess, "platform:", sys.platform, flush=True)
    trial("namespace")
    trial("internal")
    trial("data_init")
    os._exit(0)
