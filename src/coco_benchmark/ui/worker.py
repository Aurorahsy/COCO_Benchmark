"""A fresh spawned process per confirmed job. Transport secrets only in memory."""

import asyncio
import multiprocessing
import signal
from threading import Thread

from coco_benchmark.metrics.live import LiveMetrics
from coco_benchmark.steady import execute


def _child(connection, stop, exp, specs, key):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    live = LiveMetrics(exp.plan)

    def interrupt():
        stop.wait()
        live.request_stop()

    Thread(target=interrupt, daemon=True).start()

    async def run():
        future = asyncio.create_task(execute(exp, specs, key, live=live))
        while not future.done():
            connection.send(("progress", live.snapshot()))
            await asyncio.wait([future], timeout=0.25)
        result = await future
        connection.send(("progress", live.snapshot()))
        connection.send(("finished", result))

    try:
        if stop.is_set():
            live.request_stop()
        asyncio.run(run())
    except Exception:  # noqa: BLE001 - no API errors, arguments or credentials over IPC
        connection.send(("failed", None))
    finally:
        connection.close()


class Worker:
    def __init__(self, plan):
        self.context = multiprocessing.get_context("spawn")
        self.stop = self.context.Event()
        self.state = LiveMetrics(plan).snapshot()
        self.pid = None

    def snapshot(self):
        return {**self.state, "pid": self.pid, "stopping": self.stop.is_set()}

    def request_stop(self):
        self.stop.set()

    def run(self, exp, specs, key):
        receive, send = self.context.Pipe(duplex=False)
        process = self.context.Process(target=_child, args=(send, self.stop, exp, specs, key))
        with receive:
            try:
                process.start()
                self.pid = process.pid
            finally:
                send.close()
            try:
                while True:
                    state, data = receive.recv()
                    if state == "progress":
                        self.state = data
                    elif state == "finished":
                        return data
                    else:
                        raise RuntimeError("worker failed")
            finally:
                process.join()
                process.close()
