"""A fresh spawned process per confirmed job. Transport secrets only in memory."""

import asyncio
import multiprocessing
import signal
from threading import Event, Thread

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
            if connection.poll():
                token, payload = connection.recv()
                try:
                    response = live.adjust(payload)
                except (ValueError, TypeError, OverflowError) as exc:
                    response = {"error": str(exc)}
                connection.send(("adjusted", (token, response)))
            connection.send(("progress", live.snapshot()))
            await asyncio.wait([future], timeout=0.15)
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
        self.connection = None
        self.ack = Event()
        self.sequence = 0
        self.response = None

    def snapshot(self):
        return {**self.state, "pid": self.pid, "stopping": self.stop.is_set()}

    def request_stop(self):
        self.stop.set()

    def adjust(self, payload):
        connection = self.connection
        if not self.state.get("adjustable") or not connection or self.stop.is_set():
            raise ValueError("当前轮次暂时无法调整")
        self.sequence += 1
        self.response = None
        self.ack.clear()
        try:
            connection.send((self.sequence, payload))
        except (OSError, EOFError):
            raise ValueError("任务已结束") from None
        if not self.ack.wait(4) or not self.response:
            raise ValueError("调整未确认，请检查当前任务状态")
        return self.response

    def run(self, exp, specs, key):
        receive, send = self.context.Pipe()
        process = self.context.Process(target=_child, args=(send, self.stop, exp, specs, key))
        with receive:
            try:
                process.start()
                self.pid = process.pid
                self.connection = receive
            finally:
                send.close()
            try:
                while True:
                    state, data = receive.recv()
                    if state == "progress":
                        self.state = data
                    elif state == "adjusted":
                        token, response = data
                        if token == self.sequence:
                            self.response = response
                            self.ack.set()
                    elif state == "finished":
                        return data
                    else:
                        raise RuntimeError("worker failed")
            finally:
                self.connection = None
                self.ack.set()
                process.join()
                process.close()
