import os
import time
import threading
import psutil

from contextlib import contextmanager


@contextmanager
def measure_stage(name, interval=0.01):
    process = psutil.Process(os.getpid())

    baseline = process.memory_info().rss
    peak_rss = baseline

    stop_event = threading.Event()

    def monitor():
        nonlocal peak_rss

        while not stop_event.is_set():
            try:
                rss = process.memory_info().rss
                peak_rss = max(peak_rss, rss)
            except psutil.Error:
                pass

            stop_event.wait(interval)

    monitor_thread = threading.Thread(
        target=monitor,
        daemon=True
    )

    start_time = time.perf_counter()

    monitor_thread.start()

    try:
        yield
    finally:
        stop_time = time.perf_counter()

        stop_event.set()
        monitor_thread.join()

        # Финальное измерение после завершения этапа
        try:
            peak_rss = max(
                peak_rss,
                process.memory_info().rss
            )
        except psutil.Error:
            pass

        elapsed = stop_time - start_time

        print(f"\nStage: {name}")
        print(f"Time: {elapsed:.3f} s")
        print(f"Baseline RAM: {baseline / 1024**2:.2f} MB")
        print(f"Peak RAM: {peak_rss / 1024**2:.2f} MB")
        print(
            f"Peak increase: "
            f"{max(0, peak_rss - baseline) / 1024**2:.2f} MB"
        )



