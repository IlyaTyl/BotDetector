"""Измерение RSS процесса и доступной памяти системы в МиБ."""
from threading import Event, Thread
import psutil

MIB = 1024**2


class Probe:
    def __init__(self):
        self.process = psutil.Process()
        self.start = self.peak = self.rss()
        self.available = psutil.virtual_memory().available / MIB
        self.stop = Event()
        self.thread = Thread(target=self.sample, daemon=True)

    def rss(self):
        return self.process.memory_info().rss / MIB

    def sample(self):
        while not self.stop.wait(.05):
            self.peak = max(self.peak, self.rss())
            self.available = min(self.available, psutil.virtual_memory().available / MIB)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()

    def summary(self):
        info = self.process.memory_info()
        return dict(start_mib=self.start, end_mib=self.rss(),
                    peak_sampled_mib=max(self.peak, self.rss()),
                    peak_windows_mib=getattr(info, 'peak_wset', 0)/MIB or None,
                    min_available_mib=min(self.available, psutil.virtual_memory().available/MIB),
                    total_ram_mib=psutil.virtual_memory().total/MIB)
