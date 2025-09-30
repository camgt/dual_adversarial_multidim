import psutil
import gc
import numpy as np

class MemoryMonitor:
    def __init__(self, threshold_gb=8.0):
        self.threshold_gb = threshold_gb
        self.peak_usage = 0
        
    def check_and_cleanup(self, force_gc=False):
        process = psutil.Process()
        current_gb = process.memory_info().rss / 1024**3
        self.peak_usage = max(self.peak_usage, current_gb)
        
        if current_gb > self.threshold_gb or force_gc:
            print(f"Memory usage: {current_gb:.2f} GB (peak: {self.peak_usage:.2f} GB)")
            gc.collect()
            return True
        return False
    
    def get_available_memory_gb(self):
        return psutil.virtual_memory().available / 1024**3

