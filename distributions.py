import math, random

def log_uniform_int(low, high):
    if low >= high:
        return low
    return int(round(math.exp(random.uniform(math.log(low), math.log(high)))))