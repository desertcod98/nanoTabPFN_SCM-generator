import math, random

def log_uniform_int(low, high):
    if low >= high:
        return low
    return int(round(math.exp(random.uniform(math.log(low), math.log(high)))))

def geometric(p):
    # number of trials until first success (1, 2, 3, ...)
    return int(math.log(1.0 - random.random()) / math.log(1.0 - p)) + 1

def bernoulli(p):
    return random.random() < p