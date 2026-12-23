import math, random, torch

def log_uniform(low, high):
    if low >= high:
        return low
    return math.exp(random.uniform(math.log(low), math.log(high)))

def log_uniform_int(low, high):
    return int(round(log_uniform(low, high)))

def geometric(p):
    # number of trials until first success (1, 2, 3, ...)
    return int(math.log(1.0 - random.random()) / math.log(1.0 - p)) + 1

def bernoulli(p):
    return random.random() < p

# in dataset_creator we need to sample (n_splits, 3) with ints that range in (0, n_rows) 
# we need to do this without replacemente, and pytorch.randing unfortunately does not 
# have the option.
# to do this we sample 3 times from 0 to n_rows - 0, then -1, then -2
# if we encounter the same idx we sum 1 to b, and then we do the same 
# with c. if that is the same again we sum 1 to c again. 
def sample_3_distinct(n_rows, n_splits):
    """n_splits terne di indici diversi in [0, n_rows). Richiede n_rows >= 3."""
    a, b, c = (torch.randint(0, n_rows - k, (n_splits,)) for k in range(3))
    b += b >= a
    c += c >= torch.minimum(a, b)
    c += c >= torch.maximum(a, b)
    return torch.stack((a, b, c), dim=1)