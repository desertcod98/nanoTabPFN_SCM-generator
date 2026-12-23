import math
import torch
import random
from distributions import log_uniform, log_uniform_int, geometric, bernoulli, sample_3_distinct


def identity(x):
    return x


ACTIVATIONS = (
    identity,
    torch.tanh,
    torch.relu,
    torch.sigmoid,
    torch.sin,
)

# dataset
N_FEATURES_RANGE = (2, 20)
N_ROWS_RANGE = (80, 256)
Y_DIM = 2

# noise
ROOT_NOISE_STD = 1
NOISE_STD_RANGE = (0.05, 0.25)

# compute functions
MLP_HIDDEN_FACTOR = 2
TREE_MAX_DEPTH = 2
P_DISCRETE_ROOT = 0.15
P_CLEAN_TREE = 0.20

# we warp 30% of the columns and the coefficient of the exponent is set between 0.3 and 1.5
# we use exponential warping instead of Kumaraswamy (used in TabPFN v2 and TabICLv2)
# because it is simpler to implement
P_EXP_WARP = 0.30
EXP_WARP_RANGE = (0.3, 1.5)

# DAG
MAX_NODES_FACTOR = 1.2
P_REDIRECT = 0.3
P_GEOMETRIC_PARENT = 0.5
P_ROOT_MIN = 0.10
P_ROOT_MAX = 0.25


def sample_batch(batch_size, max_classes):
    n_features = log_uniform_int(*N_FEATURES_RANGE)
    n_rows = log_uniform_int(*N_ROWS_RANGE) # TODO make this a power of 2/4/8/16/32/64
    n_classes = log_uniform_int(2, max_classes)
    X_all, y_all = generate_datasets(batch_size, n_rows, n_features, n_classes)

    # as in TargetEncoder we choose the row of the lookup table based on the class (which for binary problems is
    # always 0 or 1) the first rows of the lookup table recieve more gradients. to fix that we create a dictionary
    # that maps each class label to a random one (e.g. 0->5) that is at most max_classes
    
    # dictionary_per_batch contains all numbers up to max_classes in a random order,
    # there is no random permutation function that works batched in pytorch so we use this
    dictionary_per_batch = torch.rand(batch_size, max_classes).argsort(dim=1)
    y_all = torch.gather(dictionary_per_batch, 1, y_all)
    return X_all, y_all

# y_dim is the number of DAG nodes that are used to divide their data into classes
# (look in discretize_y)
def generate_datasets(n_datasets, n_rows, n_features, n_classes, y_dim = Y_DIM):
    # 1) sample a directed acyclic graph (DAG) using Growing Network with Redirection with K parents
    # 2) for each unit in the graph sample a compute function (mini-MLP, decisiontree, etc) 
    #    which also takes Gaussian noise in the calculation input
    # 3) generate dataset passing Gaussian noise in the roots
    # 4) sample X and y in the units
    # 5) discretize y by choosing some splits to assign to each class
    
    X_all = torch.empty((n_datasets, n_rows, n_features), dtype=torch.float32)
    y_all = torch.empty((n_datasets, n_rows), dtype=torch.long)
    i = 0
    while i < n_datasets:
        dag = generate_DAG_with_GNR(n_features, y_dim)
        functions = generate_compute_functions(dag)
        full_dataset = generate_dataset(dag, functions, n_rows)
        x_indices, y_indices = sample_xy_indices(dag, n_features, y_dim)

        X = warp_features(full_dataset[:, x_indices])
        y = full_dataset[:, y_indices]

        y_discretized = discretize_y(y, n_classes)
        # TODO we waste computation like this, is there a better way?
        if y_discretized is None:
            continue
        X_all[i, :, :] = X
        y_all[i, :] = y_discretized
        i += 1
    return (X_all, y_all)


def sample_xy_indices(dag, n_features, y_dim):
    # pick y only among non-roots so targets always have causes
    non_roots = [node for node, parents in enumerate(dag) if len(parents) > 0]
    y_idx = random.sample(non_roots, y_dim)

    # pick X among all remaining nodes
    other_nodes = [node for node in range(len(dag)) if node not in y_idx]
    x_idx = random.sample(other_nodes, n_features)
    return x_idx, y_idx


# exponential feature warping to create heavier data distribution tails
# asymmetric tails and outliers
def warp_features(X: torch.Tensor) -> torch.Tensor:
    # apply exp(+-a * x) to a random subset of columns to get skewed / heavy-tailed distributions
    X = X.clone()
    for j in range(X.shape[1]):
        if random.random() < P_EXP_WARP:
            a = random.uniform(*EXP_WARP_RANGE)
            sign = 1.0 if random.random() < 0.5 else -1.0
            # try with -6/6 clamping TODO try other values
            X[:, j] = torch.exp((sign * a * X[:, j]).clamp(-6.0, 6.0))
    return X

# instead of discretizing 1 node, we use y_dim many nodes, to allow 
# classes to not be linearly related (if we have 3 classes A, B and C
# to transition from the A class to the C class we have to pass through
# the B class, making it so the classes have a bias between them that 
# does not reflect the data in the real world
# we use k centroids to choose the classes
def discretize_y(y: torch.Tensor, n_classes):
    # normalize different nodes to have distanes be on the same scale
    std = y.std(dim=0, keepdim=True)
    # 2 is the mininum number of classes, degenerate y
    if (std < 1e-8).all():
        return None
    y_norm = (y - y.mean(dim=0, keepdim=True)) / std.clamp(min=1e-8)

    # k = actual number of classes
    k = min(n_classes, len(y_norm))
    centroids_indexes = torch.randperm(len(y_norm))[:k]
    centroids = y_norm[centroids_indexes]

    # this is the collection of distances between each y_norm point and
    # each centroid, shape (N, M) where N is len(y_norm) and M is len(centroids)
    distances = torch.cdist(y_norm, centroids)

    # we return the list of centroids that are closest to the original points
    # to create k classes
    labels = distances.argmin(dim=1)
    if labels.unique().numel() < 2:
        return None
    return labels


def normalize(x: torch.Tensor, dim=0) -> torch.Tensor:
    std, mean = torch.std_mean(x, dim=dim, keepdim=True)
    return (x - mean) / std.clamp(min=1e-8)


def mix_noise(out: torch.Tensor, noise: torch.Tensor, noise_std: float) -> torch.Tensor:
    return (normalize(out) + noise_std * noise) / math.sqrt(1.0 + noise_std ** 2)

# the root of the dag is selected to contain discrete data with a probability
# of P_DISCRETE_ROOT
def sample_root(n_rows: int, root_noise_std: float) -> torch.Tensor:
    if random.random() < P_DISCRETE_ROOT:
        # TODO maybe change maximum range of discrete values
        n_vals = log_uniform_int(2, 20)
        return normalize(torch.randint(0, n_vals, (n_rows,)).float())
    return torch.randn(n_rows) * root_noise_std


def generate_dataset(dag, functions, n_rows, root_noise_std=ROOT_NOISE_STD):
    noise_std = log_uniform(*NOISE_STD_RANGE)
    dataset = torch.randn((n_rows, len(dag)))
    for node_idx, node_parents in enumerate(dag):
        if not node_parents:
            dataset[:, node_idx] = sample_root(n_rows, root_noise_std)
        else:
            dataset[:, node_idx] = functions[node_idx](
                dataset[:, list(node_parents)],
                dataset[:, node_idx],
                noise_std,
            )
    return dataset


# TODO fixed constant of hidden dimension! to be changed in the future!!
def make_mini_mlp(n_in):
    act = random.choice(ACTIVATIONS)
    hidden_dim = n_in * MLP_HIDDEN_FACTOR
    b1 = 1.0 / math.sqrt(n_in)
    b2 = 1.0 / math.sqrt(hidden_dim)
    w1 = torch.empty(n_in, hidden_dim).uniform_(-b1, b1)
    bias1 = torch.empty(hidden_dim).uniform_(-b1, b1)
    w2 = torch.empty(hidden_dim).uniform_(-b2, b2)
    bias2 = random.uniform(-b2, b2)
    return lambda x, noise, noise_std: mix_noise(act(x @ w1 + bias1) @ w2 + bias2, noise, noise_std)

def make_random_decision_tree(n_in):
    # TODO tweak max tree depth
    depth = random.randint(1, min(n_in, TREE_MAX_DEPTH))
    n_nodes = 2**(depth + 1) - 1
    n_splits = 2**depth - 1
    heap_tree = torch.empty(n_nodes)
    feat_to_split_idx = torch.randint(0, n_in, (n_splits,))
    clean_discrete = random.random() < P_CLEAN_TREE


    def extract_splits_and_do_decisions(x, noise, noise_std):
        # for each split we sample 3 rows that will be used to do the median
        # we do the median so at least 1 point is under and 1 is over 
        # (if they are not duplicates)
        splits_three_rows_idx = sample_3_distinct(x.shape[0], n_splits)
        
        values_to_median = x[splits_three_rows_idx, feat_to_split_idx.unsqueeze(1)]
        heap_tree[:n_splits] = torch.median(values_to_median, dim=1).values

        # now put random values in leaves
        heap_tree[n_splits:] = torch.rand(n_nodes - n_splits)

        # the heap tree is ready. evaluate the inputs on it:
        # each element in index i represents in which node of the tree the i-th row is
        current_rows_to_nodes_idx = torch.zeros(x.shape[0], dtype=torch.long)
        for _ in range(depth):
            # x (n_rows, n_feat)
            # feat_to_split_idx (n_splits,)
            # heap_tree (n_nodes,) = (n_splits + n_leaves,)
            # goes_right has to have (n_rows,)
            cols_to_eval = feat_to_split_idx[current_rows_to_nodes_idx]

            values = torch.gather(x, dim=1, index=cols_to_eval.unsqueeze(1)).squeeze(1)
            goes_right = values >= heap_tree[current_rows_to_nodes_idx]

            # go to next node
            current_rows_to_nodes_idx.mul_(2).add_(1).add_(goes_right)
        out = heap_tree[current_rows_to_nodes_idx]
        if clean_discrete:
            std, mean = torch.std_mean(out)
            if std > 1e-8:
                return (out - mean) / std
        return mix_noise(out, noise, noise_std)

    return extract_splits_and_do_decisions
    
FUNCTIONS = (
    make_mini_mlp,
    make_random_decision_tree
)
def generate_compute_functions(dag):
    functions = [None] * len(dag)
    for i, parents in enumerate(dag):

        # roots will have only noise
        if not parents:
            continue
        # n of inputs is n of parents
        functions[i] = random.choice(FUNCTIONS)(len(parents))
    return functions

def generate_DAG_with_GNR(
        n_features,
        y_dim,
        max_nodes_factor = MAX_NODES_FACTOR, 
        p_redirect = P_REDIRECT, 
        p_geometric_parent = P_GEOMETRIC_PARENT, 
        p_root_min = P_ROOT_MIN, 
        p_root_max = P_ROOT_MAX
        ):
    # y_dim is the number of y columns
    min_n_nodes = n_features + y_dim
    n_nodes = random.randint(min_n_nodes, math.floor(max_nodes_factor * min_n_nodes))

    parents = [set() for _ in range(n_nodes)]

    # place all roots at the start (0..n_roots-1) so no isolated roots appear at the end of the DAG
    p_root = random.uniform(p_root_min, p_root_max)
    n_roots = max(1, min(round(p_root * n_nodes), n_nodes - y_dim))

    for i in range(n_roots, n_nodes):

        # we do min as a node can only have parents in the previous ones
        n_parents = min(geometric(p_geometric_parent), i)
        candidates = random.sample(range(i), n_parents)

        parents_set = set()
        for parent in candidates:
            if bernoulli(p_redirect) and parents[parent]:
                # cast to list as choice does not work on sets
                new_parent = random.choice(list(parents[parent]))
                parents_set.add(new_parent)
            else:
                parents_set.add(parent)
        parents[i] = parents_set
    return parents


def get_prior_config(max_classes):
    return {
        "functions": [fn.__name__ for fn in FUNCTIONS],
        "activations": [fn.__name__ for fn in ACTIVATIONS],
        "n_features_range": list(N_FEATURES_RANGE),
        "n_rows_range": list(N_ROWS_RANGE),
        "n_classes_range": [2, max_classes],
        "y_dim": Y_DIM,
        "root_noise_std": ROOT_NOISE_STD,
        "noise_std_range": list(NOISE_STD_RANGE),
        "mlp_hidden_factor": MLP_HIDDEN_FACTOR,
        "tree_max_depth": TREE_MAX_DEPTH,
        "p_discrete_root": P_DISCRETE_ROOT,
        "p_clean_tree": P_CLEAN_TREE,
        "p_exp_warp": P_EXP_WARP,
        "exp_warp_range": list(EXP_WARP_RANGE),
        "max_nodes_factor": MAX_NODES_FACTOR,
        "p_redirect": P_REDIRECT,
        "p_geometric_parent": P_GEOMETRIC_PARENT,
        "p_root_min": P_ROOT_MIN,
        "p_root_max": P_ROOT_MAX,
        "roots_first": True,
        "y_non_root": True,
    }