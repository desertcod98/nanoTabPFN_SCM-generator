import math
import torch
import random
from distributions import log_uniform_int, geometric, bernoulli

ACTIVATIONS = (
    lambda x: x,  # identity
    torch.tanh,
    torch.relu,
    torch.sigmoid,
    torch.sin
)

def sample_batch(batch_size, max_classes):
    n_features = log_uniform_int(2, 20)
    n_rows = log_uniform_int(80, 256) # TODO make this a power of 2/4/8/16/32/64
    n_classes = log_uniform_int(2, max_classes)
    return generate_datasets(batch_size, n_rows, n_features, n_classes)

# y_dim is the number of DAG nodes that are used to divide their data into classes
# (look in discretize_y)
def generate_datasets(n_datasets, n_rows, n_features, n_classes, y_dim = 2):
    # 1) sample a directed acyclic graph (DAG) using Growing Network with Redirection with K parents
    # 2) for each unit in the graph sample a compute function (mini-MLP, decisiontree, etc) 
    #    which also takes Gaussian noise in the calculation input
    # 3) generate dataset passing Gaussian noise in the roots
    # 4) sample X and y in the units
    # 5) discretize y by choosing some splits to assign to each class
    
    X_all = torch.empty((n_datasets, n_rows, n_features), dtype=torch.float32)
    y_all = torch.empty((n_datasets, n_rows), dtype=torch.long)
    for i in range(n_datasets):
        dag = generate_DAG_with_GNR(n_features, y_dim)
        functions = generate_compute_functions(dag)
        full_dataset = generate_dataset(dag, functions, n_rows)
        indices = random.sample(range(len(dag)), n_features + y_dim)
        y_indices = indices[:y_dim]
        x_indices = indices[y_dim:]

        X = full_dataset[:, x_indices]
        y = full_dataset[:, y_indices]

        # TODO handle degenerate y (discretize_y returns None)
        y_discretized = discretize_y(y, n_classes)
        X_all[i, :, :] = X
        y_all[i, :] = y_discretized
    return (X_all, y_all)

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
    return distances.argmin(dim=1)
    

def generate_dataset(dag, functions, n_rows, root_noise_std=1, noise_std=0.1):
    dataset = torch.randn((n_rows, len(dag)))
    for node_idx, node_parents in enumerate(dag):
        if not node_parents:
            if root_noise_std != 1:
                dataset[:, node_idx] *= root_noise_std
        else:
            out = functions[node_idx](dataset[:, list(node_parents)])
            out.add_(dataset[:, node_idx], alpha=noise_std)
            std, mean = torch.std_mean(out)
            dataset[:, node_idx] = out.sub_(mean).div_(std.clamp_(min=1e-8))
    return dataset


# TODO fixed constant of hidden dimension! to be changed in the future!!
def make_mini_mlp(n_in):
    act = random.choice(ACTIVATIONS)
    hidden_dim = n_in * 2
    b1 = 1.0 / math.sqrt(n_in)
    b2 = 1.0 / math.sqrt(hidden_dim)
    w1 = torch.empty(n_in, hidden_dim).uniform_(-b1, b1)
    bias1 = torch.empty(hidden_dim).uniform_(-b1, b1)
    w2 = torch.empty(hidden_dim).uniform_(-b2, b2)
    bias2 = random.uniform(-b2, b2)
    return lambda x: act(x @ w1 + bias1) @ w2 + bias2

def make_random_decision_tree(n_in):
    # TODO tweak max tree depth
    depth = min(random.randint(1, n_in), 3)
    n_nodes = int(2**(depth + 1) - 1)
    n_splits = 2**depth - 1
    heap_tree = torch.empty(n_nodes)
    feat_to_split_idx = torch.randint(0, n_in, (n_splits,))


    def extract_splits_and_do_decisions(x):
        # for each split we sample 3 rows that will be used to do the median
        splits_three_rows_idx = torch.randint(0, x.shape[0], (n_splits, 3)) 
        
        for level in range(depth):
            first_split_idx = 2**level - 1
            last_split_idx = 2**(level + 1) - 2
            level_splits_three_rows_idx = splits_three_rows_idx[first_split_idx:last_split_idx+1]
            level_feat_idx = feat_to_split_idx[first_split_idx: last_split_idx+1]
            # level_feat_idx contains, for each split, the idx of the feature to use
            # level_splits_three_rows_idx contains, for each split, the 3 idx of the rows to do the median of
            # we need to take those 3 rows, then take the feature of those rows, then median

            # to get values_to_median (n_level_splits, 3)
            # we need the indices that we use to index x to be (n_level_splits, 3)
            # level_splits_three_rows_idx is (n_level_splits, 3)
            # level_feat_idx is (n_level_splits,), so we need to reshape and broadcast will do the rest

            level_feat_idx = level_feat_idx.reshape(-1, 1)
            values_to_median = x[level_splits_three_rows_idx, level_feat_idx]
            heap_tree[first_split_idx:last_split_idx+1] = torch.median(values_to_median, dim=1).values

        # now put random values in leaves
        first_leaf_idx = n_splits
        heap_tree[first_leaf_idx:len(heap_tree)] = torch.rand(len(heap_tree) - first_leaf_idx)

        # the heap tree is ready. evaluate the inputs on it:
        # each element in index i represents in which node of the tree the i-th row is
        current_rows_idx = torch.zeros(x.shape[0], dtype=torch.long)
        for level in range(depth):
            # x (n_rows, n_feat)
            # feat_to_split_idx (n_splits,)
            # heap_tree (n_nodes,) = (n_splits + n_leaves,)
            # goes_right has to have (n_rows,)
            rows_to_eval = torch.arange(x.shape[0])
            cols_to_eval = feat_to_split_idx[current_rows_idx]
            goes_right = (x[rows_to_eval, cols_to_eval] >= heap_tree[current_rows_idx]).long()

            # go to next node
            current_rows_idx = current_rows_idx * 2 + 1 + goes_right
        return heap_tree[current_rows_idx]

    return extract_splits_and_do_decisions
    
FUNCTIONS = (
    make_mini_mlp,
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
        max_nodes_factor = 4, 
        p_redirect = 0.3, 
        p_geometric_parent = 0.5, 
        p_root_min = 0.05, 
        p_root_max = 0.35
        ):
    # y_dim is the number of y columns
    min_n_nodes = n_features + y_dim
    n_nodes = random.randint(min_n_nodes, max_nodes_factor * min_n_nodes)

    parents = [set() for _ in range(n_nodes)]

    # we sample a p_root for this dataset that determines on average how many roots we have
    p_root = random.uniform(p_root_min, p_root_max)

    # we skip node 0 as it is always a root
    for i in range(1, n_nodes):
        if random.random() < p_root:
            continue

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