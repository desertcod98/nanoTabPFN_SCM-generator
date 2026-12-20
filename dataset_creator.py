import torch
import random
from distributions import log_uniform_int

ACTIVATIONS = (
    lambda x: x,  # identity
    torch.tanh,
    torch.relu,
    torch.sigmoid,
    torch.sin
)

def sample_batch(batch_size, max_classes):
    n_features = log_uniform_int(2, 100)
    n_rows = log_uniform_int(100, 1024) # TODO make this a power of 2/4/8/16/32/64
    n_classes = log_uniform_int(2, max_classes)
    return generate_datasets(batch_size, n_rows, n_features, n_classes)

# y_dim is the number of DAG nodes that are used to divide their data into classes
# (look in discretize_y)
@torch.no_grad() # as we use Linear at some point, torch autograd will pointlessly keep the grad in memory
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
    y_norm = (y - y.mean(dim=0, keepdim=True)) / y.std(dim=0, keepdim=True).clamp(min=1e-8)
    y_unique = y_norm.unique(dim=0)

    # 2 is the mininum number of classes, degenerate y
    if len(y_unique) < 2:
        return None

    # k = actual number of classes
    k = min(n_classes, len(y_unique))
    centroids_indexes = torch.randperm(len(y_unique))[:k]
    centroids = y_unique[centroids_indexes]

    # this is the collection of distances between each y_norm point and
    # each centroid, shape (N, M) where N is len(y_norm) and M is len(centroids)
    distances = torch.cdist(y_norm, centroids)

    # we return the list of centroids that are closest to the original points
    # to create k classes
    return distances.argmin(dim=1)
    

def generate_dataset(dag, functions, n_rows, root_noise_std=1):
    dataset = torch.empty((n_rows, len(dag)))
    for node_idx, node_parents in enumerate(dag):
        if not node_parents:
            dataset[:, node_idx] = torch.randn(n_rows) * root_noise_std
        else:
            out = functions[node_idx](dataset[:, list(node_parents)])
            dataset[:, node_idx] = (out - out.mean()) / out.std().clamp(min=1e-8)
    return dataset


# TODO fixed constant of hidden dimension! to be changed in the future!!
def make_mini_mlp(n_in):
    act = random.choice(ACTIVATIONS)
    hidden_dim = n_in * 2
    l1 = torch.nn.Linear(n_in, hidden_dim)
    l2 = torch.nn.Linear(hidden_dim, 1)
    return lambda x: l2(act(l1(x))).squeeze(-1)

FUNCTIONS = (
    make_mini_mlp,
)
def generate_compute_functions(dag, noise_std=0.1):
    functions = [None] * len(dag)
    for i, parents in enumerate(dag):

        # roots will have only noise
        if not parents:
            continue
        # n of inputs is n of parents
        f = random.choice(FUNCTIONS)(len(dag[i]))

        # add noise to all the outputs
        functions[i] = lambda x, f=f: f(x) + torch.randn(x.shape[0]) * noise_std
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

    # the 0 node is a parent by default, so we subtract 1
    n_parents_dist = torch.distributions.Geometric(probs=p_geometric_parent) 
    redirect_dist = torch.distributions.Bernoulli(probs=p_redirect)

    # we sample a p_root for this dataset that determines on average how many roots we have
    p_root = random.uniform(p_root_min, p_root_max)

    # we skip node 0 as it is always a root
    for i in range(1, n_nodes):
        if random.random() < p_root:
            continue

        # we do min as a node can only have parents in the previous ones
        n_parents = min(int(n_parents_dist.sample().item()) + 1, i)
        candidates = random.sample(range(i), n_parents)

        parents_set = set()
        for parent in candidates:
            redirect = redirect_dist.sample().item() == 1
            if redirect and parents[parent]:
                # cast to list as choice does not work on sets
                new_parent = random.choice(list(parents[parent]))
                parents_set.add(new_parent)
            else:
                parents_set.add(parent)
        parents[i] = parents_set
    return parents
    
