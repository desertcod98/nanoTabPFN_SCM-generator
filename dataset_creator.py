import torch
import random

ACTIVATIONS = (
    lambda x: x,  # identity
    torch.tanh,
    torch.relu,
    torch.sigmoid,
    torch.sin
)

def generate_datasets(n_datasets, n_rows, n_features, n_classes):
    # 1) sample a directed acyclic graph (DAG) using Growing Network with Redirection with K parents
    # 2) for each unit in the graph sample a compute function (mini-MLP, decisiontree, etc) 
    #    which also takes Gaussian noise in the calculation input
    # 3) generate dataset passing Gaussian noise in the roots
    # 4) sample X and y in the units
    # 5) discretize y by choosing some splits to assign to each class
    dag = generate_DAG_with_GNR(n_features)
    functions = generate_compute_functions(dag)
    full_dataset = generate_dataset(dag, functions, n_rows)
    indices = random.sample(range(len(dag)), n_features + 1)
    y_idx = indices[0]
    x_indices = indices[1:]

    X = full_dataset[:, x_indices]
    y = full_dataset[:, y_idx]

def generate_dataset(dag, functions, n_rows, root_noise_std=1):
    dataset = torch.empty((n_rows, len(dag)))
    for node_idx, node_parents in enumerate(dag):
        if not node_parents:
            dataset[:, node_idx] = torch.randn(n_rows) * root_noise_std
        else:
            dataset[:, node_idx] = functions[node_idx](dataset[:, list(node_parents)])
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
        max_nodes_factor = 4, 
        p_redirect = 0.3, 
        p_geometric_parent = 0.5, 
        p_root_min = 0.05, 
        p_root_max = 0.35
        ):
    # 1 is the y column
    min_n_nodes = n_features + 1 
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
    
