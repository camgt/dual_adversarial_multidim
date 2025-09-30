# %%
import numpy as np
import time
import colored_rips

from colored_rips import colored_rips
from dual_solver import solve, extract_groupings, exp_alpha, log_alpha
from utils import MemoryMonitor

memory_monitor = MemoryMonitor(threshold_gb=6.0)  # Adjust based on your system

# %%


lamb_lin = 0.02


RELOAD_DATA = True
NUM_IMAGES_x_GROUP = 50

#distance function
cost_functions = ['euclidean', 'chebyshev']
# eps_ranges = { 'euclidean': np.linspace(650, 1200, 11)}

eps_ranges = {'chebyshev': np.linspace(126,127.5,15),
              'euclidean': np.linspace(650, 1050, 15)}
alphas = [0, 0.75, 1]

# %%

data_file = 'data_MNIST.npy'


if RELOAD_DATA:
    data_images = np.load('train_images.npy')
    data_labels = np.load('train_labels.npy')
    data = [[] for i in range(4)]
    numcounts = np.zeros(4)
    subgroup = {1: 0, 4: 1, 7: 2, 9: 3}
    for i, label in enumerate(data_labels):
        ilabel = int(label)
        if ilabel in subgroup:
            if numcounts[subgroup[ilabel]] == NUM_IMAGES_x_GROUP:
                continue
            data[subgroup[ilabel]].append(data_images[i])
            numcounts[subgroup[ilabel]] += 1
        if numcounts.sum() == 4 * NUM_IMAGES_x_GROUP:
            break    
    data = [np.array(d) for d in data]
    np.save(data_file, data)
else:
    data = np.load(data_file, allow_pickle=True)




# %%

#number of classes
m = len(data)
#number of points of each class
n = np.array([d.shape[0] for d in data]).mean()
# total number of points
N = m*n


#marginal matrix
marginals = [np.ones(len(d))/(N) for d in data]


maximum_orders = [2, 3]
costs_output = {}
time_output = {}
is_solved_output = {}
np.savez('saved_data/MNIST_parameters.npz', alphas=alphas, eps_ranges=eps_ranges,  maximum_orders=maximum_orders, cost_functions=cost_functions)

for cost_function in cost_functions:
    print('===============================')
    print('Cost function:', cost_function)
    eps_vec = eps_ranges[cost_function]
    print(eps_vec)
    for maximum_order in maximum_orders:
        print('Max truncation order: ', maximum_order)
        # intial_dual = [None for _ in alphas]  # Initialize duals for warm start
        warm_start = None
        for epsilon in eps_vec:
            print(epsilon)
            thres = colored_rips(data, epsilon, maximum_order, distance=cost_function)
            groupings = extract_groupings(thres)        
            for i, alpha in enumerate(alphas):    
                s = time.time()   
                print(alpha)
                partial_cost, dual, is_solved, _ = solve(groupings, marginals, alpha=alpha, return_classifier=False, max_iter=8000, feasible_point=warm_start)
                if is_solved:
                    # Save a small perturbation of previous solution as warm_start for next search
                    warm_start = exp_alpha(dual, alpha) * (1-lamb_lin) + lamb_lin * np.ones_like(dual) 
                    e = time.time()
                    # Store results
                    time_output[(alpha, epsilon, maximum_order, cost_function)] = e-s
                    costs_output[(alpha, epsilon, maximum_order, cost_function)] = partial_cost
                    is_solved_output[(alpha, epsilon, maximum_order, cost_function)] = is_solved

                    print('Order ', maximum_order, '==> Time: ',e-s, 'Cost: ', partial_cost)
    
        # Save results
        np.savez('saved_data/MNIST_partial_costs_times.npz', costs=costs_output, times=time_output)
