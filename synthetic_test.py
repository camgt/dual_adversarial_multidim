import numpy as np
import scipy as sp
import matplotlib.pyplot as plt

import sys
import os
sys.path.append(os.path.abspath('../'))

from colored_rips import colored_rips
from dual_solver import solve, extract_groupings, extract_groupings_unique, exp_alpha


# required settings
k = 3
max_order = 4
distance = 'euclidean'


# size of perturbation
lamb_lin = 0.02


# create some basic data 
npoints = [20, 20, 20]
centers = [(-2,2),(2,2),(-2,-2)]
colored_points = []
for i in range(k):
    colored_points += [sp.stats.multivariate_normal.rvs(mean=centers[i], size=(npoints[i]))]

plt.figure(figsize=(8,6))
for i in range(k):
    plt.scatter(colored_points[i][:, 0], colored_points[i][:, 1], marker='o', label=f'group={i}')
plt.title('Colored Points by Group')
plt.legend()
plt.tight_layout()
plt.savefig('saved_data/synthetic_colored_points.png')
plt.show()



# place weights on the points
weights = [np.ones(n)/(n*len(npoints)) for n in npoints]

# parameter grids
alphas = [0, 0.25, 0.5, 0.75, 1, 1.5]
thresholds = [0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3, 3.25, 3.5, 3.75]

costs = np.zeros((len(alphas), len(thresholds)))


costs = {}
duals = {}
classifiers = {}
is_solved_dict = {}

# Save colored_points for reproducibility
np.save('saved_data/synthetic_colored_points.npy', np.array(colored_points, dtype=object))

warm_start = None
for j, threshold in enumerate(thresholds):
    # get the groupings for this threshold
    thres = colored_rips(colored_points, threshold, max_order, distance=distance)
    groupings = extract_groupings(thres)
    groupings_unique = extract_groupings_unique(thres)
    for i, alpha in enumerate(alphas):
        print(f'Alpha={alpha}, epsilon={threshold}')
        cost, dual, is_sol, classifier = solve(groupings, weights, alpha=alpha, 
                                       max_iter=10000, return_classifier=True,
                                       feasible_point=warm_start)

        if is_sol:
            warm_start = exp_alpha(dual, alpha=alpha) * (1-lamb_lin) + lamb_lin * np.ones_like(dual)  # Use the (transformed) current dual solution as a warm start for the next iteration
            costs[(alpha, threshold)] = cost
            duals[(alpha, threshold)] = dual
            classifiers[(alpha, threshold)] = classifier
        is_solved_dict[(alpha, threshold)] = is_sol
    # Save a summary file with all costs, alphas, and thresholds
    np.savez('saved_data/synthetic_summary_results.npz', costs=costs, alphas=np.array(alphas), thresholds=np.array(thresholds), duals=duals, classifiers=classifiers)
    
