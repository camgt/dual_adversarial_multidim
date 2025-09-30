import numpy as np
import cvxpy as cp
from cvxopt import matrix, solvers, spdiag, spmatrix, sparse
# import miniball
# from fast_entropic import fast_colored_rips

solvers.options['show_progress'] = False

###
# This file contains the implementation of the dual solver for adversarial risk minimization.
###

class alphaLogLossDual:
    """
    Solves the alpha-log loss function dual formulation.
    The problem is:
        - maximize sum_j f_alpha(x_j) mu_j
        subject to A x <= 1, x >= 0
    where f_alpha(x) = x^{1-alpha}* sign(1-alpha) for alpha != 1, log(x) for alpha == 1; and mu_j is the total weight of item j (including all mu^i's).
    """
    def __init__(self, A, mu , nlabels, alpha=0.5, feasible_point=None):
        """
        Args:
            A (np.ndarray): Constraint matrix (m x n)
            mu (np.ndarray): Weights for each item (n,)
            alpha (float): Fairness parameter
        """
        self.alpha = alpha
        self.A = A
        self.mu = mu
        self.n = len(mu)
        self.nlabels = nlabels
        self.feasible_point = feasible_point

    def solve_cvxopt(self, verbose = False, max_iter=1000):
        """
        Solves the alpha-log loss dual problem using cvxopt's convex programming solver (cp).
        Returns:
            x (np.ndarray): Optimal solution vector (n,)
            obj_val (float): Optimal objective value
        """
        n = self.n
        alpha = self.alpha
        mu = np.asarray(self.mu, dtype=float).reshape(-1,1)
        A = (self.A).T

        # Prepare Gx <= h for x >= 0 (use plain Python lists for indices)
        Gaux = spmatrix(-1.0, list(range(n)), list(range(n)))
        haux = matrix(0.0, (n, 1))

        if verbose:
            print( 'n: ({}), alpha: ({}), mu size: ({}), A size: ({}), G size: ({}'   .format(n, alpha, mu.shape, A.size, Gaux.size))
        # Prepare Ax <= b for the general constraint
        if A is not None:
            if isinstance(A, np.ndarray):
                # ensure float dtype and convert to cvxopt matrix
                A_mat = matrix(np.asarray(A, dtype=float))
            else:
                A_mat = A
            b = matrix(np.ones((A_mat.size[0], 1), dtype=float))

            # Combine G and A into a single matrix for cvxopt
            G = sparse([[A_mat, Gaux]])
            h = matrix([[b, haux]])     
            if verbose:    
                print( 'G size: ({}), h size: ({})'   .format(G.size, h.size))   
        else:
            A_mat = None
            b = None

        if self.feasible_point is None:
            self.feasible_point = matrix( 1.0/(n* max(G)), (n,1))
        else:
            self.feasible_point = matrix( np.asarray(self.feasible_point, dtype=float).reshape(-1,1) )

        # Define the nonlinear objective and its gradient and Hessian
        def F(x=None, z=None):
            # Provide a valid initial point and its gradient when x is None
            if x is None:
                # Initial feasible point
                return 0, self.feasible_point

            if np.any( np.array(x) <= 0):
                return None

            if alpha == 1:
                f = -np.sum(mu * np.log(x))
                Df = -mu / x
                Hf_aux = (mu / (x ** 2))
            else:
                f = -np.sum(mu * (x ** (1 - alpha) - 1) / (1 - alpha))
                Df = -mu * x ** (-alpha)
                if alpha == 0:
                    Hf_aux = np.zeros_like(x)
                else:
                    Hf_aux = mu * alpha * x ** (-alpha - 1)

            Hf = spmatrix(Hf_aux, np.arange(n), np.arange(n))

            if z is None:
                return float(f), matrix(Df.reshape((1, n)))
            else:
                # cp expects the Hessian scaled by the first dual variable z[0]
                return float(f), matrix(Df.reshape((1, n))), z[0] * Hf

        solvers.options['max_iters'] = max_iter
        if alpha == 0:
            sol = solvers.lp(-matrix(mu), G=G, h=h)
            return sol['x'], sol['primal objective']+1, sol['status']
        
        sol = solvers.cp(F=F, G=G, h=h)
        return sol['x'], sol['primal objective'], sol['status']
###

def compute_merging_cost(k, groupings):
    """
    compute_meging_cost given a set of datapoints each from a different class 
        and mass one finds the exact optimal way of merging the points together.

    :param k: number of points being considered
    :param groupings: output of basic_rips, a dictionary where the keys are the
        valid ways to merge things together
    :return: the cost to merge
    """
    
    ngroups = len(groupings)
    
    # builds a group-point incidence matrix
    incidence_matrix = np.zeros((k,ngroups))
    i = 0
    for group in groupings:

        incidence_matrix[group, i] = 1
        i += 1

    sum_matrix = matrix(incidence_matrix)
    sum_vector = matrix(np.ones(k))

    # creates a matrix-vector pair for enforcing non-negativity constraints
    non_neg_matrix = matrix(np.diag(np.ones(ngroups)*-1))
    non_neg_vector = matrix(0, (ngroups, 1), tc='d')
    
    # vector for the inner product in the LP
    objective_vector = matrix(1.0, (ngroups,1), tc='d')
    
    # solves the linear program for the assignments
    # for details see https://cvxopt.org/userguide/coneprog.html#cvxopt.solvers.lp
    sol = solvers.lp(objective_vector, non_neg_matrix, non_neg_vector, 
        A=sum_matrix, b=sum_vector)
    
    return sol['primal objective'] 


def starting_indices (npoints):
     # helper function for ease of indexing rows across colors
    start_inds = np.cumsum(npoints)# - npoints[0]
    start_inds[1:] = start_inds[0:-1]
    start_inds[0] = 0
    return start_inds



def make_sparse_sum_constraints(groupings, npoints):
    """
    make_sparse_sum_constraints generates the equality constraint matrix 
        for the optimization problem. 
    
    :param groupings: colored vietoris-rips groups, this is output by colored_rips 
    :param npoints: list of number of points for each color
    :return: A sparse matrix for enforcing the equality constraints in the LP
    """

    start_inds = starting_indices(npoints)
    def h_index(g,i):
        return start_inds[g] + i #+ g * num_total_points
    
    # for generating a sparse all-1's matrix you need two arrays
    # one for the row, and one for columns indices.
    # each row corresponds to a single point
    # and each column corresponds to a colored complex.
    row_inds = []
    col_inds = []
    
    # the matrix is filled column-by-column
    current_col = 0
    
    # each "grouping" corresponds to a group of colors being fused 
    for group in groupings:        
        # iterates over all given complexes
        complexes = groupings[group]        
        # for color in complexes:
        #     for x in groupings[group][color]:
        #         row_inds += [ x + start_inds[color] + num_total_points * (r-1) for r in group ]
        #         col_inds += [current_col]*len(group)
        #         current_col += 1

        for comp in complexes:
            # the row indices correspond to the points in the complex
            row_inds += [h_index(g,i) for (g,i) in zip(group,comp)]
            
            # each row index needs a corresponding column index
            col_inds += [current_col] * len(group)
            
            # move on to the next complex
            current_col += 1    
    
    # creates a sparse matrix compatible with cvxopt for fast LP solving
    return spmatrix(1.0, # every non-zero entry is a 1.0
                    np.array(row_inds, dtype=int), 
                    np.array(col_inds,dtype=int), 
                    tc='d') # d is required by the library


###


def extract_groupings(thresholds):
    """
    extract_groupings converts structured data from fast_colored_rips
        into the format expected by solve
        
    :param threholds: output of fast_colored_rips
    :return: a dictionary with the structure expected by solve
    """
    
    groupings = {}
    for t in thresholds:
        if len(t) > 4:
            groupings[t] = thresholds
            continue
        
        groupings[t] = list(zip(*np.nonzero(thresholds[t])))

        
    return groupings

def extract_groupings_unique(thresholds):
    """
    extract_groupings_unique converts structured data from fast_colored_rips
        into the format expected by solve
        
    :param threholds: output of fast_colored_rips
    :return: a dictionary with the structure expected by solve
    """
    
    groupings = {}
    for t in thresholds:
        if len(t) > 4:
            groupings[t] = thresholds
            continue
        

        aux =  np.nonzero(thresholds[t])
        groupings[t] = [ np.unique(x) for x in aux ]
        
    return groupings

###


def exp_alpha(x, alpha):
    '''
    Computes the generalized exponential function exp_alpha(x) based on the value of alpha.
    For alpha = 1, it computes the standard exponential function.
    For alpha != 1, it computes the generalized exponential function.
    Controls for the domain of the function to avoid invalid values.'''    
    
    # make sure alpha is larger than 0
    assert alpha >= 0

    # if alpha == 0:
    #     return x+1
    if alpha == 1:
        return np.exp(x)
    else:
        # We need to handle the domain of exp_alpha
        # We can use np.maximum/minimum to enforce this.
        if alpha < 1:
            x = np.maximum(x, -1/(1-alpha))
        # else: 
        #     x = np.minimum(x,-1/(1-alpha))
        return ( (1-alpha) * x +1)**(1/(1-alpha))


def log_alpha(x,alpha):
    '''
    Computes the generalized logarithm function log_alpha(x) based on the value of alpha.
    For alpha = 1, it computes the standard logarithm function.
    For alpha != 1, it computes the generalized logarithm function.
    Controls for the domain of the function to avoid invalid values.
    '''

    # make sure alpha is larger than 0
    assert alpha >= 0
    if alpha >= 1:
        assert np.all(x > 0)
    else:
        assert np.all(x >=0)
    if alpha == 1:
        return np.log(x)
    else:
        # We need to handle the domain of log_alpha
        # We can use np.maximum/minimum to enforce this.
        return ( x**(1-alpha) - 1)/(1-alpha)


def compute_classifier_matrix_from_groupings(groupings, b, npoints):
    """
    Computes matrix O where O[x,j] follows the mathematical definition using groupings dictionary.
    
    Args:
        groupings (dict): Dictionary where keys are tuples of group indices (subsets of [0,...,k-1])
                         and values are lists of tuples with point indices for each group
        b (np.ndarray): Vector of dual variables (phi values)
        npoints (list): Number of points in each group/class
    
    Returns:
        O (np.ndarray): Matrix of shape (sum(npoints), len(npoints)) 
    """
    k = len(npoints)  # number of classes
    total_points = sum(npoints)
    start_inds = starting_indices(npoints)
    
    # Helper function to convert (group, point_idx) to flat index
    def flat_index(group, point_idx):
        return start_inds[group] + point_idx
    
    # Helper function to get group from flat index
    def get_group_from_flat(flat_idx):
        for g in range(k):
            if start_inds[g] <= flat_idx < start_inds[g] + npoints[g]:
                return g
        return -1  # Invalid index
    
    # O = np.zeros((total_points, k))
    O = np.full((total_points, k), -np.inf)  # Initialize with -infinity
    # Fill diagonal elements first
    for flat_x in range(total_points):
        group_x = get_group_from_flat(flat_x)
        if group_x >= 0:
            O[flat_x, group_x] = b[flat_x]
    
    # Fill off-diagonal elements based on groupings
    for group_tuple in groupings:
        complexes = groupings[group_tuple]
        
        for complex_tuple in complexes:
            # Find the maximum phi value among all points in this complex
            max_phi = -np.inf
            complex_points = []
            
            # Collect all points in this complex and find max phi
            for group_idx, point_idx in zip(group_tuple, complex_tuple):
                flat_idx = flat_index(group_idx, point_idx)
                complex_points.append((flat_idx, group_idx))
                max_phi = max(max_phi, b[flat_idx])
            
            # For each point in the complex, update its values for other groups in the complex
            for flat_idx, point_group in complex_points:
                for target_group in group_tuple:
                    if target_group == point_group:
                        continue
                    O[flat_idx, target_group] = max(O[flat_idx, target_group], max_phi)
                    
    return O

def find_z(x, alpha, tol=1e-6, max_iter=100, initial_z=None):
    """
    Finds z such that sum(exp_alpha(x_i - z)) = 1 using Newton's method.
    """
    if alpha == 1:
        # For alpha = 1, we can solve this directly
        return np.log(np.sum(np.exp(x)))
    
    if initial_z is None:
        z = log_alpha(np.sum(exp_alpha(x, alpha)), alpha)
    else:
        z = initial_z

    for _ in range(max_iter):
        y = x - z          
        exp_vals = exp_alpha(y, alpha)
        f_z = np.sum(exp_vals) - 1

        # Derivative of exp_alpha(y) w.r.t y is exp_alpha(y)^alpha
        # Derivative of sum(exp_alpha(x_i - z)) w.r.t z is -sum(exp_alpha(x_i-z)^alpha)
        df_z = -np.sum(exp_vals**alpha)

        if abs(f_z) < tol:
            break
            
        if df_z == 0: # Avoid division by zero
            # This can happen if we are far from the solution,
            # e.g., all exp_vals are zero.
            # A small step in a reasonable direction can help.
            z -= np.sign(f_z) * 0.1 
            continue

        # Newton's method update
        z = z - f_z / df_z
    
    return z





def solve(groupings, weights, return_classifier = True, 
          alpha=0.5, metric='euclidean', max_iter=1000, 
          verbose = False, feasible_point=None):
    """
    solve returns the optimal measures mu_A based on the groupings and weights
    
    :param groupings: colored vietoris-rips groups, this is output by colored_rips
    :param weights: list of vectors representing the amount of mass at each point
    :param return_mu_As: whether or not to return the measures mu_A
    :param metric: distance to use if return_mu_As is set to True. Must be 
        euclidean or chebyshev
    :return: A dictionary of optimal point placements and weights
    """
    
    npoints = [len(w) for w in weights]
    
    # creates a matrix-vector pair for enforcing equality constraints
    sum_matrix = make_sparse_sum_constraints(groupings, npoints)
    sum_vector = np.concatenate(weights)
    # feasible_point=[exp_alpha(x,alpha=alpha ) for x in feasible_point] if feasible_point is not None else None
    problem = alphaLogLossDual(sum_matrix, sum_vector , len(weights),
                               alpha=alpha, feasible_point=feasible_point)


    psi, cost, status = problem.solve_cvxopt(verbose = verbose, max_iter=max_iter)
    psi = np.array(psi).flatten()
    phii = log_alpha(psi,alpha)
    is_solved = (status == 'optimal')
    if status != 'optimal':
        print("Warning: The optimization did not converge to an optimal solution. Status:", status)
    

    if not return_classifier:
        return cost, phii, is_solved, None
    
    
    # Compute the classifier matrix using groupings
    phi_star = compute_classifier_matrix_from_groupings(groupings, phii, npoints)

    
    # Find normalization constant z for each point
    z_values = np.zeros(phi_star.shape[0])
    for i in range(phi_star.shape[0]):
        z_values[i] = find_z(phi_star[i, :], alpha)


   # Compute normalized classifier
    classifier = np.zeros_like(phi_star)
    for i in range(phi_star.shape[0]):
        classifier[i, :] = exp_alpha(phi_star[i, :] - z_values[i], alpha)

    return cost, phii, is_solved, classifier



def compute_classifier_for_point(x, phii, epsilon, npoints, colored_points, alpha, metric='euclidean'):
    """
    Computes the classifier vector f(x) for a given input point x.
    
    Args:
        x (np.ndarray): Input point to classify
        phii (np.ndarray): Vector of dual variables (phi values) for all points
        epsilon (float): Distance threshold for neighborhood
        npoints (list): Number of points in each group/class
        colored_points (list): List of arrays of points, each outer element is one color
        metric (str): Distance metric to use ('euclidean' or 'chebyshev')
    
    Returns:
        f (np.ndarray): Classifier vector of length len(npoints), where f[i] is the 
                       supremum of phii values for points in class i within epsilon of x
    """
    from scipy.spatial.distance import cdist
    
    k = len(npoints)  # number of classes
    start_inds = starting_indices(npoints)
    f = np.full(k, -np.inf)  # Initialize with -infinity
    
    # For each class
    for class_idx in range(k):
        class_points = colored_points[class_idx]
        
        # Compute distances from x to all points in this class
        if metric == 'euclidean':
            distances = cdist([x], class_points, metric='euclidean')[0]
        elif metric == 'chebyshev':
            distances = cdist([x], class_points, metric='chebyshev')[0]
        else:
            raise ValueError(f"Unsupported metric: {metric}")
        
        # Find points within epsilon distance
        nearby_indices = np.where(distances < epsilon)[0]
        
        if len(nearby_indices) > 0:
            # Get the phii values for nearby points in this class
            nearby_phii_indices = start_inds[class_idx] + nearby_indices
            nearby_phii_values = phii[nearby_phii_indices]
            
            # Take the supremum (maximum) over nearby points
            faux = np.max(nearby_phii_values)
        # If no points are nearby, f[class_idx] remains -inf
            z_aux = find_z(faux, alpha)
            f[class_idx] = exp_alpha(faux - z_aux, alpha)

    return f
