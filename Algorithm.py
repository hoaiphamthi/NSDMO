import numpy as np
from pymoo.indicators.hv import HV

class MinNormSolver:
    MAX_ITER = 250
    STOP_CRIT = 1e-16

    def _min_norm_element_from2(v1v1, v1v2, v2v2):
        """
        Analytical solution for min_{c} |cx_1 + (1-c)x_2|_2^2
        d is the distance (objective) optimzed
        v1v1 = <x1,x1>
        v1v2 = <x1,x2>
        v2v2 = <x2,x2>
        """
        if v1v2 >= v1v1:
            # Case: Fig 1, third column
            gamma = 0.999
            cost = v1v1
            return gamma, cost
        if v1v2 >= v2v2:
            # Case: Fig 1, first column
            gamma = 0.001
            cost = v2v2
            return gamma, cost
        # Case: Fig 1, second column
        gamma = -1.0 * ( (v1v2 - v2v2) / (v1v1+v2v2 - 2*v1v2) )
        cost = v2v2 + gamma*(v1v2 - v2v2)
        return gamma, cost

    def _min_norm_2d(vecs, dps):
        """
        Find the minimum norm solution as combination of two points
        This solution is correct if vectors(gradients) lie in 2D
        ie. min_c |\sum c_i x_i|_2^2 st. \sum c_i = 1 , 1 >= c_1 >= 0 for all i, c_i + c_j = 1.0 for some i, j
        """
        dmin = 1e12
        for i in range(len(vecs)):
            for j in range(i+1,len(vecs)):
                if (i,j) not in dps:
                    dps[(i, j)] = 0.0
                    dps[(i,j)] = np.dot(vecs[i], vecs[j])
                    dps[(j, i)] = dps[(i, j)]
                if (i,i) not in dps:
                    dps[(i, i)] = 0.0
                    dps[(i,i)] = np.dot(vecs[i], vecs[i])
                if (j,j) not in dps:
                    dps[(j, j)] = 0.0   
                    dps[(j, j)] = np.dot(vecs[j], vecs[j])
                c,d = MinNormSolver._min_norm_element_from2(dps[(i,i)], dps[(i,j)], dps[(j,j)])
                if d < dmin:
                    dmin = d
                    sol = [(i,j),c,d]
        return sol, dps

    def _projection2simplex(y):
        """
        Given y, it solves argmin_z |y-z|_2 st \sum z = 1 , 1 >= z_i >= 0 for all i
        """
        m = len(y)
        sorted_y = np.flip(np.sort(y), axis=0)
        tmpsum = 0.0
        tmax_f = (np.sum(y) - 1.0)/m
        for i in range(m-1):
            tmpsum+= sorted_y[i]
            tmax = (tmpsum - 1)/ (i+1.0)
            if tmax > sorted_y[i+1]:
                tmax_f = tmax
                break
        return np.maximum(y - tmax_f, np.zeros(y.shape))
    
    def _next_point(cur_val, grad, n):
        proj_grad = grad - ( np.sum(grad) / n )
        tm1 = -1.0*cur_val[proj_grad<0]/proj_grad[proj_grad<0]
        tm2 = (1.0 - cur_val[proj_grad>0])/(proj_grad[proj_grad>0])
        
        skippers = np.sum(tm1<1e-7) + np.sum(tm2<1e-7)
        t = 1
        if len(tm1[tm1>1e-7]) > 0:
            t = np.min(tm1[tm1>1e-7])
        if len(tm2[tm2>1e-7]) > 0:
            t = min(t, np.min(tm2[tm2>1e-7]))

        next_point = proj_grad*t + cur_val
        next_point = MinNormSolver._projection2simplex(next_point)
        return next_point

    def find_min_norm_element(vecs):
        """
        Given a list of vectors (vecs), this method finds the minimum norm element in the convex hull
        as min |u|_2 st. u = \sum c_i vecs[i] and \sum c_i = 1.
        It is quite geometric, and the main idea is the fact that if d_{ij} = min |u|_2 st u = c x_i + (1-c) x_j; the solution lies in (0, d_{i,j})
        Hence, we find the best 2-task solution, and then run the projected gradient descent until convergence
        """
        # Solution lying at the combination of two points
        dps = {}
        init_sol, dps = MinNormSolver._min_norm_2d(vecs, dps)
        
        n=len(vecs)
        sol_vec = np.zeros(n)
        sol_vec[init_sol[0][0]] = init_sol[1]
        sol_vec[init_sol[0][1]] = 1 - init_sol[1]

        if n < 3:
            # This is optimal for n=2, so return the solution
            return sol_vec , init_sol[2]
    
        iter_count = 0

        grad_mat = np.zeros((n,n))
        for i in range(n):
            for j in range(n):
                grad_mat[i,j] = dps[(i, j)]
                
        while iter_count < MinNormSolver.MAX_ITER:
            grad_dir = -1.0*np.dot(grad_mat, sol_vec)
            new_point = MinNormSolver._next_point(sol_vec, grad_dir, n)
            # Re-compute the inner products for line search
            v1v1 = 0.0
            v1v2 = 0.0
            v2v2 = 0.0
            for i in range(n):
                for j in range(n):
                    v1v1 += sol_vec[i]*sol_vec[j]*dps[(i,j)]
                    v1v2 += sol_vec[i]*new_point[j]*dps[(i,j)]
                    v2v2 += new_point[i]*new_point[j]*dps[(i,j)]
            nc, nd = MinNormSolver._min_norm_element_from2(v1v1, v1v2, v2v2)
            new_sol_vec = nc*sol_vec + (1-nc)*new_point
            change = new_sol_vec - sol_vec
            if np.sum(np.abs(change)) < MinNormSolver.STOP_CRIT:
                return sol_vec, nd
            sol_vec = new_sol_vec   
        return sol_vec, nd

    def find_min_norm_element_FW(vecs):
        """
        Given a list of vectors (vecs), this method finds the minimum norm element in the convex hull
        as min |u|_2 st. u = \sum c_i vecs[i] and \sum c_i = 1.
        It is quite geometric, and the main idea is the fact that if d_{ij} = min |u|_2 st u = c x_i + (1-c) x_j; the solution lies in (0, d_{i,j})
        Hence, we find the best 2-task solution, and then run the Frank Wolfe until convergence
        """
        # Solution lying at the combination of two points
        dps = {}
        init_sol, dps = MinNormSolver._min_norm_2d(vecs, dps)
        
        n=len(vecs)
        sol_vec = np.zeros(n)
        sol_vec[init_sol[0][0]] = init_sol[1]
        sol_vec[init_sol[0][1]] = 1 - init_sol[1]

        if n < 3:
            # This is optimal for n=2, so return the solution
            return sol_vec , init_sol[2]
    
        iter_count = 0

        grad_mat = np.zeros((n,n))
        for i in range(n):
            for j in range(n):
                grad_mat[i,j] = dps[(i, j)]
        
        while iter_count < MinNormSolver.MAX_ITER:
            t_iter = np.argmin(np.dot(grad_mat, sol_vec))

            v1v1 = np.dot(sol_vec, np.dot(grad_mat, sol_vec))
            v1v2 = np.dot(sol_vec, grad_mat[:, t_iter])
            v2v2 = grad_mat[t_iter, t_iter]

            nc, nd = MinNormSolver._min_norm_element_from2(v1v1, v1v2, v2v2)
            new_sol_vec = nc*sol_vec
            new_sol_vec[t_iter] += 1 - nc

            change = new_sol_vec - sol_vec
            if np.sum(np.abs(change)) < MinNormSolver.STOP_CRIT:
                return sol_vec, nd
            sol_vec = new_sol_vec
            iter_count += 1
        return sol_vec, nd

# algorithm
def NSDMO1(F,m, grad_F, x_0, epsilon=2*1e-8, max_iter=500):
    eta_0 = 0.99
    eta_1 = 0.98
    gamma = 1
    t_k_mean = []
    lambda_0 = MinNormSolver.find_min_norm_element_FW(grad_F(x_0))[0]
    d_0 = -np.sum(lambda_0[:, np.newaxis]* grad_F(x_0), axis=0)
    if  np.linalg.norm(d_0)**2 < epsilon:
        return x_0, 0, 0
    else:
        t_k = armijo_line_search(F, x_0, d_0, grad_F(x_0))
        x_k = x_0 + t_k * d_0
        x_k_pre = x_0
        grad_xk_pre = grad_F(x_k)
        t_k_mean.append(t_k)
        for k in range(1, max_iter):
            # Compute λk:
            lambda_k = MinNormSolver.find_min_norm_element_FW(grad_F(x_k))[0]
            # Compute dk
            d_k = -np.sum(lambda_k[:, np.newaxis] * grad_F(x_k), axis=0)
            # Check dk
            if np.linalg.norm(d_k)**2 < epsilon:
                return x_k, k, np.mean(t_k_mean)      
            else:
                x_k_pre = x_k
                x_k = x_k + t_k * d_k 
                # Compute stepsize
                # VP
                norm_delta_xk = np.linalg.norm(x_k - x_k_pre)
                cond2 = (eta_0 / t_k) *norm_delta_xk**2
                #VT
                grad_xk = grad_F(x_k)
                cond1 = np.sum(lambda_k * np.dot(grad_xk - grad_xk_pre, x_k - x_k_pre))
                if cond1 > cond2:
                    t_k = eta_1*norm_delta_xk**2/cond1
                else:  
                    vareps_k = gamma*(0.9)**k
                    t_k = (1 + vareps_k)*t_k 
                t_k_mean.append(t_k)
                grad_xk_pre = grad_xk
        return x_k, k, np.mean(t_k_mean)
    
def NSDMO2(F,m, grad_F, x_0, epsilon=2*1e-8, max_iter=500):
    eta_0 = 0.99
    eta_1 = 0.98
    alpha = 1.2
    beta = 4
    t_k_mean = []
    lambda_0 = MinNormSolver.find_min_norm_element_FW(grad_F(x_0))[0]
    d_0 = -np.sum(lambda_0[:, np.newaxis]* grad_F(x_0), axis=0)
    if  np.linalg.norm(d_0)**2 < epsilon:
        return x_0, 0, 0
    else:
        t_k = armijo_line_search(F, x_0, d_0, grad_F(x_0))
        #t_k = 1
        x_k = x_0 + t_k * d_0
        x_k_pre = x_0
        grad_xk_pre = grad_F(x_k)
        t_k_mean.append(t_k)
        for k in range(1, max_iter):
            # Compute λk:
            lambda_k = MinNormSolver.find_min_norm_element_FW(grad_F(x_k))[0]
            # Compute dk
            d_k = -np.sum(lambda_k[:, np.newaxis] * grad_F(x_k), axis=0)
            # Check dk
            if np.linalg.norm(d_k)**2 < epsilon:               
                return x_k, k, np.mean(t_k_mean) 
            else:
                x_k_pre = x_k
                x_k = x_k + t_k * d_k 
                # Compute stepsize
                # VP
                norm_delta_xk = np.linalg.norm(x_k - x_k_pre)
                cond2 = (eta_0 / t_k) *norm_delta_xk**2
                #VT
                grad_xk = grad_F(x_k)
                cond1 = max(abs(np.dot(grad_xk[i] - grad_xk_pre[i],x_k - x_k_pre)) for i in range(m))
                if cond1 > cond2:
                    t_k = eta_1*norm_delta_xk**2/cond1
                else:  
                    vareps_k = alpha*(np.log(k))**beta/k**1.1
                    t_k = (1 + vareps_k)*t_k 
                t_k_mean.append(t_k)
                grad_xk_pre = grad_xk
        return x_k, k, np.mean(t_k_mean)  
    
def NSDMO3(F,m, grad_F, x_0, epsilon=2*1e-8, max_iter=500):
    eta_0 = 0.99
    eta_1 = 0.98
    gamma = 1
    t_k_mean = []
    lambda_0 = MinNormSolver.find_min_norm_element_FW(grad_F(x_0))[0]
    d_0 = -np.sum(lambda_0[:, np.newaxis]* grad_F(x_0), axis=0)
    if  np.linalg.norm(d_0)**2 < epsilon:
        return x_0, 0, 0
    else:
        t_k = armijo_line_search(F, x_0, d_0, grad_F(x_0))
        x_k = x_0 + t_k * d_0
        x_k_pre = x_0
        grad_xk_pre = grad_F(x_k)
        t_k_mean.append(t_k)
        for k in range(1, max_iter):
            # Compute λk:
            lambda_k = MinNormSolver.find_min_norm_element_FW(grad_F(x_k))[0]
            # Compute dk
            d_k = -np.sum(lambda_k[:, np.newaxis] * grad_F(x_k), axis=0)
            # Check dk
            if np.linalg.norm(d_k)**2 < epsilon:
                return x_k, k, np.mean(t_k_mean) 
            else:
                x_k_pre = x_k
                x_k = x_k + t_k * d_k 
                # Compute stepsize
                # VP
                norm_delta_xk = np.linalg.norm(x_k - x_k_pre)
                cond2 = (eta_0 / t_k) *norm_delta_xk
                #VT
                grad_xk = grad_F(x_k)
                cond1 = np.sum(lambda_k * np.linalg.norm(grad_xk - grad_xk_pre, axis=1))
                if cond1 > cond2:
                    t_k = eta_1*norm_delta_xk/cond1
                else:  
                    vareps_k = gamma*(0.9)**k
                    t_k = (1 + vareps_k)*t_k 
                t_k_mean.append(t_k)
                grad_xk_pre = grad_xk
        return x_k, k, np.mean(t_k_mean)


def NSDMO4(F, m, grad_F, x_0, epsilon=2*1e-8, max_iter=500):
    eta_0 = 0.99
    eta_1 = 0.98
    alpha = 1.2
    beta = 4
    t_k_mean= []
    lambda_0 = MinNormSolver.find_min_norm_element_FW(grad_F(x_0))[0]
    d_0 = -np.sum(lambda_0[:, np.newaxis]* grad_F(x_0), axis=0)
    if  np.linalg.norm(d_0)**2 < epsilon:
        return x_0, 0, 0
    else:
        t_k = armijo_line_search(F, x_0, d_0, grad_F(x_0))
        x_k = x_0 + t_k * d_0
        x_k_pre = x_0
        grad_xk_pre = grad_F(x_k)
        t_k_mean.append(t_k)
        for k in range(1, max_iter):
            # Compute λk:
            lambda_k = MinNormSolver.find_min_norm_element_FW(grad_F(x_k))[0]
            # Compute dk
            d_k = -np.sum(lambda_k[:, np.newaxis] * grad_F(x_k), axis=0)
            # Check dk
            if np.linalg.norm(d_k)**2 < epsilon:
                return x_k, k, np.mean(t_k_mean) 
            else:
                x_k_pre = x_k
                x_k = x_k + t_k * d_k 
                # Compute stepsize
                # VP
                norm_delta_xk = np.linalg.norm(x_k - x_k_pre)
                cond2 = (eta_0 / t_k) *norm_delta_xk
                #VT
                grad_xk = grad_F(x_k)
                cond1 = max(np.linalg.norm(grad_xk[i] - grad_xk_pre[i]) for i in range(m))
                if cond1 > cond2:
                    t_k = eta_1*norm_delta_xk/cond1
                else:   
                    vareps_k = alpha*(np.log(k))**beta/k**1.1
                    t_k = (1 + vareps_k)*t_k 
                t_k_mean.append(t_k)
                grad_xk_pre = grad_xk
        return x_k, k, np.mean(t_k_mean)

#SDMO
def SDMO(F,m, grad_F, x_0, epsilon=2*1e-8, max_iter=500):
    x_k = x_0
    t_k = []
    for k in range(max_iter):
        # Compute λk:
        lambda_k = MinNormSolver.find_min_norm_element_FW(grad_F(x_k))[0]
        # Compute dk
        d_k = -np.sum(lambda_k[:, np.newaxis] * grad_F(x_k), axis=0)
        # Check dk
        
        if np.linalg.norm(d_k)**2 < epsilon:
            return x_k, k, np.mean(t_k) if t_k else 0           
        else:            
            beta_k = armijo_line_search(F, x_k, d_k, grad_F(x_k))
            x_k = x_k + beta_k * d_k  
            t_k.append(beta_k)
    return x_k, k, np.mean(t_k)

    
def BBDMO(F,m, grad_F, x_0, epsilon=2*1e-8, max_iter=500):
    x_k = x_0
    t_k = []
    x_k_pre = 0
    for k in range(max_iter):
        # Compute alpha_k
        if k == 0:
            grad_F_new = grad_F(x_k)
        else:
            alpha_k = find_alpha_k_BBDMO(F,m,x_k, x_k_pre, grad_F)
            # Compute new gradient
            grad_F_new = grad_F(x_k)/alpha_k[:, np.newaxis]
        # Compute λk:
        lambda_k = MinNormSolver.find_min_norm_element_FW(grad_F_new)[0]
        # Compute dk
        d_k = -np.sum(lambda_k[:, np.newaxis] * grad_F_new, axis=0)
        # Update x_k_pre
        x_k_pre = x_k          
        if np.linalg.norm(d_k)**2 < epsilon:
            return x_k, k, np.mean(t_k) if t_k else 0
        else:
            beta_k = armijo_line_search(F, x_k, d_k, grad_F(x_k))
            x_k = x_k + beta_k * d_k  
            t_k.append(beta_k)
    return x_k, k, np.mean(t_k)
    
def armijo_line_search(F, x_k, d_k, grad_F, sigma=1e-4, gamma=0.5):
    beta = 1.0
    while np.any(F(x_k + beta * d_k) >  F(x_k) + sigma * beta * (grad_F@ d_k)):
        beta *= gamma
        if beta < 1e-4:
            break
    return beta

def find_alpha_k_BBDMO(F,m, x_k, x_k_pre, grad_F):
    alpha_min = 0.001
    alpha_max = 1000
    
    s_k = x_k - x_k_pre  
    grad_F_xk = grad_F(x_k)
    grad_F_xk_pre = grad_F(x_k_pre)
    
    y_k = grad_F_xk - grad_F_xk_pre
    
    alpha_k = np.zeros(m)
    for i in range(m):
        dot_product = np.dot(s_k, y_k[i, :])
        norm_s = np.linalg.norm(s_k)
        norm_y = np.linalg.norm(y_k[i, :])
        if dot_product > 0:
            alpha_k[i] = max(alpha_min, min(dot_product / (norm_s ** 2), alpha_max))
        elif dot_product < 0:
            alpha_k[i] = max(alpha_min, min(norm_y / norm_s, alpha_max))
        else:
            alpha_k[i] = alpha_min
    return alpha_k

class computePoints:
    @staticmethod
    def find_nondominated_points(f_opt):
        n = len(f_opt)
        X_E = set(range(n))  # Initialize with all points
        eliminated = set()
        for i in range(n - 1):
            for j in range(i + 1, n):
                if np.all(f_opt[i] <= f_opt[j]) and np.any(f_opt[i] < f_opt[j]):
                    X_E.discard(j)
                    eliminated.add(j)
                elif np.all(f_opt[j] <= f_opt[i]) and np.any(f_opt[j] < f_opt[i]):
                    X_E.discard(i)
                    eliminated.add(i)
                    break
        nondominated_points = [f_opt[i] for i in X_E]
        return nondominated_points

    @staticmethod
    def compute_hypervolume(f_nondominated, reference_point):
        f_nondominated = np.array(f_nondominated)
        reference_point = np.array(reference_point)
        if f_nondominated.shape[0] == 0:
            return 0.0
        hv = HV(ref_point=reference_point)
        return hv(f_nondominated)

    @staticmethod
    def compute_metrics(f_opts, x_opts, methods):
        metrics = {}
        results = {}

        # method_nondominated
        method_nondominated = {}
        for method in methods:
            solutions_f = np.array(f_opts[method])
            method_nondominated[method] = computePoints.find_nondominated_points(solutions_f)

        # all_nondominated 
        all_nondominated = [p for method in methods for p in method_nondominated[method]]
        F_nondominated = computePoints.find_nondominated_points(all_nondominated)
        
        # reference points of HV
        reference_point = np.max(np.vstack(all_nondominated), axis=0) + 1

        for method in methods:
            solutions_f = np.array(f_opts[method])
            solutions_x = np.array(x_opts[method])
            
            # method_nondominated
            F_method = np.array(method_nondominated[method])
            indices = np.array(
                [i for i in range(len(solutions_f)) if any(np.all(solutions_f[i] == q) for q in F_method)],
                dtype=int
            )
            X_method = solutions_x[indices] if len(indices) > 0 else np.array([])

            num_nondominated = len(F_method)

            # Purity
            F_method_filtered = np.array([p for p in F_method if any(np.all(p == q) for q in F_nondominated)])
            purity_metric = len(F_method_filtered) / num_nondominated if num_nondominated > 0 else 0

            # Hypervolume
            hv_metric = computePoints.compute_hypervolume(F_method, reference_point) if reference_point is not None else 0

            # IGD+
            if num_nondominated > 0 and len(F_nondominated) > 0:
                distances = []
                for b in F_nondominated:
                    # modified distance: clip phần tử âm về 0
                    diff = (F_method - b).clip(0, None)
                    d = np.linalg.norm(diff, axis=1).min()
                    distances.append(d)
                igd_metric = np.mean(distances)
            else:
                igd_metric = float("inf")

            metrics[method] = {
                "Purity": purity_metric,
                "N": num_nondominated,
                "Hypervolume": hv_metric,
                "IGD": igd_metric
            }

            results[method] = {
                "F_nondominated": F_method,
                "X_nondominated": X_method
            }

        return metrics, results



