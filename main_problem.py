import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from matplotlib.ticker import MaxNLocator,FuncFormatter,LogLocator, NullLocator
from tabulate import tabulate
from collections import defaultdict
from Algorithm import SDMO, BBDMO, NSDMO1, NSDMO2, NSDMO3, NSDMO4, computePoints

class Function:
    
    def SSFYY2(x):
        f1 = 10 + x**2 -10*np.cos(x*np.pi/2)
        f2 = (x-4)**2
        return np.array([f1, f2])
    
    def PNR(x):
        f1 = x[0]**4 + x[1]**4 - x[0]**2 + x[1]**2 - 10*x[0]*x[1] + 0.25*x[0] + 20
        f2 = (x[0] - 1)**2 + x[1]**2
        return np.array([f1, f2])
    
    def Imbalance1(x):
        f1 = 0.1*x[0]**2 + 10*x[1]**2 
        f2 = (x[0]-50)**2 + 100*(x[1]+50)**2
        return np.array([f1, f2])
    
    def Imbalance2(x):
        f1 = x[0]**2 + x[1]**2 
        f2 = 100*(x[0]-50)**2 + 100*(x[1]+50)**2
        return np.array([f1, f2])
    
    def Hil(x):
        a_x = (2 * np.pi / 360) * (45 + 40 * np.sin(2 * np.pi * x[0]) + 25 * np.sin(2 * np.pi * x[1]))
        b_x = 1 + 0.5 * np.cos(2 * np.pi * x[0])

        f1 = np.cos(a_x) * b_x
        f2 = np.sin(a_x) * b_x
        return np.array([f1, f2])
    
    def FF1(x):
        f1 = 1 - np.exp(-(x[0]-1)**2-(x[1]+1)**2)
        f2 = 1 - np.exp(-(x[0]+1)**2-(x[1]-1)**2)
        return np.array([f1, f2])
        
    def SP1(x):
        f1 = (x[0]-1)**2 + (x[0]-x[1])**2
        f2 = (x[1]-3)**2 + (x[0]-x[1])**2
        return np.array([f1, f2])
    
    def VU1(x):
        f1 = 1/(x[0]**2 + x[1]**2 + 1)
        f2 = x[0]**2 + 3*x[1]**2 + 1
        return np.array([f1, f2])
        
    def SD(x):
        f1 = 2 * x[0] + np.sqrt(2) * x[1] + np.sqrt(2) * x[2] + x[3]
        f2 = 2 / x[0] + (2 * np.sqrt(2)) / x[1] + (2 * np.sqrt(2)) / x[2] + 2 / x[3]
        return np.array([f1, f2])
    
    def DD1(x):
        f1 = x[0]**2 + x[1]**2  + x[2]**2 + x[3]**2 + x[4]**2
        f2 = 3*x[0] + 2*x[1] - x[2]/3 + 0.01*(x[3]-x[4])**3
        return np.array([f1, f2])
    
    def JOS1(x):
        f1 = np.mean(x**2)       
        f2 = np.mean((x - 2)**2)
        return np.array([f1, f2])
        
    def MHHM1(x):
        f1 = (x-0.8)**2
        f2 = (x-0.85)**2
        f3 = (x-0.9)**2
        return np.array([f1, f2, f3])
    
    def IKK1(x):
        f1 = x[0]**2
        f2 = (x[0]-20)**2
        f3 = x[1]**2
        return np.array([f1, f2, f3])
   
    def AP1(x):
        f1 = (1/4)*((x[0]-1)**4 + 2*(x[1]-2)**4)
        f2 = np.exp((x[0]+x[1])/2) + x[0]**2 + x[1]**2
        f3 = (np.exp(-x[0]) + 2*np.exp(-x[1]))/6
        return np.array([f1, f2, f3])
    
    def AP4(x):
        f1 = ((x[0]-1)**4 + 2*(x[1]-2)**4 + 3*(x[2]-3)**4)/9
        f2 = np.exp((x[0]+x[1]+x[2])/3) + x[0]**2 + x[1]**2 + x[2]**2
        f3 = (3*np.exp(-x[0]) + 4*np.exp(-x[1]) + 3*np.exp(-x[2]))/12
        return np.array([f1, f2, f3])
    
    def MGH26a(x):
        f1 = 3 - np.sum(np.cos(x)) + 1 * (1 - np.cos(x[0])) - np.sin(x[0])
        f2 = 3 - np.sum(np.cos(x)) + 2 * (1 - np.cos(x[1])) - np.sin(x[1])
        f3 = 3 - np.sum(np.cos(x)) + 3 * (1 - np.cos(x[2])) - np.sin(x[2])     
        return np.array([f1, f2, f3])
 
    def FDS(x):
        n = len(x)
        i = np.arange(1, n+1)  
        f1 = np.sum(i * (x[i-1] - i) ** 4) / n**2  
        f2 = np.exp(np.sum(x) / n) + np.linalg.norm(x, 2) ** 2  
        f3 = np.sum(i * (n - i + 1) * np.exp(-x)) / (n * (n + 1))
        return np.array([f1, f2, f3])
   
    def TRIDIA2(x):
        f1 = (2 * x[0] - 1)**2 + x[1]**2
        f2 = 2 * (2 * x[0] - x[1])**2 - 1 * x[0]**2 + 2 * x[1]**2
        f3 = 3 * (2 * x[1] - x[2])**2 - 2 * x[1]**2 + 3 * x[2]**2
        f4 = 4 * (2 * x[2] - x[3])**2 - 3 * x[2]**2
        return np.array([f1, f2, f3, f4]) 
    
    def MGH26b(x):
        f1 = 4 - np.sum(np.cos(x)) + 1 * (1 - np.cos(x[0])) - np.sin(x[0])
        f2 = 4 - np.sum(np.cos(x)) + 2 * (1 - np.cos(x[1])) - np.sin(x[1])
        f3 = 4 - np.sum(np.cos(x)) + 3 * (1 - np.cos(x[2])) - np.sin(x[2])
        f4 = 4 - np.sum(np.cos(x)) + 4 * (1 - np.cos(x[3])) - np.sin(x[3])     
        return np.array([f1, f2, f3, f4])
    
    def MGH26c(x):
        f1 = 5 - np.sum(np.cos(x)) + 1 * (1 - np.cos(x[0])) - np.sin(x[0])
        f2 = 5 - np.sum(np.cos(x)) + 2 * (1 - np.cos(x[1])) - np.sin(x[1])
        f3 = 5 - np.sum(np.cos(x)) + 3 * (1 - np.cos(x[2])) - np.sin(x[2])
        f4 = 5 - np.sum(np.cos(x)) + 4 * (1 - np.cos(x[3])) - np.sin(x[3]) 
        f5 = 5 - np.sum(np.cos(x)) + 5 * (1 - np.cos(x[4])) - np.sin(x[4])
        return np.array([f1, f2, f3, f4, f5])  
    
class Gradient:
    
    def SSFYY2(x):
        df1_dx = 2*x + (10*np.pi/2)*np.sin(x*np.pi/2)
        df2_dx = 2*(x-4)
        return np.array([df1_dx, df2_dx])
    
    def PNR(x):
        df1_dx = np.array([4*x[0]**3 - 2*x[0] - 10*x[1] + 0.25, 4*x[1]**3 + 2*x[1] - 10*x[0]])
        df2_dx = np.array([2*(x[0]-1), 2*x[1]])
        return np.array([df1_dx, df2_dx])
    
    def Imbalance1(x):
        df1_dx = np.array([0.2 * x[0], 20 * x[1]])
        df2_dx = np.array([2 * (x[0] - 50), 200 * (x[1] + 50)])
        return np.array([df1_dx, df2_dx])
    
    def Imbalance2(x):
        df1_dx = np.array([2 * x[0], 2 * x[1]])
        df2_dx = np.array([200 * (x[0] - 50), 200 * (x[1] + 50)])
        return np.array([df1_dx, df2_dx])
    
    def Hil(x):
        factor = np.pi / 180

        a_x = factor * (45 + 40 * np.sin(2 * np.pi * x[0]) + 25 * np.sin(2 * np.pi * x[1]))
        b_x = 1 + 0.5 * np.cos(2 * np.pi * x[0])

        da_dx0 = factor * 40 * np.cos(2 * np.pi * x[0]) * 2 * np.pi
        da_dx1 = factor * 25 * np.cos(2 * np.pi * x[1]) * 2 * np.pi
        db_dx0 = -0.5 * 2 * np.pi * np.sin(2 * np.pi * x[0])

        df1_dx0 = -np.sin(a_x) * da_dx0 * b_x + np.cos(a_x) * db_dx0
        df1_dx1 = -np.sin(a_x) * da_dx1 * b_x

        df2_dx0 = np.cos(a_x) * da_dx0 * b_x + np.sin(a_x) * db_dx0
        df2_dx1 = np.cos(a_x) * da_dx1 * b_x
    
        return np.array([[df1_dx0, df1_dx1], [df2_dx0, df2_dx1]])  
    
    def FF1(x):
        df1_dx0 = 2 * (x[0] - 1) * np.exp(-(x[0] - 1) ** 2 - (x[1] + 1) ** 2)
        df1_dx1 = 2 * (x[1] + 1) * np.exp(-(x[0] - 1) ** 2 - (x[1] + 1) ** 2)
        df2_dx0 = 2 * (x[0] + 1) * np.exp(-(x[0] + 1) ** 2 - (x[1] - 1) ** 2)
        df2_dx1 = 2 * (x[1] - 1) * np.exp(-(x[0] + 1) ** 2 - (x[1] - 1) ** 2)
        return np.array([[df1_dx0, df1_dx1], [df2_dx0, df2_dx1]])   
        
    def SP1(x):
        df1_dx0 = 2*(x[0]-1) + 2*(x[0]-x[1])
        df1_dx1 = -2*(x[0]-x[1])
        df2_dx0 = 2*(x[0]-x[1])
        df2_dx1 = 2*(x[1]-3) - 2*(x[0]-x[1])
        return np.array([[df1_dx0, df1_dx1], [df2_dx0, df2_dx1]])
       
    def VU1(x):
        df1_dx0 = -2*x[0] / (x[0]**2 + x[1]**2 + 1)**2
        df1_dx1 = -2*x[1] / (x[0]**2 + x[1]**2 + 1)**2
        df2_dx0 = 2*x[0]
        df2_dx1 = 6*x[1]
        return np.array([[df1_dx0, df1_dx1], [df2_dx0, df2_dx1]])
        
    def SD(x):
        df1_dx = np.array([2, np.sqrt(2), np.sqrt(2), 1])
        df2_dx = np.array([-2 / x[0]**2, -2 * np.sqrt(2) / x[1]**2, -2 * np.sqrt(2) / x[2]**2, -2 / x[3]**2])
        return np.array([df1_dx, df2_dx])
    
    def DD1(x):
        df1_dx = 2 * np.array(x)
        df2_dx = np.array([3, 2, -1/3, 0.03 * (x[3] - x[4])**2, -0.03 * (x[3] - x[4])**2])
        return np.array([df1_dx, df2_dx])
    
    def JOS1(x):
        df1_dx = 2 * x / len(x)
        df2_dx = 2 * (x - 2) / len(x)
        return np.array([df1_dx, df2_dx])
    
    def MHHM1(x):
        df1_dx = 2 * (x - 0.8)
        df2_dx = 2 * (x - 0.85)
        df3_dx = 2 * (x - 0.9)
        return np.array([df1_dx, df2_dx, df3_dx])
    
    def IKK1(x):
        df1_dx0 = 2 * x[0]
        df1_dx1 = 0
        df2_dx0 = 2 * (x[0] - 20)
        df2_dx1 = 0
        df3_dx0 = 0
        df3_dx1 = 2 * x[1]
        return np.array([[df1_dx0, df1_dx1], [df2_dx0, df2_dx1], [df3_dx0, df3_dx1]])
        
    def AP1(x):
        df1_dx0 = (x[0]-1)**3  
        df1_dx1 = 2 * (x[1]-2)**3  
        
        df2_dx0 = (1/2) * np.exp((x[0]+x[1])/2) + 2*x[0]
        df2_dx1 = (1/2) * np.exp((x[0]+x[1])/2) + 2*x[1]
        
        df3_dx0 = -np.exp(-x[0]) / 6
        df3_dx1 = -2 * np.exp(-x[1]) / 6
        
        return np.array([[df1_dx0, df1_dx1], [df2_dx0, df2_dx1], [df3_dx0, df3_dx1]]) 
    
    def AP4(x):
        df1_dx0 = (4 * (x[0] - 1)**3) / 9  
        df1_dx1 = (8 * (x[1] - 2)**3) / 9  
        df1_dx2 = (12 * (x[2] - 3)**3) / 9  
        
        df2_dx0 = np.exp((x[0] + x[1] + x[2]) / 3) / 3 + 2 * x[0]
        df2_dx1 = np.exp((x[0] + x[1] + x[2]) / 3) / 3 + 2 * x[1]
        df2_dx2 = np.exp((x[0] + x[1] + x[2]) / 3) / 3 + 2 * x[2]

        df3_dx0 = -3 * np.exp(-x[0]) / 12  
        df3_dx1 = -4 * np.exp(-x[1]) / 12  
        df3_dx2 = -3 * np.exp(-x[2]) / 12  
        
        return np.array([[df1_dx0, df1_dx1, df1_dx2], [df2_dx0, df2_dx1, df2_dx2], [df3_dx0, df3_dx1, df3_dx2]])
        
    def MGH26a(x):
        df1_dx = np.array([2*np.sin(x[0]) - np.cos(x[0]) , np.sin(x[1]), np.sin(x[2])])
        df2_dx = np.array([np.sin(x[0]), 3 * np.sin(x[1]) - np.cos(x[1]), np.sin(x[2])])
        df3_dx = np.array([np.sin(x[0]), np.sin(x[1]), 4 * np.sin(x[2]) - np.cos(x[2])])       
        return np.array([df1_dx, df2_dx, df3_dx])
    
    def FDS(x):
        n = len(x)
        i = np.arange(1, n+1)
        df1_dx = 4 * i * (x[i-1] - i) ** 3 / n**2
        df2_dx = (np.exp(np.sum(x) / n) / n) + 2 * x
        df3_dx = -i * (n - i + 1) * np.exp(-x) / (n * (n + 1))
        return np.array([df1_dx, df2_dx, df3_dx])
    
    def TRIDIA2(x):
        df1_dx = np.array([4 * (2 * x[0] - 1), 2 * x[1], 0, 0])
        df2_dx = np.array([8 * (2 * x[0] - x[1]) - 2 * x[0], -4 * (2 * x[0] - x[1]) + 4 * x[1], 0, 0])
        df3_dx = np.array([0, 12 * (2 * x[1] - x[2]) - 4 * x[1], -6 * (2 * x[1] - x[2]) + 6 * x[2], 0])
        df4_dx = np.array([0, 0, 16 * (2 * x[2] - x[3]) - 6 * x[2], -8 * (2 * x[2] - x[3])])
        return np.array([df1_dx, df2_dx, df3_dx, df4_dx])
 
    def MGH26b(x):
        df1_dx = np.array([2*np.sin(x[0]) - np.cos(x[0]) , np.sin(x[1]), np.sin(x[2]), np.sin(x[3])])
        df2_dx = np.array([np.sin(x[0]), 3 * np.sin(x[1]) - np.cos(x[1]), np.sin(x[2]), np.sin(x[3])])
        df3_dx = np.array([np.sin(x[0]), np.sin(x[1]), 4 * np.sin(x[2]) - np.cos(x[2]), np.sin(x[3])])
        df4_dx = np.array([np.sin(x[0]), np.sin(x[1]), np.sin(x[2]), 5 * np.sin(x[3]) - np.cos(x[3])])       
        return np.array([df1_dx, df2_dx, df3_dx, df4_dx])
    
    def MGH26c(x):
        df1_dx = np.array([2*np.sin(x[0]) - np.cos(x[0]) , np.sin(x[1]), np.sin(x[2]), np.sin(x[3]), np.sin(x[4])])
        df2_dx = np.array([np.sin(x[0]), 3 * np.sin(x[1]) - np.cos(x[1]), np.sin(x[2]), np.sin(x[3]), np.sin(x[4])])
        df3_dx = np.array([np.sin(x[0]), np.sin(x[1]), 4 * np.sin(x[2]) - np.cos(x[2]), np.sin(x[3]), np.sin(x[4])])
        df4_dx = np.array([np.sin(x[0]), np.sin(x[1]), np.sin(x[2]), 5 * np.sin(x[3]) - np.cos(x[3]), np.sin(x[4])]) 
        df5_dx = np.array([np.sin(x[0]), np.sin(x[1]), np.sin(x[2]), np.sin(x[3]), 6 * np.sin(x[4]) - np.cos(x[4])])
        return np.array([df1_dx, df2_dx, df3_dx, df4_dx, df5_dx])
    
# Problems:
problems = [
    ("SSFYY2", 2, 1, -100, 100),  # 0
    ("PNR", 2, 2, -2, 2),  # 1
    ("Imbalance1", 2, 2, -2, 2),  # 2
    ("Imbalance2", 2, 2, -2, 2),  #3
    ("Hil", 2, 2, 0, 5),  # 4
    ("FF1", 2, 2, -1, 1),  # 5
    ("SP1", 2, 2, -100, 100),  # 6
    ("VU1", 2, 2, -3, 3),  # 7
    ("SD", 2, 4, np.array([1, np.sqrt(2), np.sqrt(2), 1]), np.array([3, 3, 3, 3])),  # 8
    ("DD1", 2, 5, -20, 20),  # 9
    ("JOS1", 2, 50, -50, 50),  # 10
    ("MHHM1", 3, 1, 0, 1),  # 11
    ("IKK1", 3, 2, -50, 50),  # 12
    ("AP1", 3, 2, -10, 10),  # 13
    ("AP4", 3, 3, -10, 10),  # 14
    ("MGH26a", 3, 3, -1, 1), # 15
    ("FDS", 3, 10, -2, 2),  # 16    
    ("TRIDIA2", 4, 4, -1, 1),  # 17
    ("MGH26b", 4, 4, -1, 1), # 18   
    ("MGH26c", 5, 5, -1, 1), # 19
    
]

# List methods
methods = {
    "SDMO": SDMO,
    "BBDMO": BBDMO,
    "NSDMO1": NSDMO1,
    "NSDMO2": NSDMO2,
    "NSDMO3": NSDMO3,
    "NSDMO4": NSDMO4,
}

def run_problem(problem_index, problems, Funcion, Gradient, methods, computePerformance, nmax):
    # Select problem
    selected_problem = problems[problem_index]  
    problem_name, m, n, x_min, x_max = selected_problem
    print("Run problem:", problem_name)

    # Call function in class Function
    F = getattr(Function, problem_name)
    grad_F = getattr(Gradient, problem_name)

    # Save results
    x_opts = {method: np.zeros((nmax, n)) for method in methods}
    f_opts = {method: np.zeros((nmax, m)) for method in methods}
    iters = {name: np.zeros(nmax) for name in methods}
    times = {name: np.zeros(nmax) for name in methods}
    stepsizes = {name: np.zeros(nmax) for name in methods}
    
    # Random x
    np.random.seed(0)
    if isinstance(x_min, np.ndarray) and isinstance(x_max, np.ndarray):
        x_samples = np.array([x_min + (x_max - x_min) * np.random.rand(n) for _ in range(nmax)])
    else:
        x_samples = x_min + (x_max - x_min) * np.random.rand(nmax, n)

    for method_name, method_func in methods.items():
        print(f"\nRun {method_name}")
        
        for i, x_0 in enumerate(x_samples):
            start_time = time.time()     
            x_opt, iter, stepsize = method_func(F, m, grad_F, x_0)
            times[method_name][i] = time.time() - start_time
            
            x_opts[method_name][i] = x_opt
            iters[method_name][i] = iter
            stepsizes[method_name][i] = stepsize
            f_opts[method_name][i] = F(x_opt).squeeze()   
            
        # Result for each method
        print(f"{method_name}: time={np.nanmean(times[method_name]) * 1000:.3f}ms, iters={np.nanmean(iters[method_name]):.3f},  "
              f"stepsize={np.nanmean(stepsizes[method_name]):.3f}")
        
    # Compute Pareto points
    metrics, results = computePoints.compute_metrics(f_opts,x_opts, methods)
    
    table = [[
        m,
        round(np.nanmean(times[m]) * 1000, 8),           
        round(np.nanmean(iters[m]), 8),                  
        round(np.nanmean(times[m]) * 1000/np.nanmean(iters[m]),8),
        round(np.nanmean(stepsizes[m]), 8),              
        metrics[m]["N"],                                 
        round(metrics[m]["Purity"], 8),                                          
        round(metrics[m]["Hypervolume"], 8)  ,            
        metrics[m]["IGD"]
    ] for m in methods]

    # Print table
    headers = ["Method", " CPU Time(ms)", "Iter", "CPU Time/Iter", "Stepsize", "Nondominated points", "Purity", "Hypervolume","IGD+"]
    print(tabulate(table, headers=headers, tablefmt="grid"))
    
    
    # Save to DataFrame
    columns = ["Method", "CPU Time(ms)", "Iter", "CPU Time/Iter", "Stepsize", "Nondominated points", "Purity",  "Hypervolume","IGD+"]
    df = pd.DataFrame(table, columns=columns)
    df["Problem"] = problem_name

    # Figure
    use_subplots = (f_opts[list(methods.keys())[0]].shape[1] == 2 and x_opts[list(methods.keys())[0]].shape[1] == 2)

    n_obj = f_opts[list(methods.keys())[0]].shape[1]
    if n_obj > 3:
        return df


    if use_subplots:
        fig, axes = plt.subplots(2, 6, figsize=(19, 9))
        fig.text(0.5, 0.93, 'outcome space', fontsize=11, ha='center', color='blue')
        fig.text(0.5, 0.465, 'decision space', fontsize=11, ha='center', color='blue')
        fig.subplots_adjust(hspace=4.5)
    else:
        fig = plt.figure(figsize=(19, 9))
        if f_opts[list(methods.keys())[0]].shape[1] == 2 or f_opts[list(methods.keys())[0]].shape[1] == 3:
            fig.text(0.5, 0.93, 'outcome space', fontsize=11, ha='center', color='blue')
        if x_opts[list(methods.keys())[0]].shape[1] == 2:
            fig.text(0.5, 0.55, 'decision space', fontsize=11, ha='center', color='blue')
        if x_opts[list(methods.keys())[0]].shape[1] == 3:
            fig.text(0.5, 0.45, 'decision space', fontsize=11, ha='center', color='blue')

    fig.suptitle(problem_name, fontsize=16, color='red')

    for i, method in enumerate(methods):
        f_values = np.array(f_opts[method])  
        x_values = np.array(x_opts[method])  

        # List Pareto
        F_Pareto = np.array(results[method]["F_nondominated"])
        x_Pareto = np.array(results[method]["X_nondominated"])

        # List Non-Pareto
        nonPareto_points = np.array([not any(np.all(f == nd) for nd in F_Pareto) for f in f_values])
        F_nonPareto = f_values[nonPareto_points]
        x_nonPareto = x_values[nonPareto_points]

        n_fp = len(F_Pareto)
        n_fnp = len(F_nonPareto)
        
        h1 = plt.Line2D([0], [0], marker='*', color='r', linestyle='None', markersize=5)
        h2 = plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='b', markeredgecolor='b', markersize=5, alpha=0.5)
        
        if problem_name == "Hil" or problem_name == "AP1":
            loc_pos = "upper left"
        elif problem_name == "VU1":
            loc_pos = "upper center"
        elif problem_name == "DD1":
            loc_pos = "lower left"
        else:
            loc_pos = "best"

        # Plot f
        if f_values.shape[1] == 2:
            ax_f = axes[0, i] if use_subplots else fig.add_subplot(2, 6, i + 1)
            ax_f.scatter(F_nonPareto[:, 0], F_nonPareto[:, 1], facecolors='b', edgecolors='b', s=50, alpha=0.5)
            if n_fp > 0:
                ax_f.scatter(F_Pareto[:, 0], F_Pareto[:, 1], color='r', marker='*', s=50)
            ax_f.set_xlabel("$f_1$")
            ax_f.set_ylabel("$f_2$")
            ax_f.legend([h1, h2], [f"Pareto ({n_fp})", f"Non-Pareto ({n_fnp})"], loc=loc_pos, fontsize=10)

        elif f_values.shape[1] == 3:
            ax_f = fig.add_subplot(2, 6, i + 1, projection="3d")
            ax_f.scatter(F_nonPareto[:, 0], F_nonPareto[:, 1], F_nonPareto[:, 2], facecolors='b', edgecolors='b', s=50, alpha=0.5)
            if n_fp > 0:
                ax_f.scatter(F_Pareto[:, 0], F_Pareto[:, 1], F_Pareto[:, 2], color='r', marker='*', s=50)
            ax_f.set_xlabel("$f_1$")
            ax_f.set_ylabel("$f_2$")
            ax_f.set_zlabel("$f_3$")
            ax_f.auto_scale_xyz(f_values[:, 0], f_values[:, 1], f_values[:, 2])
            ax_f.view_init(elev=20, azim=-9)  
            ax_f.legend([h1, h2], [f"Pareto ({n_fp})", f"Non-Pareto ({n_fnp})"], loc='upper left', fontsize=9)
        else:
            continue        
        ax_f.set_title(method, fontsize=12)
        
        # Plot x
        if x_values.shape[1] == 2:
            ax_x = axes[1, i] if use_subplots else fig.add_subplot(2, 6, i + 7)
            ax_x.scatter(x_nonPareto[:, 0], x_nonPareto[:, 1], facecolors='b', edgecolors='b', s=50, alpha=0.5)
            if x_Pareto.size != 0:
                ax_x.scatter(x_Pareto[:, 0], x_Pareto[:, 1], color='r', marker='*', s=50)
            ax_x.set_xlabel("$x_1$")
            ax_x.set_ylabel("$x_2$")
            ax_x.legend([h1, h2], [ "Pareto","Non-Pareto"], loc=loc_pos, fontsize=10)
            
        elif x_values.shape[1] == 3:
            ax_x = fig.add_subplot(2, 6, i + 7, projection="3d")
            ax_x.scatter(x_nonPareto[:, 0], x_nonPareto[:, 1], x_nonPareto[:, 2], facecolors='b', edgecolors='b', s=50, alpha=0.5)
            if x_Pareto.size != 0:
                ax_x.scatter(x_Pareto[:, 0], x_Pareto[:, 1], x_Pareto[:, 2], color='r', marker='*', s=50)
            ax_x.set_xlabel("$x_1$")
            ax_x.set_ylabel("$x_2$")
            ax_x.set_zlabel("$x_3$")
            ax_x.auto_scale_xyz(x_values[:, 0], x_values[:, 1], x_values[:, 2])
            ax_x.view_init(elev=20, azim=-9)
            ax_x.legend([h1, h2], [ "Pareto","Non-Pareto"], loc='upper left', fontsize=9)
        else:
            continue 
        ax_x.set_title(method, fontsize=12)
    
    # Adjust the space 
    fig.tight_layout(rect=[0, 0, 0.98, 0.98])
    plt.show()
    
    # Save figure as PDF
    pdf_filename = f"{problem_name}.pdf"
    fig.savefig(pdf_filename, bbox_inches='tight', pad_inches=0.3)
    print(f"Figure saved to {pdf_filename}")
    
    # f_start --> f_opt
    n_methods = len(methods)
    ncols = 3
    nrows = int(np.ceil(n_methods / ncols))

    fig_conn, axes_conn = plt.subplots(nrows, ncols, figsize=(18, 10))
    axes_conn = axes_conn.flatten()  
    fig_conn.suptitle(f"{problem_name}", fontsize=14, color="red")

    for idx, method in enumerate(methods):
        ax = axes_conn[idx]
        f_values = np.array(f_opts[method])
        F_Pareto = np.array(results[method]["F_nondominated"])

        if f_values.shape[1] == 2:
            for j, x_0 in enumerate(x_samples):
                f_start = F(x_0).squeeze()
                f_opt = f_opts[method][j]

                if any(np.allclose(f_opt, f_p, atol=1e-8) for f_p in F_Pareto):
                    ax.plot([f_start[0], f_opt[0]], [f_start[1], f_opt[1]], "k-", linewidth=0.5)
                    ax.scatter(f_start[0], f_start[1], c="blue", s=15, marker="o")
                    ax.scatter(f_opt[0], f_opt[1], c="red", s=15, marker="x")

            ax.set_xlabel("$f_1$")
            ax.set_ylabel("$f_2$")
            ax.set_title(method, fontsize=11)

        elif f_values.shape[1] == 3:
            ax = fig_conn.add_subplot(nrows, ncols, idx+1, projection="3d")
            for j, x_0 in enumerate(x_samples):
                f_start = F(x_0).squeeze()
                f_opt = f_opts[method][j]

                if any(np.allclose(f_opt, f_p, atol=1e-8) for f_p in F_Pareto):
                    ax.plot([f_start[0], f_opt[0]],
                            [f_start[1], f_opt[1]],
                            [f_start[2], f_opt[2]], "k-", linewidth=0.5)
                    ax.scatter(f_start[0], f_start[1], f_start[2], c="blue", s=15, marker="o")
                    ax.scatter(f_opt[0], f_opt[1], f_opt[2], c="red", s=15, marker="x")

            ax.set_xlabel("$f_1$")
            ax.set_ylabel("$f_2$")
            ax.set_zlabel("$f_3$")
            ax.set_title(method, fontsize=11)

    for k in range(n_methods, len(axes_conn)):
        fig_conn.delaxes(axes_conn[k])

    fig_conn.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()
    fig_conn.savefig(f"{problem_name}_plot.pdf", bbox_inches='tight', pad_inches=0.3)

    return df

def performance_profile_plot(results, methods, metric_name, tau_max_main=300, zoom_xlim=None, num_points=100, save_png=True):
    problems = list(results.keys())
    invert_metrics = {"Purity metric", "Hypervolume", "the number of obtained nondominated points", "the average stepsize"}

    r = defaultdict(list)
    for problem in problems:
        values = results[problem]
        all_vals = [values[m][metric_name] for m in methods if metric_name in values[m]]

        if metric_name in invert_metrics:
            best_val = max(all_vals)  # maximize metrics
        else:
            best_val = min(v for v in all_vals if v > 0) if any(v > 0 for v in all_vals) else float("inf")

        for method in methods:
            val = values[method][metric_name]
            if metric_name in invert_metrics:
                ratio = best_val / val if val > 0 else float("inf")
            else:
                ratio = val / best_val if best_val > 0 else float("inf")
            r[method].append(ratio)

    # --- Compute performance profile curves ---
    tau_values_main = np.logspace(0, np.log10(tau_max_main), num_points)
    perf_main, rho_at_1 = {}, {}
    for method in methods:
        rp = np.array(r[method])
        perf_main[method] = [np.mean(rp <= tau) for tau in tau_values_main]
        rho_at_1[method] = np.mean(rp <= 1)

    # --- Optional zoom ---
    perf_zoom, tau_values_zoom = {}, None
    if zoom_xlim:
        tau_start = max(tau_max_main + 1, zoom_xlim[0])
        tau_values_zoom = np.logspace(np.log10(tau_start), np.log10(zoom_xlim[1]), num_points)
        for method in methods:
            rp = np.array(r[method])
            perf_zoom[method] = [np.mean(rp <= tau) for tau in tau_values_zoom]

    # --- Plot ---
    if zoom_xlim:
        fig, (ax, ax_zoom) = plt.subplots(
            1, 2, figsize=(10, 7), sharey=True,
            gridspec_kw={"width_ratios": [3, 1], "wspace": 0.06}
        )
    else:
        fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
        ax_zoom = None

    # Define styles
    other_colors = ["black", "blue", "green", "purple"]
    markers = ["*", "o", "s", "D", "^", "v"]
    marker_size = 100
    mark_spacing = 20

    # --- Main plot ---
    for i, method in enumerate(methods):
        # Define color and linestyle
        if method == "NSDMO1":
            color, linestyle = "red", "-"
        elif method == "BBDMO":
            color, linestyle = "gold", "-"
        else:
            idx = [m for m in methods if m not in ["NSDMO1", "BBDMO"]].index(method)
            color, linestyle = other_colors[idx], "--"
        
        marker = markers[i % len(markers)]
        
        # Offset marker to avoid overlap
        start_idx = i * (len(tau_values_main) // len(methods)) 

        # Plot line with markers
        ax.plot(
            tau_values_main, perf_main[method],
            label=method, color=color, linestyle=linestyle, linewidth=2.8,
            marker=marker, markersize=6, markevery=(start_idx, mark_spacing), zorder=1
        )
        
        # Highlight point at tau=1
        ax.scatter(
            [1], [rho_at_1[method]],
            facecolor="none", edgecolor=color,
            marker=marker, s=marker_size, linewidth=1.5,
            zorder=7, clip_on=False
        )

    ax.set_xscale("log")
    ax.set_xlim(1, tau_max_main)
    ax.set_ylim(0, 1.01)
    ax.set_yticks(np.arange(0, 1.01, 0.1))
    ax.set_xlabel(r'$\tau$', fontsize=12)
    ax.set_ylabel(r'$\rho_a(\tau)$', fontsize=12)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5) if ax.get_xlim()[1] < 10 else LogLocator(base=10))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}" if x < 10 or ax.get_xlim()[1] < 10 or not np.isclose(x, 10**round(np.log10(x))) else rf'$10^{{{int(np.log10(x))}}}$'))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_title(f'Performance profiles for {metric_name} - Set 1', fontsize=11)
    ax.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.7)
    ax.legend(fontsize=10, loc='lower right', bbox_to_anchor=(1, 0))

    # --- Zoom plot ---
    if ax_zoom is not None and tau_values_zoom is not None:
        for i, method in enumerate(methods):
            if method == "NSDMO1":
                color, linestyle = "red", "-"
            elif method == "BBDMO":
                color, linestyle = "gold", "-"
            else:
                idx = [m for m in methods if m not in ["NSDMO1", "BBDMO"]].index(method)
                color, linestyle = other_colors[idx], "--"
            
            marker = markers[i % len(markers)]
            start_idx = i * (len(tau_values_main) // len(methods)) 
            
            ax_zoom.plot(
                tau_values_zoom, perf_zoom[method],
                color=color, linestyle=linestyle, linewidth=2.5,
                marker=marker, markersize=5, markevery=(start_idx, mark_spacing)
            )

        ax_zoom.set_xscale("log")
        ax_zoom.set_xlim(tau_values_zoom[0], zoom_xlim[1])
        ax_zoom.set_ylim(0, 1.01)
        ax_zoom.set_yticks(np.arange(0, 1.01, 0.1))
        ax_zoom.set_xlabel(r'$\tau$')
        ax_zoom.xaxis.set_major_locator(LogLocator(base=10) if ax_zoom.get_xlim()[1] >= 100 else MaxNLocator(nbins=5))
        ax_zoom.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}" if (x < 100 or ax_zoom.get_xlim()[1] < 10) else rf"$10^{{{int(np.log10(x))}}}$"))
        ax_zoom.xaxis.set_minor_locator(NullLocator())       
        ax_zoom.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.7)

    if save_png:
        safe_metric_name = metric_name.replace("/", "_")
        plt.savefig(f"PerformanceProfiles_{safe_metric_name}_set1.png", dpi=300, bbox_inches="tight")

    plt.show()

def run_all_problems(nmax):
    nmax = nmax
    all_dfs = []

    print("\n======================= START =======================")

    # === Run all problems ===
    for problem_index in range(len(problems)):
        df = run_problem(
            problem_index,
            problems,
            Function,
            Gradient,
            methods,
            computePoints,
            nmax
        )
        all_dfs.append(df)

    print("\n======================= DONE =======================")

    # === Save all results ===
    final_df = pd.concat(all_dfs, ignore_index=True)
    final_df.to_excel("All_Results_set1.xlsx", index=False)
    print("All results saved to All_Results_set1.xlsx")

    metrics_all = defaultdict(dict)

    # === Collect results ===
    for (problem, group) in final_df.groupby("Problem"):
        for _, row in group.iterrows():
            method = row["Method"]
            original_metrics = {
                "Purity metric": row["Purity"],
                "Hypervolume": row["Hypervolume"],
                "the number of obtained nondominated points": row["Nondominated points"],
                "the average CPU time(ms)": row["CPU Time(ms)"],
                "the average number of iterations": row["Iter"],
                "the average CPU time for each iteration": row["CPU Time/Iter"],
                "IGD+": row["IGD+"],
                "the average stepsize": row["Stepsize"]
            }

            metrics_all[problem][method] = original_metrics

    # === Main tau_max for each metric ===
    metric_configs = {
        "Purity metric": {"tau_max": 2},
        "Hypervolume": {"tau_max": 4},
        "the number of obtained nondominated points": {"tau_max": 3},
        "the average CPU time(ms)": {"tau_max": 200},
        "the average number of iterations": {"tau_max": 250},
        "the average CPU time for each iteration": {"tau_max": 8},
        "IGD+": {"tau_max": 6},
        "the average stepsize": {"tau_max":120}
    }

    # === Zoom configurations===
    zoom_configs = {
        "IGD+": {"zoom_xlim": (100, 1000)},
        "Hypervolume": {"zoom_xlim": (50, 1e7)},
        "Purity metric": {"zoom_xlim": (4, 5)}
    }

    # === Draw performance profile for all metrics ===
    for metric_name, config in metric_configs.items():
        zoom_conf = zoom_configs.get(metric_name, None)

        performance_profile_plot(
            results=metrics_all,                
            methods=list(next(iter(metrics_all.values())).keys()),  
            metric_name=metric_name,
            tau_max_main=config.get("tau_max", 300),  # main plot limit
            zoom_xlim=zoom_conf["zoom_xlim"] if zoom_conf else None,
            num_points=100
        )

if __name__ == "__main__":
      run_all_problems(200)
  





























