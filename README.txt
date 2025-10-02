Code for the paper "Steepest descent method using novel adaptive stepsizes 
for unconstrained nonlinear multiobjective programming" by Pham Thi Hoai and Hoang Thi Hai Yen

1. OVERVIEW
-----------
This repository provides implementations of 20 benchmark test problems, together with a problem related to linear regression, 
which is examined using 10 input datasets.

The code consists of three main Python files and a folder containing the data from 10 datasets:
- The 'Algorithm.py' file contains all algorithm implementations (NSDMO1, NSDMO2, NSDMO3, NSDMO4, SDMO, BBDMO), 
along with the computational functions used within them, including functions to calculate the backtracking stepsize, 
determine the $λ_k$ values, and evaluate performance indicators based on the obtained solution set, 
such as the Purity metric, HV, and IGD+.​ Each algorithm returns the solution $x_k$, the number of iterations $k$, 
and the average step size $t_k$ over the course of the iterations.

- The 'main_problem.py' file contains the list of test problems, including their corresponding functions and gradients. 
It is responsible for executing the algorithms, printing the numerical results, and visualizing the solutions. 
Additionally, this file exports the results to an Excel file, saves the problem figures as PDF files, and computes the performance profiles of the indicators, 
which are both displayed on the screen and saved for later use.

- The 'main_data.py' file contains the functions and gradients of the convex problem related to linear regression, 
as well as the routines for reading the data from the 10 datasets, normalizing the data, and splitting it into training and testing sets with an 8:2 ratio. 
The training set is used for running the algorithms. Similar to 'main_problem.py', this file also computes the performance indicators and prints the results.

- The 'dataset' folder consists of two subfolders, 'X_data' and 'y_data', which store the metric X and the prediction vector y for each dataset, respectively. 
All files are saved in .npy format for efficient data loading. Starting with the raw data (as referenced in the paper), we performed initial preprocessing steps, 
including handling missing values, transforming time, categorical, and boolean variables into numerical form, selecting the target field, and removing irrelevant columns. 
As a result, two corresponding files, X.npy and y.npy, were obtained.The processed files for each dataset were named accordingly and stored in the folder 'File_data_preprocessing'.
-------------------------------------------------------------

2. HOW TO USE  
-------------
The parameters of each algorithm are pre-defined in the code. The main files are designed to run across all test problems and datasets. 
The only input required from the user is the number of random points (nmax), which should be passed to the functions run_all_problems() and run_all_data() in the respective main files.

The program will:
- Display results in the console  
- Show the figure on the screen
- Export numerical results to an Excel file  
- Save a problem figure as a PDF 

To ensure consistency and fairness across algorithms, we use np.random to generate the same number of sample points for all methods within a predefined range. 
Specifically, np.random.seed(0) is set to guarantee that the random data remains the same on every run.

------------------------------------------------------------

3. REQUIREMENTS
---------------
Language: Python 3.11
Required libraries:
- numpy
- matplotlib 
- pandas 
- time
- tabulate
- defaultdict
- sklearn
- FuncFormatter, LogLocator, MaxNLocator, NullLocator
