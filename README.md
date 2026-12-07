Code for the paper "Steepest descent method using novel adaptive stepsizes
for unconstrained nonlinear multiobjective programming" by Pham Thi Hoai and Hoang Thi Hai Yen

## 1. OVERVIEW

This repository provides implementations of 20 benchmark test problems, together with a problem related to linear regression,
which is examined using 10 input datasets.

The code consists of four main Python files and a folder containing the data from 10 datasets:

- The `Algorithm.py` file contains all algorithm implementations (NSDMO1, NSDMO2, NSDMO3, NSDMO4, SDMO, BBDMO),
along with the computational functions used within them, including functions to calculate the backtracking stepsize,
determine the $λ_k$ values, and evaluate performance indicators based on the obtained solution set,
such as the Purity metric, HV, and IGD+. Each algorithm returns the solution $x_k$, the number of iterations $k$,
and the average step size $t_k$ over the course of the iterations.

- The `main_problem.py` file contains the list of test problems, including their corresponding functions and gradients.
It is responsible for executing the algorithms, printing the numerical results, and visualizing the solutions.
Additionally, this file exports the results to an Excel file, saves the problem figures as PDF files, and computes the performance profiles of the indicators,
which are both displayed on the screen and saved for later use.

- The `main_data.py` file contains the functions and gradients of the convex problem related to linear regression,
as well as the routines for reading the data from the 10 datasets, normalizing the data, and splitting it into training and testing sets with an 8:2 ratio.
The training set is used for running the algorithms. Similar to `main_problem.py`, this file also computes the performance indicators and prints the results.

- The `main_data_genomic.py` file contains the functions and gradients of the linear regression problem on simulated genomic data (Set 3),
where the factor $1/N$ of the first objective is replaced by $1/(2N)$, as well as the routines for generating the data (see Section 4).
Similar to `main_data.py`, this file runs the algorithms on the training set, computes the performance indicators, prints the results, exports them to an Excel file,
saves the outcome-space figures as PDF files, and computes the performance profiles (saved as `PerformanceProfiles_<metric>_set3.png`).

- The `dataset` folder consists of two subfolders, `X_data` and `y_data`, which store the metric X and the prediction vector y for each dataset, respectively.
All files are saved in .npy format for efficient data loading. Starting with the raw data (as referenced in the paper), we performed initial preprocessing steps,
including handling missing values, transforming time, categorical, and boolean variables into numerical form, selecting the target field, and removing irrelevant columns.
As a result, two corresponding files, X.npy and y.npy, were obtained. The processed files for each dataset were named accordingly and stored in the folder `File_data_preprocessing`.

## 2. HOW TO USE

The parameters of each algorithm are pre-defined in the code. The main files are designed to run across all test problems and datasets.
The only input required from the user is the number of random points (nmax), which should be passed to the functions `run_all_problems()` and `run_all_data()` in the respective main files.

The program will:
- Display results in the console
- Show the figure on the screen
- Export numerical results to an Excel file
- Save a problem figure as a PDF

To ensure consistency and fairness across algorithms, we use np.random to generate the same number of sample points for all methods within a predefined range.
Specifically, np.random.seed(0) is set to guarantee that the random data remains the same on every run.

## 3. REQUIREMENTS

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

## 4. SIMULATED GENOMIC DATA (Set 3)

Set 3 applies the bi-objective problem $\min_w \left(\frac{1}{2N}\|Y - Xw\|^2,\ \|w\|^2\right)$ to genomic prediction,
where $Y$ is the vector of phenotypes of $N$ individuals and $X$ the matrix of their genotypes at $n$ markers, usually single nucleotide polymorphisms (SNPs), with $n \gg N$.
The data are simulated in `main_data_genomic.py` (functions `generate_maf_polygenic` and `real_data`) for $N \in \{20, 50, 100, 150\}$ and $n = kN$, $k \in \{100, 150, 200\}$ (12 datasets; $n$ is called `p` in the code), and each dataset is split 80%/20% into training and test individuals.
This section describes how each dataset is generated.

### Step 1: genotypes

For each marker $j = 1,\dots,n$, we draw the minor allele frequency (MAF) $q_j$, i.e., the frequency of the less common
of its two variants (alleles), and then the genotype $M_{ij}$ of each individual $i$, i.e., its number of copies of the minor allele:

$$q_j \sim \mathcal{U}(0.05,\ 0.5), \qquad M_{ij} \sim \mathrm{Binomial}(2, q_j) \in \{0,1,2\}.$$

- The MAF controls how much marker $j$ varies between individuals, since $\mathrm{Var}(M_{ij}) = 2q_j(1-q_j)$.
- Its uniform distribution follows the simulation of VanRaden (2008). The upper bound $0.5$ holds by definition of the minor allele,
  and the lower bound $0.05$ is the usual quality-control threshold (VanRaden et al., 2009). It also avoids markers that are
  monomorphic in small samples, which happens with probability $(1-q_j)^{2N} + q_j^{2N}$.
- The binomial distribution corresponds to Hardy–Weinberg equilibrium, as assumed for the founders in VanRaden (2008),
  and gives the discrete values of real genotypes.
- Markers are independent, i.e., linkage disequilibrium is not modelled, as in the base population of VanRaden (2008).

### Step 2: standardized markers

Following the second method of VanRaden (2008), each marker is standardized as

$$X_{ij} = \frac{M_{ij} - 2\hat{q}_j}{\sqrt{2\hat{q}_j(1-\hat{q}_j)}}, \qquad \hat{q}_j = \frac{1}{2N}\sum_{i=1}^{N} M_{ij}.$$

- $\hat{q}_j$ is the observed MAF in the sample. It is used because true allele frequencies are unknown in practice
  and are estimated from the genotyped individuals (VanRaden, 2008).
- Each column of $X$ then has mean zero and variance approximately one, so that rare and common markers are on the same scale,
  and $XX^\top/n$ is the genomic relationship matrix used in genomic BLUP (VanRaden, 2008).
- Columns of monomorphic markers ($\hat{q}_j \in \{0,1\}$) are set to zero (in the code, the denominator is set to 1 for these columns).

### Step 3: phenotypes

The phenotypes $Y = (y_1,\dots,y_N)^\top$ are generated from the polygenic model (de los Campos et al., 2013)

$$Y = g + \varepsilon, \qquad g = Xw^{\ast}, \qquad w^{\ast}_j \overset{\text{iid}}{\sim} \mathcal{N}\left(0, \tfrac{1}{n}\right), \qquad \varepsilon \sim \mathcal{N}\left(0, \sigma_\varepsilon^2 I_N\right),$$

where $w^{\ast}$ is the vector of true marker effects, $g$ the vector of true breeding values and $\varepsilon$ the vector of residuals,
which are independent with a common variance $\sigma_\varepsilon^2$ ($I_N$ is the $N \times N$ identity matrix).

- The variance $1/n$ gives all markers small nonzero effects, as for a trait controlled by many genes,
  and makes $\mathrm{Var}(g_i) \approx 1$ for every $n$, since the columns of $X$ have unit variance.
- The noise level is set through the heritability $h^2 = \sigma_g^2/(\sigma_g^2 + \sigma_\varepsilon^2)$,
  i.e., the proportion of phenotypic variance explained by the markers (de los Campos et al., 2013):

$$\sigma_\varepsilon^2 = \widehat{\mathrm{Var}}(g)\,\frac{1-h^2}{h^2}.$$

- $\widehat{\mathrm{Var}}(g)$ is the empirical variance of the simulated $g$ (`np.var(g)` in the code),
  so that every dataset has exactly the target heritability, and hence the same noise level.
- We use $h^2 = 0.5$, i.e., equal genetic and residual variances (signal-to-noise ratio $\sigma_g^2/\sigma_\varepsilon^2 = 1$), which gives a moderate noise level.
  Note that $h^2$ is the heritability, not a noise coefficient: the share of noise in the phenotypic variance is $1 - h^2$.
- This Gaussian model is chosen because, under it, the BLUP of $w^{\ast}$ is the Ridge solution with $\lambda = \sigma_\varepsilon^2/\sigma_w^2 = n\sigma_\varepsilon^2$
  (de los Campos et al., 2013); as it minimizes a positively weighted sum of the two objectives of the problem above, it is Pareto optimal for that problem.

### References

- de los Campos, G., Hickey, J. M., Pong-Wong, R., Daetwyler, H. D., & Calus, M. P. L. (2013).
  Whole-genome regression and prediction methods applied to plant and animal breeding. *Genetics*, 193(2), 327–345.
  doi:[10.1534/genetics.112.143313](https://doi.org/10.1534/genetics.112.143313)
- VanRaden, P. M. (2008). Efficient methods to compute genomic predictions. *Journal of Dairy Science*, 91(11), 4414–4423.
  doi:[10.3168/jds.2007-0980](https://doi.org/10.3168/jds.2007-0980)
- VanRaden, P. M., Van Tassell, C. P., Wiggans, G. R., Sonstegard, T. S., Schnabel, R. D., Taylor, J. F., & Schenkel, F. S. (2009).
  Invited review: Reliability of genomic predictions for North American Holstein bulls. *Journal of Dairy Science*, 92(1), 16–24.
  doi:[10.3168/jds.2008-1514](https://doi.org/10.3168/jds.2008-1514)
