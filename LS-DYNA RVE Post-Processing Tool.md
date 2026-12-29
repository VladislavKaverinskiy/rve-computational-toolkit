**1\. Overview**

This project provides a Python-based post-processing tool for the analysis of LS-DYNA simulations of representative volume elements (RVEs) with heterogeneous and composite microstructures.

The tool processes simulation results, evaluates the mechanical response and damage evolution of the RVE, performs phase-specific analysis, generates plots, and exports numerical results to Excel workbooks.

**2\. Configuration**

The analysis is controlled through an external configuration file named analysis_job.txt.

Each simulation case can be processed using a separate configuration file, allowing the input and output directories and analysis parameters to be modified without changing the Python source code.

**2.1. Example configuration**

\[Paths\]

cases_dir = D:\\LS_projects\\Al_Sn\\work_cases\\case_1\\

results_dir = D:\\LS_projects\\Al_Sn\\work_cases\\results

summary_file = properties.xlsx

\[Parts\]

matrix = 1

SiC_poly = 2

SiC_fl = 3

Sn = 4

bufer = 0

top = 5

bottom = 6

\[Materials\]

1 = Matrix

2 = SiC_poly

3 = SiC_fl

4 = Sn

\[Analysis\]

contact_tolerance = 1e-5

avalanche_threshold = 0.10

plateau_fraction = 0.10

\[Plotting\]

show_plots = false

**2.2. Configuration parameters**

**Paths**

|     |     |
| --- | --- |
| **Parameter** | **Description** |
| cases_dir | Directory containing the LS-DYNA simulation case and its result files. |
| results_dir | Directory where the processed results will be stored. |
| summary_file | Name of the Excel workbook used to collect summary data from processed cases. |

**Parts**

This section defines the LS-DYNA Part IDs associated with the individual RVE constituents and auxiliary components.

|     |     |
| --- | --- |
| **Parameter** | **Description** |
| matrix | Part ID assigned to the matrix phase. |
| SiC_poly | Part ID assigned to polyhedral SiC particles. |
| SiC_fl | Part ID assigned to SiC flakes. |
| Sn  | Part ID assigned to the Sn phase. |
| bufer | Part ID assigned to the buffer component. |
| top | Part ID of the upper compression plate. |
| bottom | Part ID of the lower compression plate. |

**Materials**

Defines the correspondence between material Part IDs and their descriptive names.

These names are used to identify and distinguish material phases during phase-specific post-processing.

**Analysis**

|     |     |
| --- | --- |
| **Parameter** |     | **Description** |
| contact_tolerance |     | Tolerance used to identify nodes belonging to the compression plate contact surfaces. |
| avalanche_threshold |     | Relative threshold used to identify the damage avalanche interval based on the damage rate. |
| plateau_fraction |     | Fraction of the simulation time interval used to evaluate the final stress plateau. |
| **Plotting**<br><br>**Parameter** | **Description** |     |
| show_plots | If true, generated plots are displayed interactively. If false, figures are closed after being saved. |     |
