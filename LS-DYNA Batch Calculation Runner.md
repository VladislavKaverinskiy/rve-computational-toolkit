# LS-DYNA Batch Calculation Runner

## 1. Overview

The LS-DYNA Batch Calculation Runner is a Python utility designed to
automate the execution of multiple LS-DYNA simulations.

The script recursively searches a specified directory for LS-DYNA
keyword input files (\*.k) and executes the corresponding simulations
using the LS-DYNA MPP solver and MPI.

The main features include:

-   Recursive discovery of LS-DYNA input files.

-   Automatic execution of multiple simulation cases.

-   Configurable solver executable and environment initialization
    script.

-   User-defined number of MPI processes.

-   Configurable LS-DYNA memory allocation.

-   Automatic skipping of calculations previously identified as normally
    terminated.

-   Basic verification of calculation completion using LS-DYNA message
    files.

-   Reporting of execution errors and warnings.

All configuration parameters can be specified through command-line
arguments. Default values are provided for frequently used settings.

## 2. Requirements

The following software and components are required:

-   Python 3.9 or newer.

-   LS-DYNA solver installation.

-   LS-DYNA environment initialization batch file (lsdynamsvar.bat).

-   Microsoft MPI (mpiexec).

-   A Windows operating system.

The solver executable, batch file, and MPI installation must be
accessible on the target computer.

No additional Python packages are required.

## 3. Directory Structure

The script searches recursively for LS-DYNA input files inside the
directory specified by \--root-dir.

An example directory structure is shown below:

work_cases/

│

├── case_1/

│ ├── model.k

│ ├── mes0000

│ ├── d3plot

│ └── \...

│

├── case_2/

│ ├── model.k

│ └── \...

│

├── case_3/

│ ├── model.k

│ └── \...

│

└── case_4/

├── model.k

└── \...

Each input file is executed in its own parent directory. Consequently,
LS-DYNA output files are generated in the same directory as the
corresponding input file.

**Important:** Each simulation case should preferably have its own
working directory. The completion check is performed using all mes\*
files found in the corresponding directory.

## 4. Command-Line Parameters

The script supports the following command-line arguments:

  ------------------------------------------------------------------------------------
  **Argument**   **Default value**                   **Description**
  -------------- ----------------------------------- ---------------------------------
  \--root-dir    E:\\LS_projects\\ML_RVE\\rve_it_3   Root directory for recursive
                                                     input-file discovery.

  \--lsrun-bat   Configured LS-DYNA batch file path  Path to lsdynamsvar.bat.

  \--solver      Configured LS-DYNA solver path      Path to the LS-DYNA MPP
                                                     executable.

  \--ncpu        64                                  Number of MPI processes used for
                                                     each simulation.

  \--memory      200m                                Memory allocation parameter
                                                     passed to LS-DYNA.

  \--pattern     \*.k                                File pattern used to identify
                                                     input files.
  ------------------------------------------------------------------------------------

All arguments are optional. If an argument is omitted, its default value
is used.

### 4.1. Root directory

The \--root-dir argument specifies the directory in which the script
searches for LS-DYNA input files.

The search is recursive, meaning that input files can be located in
nested subdirectories.

Example:

python runner.py \--root-dir \"D:\\LS_projects\\Al_Sn\\work_cases\"

### 4.2. LS-DYNA environment initialization

The \--lsrun-bat argument specifies the location of the LS-DYNA
environment initialization batch file.

Example:

\--lsrun-bat \"E:\\Program
Files\\ansys\\v231\\ansys\\bin\\winx64\\lsprepost48\\LS-Run
1.0\\lsdynamsvar.bat\"

This batch file is executed before starting the solver.

### 4.3. Solver executable

The \--solver argument specifies the LS-DYNA executable used for the
calculations.

For example, an MPP solver configured for Microsoft MPI can be specified
as:

\--solver \"E:\\Program
Files\\ansys\\v231\\ansys\\bin\\winx64\\lsdyna_mpp_sp_msmpi.exe\"

The selected executable must be compatible with the installed LS-DYNA
environment and MPI implementation.

### 4.4. Number of MPI processes

The \--ncpu argument defines the number of MPI processes used for each
simulation.

Example:

python runner.py \--ncpu 32

The value must be a positive integer.

The optimal number of processes depends on the computational model,
available hardware resources, memory capacity, and LS-DYNA solver
configuration.

### 4.5. Memory allocation

The \--memory argument specifies the memory allocation parameter passed
to LS-DYNA.

Default:

200m

Example:

python runner.py \--memory 300m

The value is passed directly to the solver command. Its appropriate
setting depends on the LS-DYNA version and the requirements of the
simulation.

### 4.6. Input-file search pattern

The \--pattern argument defines the filename pattern used during
recursive input-file discovery.

Default:

\*.k

Example:

python runner.py \--pattern \"\*.key\"

This option can be used to process alternative LS-DYNA keyword file
extensions.

## 5. Running the Script

### 5.1. Default execution

To start calculations using the default configuration:

python runner.py

### 5.2. Execution with custom parameters

A complete example with user-defined settings:

python runner.py \`

\--root-dir \"D:\\LS_projects\\Al_Sn\\work_cases\" \`

\--lsrun-bat \"E:\\Program
Files\\ansys\\v231\\ansys\\bin\\winx64\\lsprepost48\\LS-Run
1.0\\lsdynamsvar.bat\" \`

\--solver \"E:\\Program
Files\\ansys\\v231\\ansys\\bin\\winx64\\lsdyna_mpp_sp_msmpi.exe\" \`

\--ncpu 64 \`

\--memory 200m \`

\--pattern \"\*.k\"

### 5.3. Displaying available options

To display the command-line help:

python runner.py \--help

## 6. Calculation Execution Workflow

The script performs the following operations:

1.  Parses command-line arguments.

2.  Validates the existence of the root directory, LS-DYNA batch file,
    and solver executable.

3.  Recursively searches for input files matching the specified pattern.

4.  Checks whether each calculation has already been completed.

5.  Skips cases identified as normally terminated.

6.  Initializes the LS-DYNA environment using the specified batch file.

7.  Starts the LS-DYNA MPP solver through mpiexec.

8.  Checks the process return code and searches for normal termination
    markers.

9.  Continues with the next input file.

Each calculation is executed with the working directory set to the
parent directory of its input file.

## 7. Calculation Completion Detection

Before launching a simulation, the script checks for message files
matching the pattern:

mes\*

These files are commonly generated by LS-DYNA during MPP calculations.

The script searches their contents for one of the following normal
termination markers:

Normal termination

NORMAL TERMINATION

N o r m a l t e r m i n a t i o n

If at least one message file contains a recognized marker, the
corresponding calculation is considered completed and is skipped.

After a new calculation finishes, the same check is performed to
distinguish between a successful process return code and a confirmed
normal LS-DYNA termination.

**Note:** This is a marker-based completion check rather than a
comprehensive validation of all MPP domains or simulation output files.
In particular, multiple input files sharing one working directory may
also share the same message files.

## 8. Console Output

During execution, the script displays:

-   The total number of discovered input files.

-   The current calculation index.

-   The input file path.

-   The working directory.

-   The number of MPI processes.

-   The memory allocation parameter.

-   The executed solver command.

-   The execution status.

The following status messages may appear:

  -----------------------------------------------------------------------
  **Message**                 **Meaning**
  --------------------------- -------------------------------------------
  Found N LS-DYNA input       Number of discovered input files.
  files.                      

  SKIP: calculation already   A normal termination marker was detected;
  finished.                   execution was skipped.

  Finished successfully       The solver process returned code 0 and
                              normal termination was detected.

  WARNING                     The process returned code 0, but normal
                              termination was not detected.

  ERROR                       The solver process returned a non-zero exit
                              code.
  -----------------------------------------------------------------------

## 9. Important Considerations

-   The script processes input files sequentially. It does not launch
    multiple independent simulations concurrently.

-   The number specified by \--ncpu controls the MPI processes used by
    each individual simulation.

-   Each input file is executed in its parent directory.

-   The script does not modify the LS-DYNA input files.

-   Existing calculations are skipped only when a recognized normal
    termination marker is found in the corresponding message files.

-   A non-zero process return code is reported as an error, but the
    script continues processing subsequent input files.

-   A zero return code does not necessarily guarantee successful LS-DYNA
    termination.

-   The completion check assumes that message files in a working
    directory belong to the calculation being checked.

For reliable operation, it is recommended to maintain a separate working
directory for each simulation case.

## 10. Example Use Case

For a collection of RVE models located in separate directories, the
following command can be used:

python runner.py \`

\--root-dir \"D:\\LS_projects\\Al_Sn\\work_cases\" \`

\--ncpu 64 \`

\--memory 200m

The script will discover all matching .k files, check their completion
status, and execute the remaining calculations sequentially.

This approach is particularly useful for managing large batches of
computationally intensive LS-DYNA simulations without manually launching
each case.
