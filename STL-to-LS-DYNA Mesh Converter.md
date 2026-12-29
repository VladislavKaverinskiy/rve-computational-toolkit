**STL-to-LS-DYNA Mesh Converter**

**1\. Overview**

The stl_to_k.py script converts a closed STL surface geometry into a regular hexahedral mesh compatible with LS-DYNA.

The converter generates a structured Cartesian grid within a user-defined cubic RVE domain. Each hexahedral element is classified according to whether its centroid is located inside or outside the STL surface.

The resulting mesh is exported as an LS-DYNA keyword file (.k), containing:

- Nodal coordinates (\*NODE);
- Hexahedral solid elements (\*ELEMENT_SOLID);
- Material definitions (\*MAT_ELASTIC);
- Solid section definitions (\*SECTION_SOLID);
- Part definitions (\*PART).

The converter is designed for importing geometries created in external CAD systems, surface modelling software, or other geometry-generation tools.

Unlike the RVE Generator, which constructs microstructures algorithmically, this tool allows existing surface geometries to be converted into a finite-element representation.

**2\. Requirements**

The script requires Python and the following packages:

pip install numpy trimesh

Depending on the installed trimesh version and the selected spatial-query backend, an additional package may be required for point-in-mesh operations:

pip install rtree

The input STL file must represent a closed, watertight surface with consistent face orientation and a valid enclosed volume.

**3\. Input Geometry Requirements**

Before conversion, the STL geometry must satisfy the following conditions:

1.  The STL file must contain a non-empty triangular mesh.
2.  All vertex coordinates must be finite.
3.  The surface must be watertight.
4.  The mesh winding must be consistent.
5.  The enclosed volume must be valid and positive after orientation correction.

The converter checks these conditions before generating the finite-element mesh.

**Important:** The STL file defines the geometry to be classified, not the finite-element mesh itself. The actual mesh is generated independently as a regular hexahedral grid.

**4\. Mesh Generation Principle**

The computational domain is defined by its bounding coordinates:

\[  
\\mathbf{B} =  
\\begin{bmatrix}  
x_{\\min} & x_{\\max}\\  
y_{\\min} & y_{\\max}\\  
z_{\\min} & z_{\\max}  
\\end{bmatrix}  
\]

The domain must be cubic:

\[  
L_x=L_y=L_z=L  
\]

The specified element size (h) must divide the domain length exactly:

\[  
n=\\frac{L}{h}, \\qquad n\\in\\mathbb{N}  
\]

where (n) is the number of elements along each coordinate axis.

The total number of hexahedral elements is:

\[  
N_{\\mathrm{elements}}=n^3  
\]

The converter creates a regular grid and calculates the centroid of each hexahedral cell.

For every centroid (\\mathbf{x}\_c), the point-in-mesh operation determines whether it belongs to the interior of the STL geometry:

\[  
P(\\mathbf{x}\_c)=  
\\begin{cases}  
1, & \\mathbf{x}_c \\in \\Omega_{\\mathrm{STL}},\\  
0, & \\mathbf{x}_c \\notin \\Omega_{\\mathrm{STL}}.  
\\end{cases}  
\]

Elements are assigned to the corresponding LS-DYNA parts according to this classification.

The classification is performed using element centroids. Consequently, the method does not explicitly calculate intersections between the STL surface and individual hexahedral cells.

This approach is computationally efficient, but the representation of thin features and small geometric details depends on the selected element size.

**5\. Job Configuration File**

All conversion parameters are specified in an external INI configuration file.

This approach separates the geometry-processing algorithm from the parameters of individual conversion jobs.

Create a text file, for example:

stl_to_k_job.ini

A typical configuration is shown below:

\[Paths\]

stl_path = gyroid_surface.stl

output_path = gyroid.k

\[Geometry\]

xmin = 0.0

xmax = 29.7

ymin = 0.0

ymax = 29.7

zmin = 0.0

zmax = 29.7

\[Mesh\]

element_size = 0.297

elform = 13

chunk_size = 100000

\[Parts\]

inside_pid = 1

outside_pid = 2

\[Material_1\]

name = Gyroid

E = 2000

nu = 0.35

rho = 1.25e-9

\[Material_2\]

name = Matrix

E = 5000

nu = 0.30

rho = 2.70e-9

**5.1. Paths**

|     |     |
| --- | --- |
| **Parameter** | **Description** |
| stl_path | Path to the input STL geometry |
| output_path | Path to the resulting LS-DYNA keyword file |

Relative paths are resolved with respect to the directory containing the job configuration file.

Absolute paths can also be specified.

**5.2. Geometry**

The \[Geometry\] section defines the computational domain.

|     |     |
| --- | --- |
| **Parameter** | **Description** |
| xmin, xmax | Minimum and maximum X coordinates |
| ymin, ymax | Minimum and maximum Y coordinates |
| zmin, zmax | Minimum and maximum Z coordinates |

The domain must be cubic, and its dimensions must be compatible with the specified element size.

**5.3. Mesh**

|     |     |
| --- | --- |
| **Parameter** | **Description** |
| element_size | Target edge length of the regular hexahedral elements |
| elform | LS-DYNA solid element formulation identifier |
| chunk_size | Number of cell centroids processed in one batch |

The chunk_size parameter controls memory consumption during point-in-mesh classification.

Smaller values reduce temporary memory requirements but may increase processing overhead. Larger values may improve processing efficiency at the expense of higher memory consumption.

**5.4. Parts**

|     |     |
| --- | --- |
| **Parameter** | **Description** |
| inside_pid | Part ID assigned to elements located inside the STL geometry |
| outside_pid | Part ID assigned to elements located outside the STL geometry |

The two IDs must be positive and different.

**5.5. Material Definitions**

Each part must have a corresponding material configuration section:

\[Material_1\]

name = Gyroid

E = 2000

nu = 0.35

rho = 1.25e-9

The section name follows the convention:

Material_&lt;PID&gt;

where &lt;PID&gt; is the corresponding part ID.

|     |     |
| --- | --- |
| **Parameter** | **Description** |
| name | Material or phase name |
| E   | Young's modulus |
| nu  | Poisson's ratio |
| rho | Material density |

The converter uses these parameters to generate \*MAT_ELASTIC definitions.

The numerical values must be consistent with the unit system used in the subsequent LS-DYNA simulation.

**Note:** The current implementation uses the part ID as the corresponding material ID and solid section ID. Therefore, each part has its own material and section identifiers.

**6\. Running the Converter**

Run the script from a terminal:

python stl_to_k.py --job-file stl_to_k_job.ini

The --job-file argument specifies the configuration file.

To display the available command-line options:

python stl_to_k.py --help

The conversion process consists of the following stages:

1.  Reading and validating the job configuration.
2.  Checking the input STL file.
3.  Validating the computational domain and mesh resolution.
4.  Loading and validating the STL geometry.
5.  Scaling the STL geometry to the specified computational domain.
6.  Generating the regular hexahedral grid.
7.  Classifying element centroids.
8.  Assigning elements to the corresponding parts.
9.  Writing the LS-DYNA keyword file.
10. Reporting mesh statistics.

**7\. Output File**

The resulting .k file contains the complete finite-element mesh and its associated material and part definitions.

The generated keyword file includes:

|     |     |
| --- | --- |
| **LS-DYNA keyword** | **Contents** |
| \*KEYWORD | Start of the keyword file |
| \*NODE | Nodal coordinates |
| \*MAT_ELASTIC | Material properties |
| \*SECTION_SOLID | Solid element section definitions |
| \*PART | Part definitions |
| \*ELEMENT_SOLID | Hexahedral element connectivity |
| \*END | End of the keyword file |

The mesh can subsequently be imported into LS-PrePost or used directly in an LS-DYNA calculation.

**8\. Conversion Statistics**

After successful conversion, the script reports the main characteristics of the generated mesh.

These include:

|     |     |
| --- | --- |
| **Parameter** | **Description** |
| output_path | Output keyword file |
| nodes | Total number of generated nodes |
| elements | Total number of hexahedral elements |
| inside_elements | Number of elements assigned to the inside part |
| outside_elements | Number of elements assigned to the outside part |
| elements_per_axis | Number of elements along each coordinate axis |
| element_size | Actual element size |
| rve_volume | Volume of the computational domain |
| stl_volume | Volume of the scaled STL geometry |

The number of elements assigned to the two parts should satisfy:

\[  
N_{\\mathrm{elements}} =  
N_{\\mathrm{inside}}+  
N_{\\mathrm{outside}}  
\]

This relation can be used as a basic consistency check.

**9\. Practical Recommendations**

**9.1. Selecting the Element Size**

The element size should be selected according to the characteristic dimensions of the geometry.

Features substantially smaller than the element size may be represented inaccurately or completely missed.

For example, a thin wall may not contain any element centroids even if the STL surface itself is geometrically valid.

It is therefore recommended to perform a preliminary mesh-resolution study for geometries containing small-scale features.

**9.2. Computational Cost**

The total number of elements increases cubically with the number of elements along one axis:

\[  
N_{\\mathrm{elements}}=n^3  
\]

Reducing the element size by a factor of two increases the total number of elements by a factor of eight.

The mesh resolution should therefore be chosen with consideration of both geometric accuracy and available computational resources.

**9.3. STL Geometry Quality**

The converter expects a closed surface. Open surfaces, self-intersections, inconsistent face orientation, or degenerate triangles may cause validation or point-in-mesh classification problems.

The STL geometry should be checked and repaired in the originating CAD or mesh-processing software when necessary.

**9.4. Material Properties**

The generated material definitions use the linear elastic material model \*MAT_ELASTIC.

The converter does not automatically generate plasticity, damage, contact, or other advanced constitutive models.

These definitions can be modified or extended in the LS-DYNA keyword file or through subsequent preprocessing tools.

**10\. Limitations**

The current implementation has the following limitations:

- Only closed, watertight STL surfaces are accepted.
- The generated mesh is a regular Cartesian hexahedral grid.
- Element classification is based on centroid positions.
- Surface intersections with individual elements are not explicitly evaluated.
- The current STL scaling procedure uniformly fits the geometry to the specified RVE bounding box. Non-uniform scaling is rejected.
- Material definitions are limited to \*MAT_ELASTIC.
- The converter does not generate boundary conditions, contact definitions, or loading conditions.

The resulting mesh is intended as a geometric and finite-element preprocessing stage. Additional LS-DYNA model definitions may be required before performing a simulation.

**11\. Example Workflow**

A typical workflow for converting an externally generated microstructure into an LS-DYNA model is:

1.  Create or export a closed STL geometry using CAD or surface-modelling software.
2.  Inspect the STL geometry and ensure that it is watertight.
3.  Define the RVE dimensions and element size.
4.  Create the INI job configuration file.
5.  Run stl_to_k.py.
6.  Inspect the resulting .k file in LS-PrePost.
7.  Apply additional mesh processing if necessary.
8.  Add the required simulation settings and run LS-DYNA.

The converter can therefore be used as an independent geometry-import module within a broader RVE modelling and simulation workflow.