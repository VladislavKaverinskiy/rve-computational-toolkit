**STL-Based Interface Mesh Smoothing**

**1\. Overview**

The smooth_interface_to_stl.py script performs geometry-based smoothing of interfaces in an existing hexahedral LS-DYNA mesh.

Unlike conventional mesh-smoothing algorithms, which modify nodal coordinates according to local geometric or numerical averaging, this tool uses an original STL surface as a geometric reference.

The script identifies nodes shared by elements belonging to different LS-DYNA parts and projects these nodes toward the closest points on the STL surface.

The resulting nodal displacement is controlled by two parameters:

- strength — determines the fraction of the projection displacement to apply;
- max_move — limits the maximum accepted projection distance relative to the characteristic element size.

An additional Jacobian-based safety procedure reduces the applied displacement if the proposed nodal movements cause any element to become degenerate or inverted at its center.

The script is intended for correcting the geometry of interfaces in an existing finite-element mesh, particularly meshes obtained by discretizing complex microstructures using regular Cartesian hexahedral grids.

**Main features**

- Reads an existing LS-DYNA keyword file.
- Identifies nodes shared by elements with different Part IDs.
- Loads an original STL surface as a geometric reference.
- Uniformly scales and translates the STL to match the mesh bounding box.
- Projects interface nodes onto the closest points of the STL surface.
- Rejects projections exceeding a specified distance threshold.
- Checks element Jacobian determinants before and after smoothing.
- Automatically reduces the applied displacement if necessary.
- Preserves the original LS-DYNA keyword cards, modifying only nodal coordinate records.

**2\. Requirements**

The script requires Python and the following packages:

pip install numpy trimesh rtree

The rtree package provides spatial-indexing functionality used by trimesh.proximity.closest_point().

Python 3.10 or newer is recommended because the script uses the newline argument of Path.write_text().

**3\. Input Files**

The script requires two input files.

**3.1. LS-DYNA Keyword File**

The input .k file must contain:

- A \*NODE section with nodal IDs and coordinates.
- An \*ELEMENT_SOLID section containing 8-node hexahedral elements.
- Valid references from element connectivity to existing node IDs.

The script reads the first eight node IDs from each solid element record.

The mesh must contain at least two different Part IDs sharing nodes along their interfaces.

**Important:** The current implementation identifies interface nodes by checking whether a node belongs to elements with different Part IDs. It does not determine which particular pair of parts shares the node.

Consequently, if the input model contains several phases with different Part IDs, all nodes shared by different parts are considered interface nodes and are projected toward the same STL surface.

For the intended two-phase application, the input mesh should therefore contain two parts representing the regions separated by the reference STL surface.

**3.2. Reference STL File**

The STL file represents the target geometry of the interface.

The surface must satisfy the following conditions:

- It must be a valid triangular mesh.
- It must be watertight.
- Its face winding must be consistent.
- It must have non-zero dimensions along all three coordinate axes.

The STL surface is used exclusively as a geometric reference. The script does not regenerate the finite-element mesh or modify its element connectivity.

**4\. Smoothing Principle**

**4.1. Interface Node Identification**

For every node, the script determines the set of Part IDs of elements connected to that node.

A node is classified as an interface node if it belongs to elements with more than one distinct Part ID:

\[  
\\left|\\mathcal{P}(n)\\right|>1  
\]

where (\\mathcal{P}(n)) denotes the set of Part IDs associated with node (n).

Only these nodes are considered for geometric correction.

Nodes belonging exclusively to one Part remain unchanged.

**4.2. STL Alignment**

Before projection, the STL geometry is uniformly scaled and translated to match the bounding box of the finite-element mesh.

The scale factors along the three coordinate axes are calculated as:

\[  
s_x=\\frac{L_x^{\\mathrm{mesh}}}{L_x^{\\mathrm{STL}}},  
\\qquad  
s_y=\\frac{L_y^{\\mathrm{mesh}}}{L_y^{\\mathrm{STL}}},  
\\qquad  
s_z=\\frac{L_z^{\\mathrm{mesh}}}{L_z^{\\mathrm{STL}}}  
\]

Uniform scaling is possible only if:

\[  
s_x\\approx s_y\\approx s_z  
\]

The transformation applied to each STL vertex is:

\[  
\\mathbf{x}'=  
s(\\mathbf{x}-\\mathbf{x}_{\\min}^{\\mathrm{STL}})_  
_+\\mathbf{x}_{\\min}^{\\mathrm{mesh}}  
\]

where (s) is the common scale factor.

This operation aligns the minimum bounding-box corners of the STL and the finite-element mesh.

The script does not perform rotational alignment. The STL and mesh must already have compatible orientations and matching aspect ratios.

**4.3. Projection onto the STL Surface**

For every interface node (\\mathbf{x}\_i), the closest point on the STL surface is calculated:

\\underset{\\mathbf{p}\\in S_{\\mathrm{STL}}}{\\operatorname{argmin}}  
\\left|\\mathbf{p}-\\mathbf{x}\_i\\right|  
\]

The corresponding projection distance is:

\[  
d_i=\\left|\\mathbf{x}\_i^{\*}-\\mathbf{x}\_i\\right|  
\]

The script estimates a characteristic element size (h) using the median length of three representative element edges.

The estimate is based on the first 10,000 elements, or all elements if the mesh contains fewer than 10,000.

The maximum accepted projection distance is:

\[  
d_{\\max}=m h  
\]

where (m) is the max_move parameter.

Projections satisfying

\[  
d_i\\leq d_{\\max}  
\]

are accepted. More distant projections are rejected, and the corresponding nodes remain unchanged.

**4.4. Displacement Control**

For accepted interface nodes, the projection displacement is:

\[  
\\Delta\\mathbf{x}\_i=  
\\mathbf{x}\_i^{\*}-\\mathbf{x}\_i  
\]

The displacement field is multiplied by the strength parameter:

\\text{strength}\\cdot\\Delta\\mathbf{x}\_i  
\]

The final nodal coordinates are:

\\mathbf{x}\_i+  
\\alpha\\Delta\\mathbf{x}\_i^{\\mathrm{applied}}  
\]

where (\\alpha) is an additional global safety coefficient determined by the Jacobian validation procedure.

Thus, the actual displacement depends on both strength and the automatically determined value of (\\alpha).

**4.5. Jacobian-Based Mesh Quality Protection**

Before modifying nodal coordinates, the script calculates the signed Jacobian determinant at the center of every hexahedral element.

The calculation assumes the following element node ordering:

\[  
n_{000},n_{100},n_{110},n_{010},  
n_{001},n_{101},n_{111},n_{011}  
\]

All original elements must have positive center Jacobians:

\[  
J_e^{0}>0  
\]

If any element has a non-positive center Jacobian, the script stops and reports the number of affected elements.

After calculating the proposed nodal displacements, the script checks the Jacobians of the modified mesh.

The initial safety coefficient is:

\[  
\\alpha=1  
\]

If any element violates the prescribed Jacobian threshold, the coefficient is repeatedly halved:

\[  
\\alpha_{k+1}=\\frac{\\alpha_k}{2}  
\]

The process continues until all elements satisfy:

\[  
J_e^{\\mathrm{new}}>  
\\max\\left(10^{-4}J_{\\min}^{0},10^{-14}\\right)  
\]

where (J_{\\min}^{0}) is the minimum original center Jacobian.

If no acceptable displacement is found before the coefficient drops below (1/1024), the script sets (\\alpha=0) and retains the original nodal coordinates.

This procedure provides a basic protection against element inversion or degeneration at the element centers. It does not guarantee positive Jacobians at all integration points or prevent every possible form of element distortion.

**5\. Command-Line Parameters**

The script is executed directly from a terminal.

The following arguments are available:

|     |     |     |     |
| --- | --- | --- | --- |
| **Argument** | **Required** | **Default** | **Description** |
| \--input | Yes | —   | Input LS-DYNA keyword file |
| \--stl | Yes | —   | Reference STL surface |
| \--output | Yes | —   | Output LS-DYNA keyword file |
| \--strength | No  | 0.8 | Fraction of the projection displacement to apply |
| \--max-move | No  | 1.5 | Maximum accepted projection distance in characteristic element sizes |

**5.1. Input and Output Files**

\--input specifies the original LS-DYNA mesh.

\--stl specifies the reference surface used for interface correction.

\--output specifies the destination of the modified keyword file.

The output file can be written to a different directory. Missing parent directories are created automatically.

It is recommended to use a separate output filename to preserve the original mesh.

**5.2. Strength**

The strength parameter controls the initial projection displacement:

\[  
0\\leq\\text{strength}\\leq1  
\]

|     |     |
| --- | --- |
| **Value** | **Effect** |
| 0.0 | No nodal displacement |
| 0.25 | 25% of the projection displacement |
| 0.5 | 50% of the projection displacement |
| 0.8 | 80% of the projection displacement |
| 1.0 | Full projection displacement before Jacobian-based reduction |

A lower value provides a more conservative correction.

A value of 1.0 does not necessarily mean that all interface nodes reach the STL surface, because the Jacobian safety procedure may reduce the applied displacement.

**5.3. Max Move**

The max_move parameter defines the maximum accepted projection distance in units of the estimated characteristic element size:

\[  
d_{\\max}=\\text{max_move}\\cdot h  
\]

For example, if:

\[  
h=0.1  
\]

and:

\[  
\\text{max_move}=1.5  
\]

then the maximum accepted projection distance is:

\[  
d_{\\max}=0.15  
\]

Nodes farther from the reference surface are not moved.

This parameter prevents interface nodes from being projected over excessively large distances, which could indicate incorrect STL alignment or an incompatible reference geometry.

**6\. Running the Script**

A basic execution command is:

python smooth_interface_to_stl.py --input mesh.k --stl geometry.stl --output mesh_smoothed.k

To specify the projection strength and maximum movement distance:

python smooth_interface_to_stl.py --input mesh.k --stl geometry.stl --output mesh_smoothed.k --strength 0.8 --max-move 1.5

An example using absolute paths on Windows:

python smooth_interface_to_stl.py \`

\--input "D:\\RVE\\mesh.k" \`

\--stl "D:\\RVE\\geometry.stl" \`

\--output "D:\\RVE\\mesh_smoothed.k" \`

\--strength 0.8 \`

\--max-move 1.5

To display all available command-line options:

python smooth_interface_to_stl.py --help

**7\. Processing Workflow**

The script performs the following operations:

1.  Reads the input LS-DYNA keyword file.
2.  Extracts nodal coordinates and 8-node solid element connectivity.
3.  Checks node references and duplicate node IDs.
4.  Loads and validates the reference STL surface.
5.  Scales and translates the STL to match the mesh bounding box.
6.  Identifies nodes shared by elements with different Part IDs.
7.  Calculates the closest points on the STL surface.
8.  Estimates the characteristic element size.
9.  Rejects projections exceeding the maximum permitted distance.
10. Constructs the nodal displacement field.
11. Checks the original element Jacobians.
12. Determines a safe global displacement coefficient.
13. Updates the nodal coordinate records.
14. Writes the resulting LS-DYNA keyword file.

**8\. Console Output**

During execution, the script reports the main processing parameters and results.

Typical output includes:

|     |     |
| --- | --- |
| **Output** | **Description** |
| STL scale factor | Uniform scaling factor applied to the STL |
| Mesh bounds | Minimum and maximum mesh coordinates |
| Nodes | Total number of mesh nodes |
| Elements | Total number of hexahedral elements |
| Interface nodes | Number of nodes shared by different Part IDs |
| Accepted projections | Number of nodes satisfying the maximum-distance criterion |
| Rejected distant projections | Number of nodes excluded from projection |
| Characteristic element size | Estimated representative element size |
| Applied displacement fraction | Final global safety coefficient (\\alpha) |
| Moved nodes | Number of nodes with non-zero applied displacement |
| Maximum node movement | Maximum actual nodal displacement |
| Output | Location of the resulting keyword file |

The number of accepted projections does not necessarily equal the number of moved nodes. For example, if strength=0, accepted nodes receive zero displacement.

Similarly, if the Jacobian-based procedure rejects the proposed movement, the output mesh retains its original coordinates.

**9\. Output File Preservation**

The script modifies only the nodal coordinate records in the original keyword file.

Other keyword cards are retained from the input file, including:

- Element connectivity;
- Part definitions;
- Material definitions;
- Section definitions;
- Boundary conditions;
- Contact definitions;
- Other keyword cards and comments.

The updated node coordinates are written in comma-separated format with up to 12 significant digits.

The script does not regenerate the mesh or renumber nodes and elements.

**Note:** Although the original keyword cards are retained, the formatting of the modified \*NODE records is not preserved exactly. These records are rewritten using the script's output format.

**10\. Practical Recommendations**

**10.1. Verify STL Alignment**

The STL is aligned to the mesh using uniform scaling and translation of its minimum bounding-box corner.

Before running the script, ensure that both geometries have:

- The same orientation;
- Compatible aspect ratios;
- Corresponding spatial extents;
- The same intended interface geometry.

The script does not automatically correct rotations or determine whether the STL represents the correct internal phase boundary.

**10.2. Start with Conservative Parameters**

For an initial test, use:

python smooth_interface_to_stl.py --input mesh.k --stl geometry.stl --output mesh_smoothed.k --strength 0.5 --max-move 1.0

After inspecting the result, the projection strength can be increased if necessary.

It is recommended to compare several values of strength and max_move rather than immediately applying full projection.

**10.3. Check the Output Mesh**

After smoothing, inspect the resulting mesh in LS-PrePost or another finite-element visualization tool.

Pay particular attention to:

- Interface geometry;
- Local element distortion;
- Element aspect ratios;
- Mesh continuity;
- Contact and boundary regions;
- The distribution of the two phases.

The Jacobian validation performed by the script is not a substitute for a complete mesh-quality assessment.

**10.4. Preserve the Original Mesh**

Always retain an unmodified copy of the input .k file.

The smoothing operation changes nodal coordinates and can affect the geometry of the finite-element model, even though element connectivity and other keyword definitions remain unchanged.

**11\. Limitations**

The current implementation has the following limitations:

- Only 8-node \*ELEMENT_SOLID elements are processed.
- The keyword reader supports comma-separated and whitespace-separated records; it is not a general-purpose LS-DYNA keyword parser.
- Element records are expected to contain the element ID, Part ID, and eight node IDs on one line.
- Interface nodes are identified using shared nodes between different Part IDs.
- All identified interface nodes are projected toward the same STL surface.
- STL alignment is limited to uniform scaling and translation.
- Rotational alignment and non-uniform scaling are not supported.
- The characteristic element size is estimated from the first 10,000 elements.
- Projection distance is measured to the closest STL surface point, without considering the intended direction of movement.
- Jacobian validation is performed at element centers, not at all integration points.
- The script does not perform a complete mesh-quality assessment.
- The script does not modify element connectivity, material properties, or boundary conditions.

The tool is intended for meshes whose topology is already established and whose interface geometry requires correction against a known reference surface.

**12\. Example Workflow**

A typical workflow for correcting the interface of an STL-derived finite-element microstructure is:

1.  Generate or obtain a closed STL representation of the microstructure.
2.  Convert the STL into a regular hexahedral LS-DYNA mesh using stl_to_k.py.
3.  Inspect the generated mesh and verify the Part assignments.
4.  Run smooth_interface_to_stl.py using the original STL as the reference geometry.
5.  Inspect the corrected interface in LS-PrePost.
6.  Perform additional mesh-quality checks if required.
7.  Use the resulting keyword file for LS-DYNA simulations.

This tool complements the STL-to-LS-DYNA converter by providing a separate interface-correction stage without regenerating the finite-element mesh.