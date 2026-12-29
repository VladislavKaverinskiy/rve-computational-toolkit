# rve-computational-toolkit
A Python toolkit for parametric generation of heterogeneous 3D representative volume elements (RVEs), parallel microstructure generation, LS-DYNA model preparation, and finite-element simulation post-processing.

# RVE Generator — User Guide

## 1. Overview

`RVEGenerator` is the high-level controller for constructing three-dimensional representative volume elements (RVEs) on structured hexahedral meshes and exporting the resulting mesh to LS-DYNA keyword format.

The implementation separates orchestration from geometry:

- `rve_generator.py` contains the `RVEGenerator` class, configuration defaults, phase assignment, interface smoothing, mesh reindexing, and the generation/export workflow.
- `rve_geometry.py` contains mesh utilities and the geometric routines used to construct and classify the microstructural phases.

The generator supports two levels of geometry definition:

1. **Base matrix structure**, selected by `structure_type`.
2. **Additional discrete features**, independently specified by `features_config`.

This distinction is important. For example, `gyroid` is a base continuous structure, whereas a `flake` is an additional inclusion added to an already generated base matrix.

All geometric lengths use the same coordinate units. The code does not impose a particular physical unit system; choose one consistently for `L`, radii, lengths, and mesh dimensions.

## 2. Installation and project layout

The source files used by the generator are:

```text
project/
├── rve_generator.py
├── rve_geometry.py
├── measure_stage.py
├── run_generator.py
└── test_output/
```

The implementation imports NumPy and SciPy modules, including `scipy.ndimage`, `scipy.interpolate`, and `scipy.sparse`. The geometry module also uses Python multiprocessing and shared memory.

Keep `rve_generator.py`, `rve_geometry.py`, and `measure_stage.py` importable from the script that runs the model.

## 3. Basic API

### 3.1 Create a generator from a configuration dictionary

```python
from rve_generator import RVEGenerator

config = {
    "file_name": "gyroid_sample",
    "L": 1.05,
    "nx": 100,
    "ny": 100,
    "nz": 100,
    "structure_type": "gyroid",
    "use_pores": True,
    "target_porosity": 0.35,
}

generator = RVEGenerator(config)
generator.run()
```

`RVEGenerator(config)` starts from the built-in defaults and overwrites only the keys supplied by the user. Unspecified parameters retain their default values.

### 3.2 Update parameters after construction

```python
generator = RVEGenerator()

generator.set_parameters(
    structure_type="gyroid",
    use_pores=True,
    target_porosity=0.35,
)

generator.run()
```

`set_parameters()` updates the existing configuration, validates it, and returns the generator object. Calls can therefore be chained.

### 3.3 Separate generation and export

```python
generator = RVEGenerator(config)

generator.generate()                 # Build geometry and final mesh
generator.export_k("custom_name.k")   # Export the generated mesh
```

`export_k()` requires `generate()` to have completed. The convenience method `run()` performs both operations and returns the output filename.

## 4. Windows multiprocessing requirement

When multiprocessing is enabled on Windows, the script entry point must be protected. Otherwise, spawned worker processes may import the script and execute the generation procedure again.

Use this pattern:

```python
from multiprocessing import freeze_support
from rve_generator import RVEGenerator


def main():
    config = {
        "file_name": "dendritic_example",
        "structure_type": "dendritic",
        "use_multiprocessing": True,
        "parallel_workers": 4,
    }

    generator = RVEGenerator(config)
    generator.run()


if __name__ == "__main__":
    freeze_support()
    main()
```

Keep calls that start generation or create process pools inside `main()` (or another function called from the guarded entry point). Imports and function definitions may remain at module level.

## 5. Mesh and domain parameters

| Parameter | Default | Meaning |
|---|---:|---|
| `L` | `1.05` | Side length of the cubic RVE domain. |
| `nx` | `75` | Number of mesh nodes along X. |
| `ny` | `74` | Number of mesh nodes along Y. |
| `nz` | `75` | Number of mesh nodes along Z. |
| `cell_size` | `0.35` | Characteristic period used by the periodic gyroid/grid fields. The field scale is `2π / cell_size`. |
| `rotation_angles_deg` | `(0, 0, 0)` | Rotation angles about X, Y, and Z, in degrees, applied to the sampling coordinates for continuous periodic structures. |
| `file_name` | `"rve"` | Default output basename. |
| `output_dir` | `"test_output"` | Directory used by `run()`/`export_k()` when no explicit filename is supplied. |

The mesh is generated using `nx × ny × nz` nodes. The number of hexahedral elements is:

\[
N_e=(n_x-1)(n_y-1)(n_z-1).
\]

The node coordinates span `[0, L]` in each coordinate direction. Thus, `nx`, `ny`, and `nz` are node counts, not element counts. Each hexahedron is classified using its centroid.

The current validation requires `L > 0` and each mesh dimension to be at least 2.

## 6. Base matrix structures

The accepted `structure_type` values are:

- `"dendritic"`
- `"gyroid"`
- `"grid"`
- `"closed_pores"`
- `"polyhedral_pores"`
- `"fibers"`
- `"none"`

For all non-dendritic porous base structures, set `use_pores=True`. If `use_pores=False`, the base matrix is assigned as fully solid (except for the special dendritic branch, which is generated independently).

### 6.1 Solid matrix: `structure_type="none"`

This option creates a fully solid base matrix. It is useful when the desired microstructure consists of a solid matrix with additional discrete inclusions or pores defined through `features_config`.

```python
config = {
    "file_name": "solid_matrix",
    "structure_type": "none",
    "use_pores": False,
    "features_config": [],
}
```

### 6.2 Gyroid: `structure_type="gyroid"`

The gyroid field is evaluated as

\[
G(x,y,z)=\sin x\cos y+\sin y\cos z+\sin z\cos x.
\]

The coordinates are scaled by `2π / cell_size` after applying `rotation_angles_deg`. The field is normalized, and a threshold is selected by scanning 300 candidate values to approximate `target_porosity`. A smooth transition field is then sampled at the eight nodes of each hexahedron and used for element classification.

Relevant parameters:

| Parameter | Default | Meaning |
|---|---:|---|
| `cell_size` | `0.35` | Characteristic periodic length scale. |
| `rotation_angles_deg` | `(0, 0, 0)` | Orientation of the periodic field. |
| `use_pores` | `False` | Must be `True` to activate the gyroid base-structure branch. |
| `target_porosity` | `0.5` | Target fraction used during threshold selection. |
| `interface_width` | `0.05` | Controls the width of the smooth transition applied to the scalar field. |

```python
config = {
    "file_name": "gyroid_35",
    "L": 1.05,
    "nx": 100,
    "ny": 100,
    "nz": 100,
    "cell_size": 0.35,
    "rotation_angles_deg": (0.0, 0.0, 0.0),
    "structure_type": "gyroid",
    "use_pores": True,
    "target_porosity": 0.35,
    "interface_width": 0.05,
}
```

The requested porosity is approximated on the sampled field and then discretized on the finite-element mesh. It should not be interpreted as an exact analytical porosity.

### 6.3 Orthogonal grid: `structure_type="grid"`

The grid field is

\[
Q(x,y,z)=\max(\cos x,\cos y,\cos z).
\]

It uses the same coordinate scaling, rotation, threshold-selection procedure, and phase-classification approach as the gyroid.

```python
config = {
    "file_name": "orthogonal_grid",
    "structure_type": "grid",
    "use_pores": True,
    "L": 1.05,
    "cell_size": 0.25,
    "target_porosity": 0.30,
    "rotation_angles_deg": (0.0, 0.0, 0.0),
}
```

### 6.4 Closed pores: `structure_type="closed_pores"`

Closed pores are represented through a superposition of Gaussian contributions centered at randomly distributed pore centers. The pore radii are sampled from a lognormal distribution. The resulting scalar field is normalized, thresholded, and converted into solid, pore, and interface element masks.

Relevant parameters:

| Parameter | Default | Meaning |
|---|---:|---|
| `use_pores` | `False` | Must be `True` to activate this base structure. |
| `n_pores` | `98` | Number of Gaussian pore contributions. |
| `pore_radius_mean` | `0.0043` | Mean pore-radius parameter, in domain length units. |
| `pore_radius_cv` | `0.56` | Coefficient of variation of pore radii, `standard deviation / mean`. |
| `target_porosity` | `0.5` | Target porosity used for field threshold selection. |
| `interface_width` | `0.05` | Smooth transition width in the normalized scalar field. |

```python
config = {
    "file_name": "closed_pore_matrix",
    "structure_type": "closed_pores",
    "use_pores": True,
    "n_pores": 120,
    "pore_radius_mean": 0.012,
    "pore_radius_cv": 0.25,
    "target_porosity": 0.20,
}
```

The parameter `pore_radius_mean` controls the spatial scale of the Gaussian contributions; it does not directly prescribe a final equivalent-sphere radius after thresholding and overlap.

### 6.5 Polyhedral pores: `structure_type="polyhedral_pores"`

This option generates irregular convex polyhedral voids. Each pore is defined by the intersection of randomly oriented half-spaces. The implementation samples a number of planes for each pore and accumulates the resulting pore masks.

Relevant parameters:

| Parameter | Default | Meaning |
|---|---:|---|
| `use_pores` | `False` | Must be `True` to activate the polyhedral-pore branch. |
| `n_pores` | `98` | Number of polyhedral pores. |
| `pore_radius_mean` | `0.0043` | Mean characteristic pore-size parameter. |
| `pore_radius_cv` | `0.56` | Coefficient of variation of pore-size distribution. |

```python
config = {
    "file_name": "polyhedral_pores",
    "structure_type": "polyhedral_pores",
    "use_pores": True,
    "n_pores": 150,
    "pore_radius_mean": 0.010,
    "pore_radius_cv": 0.20,
}
```

The generated polyhedra are stochastic and are not explicitly clipped at the RVE boundary. Overlap between pores is allowed. The characteristic radius is a scale parameter, not a guaranteed inscribed, circumscribed, or equivalent-volume radius.

### 6.6 Base fibers: `structure_type="fibers"`

The base fiber field is formed from randomly positioned, randomly oriented straight fiber axes. A Gaussian radial contribution is evaluated around each axis, and the combined field is classified into solid, pore, and interface regions.

Relevant parameters:

| Parameter | Default | Meaning |
|---|---:|---|
| `use_pores` | `False` | Must be `True` to activate the base fiber structure. |
| `n_fibers` | `50` | Number of straight fiber axes. |
| `fiber_radius_mean` | `0.01` | Mean fiber-radius parameter. |
| `fiber_radius_cv` | `0.05` | Coefficient of variation of fiber radii. |

```python
config = {
    "file_name": "base_fiber_network",
    "structure_type": "fibers",
    "use_pores": True,
    "n_fibers": 80,
    "fiber_radius_mean": 0.012,
    "fiber_radius_cv": 0.10,
    "target_porosity": 0.25,
}
```

**Implementation distinction:** this base-structure option uses the `fiber_structure()` scalar-field routine. It is not the same geometry as the stochastic curved cylindrical fibers available as additional features (Section 7.3).

### 6.7 Dendritic Al–Sn structure: `structure_type="dendritic"`

The dendritic option generates randomly positioned dendritic trees. Each tree consists of cylindrical primary and secondary branches. The generator first searches for a number of dendrites that gives the requested dendritic volume fraction, then generates a final realization using the selected count.

The interdendritic region is assigned to the Sn phase. Optional dendrite-boundary elements can be separated into their own Part.

| Parameter | Default | Meaning |
|---|---:|---|
| `dendritic_volume_fraction` | `0.25` | Target fraction occupied by the dendritic phase during count selection. |
| `n_dendrites_min` | `100` | Lower search bound for the number of dendrites. |
| `n_dendrites_max` | `1000` | Upper search bound. |
| `dendrite_length_mean` | `0.4` | Mean primary-branch length parameter. |
| `dendrite_length_cv` | `0.10` | Coefficient of variation of primary-branch lengths. |
| `dendrite_radius_mean` | `0.02` | Mean primary-branch radius parameter. |
| `dendrite_radius_cv` | `0.15` | Coefficient of variation of primary-branch radii. |
| `dendrite_n_primary` | `5` | Number of primary branches per tree. |
| `dendrite_n_secondary` | `5` | Number of secondary branch attempts per primary branch. |
| `dendrite_secondary_length_fraction` | `0.25` | Nominal secondary-to-primary branch length ratio. Actual secondary lengths receive a random multiplier. |
| `dendrite_branch_angle_deg` | `45.0` | Nominal angle between primary and secondary branch directions, in degrees. Actual angles are randomly varied. |
| `dendrite_radius_decay` | `0.50` | Secondary-branch radius divided by primary-branch radius. |
| `conv_tolerance` | `0.005` | Absolute acceptable difference between estimated and target dendritic volume fractions. |
| `use_dendrite_boundaries` | `False` | Enables a separate boundary phase around the dendrite mask. |
| `dendrite_boundary_width` | `0.015` | Width used to identify the boundary band from the signed surface-distance field. |
| `dendrite_boundary_part_id` | `7` | Part ID assigned to the dendrite-boundary phase. |

Example:

```python
config = {
    "file_name": "dendritic_al_sn",
    "L": 1.05,
    "nx": 75,
    "ny": 74,
    "nz": 75,
    "structure_type": "dendritic",

    "dendritic_volume_fraction": 0.25,
    "n_dendrites_min": 100,
    "n_dendrites_max": 1000,

    "dendrite_length_mean": 0.4,
    "dendrite_length_cv": 0.10,
    "dendrite_radius_mean": 0.02,
    "dendrite_radius_cv": 0.15,

    "dendrite_n_primary": 5,
    "dendrite_n_secondary": 5,
    "dendrite_secondary_length_fraction": 0.25,
    "dendrite_branch_angle_deg": 45.0,
    "dendrite_radius_decay": 0.50,

    "conv_tolerance": 0.005,

    "use_dendrite_boundaries": True,
    "dendrite_boundary_width": 0.015,
    "dendrite_boundary_part_id": 7,
}
```

The count search uses a hybrid interpolation/bisection strategy. Every trial generates a new random realization, so the estimated volume fraction is stochastic rather than a strictly deterministic function of dendrite count. The returned count is the best candidate encountered during the search.

The dendrite centers are sampled inside the domain, but branch segments are not explicitly clipped to the domain. Branches can therefore extend beyond the RVE boundary.

## 7. Additional discrete features

Additional features are defined by a list of dictionaries in `features_config`. They are generated after the base matrix and applied as non-overlapping additions in the order in which they appear in the list.

Supported feature shapes in the current class implementation are:

- `"polyhedra"` — irregular convex polyhedral particles;
- `"flake"` — thin, plate-like particles;
- `"fiber"` — stochastic curved cylindrical fibers.

### 7.1 Common feature parameters

| Key | Required/default | Meaning |
|---|---|---|
| `name` | Required for logging | Human-readable feature name. |
| `shape` | Required | One of `polyhedra`, `flake`, or `fiber`. |
| `count` | Defaults to `0` | Number of generated features. Values `<= 0` skip the feature. |
| `radius_mean` | Required | Mean characteristic radius/size parameter. |
| `radius_cv` | Required | Coefficient of variation of the size distribution. |
| `is_pore` | Required by implementation | `True` makes the feature a void; `False` makes it a solid inclusion. |
| `part_id` | Required for solid inclusions | Part ID assigned to a solid feature. |
| `aspect_ratio_range` | `(3, 10)` for flakes | Range from which the flake aspect ratio is sampled. |

Each feature receives random centers uniformly distributed in the cubic domain. Its size values are sampled from a lognormal distribution parameterized by the specified mean and coefficient of variation.

Feature masks are clipped against previously occupied feature regions and the existing pore mask. Thus, earlier features in `features_config` take precedence over later features where their geometries overlap.

### 7.2 Polyhedral particles

```python
features_config = [
    {
        "name": "ceramic_polyhedra",
        "shape": "polyhedra",
        "count": 120,
        "radius_mean": 0.008,
        "radius_cv": 0.15,
        "is_pore": False,
        "part_id": 10,
    }
]
```

Each particle is a convex polyhedron defined by randomly oriented half-spaces. The number of bounding planes is randomly selected for each particle. The particles may overlap geometrically, but the feature-assignment stage prevents an element already assigned to an earlier feature from being assigned again.

### 7.3 Flakes

```python
features_config = [
    {
        "name": "reinforcement_flakes",
        "shape": "flake",
        "count": 200,
        "radius_mean": 0.006,
        "radius_cv": 0.20,
        "aspect_ratio_range": (5, 15),
        "is_pore": False,
        "part_id": 11,
    }
]
```

A flake is a finite plate-like volume with a randomly oriented normal. Its thickness is scaled inversely with the sampled aspect ratio, while its two in-plane dimensions are independently sampled. It is therefore a thin three-dimensional inclusion, not a zero-thickness mathematical surface.

### 7.4 Curved fibers

```python
features_config = [
    {
        "name": "curved_fibers",
        "shape": "fiber",
        "count": 60,
        "radius_mean": 0.004,
        "radius_cv": 0.10,
        "length_mean": 0.25,
        "length_cv": 0.15,
        "bend_step": 0.05,
        "turn_sigma_deg": 12.0,
        "max_turn_deg": 35.0,
        "spline_subdivisions": 4,
        "is_pore": False,
        "part_id": 12,
    }
]
```

Curved fibers are generated from stochastic centerlines and refined by cubic-spline interpolation. The centerline is approximated by a sequence of straight cylindrical segments.

| Fiber key | Default | Meaning |
|---|---:|---|
| `length_mean` | Required | Mean fiber length. |
| `length_cv` | Required | Coefficient of variation of fiber lengths. |
| `bend_step` | `0.05` | Characteristic step used during stochastic centerline construction. |
| `turn_sigma_deg` | `12.0` | Standard deviation of local angular perturbations, in degrees. |
| `max_turn_deg` | `35.0` | Maximum allowed angular change per bending step, in degrees. |
| `spline_subdivisions` | `4` | Number of spline subdivisions used to refine the centerline. |

### 7.5 Combining multiple feature types

```python
config = {
    "file_name": "hybrid_composite",
    "structure_type": "none",
    "use_pores": False,
    "features_config": [
        {
            "name": "polyhedral_particles",
            "shape": "polyhedra",
            "count": 80,
            "radius_mean": 0.010,
            "radius_cv": 0.15,
            "is_pore": False,
            "part_id": 10,
        },
        {
            "name": "flake_reinforcement",
            "shape": "flake",
            "count": 100,
            "radius_mean": 0.006,
            "radius_cv": 0.20,
            "aspect_ratio_range": (4, 12),
            "is_pore": False,
            "part_id": 11,
        },
        {
            "name": "curved_fibers",
            "shape": "fiber",
            "count": 30,
            "radius_mean": 0.003,
            "radius_cv": 0.10,
            "length_mean": 0.20,
            "length_cv": 0.15,
            "is_pore": False,
            "part_id": 12,
        },
    ],
}
```

For a pore feature, set `is_pore=True`. A pore feature replaces the underlying matrix phase in the occupied elements. Solid features are assigned to their own Part ID.

## 8. Interface smoothing

After phase classification, the generator assigns element Part IDs and optionally smooths the shared mesh nodes along interfaces between different Parts. The implementation uses a Taubin-style smoothing procedure on an interface-node adjacency graph.

| Parameter | Default | Meaning |
|---|---:|---|
| `use_interface_smoothing` | `True` | Enables/disables interface-node smoothing. |
| `smoothing_iterations` | `30` | Number of smoothing iterations. |
| `smoothing_lambda` | `0.6` | Positive Laplacian coefficient; implementation requires `0 < lambda < 1`. |
| `smoothing_mu` | `-0.65` | Negative Taubin coefficient; implementation requires `-1 < mu < 0`. |
| `smoothing_max_move` | `0.50` | Maximum cumulative node movement as a fraction of characteristic element size. |
| `smoothing_freeze_outer` | `True` | Keeps nodes on the outer RVE boundary fixed. |

Example:

```python
config.update({
    "use_interface_smoothing": True,
    "smoothing_iterations": 30,
    "smoothing_lambda": 0.6,
    "smoothing_mu": -0.65,
    "smoothing_max_move": 0.5,
    "smoothing_freeze_outer": True,
})
```

Smoothing changes nodal coordinates; it does not regenerate the analytical particles, pores, fibers, or dendrites. The routine checks the original mesh Jacobians and limits cumulative movement to reduce the risk of element inversion.

`interface_width` is a separate parameter used when converting continuous scalar fields into phase masks. It is not the same as the node-displacement limit used by mesh smoothing.

## 9. Multiprocessing

| Parameter | Default | Meaning |
|---|---:|---|
| `use_multiprocessing` | `True` | Enables parallel evaluation where supported. |
| `parallel_workers` | `4` | Maximum number of worker processes. |
| `parallel_chunk_size` | `100000` | Number of centroid points assigned to each computational chunk. |
| `parallel_min_points` | `50000` | Minimum number of points required to activate parallel evaluation. |

Parallelization is used in the point-classification/evaluation stage, not necessarily in the generation of the underlying random geometry.

- **Dendrites:** the dendritic geometry is generated in the parent process. The centroid field evaluation is divided into chunks and distributed to workers using shared memory.
- **Curved feature fibers:** the curved centerlines are generated first; centroid classification against the resulting segments can then be performed in parallel.
- **Other base structures and feature shapes:** the current class implementation does not pass the multiprocessing configuration to their geometry routines.

For small meshes, multiprocessing overhead may exceed the benefit. Set `use_multiprocessing=False` to force sequential evaluation.

## 10. Randomness and reproducibility

The default configuration contains `"seed": None`. However, in the supplied `RVEGenerator` source, this value is not currently applied to `numpy.random` or Python's `random` module. Therefore, setting `seed` in the configuration alone does **not** currently guarantee reproducible geometry.

Until seed handling is implemented in the class, a caller can seed the global generators explicitly before constructing the RVE:

```python
import random
import numpy as np

random.seed(42)
np.random.seed(42)

generator = RVEGenerator(config)
generator.run()
```

The dendrite count search is also stochastic: each trial number generates a new random realization. The final dendritic geometry is generated again after the search, so its realized volume fraction may differ slightly from the volume fraction measured for the selected search candidate.

For strict reproducibility across independent runs, the implementation should be updated to use explicit random-number generator objects (for example, `numpy.random.Generator`) or to apply and document a global seed consistently.

## 11. Output and phase assignment

The generation pipeline performs the following operations:

1. Generate the structured node grid and hexahedral connectivity.
2. Calculate element centroids.
3. Generate the selected base structure.
4. Generate and apply additional features.
5. Validate that each element belongs to exactly one phase.
6. Assign Part IDs.
7. Optionally smooth interfaces.
8. Remove unused nodes and reindex the final mesh.
9. Export the LS-DYNA keyword file.

The internal phase masks include:

- `solid_mask` — solid matrix/dendritic solid elements;
- `pore_mask` — pore elements;
- `interface_mask` — transition/interface elements for continuous-field structures;
- `sn_mask` — interdendritic Sn elements in the dendritic model;
- `boundary_mask` — optional dendrite-boundary elements;
- `part_masks` — masks for additional solid inclusions, indexed by Part ID.

The standard internal Part IDs are:

| Phase | Part ID |
|---|---:|
| Solid matrix | `1` |
| Pores | `2` |
| Interface | `3` |
| Interdendritic Sn | `6` |
| Dendrite boundary | `dendrite_boundary_part_id` (default `7`) |
| Additional solid features | User-specified `part_id` |

The exporter writes nodes, solid hexahedral elements, and Part definitions in LS-DYNA keyword format. The current writer uses elastic material cards and built-in/default material data; material calibration should be performed separately before treating the exported deck as a physically complete simulation model.

## 12. Complete examples

### 12.1 Porous gyroid

```python
from multiprocessing import freeze_support
from rve_generator import RVEGenerator


def main():
    config = {
        "file_name": "gyroid_porous",
        "L": 1.05,
        "nx": 100,
        "ny": 100,
        "nz": 100,
        "cell_size": 0.35,
        "structure_type": "gyroid",
        "use_pores": True,
        "target_porosity": 0.35,
        "use_interface_smoothing": True,
    }

    RVEGenerator(config).run()


if __name__ == "__main__":
    freeze_support()
    main()
```

### 12.2 Dendritic Al–Sn with boundary phase and ceramic particles

```python
from multiprocessing import freeze_support
from rve_generator import RVEGenerator


def main():
    config = {
        "file_name": "al_sn_with_particles",
        "L": 1.05,
        "nx": 75,
        "ny": 74,
        "nz": 75,
        "structure_type": "dendritic",

        "dendritic_volume_fraction": 0.25,
        "n_dendrites_min": 100,
        "n_dendrites_max": 1000,
        "conv_tolerance": 0.005,

        "use_dendrite_boundaries": True,
        "dendrite_boundary_width": 0.015,
        "dendrite_boundary_part_id": 7,

        "features_config": [
            {
                "name": "ceramic_particles",
                "shape": "polyhedra",
                "count": 100,
                "radius_mean": 0.006,
                "radius_cv": 0.15,
                "is_pore": False,
                "part_id": 10,
            }
        ],

        "use_multiprocessing": True,
        "parallel_workers": 4,
        "parallel_chunk_size": 100000,
        "parallel_min_points": 50000,
    }

    RVEGenerator(config).run()


if __name__ == "__main__":
    freeze_support()
    main()
```

## 13. Current implementation notes and limitations

The following points are important when interpreting the current source code:

1. `seed` is present in the default configuration but is not applied by `RVEGenerator`; use explicit seeding or implement seed handling before relying on it.
2. The `structure_type="dendritic"` branch is independent of `use_pores`. The conventional pore-generation settings do not create additional base pores in the dendritic branch.
3. For `gyroid`, `grid`, `closed_pores`, `polyhedral_pores`, and base `fibers`, `use_pores=True` is required to enter the corresponding base-structure branch. With `use_pores=False`, the base matrix is solid.
4. The base `fibers` structure and the additional curved `fiber` feature are different implementations and should not be conflated.
5. The continuous-field threshold search samples 300 threshold values. `target_porosity` is therefore approximated on the sampled field and discretized mesh.
6. Random geometric features may overlap geometrically. The feature-application stage resolves element assignment by excluding already occupied feature elements; it does not physically move particles apart.
7. Dendrite branches and several particle types are not explicitly clipped at the RVE boundary.
8. The current configuration validator checks only a subset of all parameter constraints. Users should keep dimensions, radii, lengths, coefficients of variation, and feature dictionaries physically meaningful.
9. The LS-DYNA exporter assigns default elastic material properties. These defaults are placeholders for mesh export and should be replaced or verified for a production simulation.

---

This guide documents the behavior of the supplied `rve_generator.py` and `rve_geometry.py` source versions. If the implementation changes, parameter defaults, supported feature types, and the notes in this guide should be reviewed together with the code.

1. Purpose and functionality
The LS-DYNA RVE Assembly Utility is a standalone auxiliary Python script designed to automate the assembly of LS-DYNA keyword models generated by the RVE generator.
The utility combines individual RVE models with a master LS-DYNA keyword file containing the definitions and geometry of additional model components, such as loading plates and, optionally, a buffer region.
The script processes all .k files in the specified input directory and produces corresponding assembled models in the output directory.
The utility does not generate RVE microstructures or modify the geometry of the original RVE models. Its primary purpose is to automate the preparation of complete LS-DYNA models by combining the generated RVE data with predefined components from the master keyword file.
2. Input files and output
The utility requires the following inputs:
•	RVE keyword files — individual .k files generated by the RVE generator and stored in a common directory.
•	Master keyword file — an LS-DYNA .k file containing the definitions of additional model components, including their PART, MAT, node, and element data.
•	Optional buffer PID — the part identification number (PID) of a buffer region in the master file, if this component is required.
During processing, the script:
1.	Reads and parses the master keyword file.
2.	Extracts the required PART and MAT definitions.
3.	Identifies the upper and lower loading plates based on their PART identification numbers.
4.	Extracts the corresponding nodal and element data for these components.
5.	Optionally includes the buffer region specified by the user.
6.	Combines the extracted data with each RVE keyword file.
7.	Saves the assembled models in the specified output directory.
The original input RVE files are not overwritten.
3. Command-line parameters
The utility is executed from a terminal using Python. Its configuration is controlled through command-line arguments.
Parameter	Type	Default value	Description
--input-dir	String	./input	Directory containing the input RVE .k files.
--master	String	./RVE_master.k	Path to the master LS-DYNA keyword file.
--output-dir	String	./out	Directory where the assembled keyword files will be saved.
--buffer-pid	Integer	None	PID of the optional buffer region in the master file.
All parameters are optional because default values are provided. If no command-line arguments are specified, the utility uses the default configuration.
Parameter details:
•	--input-dir: Specifies the directory containing the RVE models to be processed. All applicable .k files in this directory are processed.
•	--master: Specifies the master keyword file used as the source of additional model components.
•	--output-dir: Defines the destination directory for the assembled models.
•	--buffer-pid: Specifies the PID of an additional buffer component. If omitted, the buffer region is not included.
4. Running the utility
The utility can be launched from a terminal using the following command:
python rve_assembly.py
This command executes the script using the default parameter values.
To specify custom directories and a master file, use:
python rve_assembly.py \
    --input-dir ./Al_Sn \
    --master ./RVE_dendritic_Al_Sn_master.k \
    --output-dir ./Al_Sn_out
To include a buffer region with PID 10:
python rve_assembly.py \
    --input-dir ./Al_Sn \
    --master ./RVE_dendritic_Al_Sn_master.k \
    --output-dir ./Al_Sn_out \
    --buffer-pid 10
The command-line interface also provides a built-in help message:
python rve_assembly.py --help
5. Output
For each input RVE keyword file, the utility generates a corresponding assembled .k file in the output directory.
The resulting model contains the original RVE data combined with the additional components extracted from the master keyword file. These assembled models can subsequently be used as input files for LS-DYNA simulations.
The output directory is created or used by the batch-processing routine, depending on its implementation. The input RVE files and the master keyword file should remain accessible throughout the execution.
6. Practical notes
•	The master keyword file must contain valid definitions of the loading plates.
•	The upper and lower plates are identified automatically using the two highest PART identification numbers in the master file.
•	If a buffer region is required, its PID must be explicitly specified using --buffer-pid.
•	The specified buffer PID must correspond to a valid PART definition in the master file.
•	The input directory should contain the RVE keyword files intended for assembly.
•	The utility requires Python and does not require LS-DYNA to be running during the assembly process.



