# -*- coding: utf-8 -*-
from pathlib import Path
import argparse

import numpy as np
from scipy.sparse import coo_matrix


# =============================================================
# 1. LS-DYNA KEYWORD READER
# =============================================================

def read_keyword(path):
    """
    Read nodes and 8-node solid elements while preserving
    all other keyword cards.

    Returns
    -------
    lines : list
        Original file lines.
    nodes : dict
        {NID: [x, y, z]}.
    node_lines : dict
        {NID: line_index}.
    elements : list
        [(EID, PID, connectivity), ...].
    """

    lines = path.read_text(
        encoding="ascii"
    ).splitlines(True)

    nodes = {}
    node_lines = {}
    elements = []

    section = None

    for line_index, line in enumerate(lines):

        text = line.strip()

        if text.startswith("*"):

            keyword = text.split()[0].upper()

            if keyword == "*NODE":
                section = "nodes"

            elif keyword == "*ELEMENT_SOLID":
                section = "elements"

            else:
                section = None

            continue

        if not text or text.startswith("$"):
            continue

        fields = (
            [x.strip() for x in text.split(",")]
            if "," in text
            else text.split()
        )

        try:

            if section == "nodes" and len(fields) >= 4:

                nid = int(fields[0])

                if nid in nodes:
                    raise ValueError(
                        f"Duplicate node ID: {nid}"
                    )

                nodes[nid] = [
                    float(fields[1]),
                    float(fields[2]),
                    float(fields[3])
                ]

                node_lines[nid] = line_index

            elif section == "elements" and len(fields) >= 10:

                eid = int(fields[0])
                pid = int(fields[1])

                conn = [
                    int(x) for x in fields[2:10]
                ]

                elements.append(
                    (eid, pid, conn)
                )

        except ValueError as exc:

            if "Duplicate node ID" in str(exc):
                raise

            continue

    if not nodes:
        raise ValueError(
            "No *NODE records found."
        )

    if not elements:
        raise ValueError(
            "No 8-node *ELEMENT_SOLID records found."
        )

    for eid, pid, conn in elements:

        for nid in conn:

            if nid not in nodes:

                raise ValueError(
                    f"Element {eid} references missing node {nid}."
                )

    return lines, nodes, node_lines, elements


# =============================================================
# 2. HEXAHEDRAL JACOBIAN CALCULATION
# =============================================================

def calculate_hex_jacobians(xyz, connectivity):
    """
    Calculate signed Jacobian determinants at element centres
    for standard 8-node hexahedral elements.
    """

    p = xyz[connectivity]

    dx = (
        (p[:, 1] - p[:, 0])
        + (p[:, 2] - p[:, 3])
        + (p[:, 5] - p[:, 4])
        + (p[:, 6] - p[:, 7])
    ) / 4.0

    dy = (
        (p[:, 3] - p[:, 0])
        + (p[:, 2] - p[:, 1])
        + (p[:, 7] - p[:, 4])
        + (p[:, 6] - p[:, 5])
    ) / 4.0

    dz = (
        (p[:, 4] - p[:, 0])
        + (p[:, 5] - p[:, 1])
        + (p[:, 7] - p[:, 3])
        + (p[:, 6] - p[:, 2])
    ) / 4.0

    jacobian = np.stack(
        (dx, dy, dz),
        axis=2
    )

    return np.linalg.det(jacobian)


# =============================================================
# 3. CHARACTERISTIC ELEMENT SIZE
# =============================================================

def characteristic_element_size(xyz, connectivity):
    """
    Estimate the characteristic element size using the median
    length of three edges originating from node 0.
    """

    sample = connectivity[
        :min(len(connectivity), 10000)
    ]

    p = xyz[sample]

    lengths = np.concatenate([

        np.linalg.norm(
            p[:, 1] - p[:, 0],
            axis=1
        ),

        np.linalg.norm(
            p[:, 3] - p[:, 0],
            axis=1
        ),

        np.linalg.norm(
            p[:, 4] - p[:, 0],
            axis=1
        )

    ])

    lengths = lengths[lengths > 0]

    if len(lengths) == 0:

        raise ValueError(
            "Cannot determine characteristic element size."
        )

    return float(np.median(lengths))


# =============================================================
# 4. GENERIC TAUBIN INTERFACE SMOOTHING
# =============================================================

def smooth_interface_mesh(
    points,
    hexes,
    element_pids,
    iterations=10,
    lam=0.5,
    mu=-0.53,
    max_move_fraction=0.20,
    freeze_outer_boundary=True,
):
    """
    Generic Taubin smoothing of interfaces between different Parts.

    All phases share the same moved interface nodes.
    No analytical geometry or shape metadata is required.

    Parameters
    ----------
    points : ndarray (N, 3)
        Original mesh nodes.

    hexes : ndarray (M, 8)
        Original hexahedral connectivity.

    element_pids : ndarray (M,)
        Part ID of each element, in the same order as hexes.

    iterations : int
        Number of Taubin smoothing iterations.

    lam : float
        Positive Laplacian coefficient.

    mu : float
        Negative Taubin coefficient.

    max_move_fraction : float
        Maximum cumulative movement relative to characteristic
        element size.

    freeze_outer_boundary : bool
        Keep nodes on the RVE outer boundary fixed.

    Returns
    -------
    xyz : ndarray (N, 3)
        Smoothed nodal coordinates.
    """

    if len(hexes) == 0:
        return points.copy()

    if len(element_pids) != len(hexes):
        raise ValueError(
            "element_pids must match the number of hexes."
        )

    if iterations < 0:
        raise ValueError(
            "iterations must be non-negative."
        )

    if not 0.0 < lam < 1.0:
        raise ValueError(
            "lam must be between 0 and 1."
        )

    if not -1.0 < mu < 0.0:
        raise ValueError(
            "mu must be between -1 and 0."
        )

    if max_move_fraction < 0:
        raise ValueError(
            "max_move_fraction must be non-negative."
        )

    xyz = points.astype(
        float,
        copy=True
    )

    # ---------------------------------------------------------
    # 1. Identify nodes shared by different Parts
    # ---------------------------------------------------------

    node_pid_pairs = np.column_stack((

        hexes.reshape(-1),

        np.repeat(element_pids, 8)

    ))

    unique_pairs = np.unique(
        node_pid_pairs,
        axis=0
    )

    node_ids, counts = np.unique(
        unique_pairs[:, 0],
        return_counts=True
    )

    interface_nodes = node_ids[
        counts > 1
    ]

    print(
        f"Interface nodes detected: {len(interface_nodes):,}"
    )

    if len(interface_nodes) == 0:

        print(
            "Smoothing: no inter-Part interfaces found."
        )

        return xyz

    interface_mask = np.zeros(
        len(xyz),
        dtype=bool
    )

    interface_mask[interface_nodes] = True

    # ---------------------------------------------------------
    # 2. Build the hexahedral edge graph
    # ---------------------------------------------------------

    edge_pairs = np.array([

        [0, 1], [1, 2], [2, 3], [3, 0],

        [4, 5], [5, 6], [6, 7], [7, 4],

        [0, 4], [1, 5], [2, 6], [3, 7]

    ], dtype=int)

    edges = hexes[
        :, edge_pairs
    ].reshape(-1, 2)

    # Keep only edges whose endpoints are interface nodes.

    valid = (

        interface_mask[edges[:, 0]]

        & interface_mask[edges[:, 1]]

    )

    edges = edges[valid]

    if len(edges) == 0:

        print(
            "Smoothing: no interface edge graph found."
        )

        return xyz

    # Undirected graph.

    rows = np.concatenate((
        edges[:, 0],
        edges[:, 1]
    ))

    cols = np.concatenate((
        edges[:, 1],
        edges[:, 0]
    ))

    data = np.ones(
        len(rows),
        dtype=float
    )

    adjacency = coo_matrix(

        (data, (rows, cols)),

        shape=(len(xyz), len(xyz))

    ).tocsr()

    adjacency.data[:] = 1.0

    degree = np.asarray(
        adjacency.sum(axis=1)
    ).ravel()

    active = interface_mask & (degree > 0)

    # ---------------------------------------------------------
    # 3. Freeze the outer RVE boundary
    # ---------------------------------------------------------

    movable = active.copy()

    if freeze_outer_boundary:

        lower = xyz.min(axis=0)
        upper = xyz.max(axis=0)

        sample = hexes[
            :min(len(hexes), 10000)
        ]

        h = np.median(

            np.linalg.norm(
                xyz[sample[:, 1]]
                - xyz[sample[:, 0]],
                axis=1
            )

        )

        tol = h * 1e-6

        outer = np.any(

            (np.abs(xyz - lower) <= tol)

            | (np.abs(xyz - upper) <= tol),

            axis=1

        )

        movable &= ~outer

    movable_count = int(
        np.sum(movable)
    )

    print(
        f"Movable interface nodes: {movable_count:,}"
    )

    if movable_count == 0:

        print(
            "Smoothing: no movable interface nodes."
        )

        return xyz

    # ---------------------------------------------------------
    # 4. Characteristic element size and displacement limit
    # ---------------------------------------------------------

    h = characteristic_element_size(
        xyz,
        hexes
    )

    max_move = max_move_fraction * h

    print(
        f"Characteristic element size: {h:.6g}"
    )

    print(
        f"Maximum cumulative movement: {max_move:.6g}"
    )

    original_xyz = xyz.copy()

    base_jac = calculate_hex_jacobians(
        xyz,
        hexes
    )

    if np.any(base_jac <= 0):

        raise ValueError(
            "Original mesh contains non-positive centre Jacobians."
        )

    # ---------------------------------------------------------
    # 5. Taubin smoothing
    # ---------------------------------------------------------

    def laplacian_step(current, coefficient):

        neighbor_sum = adjacency @ current

        neighbor_mean = current.copy()

        valid_nodes = degree > 0

        neighbor_mean[valid_nodes] = (

            neighbor_sum[valid_nodes]

            / degree[valid_nodes, None]

        )

        displacement = neighbor_mean - current

        displacement[~movable] = 0.0

        return (
            current + coefficient * displacement
        )

    completed_iterations = 0

    for iteration in range(iterations):

        before_iteration = xyz.copy()

        # Positive smoothing step.

        candidate = laplacian_step(
            xyz,
            lam
        )

        # Negative Taubin step.

        candidate = laplacian_step(
            candidate,
            mu
        )

        # Limit cumulative displacement from the original mesh.

        total_displacement = (
            candidate - original_xyz
        )

        lengths = np.linalg.norm(
            total_displacement,
            axis=1
        )

        too_far = lengths > max_move

        if np.any(too_far):

            total_displacement[too_far] *= (

                max_move / lengths[too_far]

            )[:, None]

            candidate = (
                original_xyz + total_displacement
            )

        # -----------------------------------------------------
        # 6. Prevent inverted or degenerate elements
        # -----------------------------------------------------

        alpha = 1.0

        threshold = max(
            float(base_jac.min()) * 1e-6,
            1e-14
        )

        while alpha >= 1.0 / 1024.0:

            trial = before_iteration + alpha * (

                candidate - before_iteration

            )

            trial_jac = calculate_hex_jacobians(
                trial,
                hexes
            )

            if np.all(trial_jac > threshold):
                break

            alpha *= 0.5

        if alpha < 1.0 / 1024.0:

            print(
                f"Smoothing stopped at iteration "
                f"{iteration + 1}: "
                "no safe displacement found."
            )

            break

        xyz = trial

        completed_iterations += 1

    # ---------------------------------------------------------
    # 7. Final statistics
    # ---------------------------------------------------------

    moved = np.linalg.norm(
        xyz - original_xyz,
        axis=1
    )

    moved = moved[moved > 0]

    print(
        f"Completed iterations: {completed_iterations}/{iterations}"
    )

    print(
        f"Moved nodes: {len(moved):,}"
    )

    if len(moved):

        print(
            f"Maximum actual movement: {moved.max():.6g}"
        )

        print(
            f"Mean actual movement: {moved.mean():.6g}"
        )

    final_jac = calculate_hex_jacobians(
        xyz,
        hexes
    )

    print(
        f"Minimum centre Jacobian before: {base_jac.min():.6g}"
    )

    print(
        f"Minimum centre Jacobian after:  {final_jac.min():.6g}"
    )

    return xyz


# =============================================================
# 5. MAIN SMOOTHING PROCEDURE
# =============================================================

def smooth_keyword_file(
    input_path,
    output_path=None,
    iterations=10,
    lam=0.5,
    mu=-0.53,
    max_move_fraction=0.20,
    freeze_outer_boundary=True,
):
    """
    Smooth interfaces in an existing LS-DYNA keyword file.

    Only nodal coordinates are modified.
    All other keyword cards remain unchanged.
    """

    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    if output_path is None:

        output_path = input_path.with_name(
            input_path.stem + "_smoothed" + input_path.suffix
        )

    output_path = Path(output_path)

    if input_path.resolve() == output_path.resolve():

        raise ValueError(
            "Input and output paths must be different. "
            "The original file will not be overwritten."
        )

    print("=" * 65)
    print("LS-DYNA INTERFACE MESH SMOOTHING")
    print("=" * 65)

    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")

    # ---------------------------------------------------------
    # 1. Read the keyword file
    # ---------------------------------------------------------

    print("\nReading keyword file...")

    lines, nodes, node_lines, elements = read_keyword(
        input_path
    )

    print(
        f"Nodes: {len(nodes):,}"
    )

    print(
        f"Elements: {len(elements):,}"
    )

    pids = sorted({
        pid for _eid, pid, _conn in elements
    })

    print(
        f"Parts: {len(pids)}"
    )

    print(
        f"Part IDs: {pids}"
    )

    # ---------------------------------------------------------
    # 2. Convert NIDs into array indices
    # ---------------------------------------------------------

    print("\nPreparing mesh arrays...")

    node_ids = sorted(nodes)

    node_index = {
        nid: i
        for i, nid in enumerate(node_ids)
    }

    xyz = np.asarray(
        [nodes[nid] for nid in node_ids],
        dtype=float
    )

    hexes = np.asarray(

        [
            [
                node_index[nid]
                for nid in conn
            ]

            for _eid, _pid, conn in elements
        ],

        dtype=np.int64

    )

    element_pids = np.asarray(
        [pid for _eid, pid, _conn in elements],
        dtype=np.int64
    )

    # ---------------------------------------------------------
    # 3. Validate the original mesh
    # ---------------------------------------------------------

    print("\nChecking original mesh...")

    base_jac = calculate_hex_jacobians(
        xyz,
        hexes
    )

    invalid_count = int(
        np.sum(base_jac <= 0)
    )

    if invalid_count:

        raise ValueError(
            f"Original mesh contains {invalid_count:,} "
            "elements with non-positive centre Jacobians. "
            "Smoothing aborted."
        )

    print(
        "Original mesh Jacobians: OK"
    )

    # ---------------------------------------------------------
    # 4. Smooth interfaces
    # ---------------------------------------------------------

    print("\nStarting interface smoothing...")

    result_xyz = smooth_interface_mesh(

        points=xyz,

        hexes=hexes,

        element_pids=element_pids,

        iterations=iterations,

        lam=lam,

        mu=mu,

        max_move_fraction=max_move_fraction,

        freeze_outer_boundary=freeze_outer_boundary

    )

    # ---------------------------------------------------------
    # 5. Update only nodal coordinate records
    # ---------------------------------------------------------

    print("\nUpdating nodal coordinates...")

    for nid, line_index in node_lines.items():

        x, y, z = result_xyz[
            node_index[nid]
        ]

        # Preserve optional fields following X, Y, Z.
        # For example, TC and RC in the supplied keyword file.

        original_fields = lines[line_index].strip()

        fields = (

            [x.strip() for x in original_fields.split(",")]

            if "," in original_fields

            else original_fields.split()

        )

        extra_fields = fields[4:]

        extra_text = ""

        if extra_fields:

            extra_text = ", " + ", ".join(
                extra_fields
            )

        original_line = lines[line_index]

        # Сохраняем исходные поля TC и RC
        tc_rc = original_line[56:72]

        lines[line_index] = (
            f"{nid:8d}"
            f"{x:16.9g}"
            f"{y:16.9g}"
            f"{z:16.9g}"
            f"{tc_rc}\n"
        )

    # ---------------------------------------------------------
    # 6. Write output file
    # ---------------------------------------------------------

    print("\nWriting output file...")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path.write_text(
        "".join(lines),
        encoding="ascii",
        newline="\n"
    )

    print("=" * 65)

    print(
        "SMOOTHING COMPLETED SUCCESSFULLY"
    )

    print(
        f"Output: {output_path}"
    )

    print("=" * 65)


# =============================================================
# 6. COMMAND-LINE INTERFACE
# =============================================================

def main():

    parser = argparse.ArgumentParser(

        description=(
            "Taubin smoothing of inter-Part interfaces "
            "in an existing LS-DYNA keyword file."
        )

    )

    parser.add_argument(
        "input",
        type=str,
        help="Input LS-DYNA keyword file (.k)"
    )

    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Output keyword file. "
             "Default: input_smoothed.k"
    )

    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
        help="Number of Taubin iterations (default: 10)"
    )

    parser.add_argument(
        "--lam",
        type=float,
        default=0.5,
        help="Positive Laplacian coefficient (default: 0.5)"
    )

    parser.add_argument(
        "--mu",
        type=float,
        default=-0.53,
        help="Negative Taubin coefficient (default: -0.53)"
    )

    parser.add_argument(
        "--max-move-fraction",
        type=float,
        default=0.20,
        help="Maximum cumulative node movement relative "
             "to characteristic element size (default: 0.20)"
    )

    parser.add_argument(
        "--no-freeze-outer-boundary",
        action="store_true",
        help="Allow movement of nodes on the outer boundary"
    )

    args = parser.parse_args()

    smooth_keyword_file(

        input_path=args.input,

        output_path=args.output,

        iterations=args.iterations,

        lam=args.lam,

        mu=args.mu,

        max_move_fraction=args.max_move_fraction,

        freeze_outer_boundary=(
            not args.no_freeze_outer_boundary
        )

    )


if __name__ == "__main__":
    main()
