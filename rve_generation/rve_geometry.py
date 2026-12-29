# -*- coding: utf-8 -*-

import numpy as np
import os
import random
import multiprocessing as mp
from time import time

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import shared_memory
from scipy.ndimage import gaussian_filter
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix

from measure_stage import measure_stage

mp_context = mp.get_context("spawn")

# =========================================================
# SHARED MEMORY WORKER DATA
# =========================================================

_worker_shm = []
_worker_centroids = None
_worker_segments = None
_worker_radii = None
_worker_mask = None


# =========================================================
# DENDRITE MULTIPROCESSING
# =========================================================

_dendrite_worker_shm = []

_dendrite_worker_points = None
_dendrite_worker_p0 = None
_dendrite_worker_vectors = None
_dendrite_worker_inv_vv = None
_dendrite_worker_radii = None

_dendrite_worker_F = None
_dendrite_worker_surface = None

_dendrite_worker_compute_F = True


# =========================================================
# WORKER INITIALIZATION
# =========================================================

def init_dendrite_worker(
    points_name,
    points_shape,

    p0_name,
    p0_shape,

    vectors_name,
    vectors_shape,

    inv_vv_name,
    inv_vv_shape,

    radii_name,
    radii_shape,

    F_name,
    surface_name,

    n_points,

    compute_F,
):
    """
        Initialize a multiprocessing worker for parallel dendritic-field evaluation.

        The function attaches the worker process to shared-memory blocks containing
        the finite-element centroid coordinates and the precomputed geometric
        parameters of dendritic segments. NumPy array views are then created over
        these memory blocks, allowing the worker to access the input data and
        write the resulting distance fields without copying the underlying arrays.

        The normalized-distance field is allocated and attached only when
        ``compute_F`` is True. Otherwise, its worker reference is set to None,
        and only the signed surface-distance field is maintained.

        This function is intended to be used as the initializer of a
        ``ProcessPoolExecutor``. It initializes process-local global variables
        that are subsequently accessed by the dendritic worker routine.

        Parameters
        ----------
        points_name : str
            Name of the shared-memory block containing the finite-element
            centroid coordinates.
        points_shape : tuple of int
            Shape of the centroid coordinate array, typically (n_points, 3).

        p0_name : str
            Name of the shared-memory block containing the starting points
            of dendritic segments.
        p0_shape : tuple of int
            Shape of the starting-point array, typically (n_segments, 3).

        vectors_name : str
            Name of the shared-memory block containing the dendritic segment
            direction vectors.
        vectors_shape : tuple of int
            Shape of the segment-vector array, typically (n_segments, 3).

        inv_vv_name : str
            Name of the shared-memory block containing the inverse squared
            lengths of dendritic segments.
        inv_vv_shape : tuple of int
            Shape of the inverse squared-length array, typically (n_segments,).

        radii_name : str
            Name of the shared-memory block containing the radii of dendritic
            segments.
        radii_shape : tuple of int
            Shape of the segment-radius array, typically (n_segments,).

        F_name : str or None
            Name of the shared-memory block allocated for the normalized-distance
            field. Required when ``compute_F`` is True; otherwise, it is not used.

        surface_name : str
            Name of the shared-memory block containing the signed
            surface-distance field.

        n_points : int
            Number of finite-element centroids and corresponding entries
            in the output distance fields.

        compute_F : bool
            If True, attach to the shared-memory block for the normalized-distance
            field and initialize its NumPy array view. If False, skip this
            allocation and maintain only the signed surface-distance field.

        Notes
        -----
        The shared-memory blocks must be created by the parent process before
        this initializer is called and must remain available throughout the
        worker's execution.

        The function stores the shared-memory handles in
        ``_dendrite_worker_shm`` to keep them alive for the lifetime of the
        worker process. The corresponding NumPy arrays are exposed through
        process-local global variables.

        The created NumPy arrays use ``float64`` data type and directly reference
        the shared-memory buffers. Consequently, modifications to writable
        output arrays are visible to other processes accessing the same blocks.

        The initializer does not create, populate, or release the shared-memory
        blocks. Their allocation and lifecycle management are handled by the
        parent process.

        Returns
        -------
        None
            Initializes process-local shared-memory handles and array references.
    """

    global _dendrite_worker_shm

    global _dendrite_worker_points
    global _dendrite_worker_p0
    global _dendrite_worker_vectors
    global _dendrite_worker_inv_vv
    global _dendrite_worker_radii

    global _dendrite_worker_F
    global _dendrite_worker_surface

    global _dendrite_worker_compute_F

    shm_points = shared_memory.SharedMemory(
        name=points_name
    )

    shm_p0 = shared_memory.SharedMemory(
        name=p0_name
    )

    shm_vectors = shared_memory.SharedMemory(
        name=vectors_name
    )

    shm_inv_vv = shared_memory.SharedMemory(
        name=inv_vv_name
    )

    shm_radii = shared_memory.SharedMemory(
        name=radii_name
    )

    shm_surface = shared_memory.SharedMemory(
        name=surface_name
    )

    _dendrite_worker_shm = [
        shm_points,
        shm_p0,
        shm_vectors,
        shm_inv_vv,
        shm_radii,
        shm_surface
    ]

    _dendrite_worker_points = np.ndarray(
        points_shape,
        dtype=np.float64,
        buffer=shm_points.buf
    )

    _dendrite_worker_p0 = np.ndarray(
        p0_shape,
        dtype=np.float64,
        buffer=shm_p0.buf
    )

    _dendrite_worker_vectors = np.ndarray(
        vectors_shape,
        dtype=np.float64,
        buffer=shm_vectors.buf
    )

    _dendrite_worker_inv_vv = np.ndarray(
        inv_vv_shape,
        dtype=np.float64,
        buffer=shm_inv_vv.buf
    )

    _dendrite_worker_radii = np.ndarray(
        radii_shape,
        dtype=np.float64,
        buffer=shm_radii.buf
    )

    _dendrite_worker_surface = np.ndarray(
        (n_points,),
        dtype=np.float64,
        buffer=shm_surface.buf
    )

    if compute_F:

        shm_F = shared_memory.SharedMemory(
            name=F_name
        )

        _dendrite_worker_shm.append(shm_F)

        _dendrite_worker_F = np.ndarray(
            (n_points,),
            dtype=np.float64,
            buffer=shm_F.buf
        )

    else:

        _dendrite_worker_F = None

    _dendrite_worker_compute_F = compute_F


# =========================================================
# PROCESS DENDRITE CHUNK
# =========================================================

def process_dendrite_chunk(bounds):
    """
    Process a subset of finite-element centroids for parallel dendritic-field evaluation.

    The function evaluates the geometric distance fields for a specified interval
    of centroid indices using the shared-memory arrays initialized by
    ``init_dendrite_worker``. Each worker processes only its assigned subset of
    points while accessing the complete set of precomputed dendritic segment
    parameters.

    For each centroid in the assigned block, the function calculates the signed
    surface-distance field and, optionally, the normalized-distance field.
    The resulting arrays are written directly into their corresponding regions
    of the shared-memory output arrays.

    The normalized-distance field is calculated only when enabled by the
    worker initialization settings. This allows computationally expensive
    evaluation of the additional field to be omitted when only the signed
    surface distance is required, for example, during the determination of
    the dendritic volume fraction.

    Parameters
    ----------
    bounds : tuple of int
        Pair of indices ``(start, stop)`` defining the half-open interval of
        centroid indices assigned to the worker. The processed points correspond
        to ``_dendrite_worker_points[start:stop]``.

    Returns
    -------
    tuple of int
        Pair ``(start, stop)`` identifying the processed interval. This allows
        the parent process to track the completed block and its position in
        the global output arrays.

    Notes
    -----
    The function relies on process-local global variables initialized by
    ``init_dendrite_worker``. It does not allocate or copy the complete input
    or output arrays.

    Only the output regions corresponding to the assigned centroid interval
    are modified. Therefore, parallel execution is safe provided that the
    workload is partitioned into non-overlapping intervals.

    The shared-memory output arrays are updated in place. The function does not
    perform interprocess synchronization or aggregate results from other workers.
    """

    start, stop = bounds

    points_chunk = _dendrite_worker_points[start:stop]

    F_chunk, surface_chunk = evaluate_dendrite_fields(
        points=points_chunk,

        p0=_dendrite_worker_p0,
        vectors=_dendrite_worker_vectors,
        inv_vv=_dendrite_worker_inv_vv,
        radii=_dendrite_worker_radii,

        compute_normalized_distance=
            _dendrite_worker_compute_F
    )

    if _dendrite_worker_compute_F:

        _dendrite_worker_F[start:stop] = F_chunk

    _dendrite_worker_surface[start:stop] = surface_chunk

    return start, stop


# =========================================================
# PARALLEL DENDRITE EVALUATION
# =========================================================

def parallel_dendrite_fields(
    points,
    p0,
    vectors,
    inv_vv,
    radii,
    workers=4,
    chunk_size=100000,
    compute_normalized_distance=True,
):
    """
    Evaluate dendritic distance fields in parallel using shared memory.

    The function distributes the evaluation of dendritic distance fields across
    multiple worker processes. The input centroid coordinates and precomputed
    geometric parameters of dendritic segments are copied into shared-memory
    blocks, allowing all workers to access the same input data without creating
    independent copies in each process.

    The centroid array is partitioned into non-overlapping chunks of a specified
    size. A ``ProcessPoolExecutor`` initialized with the ``spawn`` multiprocessing
    context assigns these chunks to worker processes. Each worker evaluates the
    distance fields for its assigned centroid interval and writes the results
    directly into the corresponding regions of shared-memory output arrays.

    Two output fields can be evaluated:

    - The normalized-distance field, representing the minimum normalized
      distance from each centroid to the dendritic segments.
    - The signed surface-distance field, representing the minimum distance
      from each centroid to the surfaces of the dendritic segments.

    The normalized-distance field is optional. Disabling its calculation reduces
    both computational workload and shared-memory requirements when only the
    signed surface-distance field is needed, for example, during iterative
    determination of the dendritic volume fraction.

    After all worker tasks have completed, the output arrays are copied into
    regular NumPy arrays. The shared-memory resources are then released,
    regardless of whether the computation completes successfully or raises
    an exception.

    Parameters
    ----------
    points : numpy.ndarray
        Array of finite-element centroid coordinates with shape
        ``(n_points, 3)``.
    p0 : numpy.ndarray
        Array of starting-point coordinates of dendritic segments with shape
        ``(n_segments, 3)``.
    vectors : numpy.ndarray
        Array of dendritic segment direction vectors with shape
        ``(n_segments, 3)``.
    inv_vv : numpy.ndarray
        Array of inverse squared segment lengths with shape
        ``(n_segments,)``. Precomputed values are used to avoid repeated
        evaluation of segment lengths during point-to-segment distance
        calculations.
    radii : numpy.ndarray
        Array of dendritic segment radii with shape ``(n_segments,)``.
    workers : int, default=4
        Maximum number of worker processes in the process pool.
    chunk_size : int, default=100_000
        Number of centroid points assigned to each computational chunk.
        The final chunk may contain fewer points.
    compute_normalized_distance : bool, default=True
        If True, calculate and return the normalized-distance field in addition
        to the signed surface-distance field. If False, skip the normalized
        field calculation and return ``None`` in its place.

    Returns
    -------
    tuple of (numpy.ndarray or None, numpy.ndarray)
        A pair ``(F, surface_distance)`` containing:

        F : numpy.ndarray or None
            Normalized-distance field with shape ``(n_points,)`` and data type
            ``float64`` if ``compute_normalized_distance`` is True;
            otherwise, None.

        surface_distance : numpy.ndarray
            Signed surface-distance field with shape ``(n_points,)`` and data
            type ``float64``.

    Notes
    -----
    The function uses shared memory for both input and output arrays. Input
    arrays are copied into shared-memory blocks once before worker execution.
    Worker processes access these blocks through NumPy array views initialized
    by ``init_dendrite_worker``.

    The computational domain is partitioned along the centroid dimension.
    Consequently, each worker writes to a unique output interval, avoiding
    overlapping writes and the need for interprocess synchronization during
    field evaluation.

    The ``spawn`` multiprocessing context ensures that worker processes are
    created independently and initialized explicitly with the required
    shared-memory references.

    All shared-memory handles created by this function are tracked in
    ``shm_objects`` and closed and unlinked in the ``finally`` block. This
    ensures resource cleanup even if an exception occurs during parallel
    execution.
    """

    n_points = len(points)

    shm_objects = []

    try:

        def create_shared_array(array):

            shm = shared_memory.SharedMemory(
                create=True,
                size=max(array.nbytes, 1)
            )

            shared_array = np.ndarray(
                array.shape,
                dtype=array.dtype,
                buffer=shm.buf
            )

            shared_array[...] = array

            shm_objects.append(shm)

            return shm

        # -------------------------------------------------
        # Input arrays
        # -------------------------------------------------

        shm_points = create_shared_array(points)

        shm_p0 = create_shared_array(p0)

        shm_vectors = create_shared_array(vectors)

        shm_inv_vv = create_shared_array(inv_vv)

        shm_radii = create_shared_array(radii)

        # -------------------------------------------------
        # Output arrays
        # -------------------------------------------------

        if compute_normalized_distance:

            F = np.empty(
                n_points,
                dtype=np.float64
            )

            shm_F = shared_memory.SharedMemory(
                create=True,
                size=max(F.nbytes, 1)
            )

            shm_objects.append(shm_F)

            shared_F = np.ndarray(
                (n_points,),
                dtype=np.float64,
                buffer=shm_F.buf
            )

        else:

            shm_F = None
            shared_F = None

        surface_distance = np.empty(
            n_points,
            dtype=np.float64
        )

        shm_surface = shared_memory.SharedMemory(
            create=True,
            size=max(surface_distance.nbytes, 1)
        )

        shm_objects.append(shm_surface)

        shared_surface = np.ndarray(
            (n_points,),
            dtype=np.float64,
            buffer=shm_surface.buf
        )

        # -------------------------------------------------
        # Chunks
        # -------------------------------------------------

        chunks = [
            (
                start,
                min(start + chunk_size, n_points)
            )
            for start in range(
                0,
                n_points,
                chunk_size
            )
        ]

        # -------------------------------------------------
        # Worker pool
        # -------------------------------------------------

        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),

            initializer=init_dendrite_worker,

            initargs=(

                shm_points.name,
                points.shape,

                shm_p0.name,
                p0.shape,

                shm_vectors.name,
                vectors.shape,

                shm_inv_vv.name,
                inv_vv.shape,

                shm_radii.name,
                radii.shape,

                shm_F.name if shm_F is not None else "",
                shm_surface.name,

                n_points,

                compute_normalized_distance,
            )

        ) as executor:

            list(
                executor.map(
                    process_dendrite_chunk,
                    chunks
                )
            )

        # -------------------------------------------------
        # Copy results before releasing shared memory
        # -------------------------------------------------

        if compute_normalized_distance:
            F = shared_F.copy()
        else:
            F = None

        surface_distance = shared_surface.copy()

        return F, surface_distance

    finally:

        for shm in shm_objects:

            shm.close()
            shm.unlink()


def init_fiber_worker(
    centroids_name,
    centroids_shape,
    segments_name,
    segments_shape,
    radii_name,
    radii_shape,
    mask_name,
    mask_shape,
):
    """
    Attach worker process to shared memory arrays.
    """

    global _worker_shm
    global _worker_centroids
    global _worker_segments
    global _worker_radii
    global _worker_mask

    shm_centroids = shared_memory.SharedMemory(
        name=centroids_name
    )

    shm_segments = shared_memory.SharedMemory(
        name=segments_name
    )

    shm_radii = shared_memory.SharedMemory(
        name=radii_name
    )

    shm_mask = shared_memory.SharedMemory(
        name=mask_name
    )

    _worker_shm = [
        shm_centroids,
        shm_segments,
        shm_radii,
        shm_mask
    ]

    _worker_centroids = np.ndarray(
        centroids_shape,
        dtype=np.float64,
        buffer=shm_centroids.buf
    )

    _worker_segments = np.ndarray(
        segments_shape,
        dtype=np.float64,
        buffer=shm_segments.buf
    )

    _worker_radii = np.ndarray(
        radii_shape,
        dtype=np.float64,
        buffer=shm_radii.buf
    )

    _worker_mask = np.ndarray(
        mask_shape,
        dtype=np.bool_,
        buffer=shm_mask.buf
    )

# =========================================================
# TPMS FIELD
# =========================================================

def gyroid(x, y, z):
    return (
        np.sin(x) * np.cos(y) +
        np.sin(y) * np.cos(z) +
        np.sin(z) * np.cos(x)
    )


# =========================================================
# ORTHOGONAL LATTICE
# =========================================================

def orthogonal_grid(x, y, z):

    return np.maximum.reduce([
        np.cos(x),
        np.cos(y),
        np.cos(z)
    ])


# =========================================================
# CLOSED POROSITY
# =========================================================

def closed_pores(points, centers, radii):
    F = np.zeros(len(points), dtype=np.float64)

    for c, r in zip(centers, radii):
        sigma2 = r**2

        diff = points - c
        r2 = np.einsum('ij,ij->i', diff, diff)

        F += np.exp(-r2 / (2 * sigma2))

    F = -F
    F = (F - np.median(F)) / (np.percentile(F, 90) - np.percentile(F, 10) + 1e-12)

    return F


# =========================================================
# FIBER STRUCTURE
# =========================================================

def fiber_structure(points, fiber_points, fiber_dirs, fiber_radii):
    F = np.zeros(len(points))

    for p0, d, r in zip(fiber_points, fiber_dirs, fiber_radii):

        v = points - p0
        proj = np.sum(v * d, axis=1)

        closest = p0 + proj[:, None] * d
        dist = np.linalg.norm(points - closest, axis=1)

        sigma2 = r**2

        F += np.exp(-(dist**2) / (2 * sigma2))

    return F


def calculate_hex_jacobians(points, hexes):
    """
    Signed Jacobian determinants at element centers.
    Assumes the standard node ordering used by voxel_to_hex().
    """
    p = points[hexes]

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

    jacobian = np.stack((dx, dy, dz), axis=2)

    return np.linalg.det(jacobian)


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
    """

    if len(hexes) == 0:
        return points.copy()

    if len(element_pids) != len(hexes):
        raise ValueError("element_pids must match the number of hexes.")

    if iterations < 0:
        raise ValueError("iterations must be non-negative.")

    if not 0.0 < lam < 1.0:
        raise ValueError("lam must be between 0 and 1.")

    if not -1.0 < mu < 0.0:
        raise ValueError("mu must be between -1 and 0.")

    xyz = points.astype(float, copy=True)

    # -----------------------------------------------------
    # 1. Identify nodes shared by different Parts
    # -----------------------------------------------------

    node_pid_pairs = np.column_stack((
        hexes.reshape(-1),
        np.repeat(element_pids, 8)
    ))

    unique_pairs = np.unique(node_pid_pairs, axis=0)

    node_ids, counts = np.unique(
        unique_pairs[:, 0],
        return_counts=True
    )

    interface_nodes = node_ids[counts > 1]

    if len(interface_nodes) == 0:
        print("Smoothing: no inter-Part interfaces found.")
        return xyz

    interface_mask = np.zeros(len(xyz), dtype=bool)
    interface_mask[interface_nodes] = True

    # -----------------------------------------------------
    # 2. Build the hexahedral edge graph
    # -----------------------------------------------------

    edge_pairs = np.array([
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7],
    ], dtype=int)

    edges = hexes[:, edge_pairs].reshape(-1, 2)

    # Keep only edges whose endpoints are interface nodes.
    valid = (
        interface_mask[edges[:, 0]]
        & interface_mask[edges[:, 1]]
    )

    edges = edges[valid]

    if len(edges) == 0:
        print("Smoothing: no interface edge graph found.")
        return xyz

    # Undirected graph.
    rows = np.concatenate((edges[:, 0], edges[:, 1]))
    cols = np.concatenate((edges[:, 1], edges[:, 0]))

    data = np.ones(len(rows), dtype=float)

    adjacency = coo_matrix(
        (data, (rows, cols)),
        shape=(len(xyz), len(xyz))
    ).tocsr()

    adjacency.data[:] = 1.0

    degree = np.asarray(adjacency.sum(axis=1)).ravel()

    active = interface_mask & (degree > 0)

    # -----------------------------------------------------
    # 3. Freeze the outer RVE boundary
    # -----------------------------------------------------

    movable = active.copy()

    if freeze_outer_boundary:
        lower = xyz.min(axis=0)
        upper = xyz.max(axis=0)

        h = np.median(
            np.linalg.norm(
                xyz[hexes[:min(len(hexes), 10000), 1]]
                - xyz[hexes[:min(len(hexes), 10000), 0]],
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

    if not np.any(movable):
        print("Smoothing: no movable interface nodes.")
        return xyz

    # -----------------------------------------------------
    # 4. Characteristic element size and displacement limit
    # -----------------------------------------------------

    sample = hexes[:min(len(hexes), 10000)]
    p = xyz[sample]

    lengths = np.concatenate([
        np.linalg.norm(p[:, 1] - p[:, 0], axis=1),
        np.linalg.norm(p[:, 3] - p[:, 0], axis=1),
        np.linalg.norm(p[:, 4] - p[:, 0], axis=1),
    ])

    lengths = lengths[lengths > 0]

    if len(lengths) == 0:
        raise ValueError("Cannot determine characteristic element size.")

    h = float(np.median(lengths))
    max_move = max_move_fraction * h

    original_xyz = xyz.copy()

    base_jac = calculate_hex_jacobians(xyz, hexes)

    if np.any(base_jac <= 0):
        raise ValueError(
            "Original mesh contains non-positive centre Jacobians."
        )

    # -----------------------------------------------------
    # 5. Taubin smoothing
    # -----------------------------------------------------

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

        return current + coefficient * displacement

    for iteration in range(iterations):

        before_iteration = xyz.copy()

        # Positive smoothing step
        candidate = laplacian_step(xyz, lam)

        # Negative Taubin step
        candidate = laplacian_step(candidate, mu)

        # Limit cumulative displacement from the original mesh.
        total_displacement = candidate - original_xyz

        lengths = np.linalg.norm(total_displacement, axis=1)

        too_far = lengths > max_move

        if np.any(too_far):
            total_displacement[too_far] *= (
                max_move / lengths[too_far]
            )[:, None]

            candidate = original_xyz + total_displacement

        # -------------------------------------------------
        # 6. Prevent inverted or degenerate elements
        # -------------------------------------------------

        alpha = 1.0
        threshold = max(float(base_jac.min()) * 1e-6, 1e-14)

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
                f"Smoothing stopped at iteration {iteration + 1}: "
                "no safe displacement found."
            )
            break

        xyz = trial

    moved = np.linalg.norm(xyz - original_xyz, axis=1)
    moved = moved[moved > 0]

    return xyz


def generate_curved_fiber(
    center,
    direction,
    length,
    bend_step=0.05,
    turn_sigma_deg=12.0,
    max_turn_deg=35.0,
    spline_subdivisions=4,
):
    """
    Generate a randomly curved 3D fiber centerline.

    The fiber grows in two directions from its center.
    Direction changes are sampled from a half-normal
    distribution and smoothed using a cubic spline.

    Parameters
    ----------
    center : (3,)
        Fiber center.

    direction : (3,)
        Initial unit direction.

    length : float
        Approximate fiber contour length.

    bend_step : float
        Distance between control points.

    turn_sigma_deg : float
        Standard deviation of angular perturbation.

    max_turn_deg : float
        Maximum angular change per step.

    spline_subdivisions : int
        Number of spline segments per control-point interval.

    Returns
    -------
    curve : (N, 3)
        Dense points along the smoothed fiber centerline.
    """

    center = np.asarray(center, dtype=float)

    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction) + 1e-12

    half_length = 0.5 * length

    n_steps = max(
        2,
        int(np.ceil(half_length / bend_step))
    )

    ds = half_length / n_steps

    # -------------------------------------------------
    # Generate one half of the fiber
    # -------------------------------------------------

    def grow_arm(initial_direction):

        points = [center.copy()]

        d = initial_direction.copy()

        for _ in range(n_steps):

            # Random angle change
            theta = abs(
                np.random.normal(
                    0.0,
                    np.deg2rad(turn_sigma_deg)
                )
            )

            theta = min(
                theta,
                np.deg2rad(max_turn_deg)
            )

            # Construct an orthonormal basis
            # in a plane perpendicular to d

            ref = np.array([1.0, 0.0, 0.0])

            if abs(np.dot(d, ref)) > 0.9:
                ref = np.array([0.0, 1.0, 0.0])

            u = np.cross(d, ref)
            u /= np.linalg.norm(u) + 1e-12

            v = np.cross(d, u)
            v /= np.linalg.norm(v) + 1e-12

            # Random turning azimuth
            phi = np.random.uniform(
                0.0,
                2.0 * np.pi
            )

            perturbation = (
                np.cos(phi) * u
                + np.sin(phi) * v
            )

            # New direction
            d = (
                np.cos(theta) * d
                + np.sin(theta) * perturbation
            )

            d /= np.linalg.norm(d) + 1e-12

            # Next point
            points.append(
                points[-1] + ds * d
            )

        return np.asarray(points)

    # -------------------------------------------------
    # Grow in both directions from the center
    # -------------------------------------------------

    arm_forward = grow_arm(direction)

    arm_backward = grow_arm(-direction)

    control_points = np.vstack([
        arm_backward[:0:-1],
        arm_forward
    ])

    # -------------------------------------------------
    # Cubic spline interpolation
    # -------------------------------------------------

    segment_lengths = np.linalg.norm(
        np.diff(control_points, axis=0),
        axis=1
    )

    s = np.concatenate([
        [0.0],
        np.cumsum(segment_lengths)
    ])

    spline = CubicSpline(
        s,
        control_points,
        axis=0,
        bc_type="natural"
    )

    n_dense = (
        (len(control_points) - 1)
        * spline_subdivisions
        + 1
    )

    s_dense = np.linspace(
        0.0,
        s[-1],
        n_dense
    )

    curve = spline(s_dense)

    return curve


def random_fiber_hexes(
    centroids,
    centers,
    directions,
    radii,
    lengths,
    bend_step=0.05,
    turn_sigma_deg=12.0,
    max_turn_deg=35.0,
    spline_subdivisions=4,
    use_multiprocessing=False,
    parallel_workers=4,
    parallel_chunk_size=100000,
    parallel_min_points=50000,
):
    """
    Generate a Boolean mask representing randomly curved cylindrical fibers.

    The function generates the geometric representation of randomly curved
    fibers and evaluates their spatial occupancy at the specified finite-element
    centroids. Each fiber is constructed from a center point, an initial
    direction, a radius, and a prescribed length. Its centerline is subsequently
    modified using a stochastic bending procedure and discretized into finite
    line segments through spline interpolation.

    The resulting segment representation is used to determine whether each
    centroid lies inside at least one fiber. The distance from a centroid to
    the finite fiber segments is evaluated using the corresponding segment
    radii, and the individual fiber regions are combined into a single Boolean
    mask.

    Depending on the problem size and the multiprocessing settings, the
    geometric classification is performed either sequentially or in parallel.
    Parallel execution is enabled only when explicitly requested, when more
    than one worker is available, and when the number of centroids reaches
    the specified minimum threshold.

    Parameters
    ----------
    centroids : numpy.ndarray
        Array of finite-element centroid coordinates with shape
        ``(n_points, 3)``.
    centers : numpy.ndarray
        Array of initial fiber center positions with shape
        ``(n_fibers, 3)``.
    directions : numpy.ndarray
        Array of initial fiber direction vectors with shape
        ``(n_fibers, 3)``. These vectors define the initial orientations
        of the fiber centerlines.
    radii : numpy.ndarray or float
        Fiber radii. May be specified as a scalar value or as an array
        containing individual radii for each fiber, depending on the
        implementation of ``generate_fiber_segments``.
    lengths : numpy.ndarray or float
        Fiber lengths. May be specified as a scalar value or as an array
        containing individual lengths for each fiber, depending on the
        implementation of ``generate_fiber_segments``.
    bend_step : float, default=0.05
        Characteristic spatial step used in the generation of the bent fiber
        centerlines. Controls the discretization of the stochastic bending
        process.
    turn_sigma_deg : float, default=12.0
        Standard deviation of the random angular deviation applied during
        fiber bending, expressed in degrees.
    max_turn_deg : float, default=35.0
        Maximum permitted angular deviation during the fiber bending process,
        expressed in degrees.
    spline_subdivisions : int, default=4
        Number of spline subdivisions used to discretize the generated fiber
        centerlines into finite line segments.
    use_multiprocessing : bool, default=False
        If True, enable multiprocessing when the remaining parallelization
        conditions are satisfied.
    parallel_workers : int, default=4
        Maximum number of worker processes used for parallel fiber-mask
        evaluation.
    parallel_chunk_size : int, default=100000
        Number of centroid points assigned to each computational chunk
        during parallel evaluation.
    parallel_min_points : int, default=50000
        Minimum number of centroids required to enable parallel execution.
        For smaller point sets, the sequential calculation is used to avoid
        multiprocessing overhead.

    Returns
    -------
    numpy.ndarray
        Boolean array with shape ``(n_points,)``. Each element indicates
        whether the corresponding finite-element centroid belongs to the
        generated fiber phase:

        - ``True``: the centroid lies inside at least one fiber.
        - ``False``: the centroid lies outside all generated fibers.

    Notes
    -----
    The fiber geometry is generated before selecting the computational mode.
    Thus, the same geometric representation is used in both sequential and
    parallel calculations, ensuring that the choice of execution mode does
    not alter the generated fiber centerlines.

    The parallelization is performed over the centroid array rather than
    over individual fibers. Each worker evaluates a separate, non-overlapping
    subset of centroids against the complete set of fiber segments.

    If the generated fiber geometry is empty, the function immediately returns
    an all-False mask without performing distance calculations.

    The function delegates fiber-segment generation and point classification
    to ``generate_fiber_segments``, ``parallel_fiber_mask``, and
    ``calculate_fiber_mask_chunk``, respectively.
    """
    # -----------------------------------------------------
    # 1. Generate fiber geometry
    # -----------------------------------------------------

    p0, p1, segment_radii = generate_fiber_segments(
        centers=centers,
        directions=directions,
        radii=radii,
        lengths=lengths,
        bend_step=bend_step,
        turn_sigma_deg=turn_sigma_deg,
        max_turn_deg=max_turn_deg,
        spline_subdivisions=spline_subdivisions,
    )

    # -----------------------------------------------------
    # 2. Empty geometry
    # -----------------------------------------------------

    if len(p0) == 0:
        return np.zeros(
            len(centroids),
            dtype=bool
        )

    # -----------------------------------------------------
    # 3. Select calculation mode
    # -----------------------------------------------------

    use_parallel = (
        use_multiprocessing
        and parallel_workers > 1
        and len(centroids) >= parallel_min_points
    )

    if use_parallel:

        mask = parallel_fiber_mask(
            centroids=centroids,
            p0=p0,
            p1=p1,
            segment_radii=segment_radii,
            workers=parallel_workers,
            chunk_size=parallel_chunk_size,
        )

    else:

        mask = calculate_fiber_mask_chunk(
            centroids,
            p0,
            p1,
            segment_radii
        )

    return mask


# =========================================================
# ROTATION (IMPORTANT)
# =========================================================

def rotation_matrix(rx, ry, rz):
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    Rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    Rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])

    return Rz @ Ry @ Rx


# =========================================================
# DENDRITIC STRUCTURE
# =========================================================

def point_segment_distance(points, p0, p1):
    """
    Calculate the Euclidean distances from multiple points to a finite line segment.

    The function computes the minimum distance from each point in a three-
    dimensional point array to the finite line segment defined by endpoints
    ``p0`` and ``p1``. The closest point on the segment is determined using
    orthogonal projection, with the projection parameter constrained to the
    interval [0, 1] to account for the finite segment boundaries.

    Degenerate segments with squared length below the numerical threshold
    ``1e-15`` are treated as points, and the distances are calculated directly
    from their endpoint ``p0``.

    The implementation is optimized for vectorized NumPy operations. It uses
    Einstein summation for dot products, in-place clipping of projection
    parameters, and in-place modification of intermediate displacement
    vectors to reduce temporary array allocation and memory overhead.

    Parameters
    ----------
    points : numpy.ndarray
        Array of three-dimensional point coordinates with shape ``(N, 3)``.
        Each row represents an independent point for which the distance
        to the segment is evaluated.
    p0 : numpy.ndarray
        Three-dimensional coordinates of the starting endpoint of the segment,
        with shape ``(3,)``.
    p1 : numpy.ndarray
        Three-dimensional coordinates of the ending endpoint of the segment,
        with shape ``(3,)``.

    Returns
    -------
    numpy.ndarray
        One-dimensional array of Euclidean distances with shape ``(N,)``.
        Each element contains the minimum distance from the corresponding
        input point to the finite line segment.

    Notes
    -----
    The projection parameter is restricted to the interval [0, 1], ensuring
    that the closest point belongs to the finite segment rather than its
    infinite supporting line.

    For degenerate segments, the function avoids division by a near-zero
    squared segment length and evaluates the Euclidean distance to ``p0``.

    The input point coordinates are not modified. Intermediate displacement
    arrays are modified in place to reduce memory allocations.

    The function is intended for repeated evaluation of point-to-segment
    distances in the geometric classification of fiber-based and dendritic
    microstructures.
    """

    v = p1 - p0
    vv = np.dot(v, v)

    # Degenerate segment
    if vv < 1e-15:
        delta = points - p0

        return np.sqrt(
            np.einsum("ij,ij->i", delta, delta)
        )

    # Vectors from the beginning of the segment to the points
    delta = points - p0

    # Projection parameter on a line
    t = np.einsum(
        "ij,j->i",
        delta,
        v
    ) / vv

    np.clip(t, 0.0, 1.0, out=t)

    # Vector from the nearest point of the segment to the centroid
    delta -= t[:, None] * v

    # Square of distance
    distance_squared = np.einsum(
        "ij,ij->i",
        delta,
        delta
    )

    return np.sqrt(distance_squared)


# =========================================================
# DENDRITE GEOMETRY PREPARATION
# =========================================================

def prepare_dendrite_segments(segments):

    p0 = np.asarray(
        [s[0] for s in segments],
        dtype=np.float64
    )

    p1 = np.asarray(
        [s[1] for s in segments],
        dtype=np.float64
    )

    radii = np.asarray(
        [s[2] for s in segments],
        dtype=np.float64
    )

    vectors = p1 - p0

    vv = np.einsum(
        "ij,ij->i",
        vectors,
        vectors
    )

    inv_vv = np.zeros_like(vv)

    valid = vv >= 1e-15

    inv_vv[valid] = 1.0 / vv[valid]

    return p0, vectors, inv_vv, radii


# =========================================================
# DENDRITE FIELD EVALUATION
# =========================================================

def evaluate_dendrite_fields(
    points,
    p0,
    vectors,
    inv_vv,
    radii,
    compute_normalized_distance=True,
):
    """
    Calculate normalized and signed distance fields for a dendritic structure.

    The function evaluates the spatial relationship between a set of
    three-dimensional points and a dendritic structure represented by a
    collection of finite line segments with individual radii.

    For each segment, the minimum Euclidean distance from every input point
    to the segment centerline is calculated using precomputed segment vectors
    and inverse squared segment lengths. The resulting distances are used
    to construct two fields describing the geometry of the dendritic phase.

    The sign of the latter field provides a geometric criterion for phase
    classification: non-positive values correspond to points inside or on
    the surface of at least one dendritic segment, whereas positive values
    indicate points outside the dendritic structure.

    Calculation of the normalized-distance field is optional. When disabled,
    the function evaluates only the signed surface-distance field, reducing
    computational workload and memory requirements. This option is particularly
    useful during iterative determination of the number of dendrites required
    to achieve a prescribed volume fraction.

    Parameters
    ----------
    points : numpy.ndarray
        Array of three-dimensional point coordinates with shape
        ``(n_points, 3)``.
    p0 : numpy.ndarray
        Array of starting-point coordinates of dendritic segments with shape
        ``(n_segments, 3)``.
    vectors : numpy.ndarray
        Array of segment direction vectors with shape
        ``(n_segments, 3)``. Each vector is defined as the difference
        between the corresponding segment endpoints.
    inv_vv : numpy.ndarray
        Array of inverse squared segment lengths with shape
        ``(n_segments,)``. These values are precomputed to avoid repeated
        segment-length calculations during distance evaluation. A value of
        zero indicates a degenerate segment.
    radii : numpy.ndarray
        Array of dendritic segment radii with shape ``(n_segments,)``.
    compute_normalized_distance : bool, default=True
        If True, calculate the normalized-distance field in addition to the
        signed surface-distance field. If False, skip normalized-distance
        calculations and return ``None`` for the corresponding output.

    Returns
    -------
    tuple of (numpy.ndarray or None, numpy.ndarray)
        A pair ``(F, surface_distance)`` containing:

        F : numpy.ndarray or None
            Minimum normalized-distance field with shape ``(n_points,)``
            and data type ``float64`` if ``compute_normalized_distance``
            is True. Otherwise, None.

        surface_distance : numpy.ndarray
            Minimum signed distance to the surfaces of the dendritic segments,
            with shape ``(n_points,)`` and data type ``float64``.

    Notes
    -----
    The function processes dendritic segments sequentially while vectorizing
    the distance evaluation over all input points. The minimum values are
    updated in place using NumPy operations, avoiding the accumulation of
    separate distance arrays for individual segments.

    Precomputed segment vectors and inverse squared lengths eliminate repeated
    geometric parameter calculations. Degenerate segments, for which the
    inverse squared length is zero, are treated as point-like primitives,
    and distances are evaluated directly from their starting points.

    The normalized-distance field is initialized and updated only when
    requested. The signed surface-distance field is always evaluated.

    The calculation assumes that each dendritic segment represents a
    cylindrical geometric primitive with a constant radius along its length.
    The resulting fields describe the minimum distance to the union of
    these primitives.
    """

    n_points = len(points)

    if compute_normalized_distance:

        F = np.full(
            n_points,
            np.inf,
            dtype=np.float64
        )

    else:
        F = None

    surface_distance = np.full(
        n_points,
        np.inf,
        dtype=np.float64
    )

    for i in range(len(p0)):

        delta = points - p0[i]

        if inv_vv[i] > 0.0:

            t = np.einsum(
                "ij,j->i",
                delta,
                vectors[i]
            )

            t *= inv_vv[i]

            np.clip(
                t,
                0.0,
                1.0,
                out=t
            )

            delta -= t[:, None] * vectors[i]

        distance = np.sqrt(
            np.einsum(
                "ij,ij->i",
                delta,
                delta
            )
        )

        # Normalized distance
        if compute_normalized_distance:

            normalized_distance = (
                distance / (radii[i] + 1e-12)
            )

            np.minimum(
                F,
                normalized_distance,
                out=F
            )

        # Signed distance to branch surface
        signed_distance = distance - radii[i]

        np.minimum(
            surface_distance,
            signed_distance,
            out=surface_distance
        )

    return F, surface_distance


def test_point_segment_distance():

    np.random.seed(42)

    points = np.random.rand(100000, 3)

    test_segments = [
        (
            np.array([0.1, 0.2, 0.3]),
            np.array([0.8, 0.7, 0.6])
        ),
        (
            np.array([0.5, 0.5, 0.5]),
            np.array([0.5, 0.5, 0.5])
        ),
        (
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0])
        ),
    ]

    for p0, p1 in test_segments:

        d_old = point_segment_distance_old(
            points, p0, p1
        )

        d_new = point_segment_distance(
            points, p0, p1
        )

        max_error = np.max(
            np.abs(d_old - d_new)
        )

        print(
            f"Maximum absolute error: {max_error:.12e}"
        )

        assert np.allclose(
            d_old,
            d_new,
            rtol=1e-12,
            atol=1e-12
        )

    print("All tests passed.")


def random_unit_vector():
    v = np.random.randn(3)
    v /= np.linalg.norm(v) + 1e-12
    return v


def generate_dendrite_tree(
    center,
    primary_length,
    primary_radius,
    n_primary=6,
    n_secondary=3,
    secondary_length_fraction=0.35,
    branch_angle_deg=45.0,
    radius_decay=0.65,
):
    """
    Generate a synthetic three-dimensional dendritic structure.

    The function constructs an individual dendrite as a collection of
    cylindrical line segments representing primary and secondary branches.
    The geometry is generated stochastically, with randomly distributed
    primary branch orientations and randomly selected secondary branch
    positions, orientations, and lengths.

    Primary branches originate at a common center and extend radially in
    random three-dimensional directions. Each primary branch is represented
    by a finite line segment with a prescribed length and radius.

    Secondary branches originate at randomly selected positions along
    the primary branches. Their orientations are generated by combining
    the corresponding primary branch direction with a randomly selected
    transverse direction. This construction produces predominantly
    transverse branching while retaining a prescribed angular relationship
    with the primary branches.

    The secondary branch length is determined as a fraction of the primary
    branch length, modified by a random scaling factor. Its radius is
    reduced relative to the primary branch radius according to the specified
    radius-decay coefficient.

    The resulting dendrite is represented as a list of geometric segments,
    each defined by its starting point, ending point, and radius. This
    representation can subsequently be used for point-to-segment distance
    evaluation and geometric reconstruction of dendritic microstructures.

    Parameters
    ----------
    center : numpy.ndarray
        Three-dimensional coordinates of the dendrite origin with shape
        ``(3,)``. All primary branches originate at this point.
    primary_length : float
        Nominal length of primary branches.
    primary_radius : float
        Radius assigned to all primary branches.
    n_primary : int, default=6
        Number of primary branches generated from the common center.
    n_secondary : int, default=3
        Number of secondary branch-generation attempts for each primary
        branch. The actual number of generated secondary branches may be
        smaller if a randomly generated transverse direction is degenerate.
    secondary_length_fraction : float, default=0.35
        Nominal secondary-to-primary branch length ratio. The actual
        secondary branch length is additionally modified by a random
        multiplicative factor uniformly distributed over [0.7, 1.3].
    branch_angle_deg : float, default=45.0
        Nominal angle between primary and secondary branch directions,
        expressed in degrees. The actual angle is randomly sampled from
        the interval [0.7 * branch_angle_deg, 1.3 * branch_angle_deg].
    radius_decay : float, default=0.65
        Ratio of the secondary branch radius to the primary branch radius.
        The secondary branch radius is calculated as the product of this
        coefficient and the primary branch radius.

    Returns
    -------
    list of tuple
        Collection of primary and secondary branch segments. Each element
        is a tuple

        ``(p0, p1, radius)``

        where:

        p0 : numpy.ndarray
            Three-dimensional starting-point coordinates of the segment.
        p1 : numpy.ndarray
            Three-dimensional ending-point coordinates of the segment.
        radius : float
            Radius of the corresponding cylindrical segment.

        The expected maximum number of generated segments is

        ``n_primary * (1 + n_secondary)``.

        The actual number may be smaller if degenerate secondary branch
        directions are rejected.

    Notes
    -----
    Primary branch directions are generated independently using
    ``random_unit_vector``. The generated directions are not explicitly
    checked for angular separation; therefore, nearly coincident primary
    branches are possible.

    For each secondary branch, its origin is randomly selected along the
    corresponding primary branch using a uniform distribution over the
    interval [0.25, 0.85] of its length.

    The function uses NumPy's random-number generator interface through
    ``np.random`` and ``random_unit_vector``. Consequently, reproducibility
    depends on the random seed and the implementation of the latter function.

    The generated branches are represented as independent cylindrical
    segments. No explicit geometric trimming, collision detection, or
    radius blending is performed at branch junctions.
    """

    segments = []

    # -----------------------------------------------------
    # Primary branches
    # -----------------------------------------------------

    primary_dirs = []

    for _ in range(n_primary):

        d = random_unit_vector()

        # avoid almost coinciding directions
        primary_dirs.append(d)

        p0 = center

        p1 = (
            center
            + d * primary_length
        )

        segments.append(
            (p0, p1, primary_radius)
        )

        # -------------------------------------------------
        # Secondary branches
        # -------------------------------------------------

        for s in range(n_secondary):

            # position along the primary branch
            t = np.random.uniform(
                0.25,
                0.85
            )

            branch_origin = (
                center
                + d * primary_length * t
            )

            # random direction
            perturb = random_unit_vector()

            # make a branch predominantly
            # transverse main branch
            perturb -= (
                np.dot(perturb, d) * d
            )

            norm = np.linalg.norm(perturb)

            if norm < 1e-12:
                continue

            perturb /= norm

            angle = np.deg2rad(
                np.random.uniform(
                    branch_angle_deg * 0.7,
                    branch_angle_deg * 1.3
                )
            )

            secondary_dir = (
                np.cos(angle) * d
                + np.sin(angle) * perturb
            )

            secondary_dir /= (
                np.linalg.norm(secondary_dir)
                + 1e-12
            )

            secondary_length = (
                primary_length
                * secondary_length_fraction
                * np.random.uniform(0.7, 1.3)
            )

            p1 = (
                branch_origin
                + secondary_dir
                * secondary_length
            )

            secondary_radius = (
                primary_radius
                * radius_decay
            )

            segments.append(
                (
                    branch_origin,
                    p1,
                    secondary_radius
                )
            )

    return segments


def dendritic_structure(
    points,
    L,
    n_dendrites,
    dendrite_length_mean,
    dendrite_length_cv,
    dendrite_radius_mean,
    dendrite_radius_cv,
    n_primary=6,
    n_secondary=3,
    secondary_length_fraction=0.35,
    branch_angle_deg=45.0,
    radius_decay=0.65,
    return_surface_distance=False,
    compute_normalized_distance=True,
    use_multiprocessing=True,
    parallel_workers=4,
    parallel_chunk_size=100000,
    parallel_min_points=50000,
):
    """
    Generate a three-dimensional dendritic microstructure and evaluate its
    geometric fields at the specified points.

    The function generates a prescribed number of dendrites with randomly
    distributed centers, lengths, and branch radii. Each dendrite is
    represented as a branched tree consisting of primary and secondary
    cylindrical segments. The resulting segments are then used to evaluate
    the geometric fields at the input points.

    Dendrite centers are sampled independently and uniformly within a cubic
    domain of characteristic size ``L``:

        center ~ U(0, L)^3.

    Individual dendrite lengths and primary branch radii are sampled from
    lognormal distributions parameterized by their specified means and
    coefficients of variation. The branching geometry is constructed by
    ``generate_dendrite_tree``.

    Two geometric fields can be evaluated:

    * Normalized distance field ``F``:

        F(x_i) = min_j [d_j(x_i) / (r_j + eps)],

      where ``d_j(x_i)`` is the distance from point ``x_i`` to the
      centerline of dendritic segment ``j``, ``r_j`` is its radius, and
      ``eps`` is a small numerical regularization parameter used by the
      underlying distance evaluation routine.

    * Minimum signed surface-distance field ``surface_distance``:

        surface_distance(x_i) = min_j [d_j(x_i) - r_j].

      Negative values indicate points located within at least one
      dendritic segment, zero corresponds to the segment surface, and
      positive values indicate points outside all segments.

    The normalized distance field is optional. The signed surface-distance
    field is always evaluated internally, but is returned only when
    ``return_surface_distance=True``.

    Depending on the input size and multiprocessing settings, field
    evaluation is performed either sequentially or in parallel. Parallel
    evaluation partitions the input points among workers while sharing the
    prepared dendrite geometry.

    Parameters
    ----------
    points : ndarray of shape (N, 3)
        Coordinates of the points at which the dendritic geometric fields
        are evaluated. Each row represents a point in three-dimensional
        space.

    L : float
        Characteristic size of the cubic domain used to distribute dendrite
        centers. The center coordinates are sampled independently and
        uniformly from the interval [0, L] along each spatial axis.

    n_dendrites : int
        Number of dendritic trees to generate.

    dendrite_length_mean : float
        Mean dendrite length used to parameterize the lognormal distribution
        from which individual primary branch lengths are sampled.

    dendrite_length_cv : float
        Coefficient of variation of the dendrite length distribution.
        Used together with ``dendrite_length_mean`` to determine the
        parameters of the lognormal distribution.

    dendrite_radius_mean : float
        Mean primary branch radius used to parameterize the lognormal
        distribution from which individual primary branch radii are sampled.

    dendrite_radius_cv : float
        Coefficient of variation of the primary branch radius distribution.
        Used together with ``dendrite_radius_mean`` to determine the
        parameters of the lognormal distribution.

    n_primary : int, default=6
        Number of primary branches generated for each dendritic tree.

    n_secondary : int, default=3
        Number of secondary branch-generation attempts per primary branch.
        The actual number of secondary branches may be smaller if a
        generated branching direction is degenerate.

    secondary_length_fraction : float, default=0.35
        Scaling factor relating the characteristic secondary branch length
        to the corresponding primary branch length.

    branch_angle_deg : float, default=45.0
        Characteristic branching angle, in degrees, used to generate
        secondary branch directions relative to their parent primary
        branches.

    radius_decay : float, default=0.65
        Multiplicative factor used to determine the radius of secondary
        branches relative to the primary branch radius.

    return_surface_distance : bool, default=False
        If True, return both the normalized distance field and the minimum
        signed surface-distance field as a tuple:

            (F, surface_distance).

        If False, return only ``F``.

    compute_normalized_distance : bool, default=True
        If True, calculate and return the normalized distance field ``F``.
        If False, skip its calculation and return ``None`` in its place.
        The signed surface-distance field is still evaluated internally.

    use_multiprocessing : bool, default=True
    Enables multiprocessing for the evaluation of dendritic
    geometric fields.

    parallel_workers : int, default=4
        Number of worker processes used for parallel field evaluation.

    parallel_chunk_size : int, default=100000
        Number of points assigned to each processing chunk.

    parallel_min_points : int, default=50000
        Minimum number of input points required to activate
        multiprocessing. Sequential evaluation is used below
        this threshold.

    Returns
    -------
    F : ndarray of shape (N,), dtype float64, or None
        Minimum normalized distance from each input point to the generated
        dendritic segments. Smaller values indicate closer proximity to a
        segment relative to its radius.

        Returns ``None`` if ``compute_normalized_distance=False``.

        If no dendritic segments are generated, returns an array filled
        with ``np.inf`` when normalized-distance calculation is enabled.

    surface_distance : ndarray of shape (N,), dtype float64
        Minimum signed distance from each input point to the surfaces of
        the generated dendritic segments. Returned only when
        ``return_surface_distance=True``.

        If no dendritic segments are generated, returns an array filled
        with ``np.inf``.

    Notes
    -----
    The geometry-generation stage is performed before selecting the
    sequential or parallel evaluation mode. Consequently, both modes
    operate on the same generated dendritic geometry for a given random
    realization.

    The number of generated segments depends on the branching parameters.
    In the absence of degenerate secondary branching directions, each
    dendritic tree contains up to

        n_primary * (1 + n_secondary)

    cylindrical segments.

    The actual number may be smaller because degenerate secondary
    directions can be rejected during tree generation.

    Dendrite centers are constrained to the cubic sampling domain, but
    branch segments are not explicitly clipped to its boundaries.
    Therefore, portions of dendrites may extend outside the domain.

    The signed surface-distance field is defined as the minimum of the
    signed distances to the individual cylindrical segments. It should
    therefore be interpreted as a minimum segment-based distance measure,
    rather than necessarily an exact Euclidean signed-distance function
    of the boundary of the complete union of intersecting dendritic
    segments.

    Randomness is introduced during the generation of dendrite centers,
    lengths, radii, and branching directions. Reproducibility depends on
    the state of the NumPy random-number generator and the implementation
    of the random direction generator used by ``generate_dendrite_tree``.

    The parallel evaluation mode is selected according to the
    multiprocessing configuration and the number of input points.
    It does not parallelize dendrite geometry generation itself.
    """
    # -----------------------------------------------------
    # Generate dendrite geometry
    # -----------------------------------------------------

    lengths = lognormal_from_mean_std(
        dendrite_length_mean,
        dendrite_length_cv,
        n_dendrites
    )

    radii = lognormal_from_mean_std(
        dendrite_radius_mean,
        dendrite_radius_cv,
        n_dendrites
    )

    centers = np.random.rand(
        n_dendrites,
        3
    ) * L

    segments = []

    for center, length, radius in zip(
        centers,
        lengths,
        radii
    ):

        tree_segments = generate_dendrite_tree(
            center=center,
            primary_length=length,
            primary_radius=radius,
            n_primary=n_primary,
            n_secondary=n_secondary,
            secondary_length_fraction=secondary_length_fraction,
            branch_angle_deg=branch_angle_deg,
            radius_decay=radius_decay,
        )

        segments.extend(tree_segments)

    # -----------------------------------------------------
    # Prepare segment arrays
    # -----------------------------------------------------

    if len(segments) == 0:

        if compute_normalized_distance:

            F = np.full(
                len(points),
                np.inf,
                dtype=np.float64
            )

        else:
            F = None

        surface_distance = np.full(
            len(points),
            np.inf,
            dtype=np.float64
        )

        if return_surface_distance:
            return F, surface_distance

        return F

    p0, vectors, inv_vv, segment_radii = (
        prepare_dendrite_segments(segments)
    )

    # -----------------------------------------------------
    # Select calculation mode
    # -----------------------------------------------------

    use_parallel = (
            use_multiprocessing
            and parallel_workers > 1
            and len(points) >= parallel_min_points
    )

    if use_parallel:

        F, surface_distance = parallel_dendrite_fields(
            points=points,

            p0=p0,
            vectors=vectors,
            inv_vv=inv_vv,
            radii=segment_radii,

            workers=parallel_workers,
            chunk_size=parallel_chunk_size,

            compute_normalized_distance=(
                compute_normalized_distance
            )
        )

    else:

        F, surface_distance = evaluate_dendrite_fields(
            points=points,

            p0=p0,
            vectors=vectors,
            inv_vv=inv_vv,
            radii=segment_radii,

            compute_normalized_distance=(
                compute_normalized_distance
            )
        )

    # -----------------------------------------------------
    # Return
    # -----------------------------------------------------

    if return_surface_distance:
        return F, surface_distance

    return F


def find_threshold_for_volume_fraction(
    F,
    target_volume_fraction,
):
    return 1.0


def random_polyhedra_hexes(
        centroids,
        centers,
        radii):

    """
    Generate a Boolean mask identifying points located inside randomly
    oriented irregular polyhedral particles.

    Each particle is represented as a convex polyhedron constructed as the
    intersection of a set of half-spaces. The half-space boundary planes
    pass through randomly oriented directions relative to the particle
    center, with their offsets defining the particle's approximate size
    and shape.

    For each particle, the number of bounding planes is sampled randomly
    from the integer interval [12, 32). Plane normals are generated from
    independent standard normal random variables and normalized to unit
    length. The corresponding plane offsets are sampled independently
    from a uniform distribution proportional to the particle radius.

    A point belongs to a particle if it satisfies all half-space
    inequalities defining that particle:

        (x_i - c) · n_j <= h_j,

    where ``x_i`` is the point coordinate, ``c`` is the particle center,
    ``n_j`` is the unit normal of plane ``j``, and ``h_j`` is its offset.

    The final mask represents the union of all generated particles:
    a point is marked as inside if it belongs to at least one particle.

    Parameters
    ----------
    centroids : ndarray of shape (N, 3)
        Coordinates of the points at which particle membership is evaluated.
        Each row represents a three-dimensional point, typically a finite
        element centroid.

    centers : ndarray of shape (M, 3)
        Coordinates of the centers of the polyhedral particles.

    radii : ndarray of shape (M,)
        Characteristic radii of the particles. Each radius scales the
        offsets of the corresponding bounding planes.

    Returns
    -------
    particle_mask : ndarray of shape (N,), dtype bool
        Boolean mask indicating particle membership. A value of ``True``
        means that the corresponding point lies inside at least one
        generated polyhedron; ``False`` indicates that it lies outside
        all generated particles.

    Notes
    -----
    The number of bounding planes is independently sampled for each
    particle:

        n_planes ~ randint(12, 32).

    Each plane normal is generated by normalizing a three-dimensional
    vector whose components are sampled independently from a standard
    normal distribution. The resulting directions are therefore
    isotropically distributed over the unit sphere.

    Plane offsets are sampled independently according to:

        h_j ~ U(0.6 r, 1.4 r),

    where r is the characteristic radius of the corresponding
    particle.

    The resulting particles are convex polyhedra defined by the
    intersection of randomly oriented half-spaces. Their geometry is
    irregular and stochastic; the parameter ``r`` controls the
    characteristic scale but does not prescribe an exact circumscribed,
    inscribed, or equivalent-volume radius.

    Particle membership is evaluated by testing all plane inequalities
    for each point. The Boolean masks of individual particles are
    accumulated using logical OR, producing the union of the generated
    particles.

    Particle boundaries are not explicitly smoothed, and no procedure
    is applied to prevent particle overlap or intersection with the
    domain boundaries.

    The geometry is generated randomly on each function call.
    Reproducibility depends on the state of the NumPy random-number
    generator.
    """

    particle_mask = np.zeros(
        len(centroids),
        dtype=bool
    )

    for c, r in zip(centers, radii):

        n_planes = np.random.randint(12, 32)

        normals = np.random.randn(n_planes, 3)
        normals /= np.linalg.norm(
            normals,
            axis=1
        )[:, None]

        offsets = r * np.random.uniform(
            0.6,
            1.4,
            n_planes
        )

        d = centroids - c

        inside = np.ones(
            len(centroids),
            dtype=bool
        )

        for n, off in zip(normals, offsets):
            inside &= (d @ n <= off)

        particle_mask |= inside

    return particle_mask


def random_flake_hexes(
        centroids,
        centers,
        radii,
        aspect_ratio_range=(5, 30)):

    """
    Generate a Boolean mask identifying points located inside randomly
    oriented, thin, plate-like particles (flakes).

    Each particle is represented as a finite rectangular plate with a
    randomly selected orientation and strongly anisotropic dimensions.
    Its geometry is defined by three mutually orthogonal unit vectors:
    a normal vector to the plate plane and two in-plane basis vectors.

    The particle thickness is inversely proportional to a randomly
    sampled aspect ratio, whereas its two in-plane dimensions are
    independently scaled by the characteristic particle radius.

    A point belongs to a particle if it satisfies all three geometric
    restrictions:

        |(x_i - c) · n0| <= thickness,
        |(x_i - c) · e1| <= a,
        |(x_i - c) · e2| <= b,

    where ``x_i`` is the point coordinate, ``c`` is the particle center,
    ``n0`` is the unit normal to the plate plane, and ``e1`` and ``e2``
    are orthogonal in-plane unit vectors.

    The final mask represents the union of all generated flakes: a point
    is marked as inside if it belongs to at least one particle.

    Parameters
    ----------
    centroids : ndarray of shape (N, 3)
        Coordinates of the points at which particle membership is evaluated.
        Each row represents a three-dimensional point, typically a finite
        element centroid.

    centers : ndarray of shape (M, 3)
        Coordinates of the centers of the plate-like particles.

    radii : ndarray of shape (M,)
        Characteristic particle radii. Each radius determines the scale
        of the in-plane dimensions and, together with the sampled aspect
        ratio, the particle thickness.

    aspect_ratio_range : tuple of float, default=(5, 30)
        Lower and upper bounds of the uniform distribution used to sample
        the particle aspect ratio. For each particle:

            aspect ~ U(aspect_ratio_range[0], aspect_ratio_range[1]).

        The thickness is calculated as:

            thickness = radius / aspect.

        Larger aspect ratios therefore produce thinner particles.

    Returns
    -------
    particle_mask : ndarray of shape (N,), dtype bool
        Boolean mask indicating particle membership. A value of ``True``
        means that the corresponding point lies inside at least one
        generated flake; ``False`` indicates that it lies outside all
        generated particles.

    Notes
    -----
    The plate orientation is generated independently for each particle.
    The normal vector is obtained by normalizing a three-dimensional
    vector sampled from a standard normal distribution, resulting in
    an isotropically distributed orientation.

    Two in-plane basis vectors are constructed using cross products:

        e1 = normalize(n0 × tmp),
        e2 = n0 × e1,

    where ``tmp`` is an independently sampled random vector. This
    construction produces an orthonormal local coordinate system,
    provided that the initial cross product is non-degenerate.

    The two in-plane half-dimensions are sampled independently:

        a ~ U(1.0 r, 2.0 r),
        b ~ U(1.0 r, 2.0 r),

    where ``r`` is the characteristic particle radius.

    The resulting particle is a rectangular parallelepiped in its local
    coordinate system, with full dimensions ``2a``, ``2b``, and
    ``2 * thickness``. It is therefore a finite plate-like volume rather
    than an ideal two-dimensional flake or an ellipsoidal particle.

    The aspect ratio controls the ratio between the characteristic
    in-plane and out-of-plane dimensions. Since ``a`` and ``b`` are
    sampled independently, the particles may also exhibit in-plane
    dimensional anisotropy.

    Membership masks of individual particles are accumulated using
    logical OR, producing the union of all generated flakes. Particle
    overlap is not explicitly prevented, and no geometric clipping
    is applied at the domain boundaries.

    The particle geometry is generated randomly on each function call.
    Reproducibility depends on the state of the NumPy random-number
    generator.

    The implementation assumes that the generated random vectors used
    for normalization and basis construction are non-degenerate.
    """

    particle_mask = np.zeros(len(centroids), dtype=bool)

    for c, r in zip(centers, radii):

        # --- key: strong anisotropy ---
        aspect = np.random.uniform(*aspect_ratio_range)

        # scale thickness
        thickness = r / aspect

        # principal normal (plane of the scale)
        n0 = np.random.randn(3)
        n0 /= np.linalg.norm(n0)

        # two basis vectors in the plane
        tmp = np.random.randn(3)
        e1 = np.cross(n0, tmp)
        e1 /= np.linalg.norm(e1)

        e2 = np.cross(n0, e1)

        # the dimensions in the plane are much larger than the thickness
        a = r * np.random.uniform(1.0, 2.0)
        b = r * np.random.uniform(1.0, 2.0)

        d = centroids - c

        # --- main limitation: thickness ---
        inside = np.abs(d @ n0) <= thickness

        # --- lateral restrictions (elliptical 'plate') ---
        inside &= (np.abs(d @ e1) <= a)
        inside &= (np.abs(d @ e2) <= b)

        particle_mask |= inside

    return particle_mask

# =========================================================
# GMSH MSH v2 ASCII WRITER
# =========================================================

def write_msh(fname):

    n_nodes = new_points.shape[0]
    n_solid = len(solid_tets)
    n_pore  = len(pore_tets)
    n_elem  = n_solid + n_pore

    with open(fname, "w") as f:

        # -------- header
        f.write("$MeshFormat\n")
        f.write("2.2 0 8\n")
        f.write("$EndMeshFormat\n")

        # -------- nodes
        f.write("$Nodes\n")
        f.write(f"{n_nodes}\n")
        for i, p in enumerate(new_points, 1):
            f.write(f"{i} {p[0]} {p[1]} {p[2]}\n")
        f.write("$EndNodes\n")

        # -------- elements
        # type 4 = 4-node tetrahedron in Gmsh v2
        f.write("$Elements\n")
        f.write(f"{n_elem}\n")

        elem_id = 1

        # solid phase -> physical group 1, elementary 1
        for e in solid_tets:
            f.write(f"{elem_id} 4 2 1 1 {e[0]} {e[1]} {e[2]} {e[3]}\n")
            elem_id += 1

        # pore phase -> physical group 2, elementary 1
        for e in pore_tets:
            f.write(f"{elem_id} 4 2 2 2 {e[0]} {e[1]} {e[2]} {e[3]}\n")
            elem_id += 1

        f.write("$EndElements\n")


# =========================================================
# LS-DYNA CLEAN WRITER
# =========================================================

def write_k(
        fname,
        nodes,
        solid_hexes,
        pore_hexes,
        interface_hexes,
        feature_hexes_or_particles=None,
        flake_hexes=None,
        materials_config=None,
        sn_hexes=None
):
    """
    Export a representative volume element (RVE) mesh to an LS-DYNA
    keyword file (.k).

    The function converts the RVE mesh representation into an LS-DYNA
    input file containing nodal coordinates, solid elements, material
    definitions, section definitions, and part assignments.

    The mesh is organized into separate material phases, each represented
    by a distinct LS-DYNA part. The basic phases (solid matrix, pores,
    and interface regions) are assigned predefined part identifiers.
    Additional phases, including particles, flakes, Sn regions, and
    dynamically defined features, can be included using optional input
    arguments.

    The exported model uses eight-node hexahedral solid elements
    (``*ELEMENT_SOLID``) and elastic material definitions
    (``*MAT_ELASTIC``). Each active part receives its own material,
    solid section, and part definition. Material properties are obtained
    from the user-supplied configuration when available or from the
    built-in defaults otherwise.

    The output file follows the LS-DYNA keyword structure:

    1. ``*KEYWORD`` — file header.
    2. ``*NODE`` — nodal coordinates.
    3. ``*MAT_ELASTIC`` — material definitions for active parts.
    4. ``*SECTION_SOLID`` — solid element section definitions.
    5. ``*PART`` — part definitions and material/section assignments.
    6. ``*ELEMENT_SOLID`` — connectivity and part assignments of
       hexahedral elements.
    7. ``*END`` — end-of-file keyword.

    Parameters
    ----------
    fname : str or path-like
        Output file path. The file is opened in text write mode; an existing
        file at the specified path is overwritten.

    nodes : ndarray of shape (N, 3)
        Coordinates of the RVE mesh nodes. Each row contains the
        three-dimensional coordinates (x, y, z) of one node.

        Node identifiers are generated automatically using one-based
        sequential numbering, starting from 1. The function assumes that
        the element connectivity arrays already reference these identifiers.

    solid_hexes : ndarray of shape (N_solid, 8)
        Eight-node hexahedral elements representing the solid matrix phase.

    pore_hexes : ndarray of shape (N_pore, 8)
        Eight-node hexahedral elements representing the pore phase.

    interface_hexes : ndarray of shape (N_interface, 8)
        Eight-node hexahedral elements representing the interface phase
        or other designated interfacial regions.

    feature_hexes_or_particles : dict or ndarray, optional
        Additional hexahedral elements representing particles or other
        structural features.

        Two input formats are supported:

        * Dictionary:
          ``{part_id: hex_array}``, where each key specifies an LS-DYNA
          part identifier and each value contains the corresponding
          hexahedral element connectivity array. The part name is taken
          from ``materials_config[part_id]["name"]`` when available;
          otherwise, it is generated as ``"feature_part_<part_id>"``.

          This format allows multiple independently identified feature
          phases to be exported.

        * ndarray:
          A single connectivity array assigned to Part ID 4 and named
          ``"particles"``.

        If ``None`` or an empty array is supplied, no additional particle
        or feature elements are added through this argument.

    flake_hexes : ndarray of shape (N_flakes, 8), optional
        Hexahedral elements representing flake-shaped particles.
        Used with the array-based form of
        ``feature_hexes_or_particles`` and assigned to Part ID 5 with
        the default name ``"flakes"``.

        This argument is ignored when
        ``feature_hexes_or_particles`` is supplied as a dictionary.

    materials_config : dict, optional
        Dictionary defining material properties and, optionally, names
        for individual parts. Entries are indexed by LS-DYNA part ID:

            {
                part_id: {
                    "name": str,
                    "E": float,
                    "nu": float,
                    "rho": float
                }
            }

        The supported material parameters are:

        * ``name`` : descriptive material or phase name.
        * ``E`` : Young's modulus.
        * ``nu`` : Poisson's ratio.
        * ``rho`` : mass density.

        The elastic constants and density are written to the corresponding
        ``*MAT_ELASTIC`` card.

        Custom material entries override the built-in defaults for the
        corresponding part IDs. If a part ID is not explicitly configured,
        its predefined material parameters are used when available.
        Otherwise, the generic fallback values are applied.

        The dictionary may also provide a custom name for dynamically
        defined feature parts.

    sn_hexes : ndarray of shape (N_Sn, 8), optional
        Hexahedral elements representing the Sn phase. When supplied and
        non-empty, these elements are assigned to Part ID 6 and named
        ``"Sn"``.

    Returns
    -------
    None
        The function writes the LS-DYNA keyword file directly to
        ``fname`` and does not return a mesh or file object.

    Notes
    -----
    **Part identification and phase assignment**

    The predefined part identifiers are assigned as follows:

    +---------+-------------------+--------------------------------------+
    | Part ID | Default name      | Phase representation                 |
    +=========+===================+======================================+
    | 1       | solid             | Solid matrix                         |
    +---------+-------------------+--------------------------------------+
    | 2       | pore              | Pores or void regions                 |
    +---------+-------------------+--------------------------------------+
    | 3       | interface         | Interface regions                    |
    +---------+-------------------+--------------------------------------+
    | 4       | particles         | Additional particles (array input)  |
    +---------+-------------------+--------------------------------------+
    | 5       | flakes            | Flake-shaped particles               |
    +---------+-------------------+--------------------------------------+
    | 6       | Sn                | Tin-containing regions               |
    +---------+-------------------+--------------------------------------+

    Dictionary-based feature input allows additional part identifiers
    beyond this predefined assignment scheme.

    The built-in default material properties are:

    +---------+-------------------+----------+------+-------------+
    | Part ID | Default name      | E        | nu   | rho         |
    +=========+===================+==========+======+=============+
    | 1       | solid             | 2000     | 0.35 | 1.25e-9     |
    +---------+-------------------+----------+------+-------------+
    | 2       | pore              | 1e-3     | 0.49 | 1e-12       |
    +---------+-------------------+----------+------+-------------+
    | 3       | interface         | 2000     | 0.35 | 1.25e-9     |
    +---------+-------------------+----------+------+-------------+
    | 4       | particles         | 5000     | 0.30 | 2.0e-9      |
    +---------+-------------------+----------+------+-------------+
    | 5       | flakes            | 5000     | 0.30 | 2.0e-9      |
    +---------+-------------------+----------+------+-------------+
    | 6       | Sn                | 5000     | 0.35 | 7.31e-9     |
    +---------+-------------------+----------+------+-------------+
    | 7       | dendrite_boundary | 2000     | 0.35 | 1.25e-9     |
    +---------+-------------------+----------+------+-------------+

    These values are fallback parameters intended to provide a complete
    material definition for each active part. They should be replaced
    with physically appropriate properties for the material system and
    unit system used in the actual simulation.

    **Material and part definitions**

    Only parts containing at least one element are exported. The active
    part identifiers are sorted in ascending order before writing.

    Each active part receives:

    * one ``*MAT_ELASTIC`` definition, with material ID equal to its
      part ID;
    * one ``*SECTION_SOLID`` definition, with section ID equal to its
      part ID and the solid formulation identifier set to 13;
    * one ``*PART`` definition, with the part, section, and material
      identifiers all set to the same part ID.

    Consequently, part IDs, section IDs, and material IDs are identical
    in the generated model.

    **Element and node numbering**

    Node identifiers are generated from the order of entries in
    ``nodes``, starting at 1. Element identifiers are also generated
    sequentially, starting at 1, across all active parts.

    Element connectivity is written without modification. Therefore,
    all connectivity entries must already correspond to the generated
    one-based node numbering. The function does not perform node
    renumbering, connectivity conversion, or mesh validation.

    **Material configuration precedence**

    For each active part, material properties are selected using the
    following precedence:

    1. User-defined entry in ``materials_config``.
    2. Built-in default entry for the corresponding part ID.
    3. Generic fallback material definition with
       ``E = 5000``, ``nu = 0.30``, and ``rho = 2.0e-9``.

    The part name stored in ``parts_data`` is used in the descriptive
    comment preceding the material card. The ``name`` field in the
    selected material configuration is not used to replace this name
    during material-card generation.

    **Input validation and limitations**

    The function assumes that the supplied arrays have compatible shapes
    and contain valid numerical data. It does not explicitly check:

    * consistency between node numbering and element connectivity;
    * validity of node references or element topology;
    * uniqueness of part, material, section, node, or element identifiers;
    * physical admissibility of material properties;
    * compatibility of the selected units with the LS-DYNA model;
    * overlap or duplicate elements between different phases.

    In particular, dictionary-based feature part IDs should not conflict
    with the predefined IDs used by the basic phases or the Sn phase.
    Such conflicts can overwrite previously collected phase data.

    The function also assumes that all material configuration entries
    for active parts contain the required ``E``, ``nu``, and ``rho``
    fields. Missing fields are not automatically filled individually
    from the default material definition.

    The output is a keyword-file representation of the supplied mesh.
    It does not include boundary conditions, contact definitions,
    loading conditions, analysis controls, or other simulation cards
    required for a complete LS-DYNA analysis.
    """
    # ---------------------------------------------------------
    # 1. COLLECTING ALL PHASES INTO A SINGLE STRUCTURE
    # ---------------------------------------------------------
    parts_data = {}

    # Default material names and parameters (we keep your format: E, nu, rho)
    default_mats = {
        1: {"name": "solid", "E": 2000, "nu": 0.35, "rho": 1.25e-9},
        2: {"name": "pore", "E": 1e-3, "nu": 0.49, "rho": 1e-12},
        3: {"name": "interface", "E": 2000, "nu": 0.35, "rho": 1.25e-9},
        4: {"name": "particles", "E": 5000, "nu": 0.30, "rho": 2.0e-9},
        5: {"name": "flakes", "E": 5000, "nu": 0.30, "rho": 2.0e-9},
        6: {
            "name": "Sn",
            "E": 5000,
            "nu": 0.35,
            "rho": 7.31e-9
        },
        7: {
            "name": "dendrite_boundary",
            "E": 2000,
            "nu": 0.35,
            "rho": 1.25e-9
        }
    }

    if materials_config is None:
        materials_config = {}

    # Basic phases
    parts_data[1] = {"name": "solid", "hexes": solid_hexes}
    parts_data[2] = {"name": "pore", "hexes": pore_hexes}
    parts_data[3] = {"name": "interface", "hexes": interface_hexes}

    if sn_hexes is not None and len(sn_hexes) > 0:
        parts_data[6] = {
            "name": "Sn",
            "hexes": sn_hexes
        }

    # Processing additional phases (dictionary or separate arrays)
    if isinstance(feature_hexes_or_particles, dict):
        for pid, h_array in feature_hexes_or_particles.items():
            name = materials_config.get(pid, {}).get("name", f"feature_part_{pid}")
            parts_data[pid] = {"name": name, "hexes": h_array}
    else:
        if feature_hexes_or_particles is not None and len(feature_hexes_or_particles) > 0:
            parts_data[4] = {"name": "particles", "hexes": feature_hexes_or_particles}
        if flake_hexes is not None and len(flake_hexes) > 0:
            parts_data[5] = {"name": "flakes", "hexes": flake_hexes}

    # ---------------------------------------------------------
    # 2. LS-DYNA FILE RECORDING
    # ---------------------------------------------------------
    with open(fname, "w") as f:
        # HEADER
        f.write("*KEYWORD\n")

        # NODES
        f.write("*NODE\n")
        for i, p in enumerate(nodes, 1):
            f.write(f"{i}, {p[0]}, {p[1]}, {p[2]}\n")

        # MATERIALS, SECTIONS & PARTS (only for existing Part IDs)
        active_pids = sorted([pid for pid, data in parts_data.items() if len(data["hexes"]) > 0])

        # MATERIALS
        for pid in active_pids:
            name = parts_data[pid]["name"]

            # Get material properties (custom -> default -> standard)
            mat_info = materials_config.get(pid, default_mats.get(pid, {
                "name": name, "E": 5000, "nu": 0.30, "rho": 2.0e-9
            }))

            f.write(f"*MAT_ELASTIC\n$ {name}\n")
            f.write(f"{pid}, {mat_info['E']}, {mat_info['nu']}, {mat_info['rho']}\n")

        # SECTIONS
        f.write("*SECTION_SOLID\n")
        for pid in active_pids:
            f.write(f"{pid}, 13\n")

        # PARTS
        for pid in active_pids:
            name = parts_data[pid]["name"]
            f.write(f"*PART\n$ {name}\n")
            f.write(f"{pid}, {pid}, {pid}\n")

        # ELEMENTS
        elem_id = 1
        for pid in active_pids:
            elems = parts_data[pid]["hexes"]
            name = parts_data[pid]["name"]

            f.write(f"*ELEMENT_SOLID\n$ {name}\n")
            for e in elems:
                f.write(
                    f"{elem_id},{pid},"
                    f"{e[0]},{e[1]},{e[2]},{e[3]},"
                    f"{e[4]},{e[5]},{e[6]},{e[7]}\n"
                )
                elem_id += 1

        # END
        f.write("*END\n")


def remap(elems):
    return np.array(
        [[node_map[int(n)] for n in el] for el in elems],
        dtype=int
    )

def smooth_step(x):
    return 1.0 / (1.0 + np.exp(-x / epsilon))


def normalize_field(F):
    F = F.astype(np.float64)

    mu = np.mean(F)
    sigma = np.std(F) + 1e-12

    return (F - mu) / sigma


def normalize_by_structure(F, structure_type):
    F = F.astype(np.float64)

    if structure_type == "gyroid":
        F = np.log1p(F)
        F = (F - np.mean(F)) / (np.std(F) + 1e-12)

    elif structure_type == "grid":
        F = (F - np.mean(F)) / (np.std(F) + 1e-12)

    elif structure_type == "fibers":
        # already positive → just scale
        F = F / (np.percentile(F, 95) + 1e-12)
        F = np.tanh(F)
        print(F)

    elif structure_type == "closed_pores":
        # IMPORTANT: Log compression instead of centering
        pass

    return F


def lognormal_from_mean_std(mean, cv, size):
    """
    mean - physical mean (radius/thickness)
    cv   - coefficient of variation (std / mean)
    """
    sigma_ln = np.sqrt(np.log(1.0 + cv**2))
    mu_ln = np.log(mean) - 0.5 * sigma_ln**2

    return np.random.lognormal(mu_ln, sigma_ln, size)


def voxel_to_hex(nx, ny, nz):
    hexes = []

    def idx(i, j, k):
        return i*ny*nz + j*nz + k

    for i in range(nx-1):
        for j in range(ny-1):
            for k in range(nz-1):

                v0 = idx(i,j,k)
                v1 = idx(i+1,j,k)
                v2 = idx(i+1,j+1,k)
                v3 = idx(i,j+1,k)

                v4 = idx(i,j,k+1)
                v5 = idx(i+1,j,k+1)
                v6 = idx(i+1,j+1,k+1)
                v7 = idx(i,j+1,k+1)

                hexes.append([v0,v1,v2,v3,v4,v5,v6,v7])

    return np.array(hexes, dtype=int)


def compute_refinement_indicator(F, nx, ny, nz):
    F3 = F.reshape(nx, ny, nz)

    gx, gy, gz = np.gradient(F3)

    grad = np.sqrt(gx**2 + gy**2 + gz**2)

    return grad.ravel()


def refine_hex(hexes):
    refined = []

    for h in hexes:
        refined += split_hex_into_8(h)

    return np.array(refined)


def split_hex_into_8(h):
    v = h  # 8 nodes

    # midpoints (very simplified structured refinement)
    # assume structured grid -> implicit connectivity

    return [h]  # placeholder for now (see note below)


def find_radius_scale(F_builder, target_vf):
    lo = 0.1
    hi = 10.0

    for _ in range(30):
        mid = 0.5 * (lo + hi)

        F = F_builder(mid)

        vf = np.mean(F <= 1.0)

        if vf < target_vf:
            lo = mid
        else:
            hi = mid

    return 0.5 * (lo + hi)


def find_best_n_dendrites(
    points,
    L,
    target_volume_fraction,
    dendrite_length_mean,
    dendrite_length_cv,
    dendrite_radius_mean,
    dendrite_radius_cv,
    n_primary=6,
    n_secondary=3,
    secondary_length_fraction=0.35,
    branch_angle_deg=45.0,
    radius_decay=0.65,
    n_min=1,
    n_max=500,
    vf_tolerance=0.002,
    max_iterations=25,
    use_multiprocessing=True,
    parallel_workers=4,
    parallel_chunk_size=100000,
    parallel_min_points=50000,
):
    """
    Determine the number of dendritic trees required to achieve a target
    volume fraction using a hybrid interpolation–bisection search.

    The function iteratively adjusts the number of generated dendrites
    to minimize the difference between the target volume fraction and
    the volume fraction estimated from the spatial distribution of
    finite element centroids.

    For each trial number of dendrites, a new dendritic microstructure
    is generated using ``dendritic_structure``. The resulting signed
    surface-distance field is evaluated at the input points, and the
    volume fraction occupied by the dendritic phase is estimated as
    the fraction of points located inside at least one dendritic segment.

    The estimated volume fraction is calculated as:

        VF(n) = (1 / N) * sum(I(surface_distance_i <= 0)),

    where:

    * ``n`` is the trial number of dendritic trees;
    * ``N`` is the number of input points;
    * ``surface_distance_i`` is the minimum signed distance from point
      ``i`` to the surfaces of the generated dendritic segments;
    * ``I`` is the indicator function, equal to 1 when the condition
      is satisfied and 0 otherwise.

    The search starts by evaluating the volume fractions at the lower
    and upper bounds of the admissible dendrite count. If the target
    value lies within the initial endpoint range, subsequent trial
    values are selected using linear interpolation (secant-type
    estimation), with bisection used as a safeguard against excessively
    unbalanced interval reduction.

    The best candidate is retained throughout the search. The algorithm
    terminates when the prescribed absolute volume-fraction tolerance
    is reached, the integer search interval can no longer be subdivided,
    or the maximum number of iterations is exhausted.

    Parameters
    ----------
    points : ndarray of shape (N, 3)
        Coordinates of the points used to estimate the dendritic volume
        fraction. Typically, these are finite element centroids
        distributed throughout the RVE.

        The volume-fraction estimate assumes that the points represent
        approximately equal-volume spatial samples. For a uniform
        hexahedral mesh, this corresponds to estimating the fraction
        of elements occupied by the dendritic phase.

    L : float
        Characteristic size of the cubic domain used to distribute
        dendrite centers. Passed directly to ``dendritic_structure``.

    target_volume_fraction : float
        Target volume fraction of the dendritic phase, expressed as
        a dimensionless fraction between 0 and 1.

    dendrite_length_mean : float
        Mean dendrite length used to parameterize the lognormal
        distribution of individual primary branch lengths.

    dendrite_length_cv : float
        Coefficient of variation of the dendrite length distribution.

    dendrite_radius_mean : float
        Mean primary branch radius used to parameterize the lognormal
        distribution of individual primary branch radii.

    dendrite_radius_cv : float
        Coefficient of variation of the primary branch radius
        distribution.

    n_primary : int, default=6
        Number of primary branches generated for each dendritic tree.

    n_secondary : int, default=3
        Number of secondary branch-generation attempts per primary
        branch.

    secondary_length_fraction : float, default=0.35
        Scaling factor relating the characteristic secondary branch
        length to the corresponding primary branch length.

    branch_angle_deg : float, default=45.0
        Characteristic branching angle, in degrees, used to generate
        secondary branch directions.

    radius_decay : float, default=0.65
        Multiplicative factor determining secondary branch radii
        relative to the corresponding primary branch radius.

    n_min : int, default=1
        Lower bound of the admissible number of dendritic trees.
        The volume fraction is evaluated at this value during
        initialization of the search interval.

    n_max : int, default=500
        Upper bound of the admissible number of dendritic trees.
        The volume fraction is evaluated at this value during
        initialization of the search interval.

    vf_tolerance : float, default=0.002
        Maximum acceptable absolute difference between the estimated
        and target volume fractions:

            abs(VF - target_volume_fraction) <= vf_tolerance.

        This is an absolute tolerance, not a relative error.

        For example, ``vf_tolerance=0.002`` corresponds to a deviation
        of 0.2 percentage points in volume fraction.

    max_iterations : int, default=25
        Maximum number of hybrid interpolation–bisection iterations
        performed after the initial endpoint evaluations.

    Returns
    -------
    best_n : int
        Number of dendritic trees corresponding to the best volume-fraction
        estimate encountered during the search.

    best_vf : float
        Estimated volume fraction corresponding to ``best_n``, calculated
        from the fraction of input points satisfying
        ``surface_distance <= 0``.

    Notes
    -----
    **Volume-fraction evaluation**

    Each trial evaluation calls ``dendritic_structure`` with normalized
    distance calculation disabled and signed surface-distance evaluation
    enabled. This avoids calculating the additional normalized distance
    field, since only the dendritic phase membership is required for
    volume-fraction estimation.

    The estimated volume fraction is therefore a discrete point-counting
    approximation rather than an analytical calculation of the total
    dendrite volume. It accounts for overlap between dendritic segments
    because a point is counted only once if it lies inside at least one
    segment.

    **Initial search interval**

    The algorithm evaluates the two endpoint configurations:

        VF_lo = VF(n_min),
        VF_hi = VF(n_max).

    The candidate with the smaller absolute deviation from the target
    is initially stored as the best result.

    If either endpoint satisfies the prescribed tolerance, the search
    terminates without further iterations.

    If the target volume fraction is outside the interval bounded by
    the two endpoint estimates, the function reports this condition
    and returns the better of the two endpoint candidates.

    **Hybrid interpolation–bisection strategy**

    When the target is bracketed by the endpoint estimates, the next
    trial number of dendrites is initially estimated by linear
    interpolation:

        n_interp = n_lo + (VF_target - VF_lo)
                   * (n_hi - n_lo) / (VF_hi - VF_lo).

    The interpolated value is rounded to the nearest integer because
    the number of dendritic trees must be an integer.

    If the endpoint volume fractions are nearly equal, with

        abs(VF_hi - VF_lo) <= 1e-12,

    the midpoint of the current integer interval is used instead.

    An additional safeguard prevents interpolation steps from being
    too close to either interval boundary. The margin is defined as:

        margin = max(1, int(0.1 * (n_hi - n_lo))).

    If the interpolated candidate falls within this margin of either
    boundary, the algorithm replaces it with the integer midpoint:

        n_next = (n_lo + n_hi) // 2.

    This safeguard promotes more balanced interval reduction and
    prevents inefficient sequences of trial values.

    After evaluating the new candidate, the best result is updated
    whenever its absolute volume-fraction error is smaller than that
    of the previously retained candidate.

    The search interval is updated according to the comparison between
    the estimated and target volume fractions:

    * If ``VF(n_next) < target_volume_fraction``, the lower bound is
      replaced by ``n_next``.
    * Otherwise, the upper bound is replaced by ``n_next``.

    This update assumes that the estimated volume fraction increases
    with the number of generated dendritic trees.

    **Stopping conditions**

    The iterative search terminates when any of the following conditions
    is met:

    * The absolute volume-fraction error falls within ``vf_tolerance``.
    * The width of the integer search interval becomes less than or
      equal to one, so no additional integer candidate can be evaluated.
    * The maximum number of iterations is reached.
    * The interpolation procedure produces no valid integer candidate
      strictly inside the current interval.

    If the tolerance is not reached, the function still returns the
    best candidate encountered during the search.

    **Stochastic nature of the evaluation**

    Each call to ``dendritic_structure`` generates a new random
    realization of the dendritic geometry. Consequently, the estimated
    volume fraction is stochastic and may vary between evaluations
    performed at the same number of dendritic trees.

    The interpolation–bisection procedure therefore operates on
    stochastic volume-fraction estimates rather than on a strictly
    deterministic function of the dendrite count.

    Reproducibility depends on the state of the NumPy random-number
    generator and the random geometry-generation procedures used by
    ``dendritic_structure``.

    The function prints the tested dendrite count, estimated volume
    fraction, and absolute error for each evaluation. It does not
    return the complete search history.
    """

    def evaluate(n):

        _, surface_distance = dendritic_structure(
            points=points,
            L=L,
            n_dendrites=n,
            dendrite_length_mean=dendrite_length_mean,
            dendrite_length_cv=dendrite_length_cv,
            dendrite_radius_mean=dendrite_radius_mean,
            dendrite_radius_cv=dendrite_radius_cv,
            n_primary=n_primary,
            n_secondary=n_secondary,
            secondary_length_fraction=secondary_length_fraction,
            branch_angle_deg=branch_angle_deg,
            radius_decay=radius_decay,
            return_surface_distance=True,
            compute_normalized_distance=False,

            use_multiprocessing=use_multiprocessing,
            parallel_workers=parallel_workers,
            parallel_chunk_size=parallel_chunk_size,
            parallel_min_points=parallel_min_points,
        )

        vf = np.mean(surface_distance <= 0.0)

        error = abs(vf - target_volume_fraction)

        print(
            f"n_dendrites={n:4d} | "
            f"Al VF={vf:.5f} | "
            f"error={error:.5f}"
        )

        return vf

    # ---------------------------------------------------------
    # Initial interval
    # ---------------------------------------------------------

    lo = n_min
    hi = n_max

    vf_lo = evaluate(lo)
    vf_hi = evaluate(hi)

    best_n = lo
    best_vf = vf_lo

    if abs(vf_hi - target_volume_fraction) < abs(
        best_vf - target_volume_fraction
    ):
        best_n = hi
        best_vf = vf_hi

    # Check tolerance at interval boundaries
    if abs(best_vf - target_volume_fraction) <= vf_tolerance:
        print("\nRequired tolerance reached at interval boundary.")

    # Target is outside the achievable interval
    elif not (
        min(vf_lo, vf_hi)
        <= target_volume_fraction
        <= max(vf_lo, vf_hi)
    ):
        print("\nTarget VF is outside the initial interval.")

    else:

        # -----------------------------------------------------
        # Hybrid interpolation / bisection search
        # -----------------------------------------------------

        for iteration in range(1, max_iterations + 1):

            width = hi - lo

            if width <= 1:
                break

            # Linear interpolation (secant method)
            denominator = vf_hi - vf_lo

            if abs(denominator) > 1e-12:
                n_interpolated = lo + (
                    (target_volume_fraction - vf_lo)
                    * (hi - lo)
                    / denominator
                )

                n_next = int(round(n_interpolated))
            else:
                n_next = (lo + hi) // 2

            # Safeguard: use bisection if interpolation
            # is too close to an interval boundary
            margin = max(1, int(0.05 * width))

            if (
                n_next <= lo + margin
                or n_next >= hi - margin
            ):
                n_next = (lo + hi) // 2

            # No integer point inside the interval
            if n_next <= lo or n_next >= hi:
                break

            print(
                f"\nIteration {iteration}: "
                f"testing n_dendrites={n_next}"
            )

            vf_next = evaluate(n_next)
            error_next = abs(
                vf_next - target_volume_fraction
            )

            # Update best result
            if error_next < abs(
                best_vf - target_volume_fraction
            ):
                best_n = n_next
                best_vf = vf_next

            # Stop when required accuracy is reached
            if error_next <= vf_tolerance:
                print("\nRequired VF tolerance reached.")
                break

            # Update interval
            if vf_next < target_volume_fraction:
                lo = n_next
                vf_lo = vf_next
            else:
                hi = n_next
                vf_hi = vf_next

    # ---------------------------------------------------------
    # Final result
    # ---------------------------------------------------------

    best_error = abs(
        best_vf - target_volume_fraction
    )

    return best_n, best_vf


def generate_fiber_segments(
    centers,
    directions,
    radii,
    lengths,
    bend_step=0.05,
    turn_sigma_deg=12.0,
    max_turn_deg=35.0,
    spline_subdivisions=4,
):
    """
    Generate curved fiber centerlines and discretize them into straight line segments.

    For each fiber, a curved centerline is generated using
    :func:`generate_curved_fiber`. Consecutive points along the resulting
    centerline are then connected to form a piecewise-linear representation
    of the fiber. Each segment is assigned the radius of its parent fiber.

    The function processes fibers independently and concatenates their
    segments into three output arrays. This representation is suitable for
    subsequent distance-field evaluation, geometric masking, and other
    operations involving cylindrical fiber segments.

    Parameters
    ----------
    centers : ndarray, shape (n_fibers, 3)
        Spatial coordinates of the fiber center points. Each center is passed
        to :func:`generate_curved_fiber` as the starting point of the
        corresponding fiber centerline.

    directions : ndarray, shape (n_fibers, 3)
        Initial direction vectors defining the orientations of the fibers.
        Their normalization and interpretation are handled by
        :func:`generate_curved_fiber`.

    radii : array_like, shape (n_fibers,)
        Radii of the individual fibers. The radius of each fiber is assigned
        uniformly to all line segments generated from its centerline.

    lengths : array_like, shape (n_fibers,)
        Total lengths of the individual fibers, passed to
        :func:`generate_curved_fiber`.

    bend_step : float, optional, default=0.05
        Characteristic step size used by :func:`generate_curved_fiber` when
        constructing the initially bent centerline.

    turn_sigma_deg : float, optional, default=12.0
        Standard deviation of the random angular perturbations controlling
        local changes in fiber direction, expressed in degrees.

    max_turn_deg : float, optional, default=35.0
        Maximum allowed angular change per bending step, expressed in degrees.

    spline_subdivisions : int, optional, default=4
        Number of subdivisions used by :func:`generate_curved_fiber` during
        spline-based centerline refinement.

    Returns
    -------
    p0 : ndarray, shape (n_segments, 3), dtype float64
        Starting coordinates of all line segments. Each row corresponds to
        the first point of one segment.

    p1 : ndarray, shape (n_segments, 3), dtype float64
        Ending coordinates of all line segments. Each row corresponds to
        the second point of the corresponding segment in `p0`.

    segment_radii : ndarray, shape (n_segments,), dtype float64
        Radius assigned to each line segment. All segments originating from
        the same fiber have an identical radius.

    Notes
    -----
    Each fiber centerline is represented as a sequence of points

    .. math::

        \\mathbf{C}_i =
        \\left[
            \\mathbf{x}_{i,0},
            \\mathbf{x}_{i,1},
            \\ldots,
            \\mathbf{x}_{i,m_i}
        \\right].

    Consecutive points define the individual line segments:

    .. math::

        \\mathbf{p}_{0,i,j} = \\mathbf{x}_{i,j},
        \\qquad
        \\mathbf{p}_{1,i,j} = \\mathbf{x}_{i,j+1}.

    The radius of every segment belonging to fiber :math:`i` is

    .. math::

        r_{i,j} = r_i.

    The total number of generated segments is therefore

    .. math::

        N_{\\mathrm{segments}} =
        \\sum_{i=1}^{n_{\\mathrm{fibers}}} (m_i - 1),

    where :math:`m_i + 1` is the number of points in the centerline of
    fiber :math:`i`.

    The resulting representation approximates each curved fiber by a
    sequence of straight cylindrical segments. The geometric accuracy of
    this approximation depends on the centerline discretization and spline
    subdivision parameters.

    If no fibers are supplied, the function returns three empty arrays with
    the shapes and data types specified above.

    The function does not perform spatial clipping, fiber-fiber collision
    detection, overlap removal, or boundary correction. It also does not
    validate the consistency of the input array lengths: iteration is
    performed using :func:`zip`, so processing stops when the shortest input
    sequence is exhausted.

    Notes on randomness
    -------------------
    Any stochastic behavior in the generated fiber trajectories is inherited
    from :func:`generate_curved_fiber`. Reproducibility therefore depends on
    the random-number generation mechanism used by that function.
    """

    all_p0 = []
    all_p1 = []
    all_radii = []

    for c, d, r, length in zip(
        centers,
        directions,
        radii,
        lengths
    ):

        centerline = generate_curved_fiber(
            center=c,
            direction=d,
            length=length,
            bend_step=bend_step,
            turn_sigma_deg=turn_sigma_deg,
            max_turn_deg=max_turn_deg,
            spline_subdivisions=spline_subdivisions,
        )

        all_p0.append(centerline[:-1])
        all_p1.append(centerline[1:])

        all_radii.append(
            np.full(
                len(centerline) - 1,
                r,
                dtype=np.float64
            )
        )

    if not all_p0:
        return (
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
            np.empty(0, dtype=np.float64)
        )

    return (
        np.concatenate(all_p0, axis=0),
        np.concatenate(all_p1, axis=0),
        np.concatenate(all_radii)
    )


def calculate_fiber_mask_chunk(
    centroids,
    p0,
    p1,
    segment_radii,
):
    """
    Calculate fiber mask for a given centroid block.

    All fiber segments are processed, regardless of
    their spatial position relative to the block.
    """

    mask = np.zeros(
        len(centroids),
        dtype=bool
    )

    for a, b, r in zip(
        p0,
        p1,
        segment_radii
    ):

        dist = point_segment_distance(
            centroids,
            a,
            b
        )

        mask |= dist <= r

    return mask


def process_fiber_chunk(bounds):
    """
    Process one centroid block.

    bounds = (start, stop)
    """

    start, stop = bounds

    centroids_chunk = _worker_centroids[start:stop]

    mask_chunk = _worker_mask[start:stop]

    for segment, r in zip(
        _worker_segments,
        _worker_radii
    ):

        dist = point_segment_distance(
            centroids_chunk,
            segment[0],
            segment[1]
        )

        mask_chunk |= dist <= r

    return start, stop


def parallel_fiber_mask(
    centroids,
    p0,
    p1,
    segment_radii,
    workers=4,
    chunk_size=100000,
):
    """
    Calculate a Boolean fiber mask using multiprocessing and shared memory.

    The function evaluates the fiber geometry at the supplied mesh centroids
    in parallel. Fiber segments are represented by their starting and ending
    points and associated radii. The input geometry and centroid coordinates
    are copied into shared memory, allowing worker processes to access the
    same data without repeatedly serializing and transferring large NumPy
    arrays.

    The centroid array is divided into consecutive, non-overlapping chunks.
    Each worker processes its assigned chunk using :func:`process_fiber_chunk`
    and writes the resulting Boolean values directly into the corresponding
    region of a shared output array.

    Multiprocessing uses the ``spawn`` start method. Worker initialization
    is performed by :func:`init_fiber_worker`, which establishes access to
    the shared input and output arrays.

    Parameters
    ----------
    centroids : ndarray, shape (n_points, 3)
        Coordinates of the mesh element centroids at which the fiber mask
        is evaluated.

    p0 : ndarray, shape (n_segments, 3)
        Starting coordinates of the fiber line segments.

    p1 : ndarray, shape (n_segments, 3)
        Ending coordinates of the fiber line segments. Each row corresponds
        to the segment defined by the matching row in `p0`.

    segment_radii : ndarray, shape (n_segments,)
        Radii associated with individual fiber segments. Each radius
        corresponds to the segment defined by the matching rows in `p0`
        and `p1`.

    workers : int, optional, default=4
        Maximum number of worker processes used by
        :class:`concurrent.futures.ProcessPoolExecutor`.

    chunk_size : int, optional, default=100000
        Number of centroid points assigned to each processing chunk.
        The final chunk may contain fewer points. This parameter controls
        the granularity of task distribution and is independent of the
        number of worker processes.

    Returns
    -------
    mask : ndarray, shape (n_points,), dtype bool
        Boolean mask containing the fiber-membership result for each
        centroid. The geometric classification criterion is implemented
        by :func:`process_fiber_chunk`.

    Notes
    -----
    The input segment endpoints are combined into a single array:

    .. math::

        \\mathbf{S}_j =
        \\left[
            \\mathbf{p}_{0,j},
            \\mathbf{p}_{1,j}
        \\right],

    with shape :math:`(n_{\\mathrm{segments}}, 2, 3)`.

    The centroid indices are partitioned into half-open intervals:

    .. math::

        [s_k, e_k),

    where each interval contains at most `chunk_size` points. Consequently,
    the processing tasks operate on disjoint portions of the output array.
    Each worker writes only to the region corresponding to its assigned
    interval, avoiding concurrent writes to the same output elements.

    Shared memory is allocated for:

    * centroid coordinates;
    * fiber segment endpoint coordinates;
    * segment radii;
    * the Boolean output mask.

    The output mask is initialized to ``False`` before processing.
    After all worker tasks have completed, the function creates an
    independent copy of the shared output array and returns it.

    All shared-memory objects are closed and unlinked in a ``finally``
    block, including when an exception occurs during worker execution.
    This prevents shared-memory resources from being left allocated
    after the function terminates.

    The function uses ``ProcessPoolExecutor`` with the ``spawn`` start
    method. Therefore, worker initialization and chunk-processing functions
    must be available to spawned processes, typically as module-level
    functions.

    The function does not generate fiber geometry: it operates on
    precomputed segment coordinates and radii. It also does not perform
    mesh modification or export the resulting mask to an external file.

    The computational result is determined by the geometric classification
    implemented in :func:`process_fiber_chunk`; this function is responsible
    for distributing the calculation and managing shared memory.
    """

    n_points = len(centroids)

    segments = np.stack(
        (p0, p1),
        axis=1
    )

    # -----------------------------------------------------
    # Allocate shared memory
    # -----------------------------------------------------

    shm_objects = []

    try:

        def create_shared_array(array):

            shm = shared_memory.SharedMemory(
                create=True,
                size=max(array.nbytes, 1)
            )

            shared_array = np.ndarray(
                array.shape,
                dtype=array.dtype,
                buffer=shm.buf
            )

            shared_array[...] = array

            shm_objects.append(shm)

            return shm

        shm_centroids = create_shared_array(centroids)

        shm_segments = create_shared_array(segments)

        shm_radii = create_shared_array(segment_radii)

        shm_mask = shared_memory.SharedMemory(
            create=True,
            size=max(n_points, 1)
        )

        shm_objects.append(shm_mask)

        shared_mask = np.ndarray(
            (n_points,),
            dtype=np.bool_,
            buffer=shm_mask.buf
        )

        shared_mask[:] = False

        # -------------------------------------------------
        # Create chunks
        # -------------------------------------------------

        chunks = [
            (start, min(start + chunk_size, n_points))
            for start in range(0, n_points, chunk_size)
        ]

        # -------------------------------------------------
        # Run workers
        # -------------------------------------------------

        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=init_fiber_worker,
            initargs=(
                shm_centroids.name,
                centroids.shape,
                shm_segments.name,
                segments.shape,
                shm_radii.name,
                segment_radii.shape,
                shm_mask.name,
                (n_points,),
            )
        ) as executor:

            list(
                executor.map(
                    process_fiber_chunk,
                    chunks
                )
            )

        return shared_mask.copy()

    finally:

        for shm in shm_objects:

            shm.close()
            shm.unlink()

