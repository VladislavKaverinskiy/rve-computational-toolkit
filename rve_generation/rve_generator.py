# -*- coding: utf-8 -*-
import os
import numpy as np

import rve_geometry as geo
from measure_stage import measure_stage


class RVEGenerator:
    """
    Main controller for representative volume element (RVE) generation.

    The class coordinates mesh generation, matrix structure construction,
    feature generation, phase classification, interface smoothing,
    mesh reindexing and LS-DYNA keyword export.

    Geometry-generation algorithms are implemented as independent functions
    in the rve_geometry module.
    """

    # =============================================================
    # INITIALIZATION
    # =============================================================

    def __init__(self, config=None):

        self.config = self._default_config()

        if config is not None:
            self.config.update(config)

        self._validate_config()

        # Geometry and phase data
        self.points = None
        self.hexes = None
        self.centroids = None

        self.solid_mask = None
        self.pore_mask = None
        self.interface_mask = None
        self.sn_mask = None
        self.boundary_mask = None

        self.part_masks = {}

        # Final mesh
        self.result_points = None
        self.result_hexes = {}

        self.element_pids = None

        # Generation metadata
        self.metadata = {}

    # =============================================================
    # DEFAULT CONFIGURATION
    # =============================================================

    @staticmethod
    def _default_config():

        return {

            # -----------------------------------------------------
            # GENERAL GEOMETRY
            # -----------------------------------------------------

            "file_name": "rve",
            "output_dir": "test_output",

            "L": 1.05,
            "cell_size": 0.35,

            "nx": 75,
            "ny": 74,
            "nz": 75,

            "rotation_angles_deg": (0.0, 0.0, 0.0),

            # -----------------------------------------------------
            # MATRIX STRUCTURE
            # -----------------------------------------------------

            "structure_type": "dendritic",
            "use_pores": False,
            "target_porosity": 0.5,

            # -----------------------------------------------------
            # BASE MATRIX PORES
            # -----------------------------------------------------

            "n_pores": 98,
            "pore_radius_mean": 0.0043,
            "pore_radius_cv": 0.56,

            # -----------------------------------------------------
            # DENDRITIC STRUCTURE
            # -----------------------------------------------------

            "dendritic_volume_fraction": 0.25,

            "use_dendrite_boundaries": False,
            "dendrite_boundary_width": 0.015,
            "dendrite_boundary_part_id": 7,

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

            # -----------------------------------------------------
            # FIBERS
            # -----------------------------------------------------

            "n_fibers": 50,
            "fiber_radius_mean": 0.01,
            "fiber_radius_cv": 0.05,

            # -----------------------------------------------------
            # ADDITIONAL FEATURES
            # -----------------------------------------------------

            "features_config": [],

            # -----------------------------------------------------
            # INTERFACE SMOOTHING
            # -----------------------------------------------------

            "use_interface_smoothing": True,

            "smoothing_iterations": 30,
            "smoothing_lambda": 0.6,
            "smoothing_mu": -0.65,

            "smoothing_max_move": 0.50,
            "smoothing_freeze_outer": True,

            "interface_width": 0.05,

            # -----------------------------------------------------
            # MULTIPROCESSING
            # -----------------------------------------------------

            "use_multiprocessing": True,
            "parallel_workers": 4,
            "parallel_chunk_size": 100000,
            "parallel_min_points": 50000,

            # -----------------------------------------------------
            # RANDOM GENERATION
            # -----------------------------------------------------

            "seed": None,
        }

    # =============================================================
    # CONFIGURATION VALIDATION
    # =============================================================

    def _validate_config(self):

        cfg = self.config

        if cfg["L"] <= 0:
            raise ValueError("L must be positive.")

        if min(cfg["nx"], cfg["ny"], cfg["nz"]) < 2:
            raise ValueError("Mesh dimensions must be >= 2.")

        allowed_structures = {
            "dendritic",
            "gyroid",
            "grid",
            "closed_pores",
            "polyhedral_pores",
            "fibers",
            "none",
        }

        if cfg["structure_type"] not in allowed_structures:
            raise ValueError(
                f"Unsupported structure type: {cfg['structure_type']}"
            )

        if cfg["n_pores"] < 0:
            raise ValueError("n_pores cannot be negative.")

        if cfg["n_fibers"] < 0:
            raise ValueError("n_fibers cannot be negative.")

        if cfg["n_dendrites_min"] > cfg["n_dendrites_max"]:
            raise ValueError(
                "n_dendrites_min cannot exceed n_dendrites_max."
            )

        if not isinstance(cfg["features_config"], (list, tuple)):
            raise TypeError("features_config must be a list or tuple.")

    # =============================================================
    # CONFIGURATION ACCESS
    # =============================================================

    def set_parameters(self, **kwargs):
        """
        Update generator parameters.

        Example:
            generator.set_parameters(
                L=2.0,
                structure_type="gyroid",
                use_pores=True
            )
        """

        self.config.update(kwargs)
        self._validate_config()

        return self

    # =============================================================
    # MESH GENERATION
    # =============================================================

    def _generate_mesh(self):

        cfg = self.config

        L = cfg["L"]

        nx = cfg["nx"]
        ny = cfg["ny"]
        nz = cfg["nz"]

        x = np.linspace(0, L, nx)
        y = np.linspace(0, L, ny)
        z = np.linspace(0, L, nz)

        X, Y, Z = np.meshgrid(
            x, y, z,
            indexing="ij"
        )

        self.points = np.column_stack([
            X.ravel(),
            Y.ravel(),
            Z.ravel()
        ])

        self.hexes = geo.voxel_to_hex(nx, ny, nz)

        hex_nodes = self.points[self.hexes]

        self.centroids = hex_nodes.mean(axis=1)

        self.num_hexes = len(self.hexes)

        self.metadata["num_nodes_initial"] = len(self.points)
        self.metadata["num_elements"] = self.num_hexes

        print(
            f"Mesh generated: "
            f"{len(self.points)} nodes, "
            f"{self.num_hexes} elements"
        )

    # =============================================================
    # PHASE MASK INITIALIZATION
    # =============================================================

    def _initialize_masks(self):

        n = self.num_hexes

        self.solid_mask = np.zeros(n, dtype=bool)
        self.pore_mask = np.zeros(n, dtype=bool)
        self.interface_mask = np.zeros(n, dtype=bool)

        self.sn_mask = np.zeros(n, dtype=bool)
        self.boundary_mask = np.zeros(n, dtype=bool)

        self.part_masks = {}

    # =============================================================
    # BASE MATRIX STRUCTURE
    # =============================================================

    def _generate_base_structure(self):

        cfg = self.config

        L = cfg["L"]
        structure_type = cfg["structure_type"]

        self._initialize_masks()

        # ---------------------------------------------------------
        # RANDOM BASE PORE GEOMETRY
        # ---------------------------------------------------------

        n_pores = cfg["n_pores"]

        pore_radii = geo.lognormal_from_mean_std(
            cfg["pore_radius_mean"],
            cfg["pore_radius_cv"],
            n_pores
        )

        pore_centers = np.random.rand(
            n_pores, 3
        ) * L

        # ---------------------------------------------------------
        # COORDINATE TRANSFORMATION
        # ---------------------------------------------------------

        angles = np.deg2rad(
            cfg["rotation_angles_deg"]
        )

        R = geo.rotation_matrix(*angles)

        pts_r = self.points @ R

        scale = 2.0 * np.pi / cfg["cell_size"]

        # ---------------------------------------------------------
        # DENDRITIC STRUCTURE
        # ---------------------------------------------------------

        if structure_type == "dendritic":

            self._generate_dendritic_structure()

        # ---------------------------------------------------------
        # CONTINUOUS MATRIX STRUCTURES
        # ---------------------------------------------------------

        elif cfg["use_pores"] and structure_type != "none":

            if structure_type in {
                "gyroid",
                "grid",
                "fibers",
                "closed_pores"
            }:

                self._generate_continuous_structure(
                    structure_type,
                    pts_r,
                    scale,
                    pore_centers,
                    pore_radii
                )

            elif structure_type == "polyhedral_pores":

                print("Generating polyhedral matrix pores...")

                self.pore_mask = geo.random_polyhedra_hexes(
                    self.centroids,
                    pore_centers,
                    pore_radii
                )

                self.solid_mask = ~self.pore_mask

            else:

                raise ValueError(
                    f"Unknown structure type: {structure_type}"
                )

        # ---------------------------------------------------------
        # SOLID MATRIX
        # ---------------------------------------------------------

        else:

            print(
                "Matrix porosity is DISABLED. "
                "Generating solid matrix..."
            )

            self.solid_mask[:] = True

        self.metadata["matrix_structure"] = structure_type

    # =============================================================
    # DENDRITIC STRUCTURE
    # =============================================================

    def _generate_dendritic_structure(self):

        cfg = self.config

        print("Generating dendritic Al-Sn structure...")

        best_n, best_vf = geo.find_best_n_dendrites(
            points=self.centroids,
            L=cfg["L"],
            target_volume_fraction=cfg["dendritic_volume_fraction"],
            dendrite_length_mean=cfg["dendrite_length_mean"],
            dendrite_length_cv=cfg["dendrite_length_cv"],
            dendrite_radius_mean=cfg["dendrite_radius_mean"],
            dendrite_radius_cv=cfg["dendrite_radius_cv"],
            n_primary=cfg["dendrite_n_primary"],
            n_secondary=cfg["dendrite_n_secondary"],
            secondary_length_fraction=cfg["dendrite_secondary_length_fraction"],
            branch_angle_deg=cfg["dendrite_branch_angle_deg"],
            radius_decay=cfg["dendrite_radius_decay"],
            n_min=cfg["n_dendrites_min"],
            n_max=cfg["n_dendrites_max"],
            vf_tolerance=cfg["conv_tolerance"],

            use_multiprocessing=cfg["use_multiprocessing"],
            parallel_workers=cfg["parallel_workers"],
            parallel_chunk_size=cfg["parallel_chunk_size"],
            parallel_min_points=cfg["parallel_min_points"],
        )

        # ---------------------------------------------------------
        # FINAL DENDRITIC GEOMETRY
        # ---------------------------------------------------------

        F, surface_distance = geo.dendritic_structure(
            points=self.centroids,
            L=cfg["L"],
            n_dendrites=best_n,
            dendrite_length_mean=cfg["dendrite_length_mean"],
            dendrite_length_cv=cfg["dendrite_length_cv"],
            dendrite_radius_mean=cfg["dendrite_radius_mean"],
            dendrite_radius_cv=cfg["dendrite_radius_cv"],
            n_primary=cfg["dendrite_n_primary"],
            n_secondary=cfg["dendrite_n_secondary"],
            secondary_length_fraction=cfg["dendrite_secondary_length_fraction"],
            branch_angle_deg=cfg["dendrite_branch_angle_deg"],
            radius_decay=cfg["dendrite_radius_decay"],
            return_surface_distance=True,

            use_multiprocessing=cfg["use_multiprocessing"],
            parallel_workers=cfg["parallel_workers"],
            parallel_chunk_size=cfg["parallel_chunk_size"],
            parallel_min_points=cfg["parallel_min_points"],
        )

        dendrite_mask = surface_distance <= 0.0

        # ---------------------------------------------------------
        # DENDRITE BOUNDARY PHASE
        # ---------------------------------------------------------

        if cfg["use_dendrite_boundaries"]:

            self.boundary_mask = (
                dendrite_mask
                &
                (
                    surface_distance
                    >= -cfg["dendrite_boundary_width"]
                )
            )

            self.solid_mask = (
                dendrite_mask
                & ~self.boundary_mask
            )

        else:

            self.solid_mask = dendrite_mask.copy()

        # ---------------------------------------------------------
        # INTERDENDRITIC Sn
        # ---------------------------------------------------------

        self.sn_mask = ~dendrite_mask

        # No conventional matrix pores or interface phase
        self.pore_mask[:] = False
        self.interface_mask[:] = False

        # ---------------------------------------------------------
        # VOLUME FRACTIONS
        # ---------------------------------------------------------

        al_vf = np.mean(self.solid_mask)
        boundary_vf = np.mean(self.boundary_mask)
        sn_vf = np.mean(self.sn_mask)

        dendrite_vf = al_vf + boundary_vf

        self.metadata.update({

            "n_dendrites": best_n,
            "estimated_dendrite_vf": best_vf,

            "al_vf": al_vf,
            "boundary_vf": boundary_vf,
            "sn_vf": sn_vf,
            "dendrite_vf": dendrite_vf,

        })

        print(f"Total dendrite VF = {dendrite_vf:.4f}")
        print(f"Sn VF = {sn_vf:.4f}")

        print(
            f"Dendritic structure: "
            f"Al VF = {al_vf:.4f}, "
            f"Boundary VF = {boundary_vf:.4f}, "
            f"Sn VF = {sn_vf:.4f}, "
            f"n_dendrites = {best_n}"
        )

        self._validate_phase_partition()

    # =============================================================
    # CONTINUOUS STRUCTURES
    # =============================================================

    def _generate_continuous_structure(
        self,
        structure_type,
        pts_r,
        scale,
        pore_centers,
        pore_radii
    ):

        cfg = self.config

        # ---------------------------------------------------------
        # FIELD GENERATION
        # ---------------------------------------------------------

        if structure_type == "gyroid":

            F = geo.gyroid(
                scale * pts_r[:, 0],
                scale * pts_r[:, 1],
                scale * pts_r[:, 2]
            )

        elif structure_type == "grid":

            F = geo.orthogonal_grid(
                scale * pts_r[:, 0],
                scale * pts_r[:, 1],
                scale * pts_r[:, 2]
            )

        elif structure_type == "fibers":

            n = cfg["n_fibers"]

            fiber_radii = geo.lognormal_from_mean_std(
                cfg["fiber_radius_mean"],
                cfg["fiber_radius_cv"],
                n
            )

            fiber_points = np.random.rand(n, 3) * cfg["L"]

            fiber_dirs = np.random.randn(n, 3)

            fiber_dirs /= (
                np.linalg.norm(
                    fiber_dirs,
                    axis=1
                )[:, None] + 1e-12
            )

            F = geo.fiber_structure(
                self.points,
                fiber_points,
                fiber_dirs,
                fiber_radii
            )

        elif structure_type == "closed_pores":

            F = geo.closed_pores(
                self.points,
                pore_centers,
                pore_radii
            )

            F = np.nan_to_num(
                F,
                nan=0.0,
                posinf=0.0,
                neginf=0.0
            )

        else:

            raise ValueError(
                f"Unsupported continuous structure: {structure_type}"
            )

        # ---------------------------------------------------------
        # FIELD NORMALIZATION
        # ---------------------------------------------------------

        F = (
            F - np.mean(F)
        ) / (
            np.std(F) + 1e-12
        )

        # ---------------------------------------------------------
        # POROSITY THRESHOLD
        # ---------------------------------------------------------

        thresholds = np.linspace(
            F.min(),
            F.max(),
            300
        )

        best_t = 0.0
        best_err = np.inf

        for t in thresholds:

            por = 1.0 - np.mean(F > t)

            err = abs(
                por - cfg["target_porosity"]
            )

            if err < best_err:

                best_t = t
                best_err = err

        threshold = best_t

        # ---------------------------------------------------------
        # SMOOTH INTERFACE FIELD
        # ---------------------------------------------------------

        epsilon = (
            cfg["interface_width"]
            * (F.max() - F.min())
        )

        raw = F - threshold

        field_scale = (
            np.percentile(np.abs(raw), 90)
            + 1e-12
        )

        w = 1.0 / (
            1.0 + np.exp(
                -(raw / field_scale) / epsilon
            )
        )

        w_hex = w[self.hexes].mean(axis=1)

        # ---------------------------------------------------------
        # PHASE CLASSIFICATION
        # ---------------------------------------------------------

        if structure_type == "fibers":

            center = np.mean(w_hex)
            margin = 0.1 * np.std(w_hex)

            self.solid_mask = (
                w_hex > center + margin
            )

            self.pore_mask = (
                w_hex < center - margin
            )

        else:

            self.solid_mask = w_hex > 0.55
            self.pore_mask = w_hex < 0.45

        self.interface_mask = ~(
            self.solid_mask | self.pore_mask
        )

        self.metadata["threshold"] = threshold
        self.metadata["threshold_error"] = best_err

    # =============================================================
    # ADDITIONAL FEATURES
    # =============================================================

    def _generate_features(self):

        cfg = self.config

        features = cfg["features_config"]

        if not features:
            return

        print("Processing additional features...")

        occupied_feature_mask = np.zeros(
            self.num_hexes,
            dtype=bool
        )

        for feat in features:

            count = feat.get("count", 0)

            if count <= 0:
                continue

            print(
                f"Generating feature: "
                f"{feat['name']} "
                f"(Count: {count})..."
            )

            radii = geo.lognormal_from_mean_std(
                feat["radius_mean"],
                feat["radius_cv"],
                count
            )

            centers = np.random.rand(
                count, 3
            ) * cfg["L"]

            shape = feat["shape"]

            # -----------------------------------------------------
            # POLYHEDRA
            # -----------------------------------------------------

            if shape == "polyhedra":

                mask = geo.random_polyhedra_hexes(
                    self.centroids,
                    centers,
                    radii
                )

            # -----------------------------------------------------
            # FLAKES
            # -----------------------------------------------------

            elif shape == "flake":

                aspect_ratio = feat.get(
                    "aspect_ratio_range",
                    (3, 10)
                )

                mask = geo.random_flake_hexes(
                    self.centroids,
                    centers,
                    radii,
                    aspect_ratio_range=aspect_ratio
                )

            # -----------------------------------------------------
            # FIBERS
            # -----------------------------------------------------

            elif shape == "fiber":

                lengths = geo.lognormal_from_mean_std(
                    feat["length_mean"],
                    feat["length_cv"],
                    count
                )

                directions = np.random.randn(
                    count, 3
                )

                directions /= (
                    np.linalg.norm(
                        directions,
                        axis=1
                    )[:, None] + 1e-12
                )

                mask = geo.random_fiber_hexes(

                    self.centroids,
                    centers,
                    directions,
                    radii,
                    lengths,

                    bend_step=feat.get("bend_step", 0.05),
                    turn_sigma_deg=feat.get("turn_sigma_deg", 12.0),
                    max_turn_deg=feat.get("max_turn_deg", 35.0),
                    spline_subdivisions=feat.get("spline_subdivisions", 4),

                    use_multiprocessing=cfg["use_multiprocessing"],
                    parallel_workers=cfg["parallel_workers"],
                    parallel_chunk_size=cfg["parallel_chunk_size"],
                    parallel_min_points=cfg["parallel_min_points"],
                )

            else:

                raise ValueError(
                    f"Unsupported feature shape: {shape}"
                )

            # -----------------------------------------------------
            # OVERLAP CONTROL
            # -----------------------------------------------------

            mask = mask.copy()

            mask &= ~occupied_feature_mask
            mask &= ~self.pore_mask

            # -----------------------------------------------------
            # DISCRETE PORES
            # -----------------------------------------------------

            if feat["is_pore"]:

                self.pore_mask[mask] = True
                self.solid_mask[mask] = False
                self.interface_mask[mask] = False
                self.boundary_mask[mask] = False

                # A pore must replace the interdendritic phase too.
                self.sn_mask[mask] = False

            # -----------------------------------------------------
            # SOLID INCLUSIONS
            # -----------------------------------------------------

            else:

                self.solid_mask[mask] = False
                self.sn_mask[mask] = False
                self.pore_mask[mask] = False
                self.interface_mask[mask] = False
                self.boundary_mask[mask] = False

                pid = feat["part_id"]

                if pid not in self.part_masks:

                    self.part_masks[pid] = np.zeros(
                        self.num_hexes,
                        dtype=bool
                    )

                self.part_masks[pid] |= mask

            occupied_feature_mask |= mask

        self._validate_phase_partition()

    # =============================================================
    # PHASE PARTITION VALIDATION
    # =============================================================

    def _validate_phase_partition(self):

        masks = [

            self.solid_mask,
            self.pore_mask,
            self.interface_mask,
            self.sn_mask,
            self.boundary_mask,

        ]

        names = [
            "solid",
            "pore",
            "interface",
            "Sn",
            "boundary",
        ]

        for i in range(len(masks)):

            for j in range(i + 1, len(masks)):

                overlap = np.count_nonzero(
                    masks[i] & masks[j]
                )

                if overlap > 0:

                    raise ValueError(
                        f"Overlapping phases: "
                        f"{names[i]} and {names[j]}, "
                        f"elements = {overlap}"
                    )

        assigned = np.zeros(
            self.num_hexes,
            dtype=bool
        )

        for mask in masks:
            assigned |= mask

        if not np.all(assigned):

            missing = np.count_nonzero(~assigned)

            raise ValueError(
                f"Unclassified elements: {missing}"
            )

    # =============================================================
    # ELEMENT PID ASSIGNMENT
    # =============================================================

    def _build_element_pids(self):

        cfg = self.config

        pids = np.zeros(
            self.num_hexes,
            dtype=np.int32
        )

        pids[self.solid_mask] = 1
        pids[self.pore_mask] = 2
        pids[self.interface_mask] = 3

        if cfg["structure_type"] == "dendritic":

            pids[self.sn_mask] = 6

        if cfg["structure_type"] == "dendritic":

            if cfg["use_dendrite_boundaries"]:

                pids[self.boundary_mask] = (
                    cfg["dendrite_boundary_part_id"]
                )

        for feat in cfg["features_config"]:

            pid = feat.get("part_id")

            if pid is not None and pid in self.part_masks:

                pids[self.part_masks[pid]] = pid

        if np.any(pids == 0):

            raise ValueError(
                f"Unassigned elements: "
                f"{np.sum(pids == 0)}"
            )

        self.element_pids = pids

    # =============================================================
    # INTERFACE SMOOTHING
    # =============================================================

    def _smooth_interfaces(self):

        cfg = self.config

        self._build_element_pids()

        if not cfg["use_interface_smoothing"]:
            return

        print("Smoothing material interfaces...")

        self.points = geo.smooth_interface_mesh(

            points=self.points,
            hexes=self.hexes,
            element_pids=self.element_pids,

            iterations=cfg["smoothing_iterations"],
            lam=cfg["smoothing_lambda"],
            mu=cfg["smoothing_mu"],

            max_move_fraction=cfg["smoothing_max_move"],

            freeze_outer_boundary=
                cfg["smoothing_freeze_outer"],
        )

    # =============================================================
    # MESH REINDEXING
    # =============================================================

    @staticmethod
    def _remap_hexes(hex_array, node_map):

        if len(hex_array) == 0:

            return np.empty(
                (0, 8),
                dtype=int
            )

        return np.array(
            [
                [node_map[n] for n in hex_element]
                for hex_element in hex_array
            ],
            dtype=int
        )

    def _reindex_mesh(self):

        hexes = self.hexes

        solid_hexes = hexes[self.solid_mask]
        pore_hexes = hexes[self.pore_mask]
        interface_hexes = hexes[self.interface_mask]

        boundary_hexes = hexes[self.boundary_mask]
        sn_hexes = hexes[self.sn_mask]

        feature_hexes = {

            pid: hexes[mask]

            for pid, mask in self.part_masks.items()

        }

        # ---------------------------------------------------------
        # COLLECT USED NODES
        # ---------------------------------------------------------

        all_arrays = [

            solid_hexes.reshape(-1),
            pore_hexes.reshape(-1),
            interface_hexes.reshape(-1),
            boundary_hexes.reshape(-1),
            sn_hexes.reshape(-1),

        ]

        for p_hexes in feature_hexes.values():

            if len(p_hexes) > 0:

                all_arrays.append(
                    p_hexes.reshape(-1)
                )

        all_hex_nodes = np.concatenate(all_arrays)

        used_nodes = np.unique(
            all_hex_nodes.astype(np.int64)
        )

        # ---------------------------------------------------------
        # NODE MAPPING
        # ---------------------------------------------------------

        node_map = {

            old: new + 1

            for new, old in enumerate(used_nodes)

        }

        self.result_points = self.points[used_nodes]

        # ---------------------------------------------------------
        # ELEMENT CONNECTIVITY REMAPPING
        # ---------------------------------------------------------

        self.result_hexes = {

            "solid": self._remap_hexes(
                solid_hexes, node_map
            ),

            "pore": self._remap_hexes(
                pore_hexes, node_map
            ),

            "interface": self._remap_hexes(
                interface_hexes, node_map
            ),

            "boundary": self._remap_hexes(
                boundary_hexes, node_map
            ),

            "sn": self._remap_hexes(
                sn_hexes, node_map
            ),

        }

        self.result_hexes["features"] = {

            pid: self._remap_hexes(
                p_hexes, node_map
            )

            for pid, p_hexes in feature_hexes.items()

        }

        # ---------------------------------------------------------
        # DENDRITE BOUNDARY PID
        # ---------------------------------------------------------

        if len(boundary_hexes) > 0:

            pid = self.config["dendrite_boundary_part_id"]

            self.result_hexes["features"][pid] = (
                self.result_hexes["boundary"]
            )

        self.metadata["num_nodes_final"] = len(
            self.result_points
        )

        self.metadata["num_elements_final"] = sum(

            len(arr)

            for key, arr in self.result_hexes.items()

            if key != "features"

        ) + sum(

            len(arr)

            for arr in self.result_hexes["features"].values()

        )

    # =============================================================
    # MAIN GENERATION PIPELINE
    # =============================================================

    def generate(self):

        print("\n===================================")
        print("RVE GENERATION")
        print("===================================\n")

        with measure_stage("Geometry generation"):

            self._generate_mesh()

            self._generate_base_structure()

            self._generate_features()

        with measure_stage("Interface smoothing"):

            self._smooth_interfaces()

        with measure_stage("Mesh reindexing"):

            self._reindex_mesh()

        print("\n===================================")
        print("RVE GENERATION COMPLETED")
        print("===================================\n")

        return self

    # =============================================================
    # LS-DYNA EXPORT
    # =============================================================

    def export_k(self, filename=None):

        if self.result_points is None:

            raise RuntimeError(
                "Generate the RVE before exporting."
            )

        cfg = self.config

        if filename is None:

            os.makedirs(
                cfg["output_dir"],
                exist_ok=True
            )

            filename = os.path.join(
                cfg["output_dir"],
                f"{cfg['file_name']}.k"
            )

        h = self.result_hexes

        print(f"Exporting LS-DYNA model: {filename}")

        with measure_stage("Keyword export"):

            geo.write_k(

                filename,

                self.result_points,

                h["solid"],
                h["pore"],
                h["interface"],

                h["features"],

                sn_hexes=h["sn"],

            )

        print("LS-DYNA export completed.")

        return filename

    # =============================================================
    # COMPLETE WORKFLOW
    # =============================================================

    def run(self, filename=None):

        self.generate()

        return self.export_k(filename)
