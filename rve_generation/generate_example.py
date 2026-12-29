from rve_generator import *

if __name__ == "__main__":
    # =========================================================
    # PARAMETERS (ENGINEERING CONTROL)
    # =========================================================
    file_name = "dendritic_none_75_p4_100"
    # random.seed(43)
    # np.random.seed(42)
    L = 1.05
    cell_size = 0.35

    nx, ny, nz = 75, 74, 75

    # =========================================================
    # INTERFACE SMOOTHING PARAMETERS
    # =========================================================

    use_interface_smoothing = True

    smoothing_iterations = 30
    smoothing_lambda = 0.6
    smoothing_mu = -0.65

    smoothing_max_move = 0.50
    smoothing_freeze_outer = True

    # Флаг включения пористости матрицы
    use_pores = False  # Поставьте False, чтобы полностью отключить поры в матрице
    target_porosity = 0.5

    # --- ТИП БАЗОВОЙ СТРУКТУРЫ МАТРИЦЫ ---
    structure_type = "dendritic"

    # Допустимые варианты:
    # "dendritic"
    # "gyroid"           - поверхностные поры TPMS Гироид
    # "grid"             - ортогональная сетка
    # "closed_pores"     - сферические закрытые поры
    # "polyhedral_pores" - ПОЛИЭДРИЧЕСКИЕ ПОРЫ в матрице (аналог включений)
    # "fibers"           - волокнистая структура
    # "none"             - сплошной материал матрицы (без пор)

    scale = 2 * np.pi / cell_size

    # =========================================================
    # PARAMETERS FOR BASE MATRIX PORES
    # =========================================================
    # Параметры для closed_pores / polyhedral_pores в матрице
    n_pores = 98
    pore_radius_mean = 0.0043
    pore_radius_cv = 0.56

    pore_radii = lognormal_from_mean_std(
        pore_radius_mean, pore_radius_cv, n_pores
    )
    pore_centers = np.random.rand(n_pores, 3) * L

    # =========================================================
    # PARAMETERS FOR DENDRITIC STRUCTURE
    # =========================================================

    dendritic_volume_fraction = 0.25

    # n_dendrites = 25

    # Граничная фаза вокруг дендритных ветвей
    use_dendrite_boundaries = False

    dendrite_boundary_width = 0.015

    dendrite_boundary_part_id = 7

    n_dendrites_min = 100
    n_dendrites_max = 1000

    dendrite_length_mean = 0.4
    dendrite_length_cv = 0.10

    dendrite_radius_mean = 0.02
    dendrite_radius_cv = 0.15

    dendrite_n_primary = 5
    dendrite_n_secondary = 5

    dendrite_secondary_length_fraction = 0.25

    dendrite_branch_angle_deg = 45.0

    dendrite_radius_decay = 0.50

    conv_tolerance = 0.005

    # Параметры для волокон (fibers)
    n_fibers = 50
    fiber_radius_mean = 0.01
    fiber_radius_cv = 0.05
    fiber_radii = lognormal_from_mean_std(
        fiber_radius_mean, fiber_radius_cv, n_fibers
    )
    fiber_points = np.random.rand(n_fibers, 3) * L
    fiber_dirs = np.random.randn(n_fibers, 3)
    fiber_dirs /= np.linalg.norm(fiber_dirs, axis=1)[:, None]

    # =========================================================
    # MULTI-FEATURE CONFIGURATION (ДОПОЛНИТЕЛЬНЫЕ ФАЗЫ И ПОРИСТОСТИ)
    # =========================================================
    # Позволяет накладывать группы включений или пор разного формфактора
    # с разным part_id и материалами.
    features_config = [

    ]

    # --- Полиэдрические поры (Дополнительные мелкие поры другого размера) ---
    # --- Чешуйки / Пластинки ---
    '''
        {
            "name": "SiC Fibers",
            "shape": "fiber",
            "is_pore": False,

            "count": 100,

            "radius_mean": 0.02,
            "radius_cv": 0.01,

            "length_mean": 2.0,
            "length_cv": 0.15,

            "part_id": 2,
        }    

        {
            "name": "SiC Fibers",
            "shape": "fiber",
            "is_pore": False,

            "count": 20,

            "radius_mean": 0.025,
            "radius_cv": 0.01,

            "length_mean": 2.0,
            "length_cv": 0.15,

            # Параметры извилистости
            "bend_step": 0.04,
            "turn_sigma_deg": 20.0,
            "max_turn_deg": 70.0,
            "spline_subdivisions": 4,

            "part_id": 4,
        }


        {
            "name": "Polyhedral Inclusions - Si",
            "shape": "polyhedra",
            "is_pore": False,
            "count": 2000,
            "radius_mean": 0.01,
            "radius_cv": 0.25,
            "part_id": 2,
        },
        {
            "name": "Flakes - Si",
            "shape": "flake",
            "is_pore": False,
            "count": 120,
            "radius_mean": 0.085,
            "radius_cv": 0.1,
            "aspect_ratio_range": (12, 16),
            "part_id": 5,
        }




        {
            "name": "Polyhedral Inclusions - Si",
            "shape": "polyhedra",
            "is_pore": False,
            "count": 1000,
            "radius_mean": 0.01,
            "radius_cv": 0.25,
            "part_id": 2,
        },
        {
            "name": "Polyhedral Inclusions - 2",
            "shape": "polyhedra",
            "is_pore": False,
            "count": 100,
            "radius_mean": 0.03,
            "radius_cv": 0.05,
            "part_id": 3,
        },
        {
            "name": "SiC Fibers",
            "shape": "fiber",
            "is_pore": False,

            "count": 20,

            "radius_mean": 0.025,
            "radius_cv": 0.01,

            "length_mean": 2.0,
            "length_cv": 0.15,

            "part_id": 4,
        }


    '''
    with measure_stage("Geometry generation"):
        # Матрица поворота
        R = rotation_matrix(np.deg2rad(0), np.deg2rad(0), np.deg2rad(0))
        R_inv = R.T
        interface_width = 0.05

        out_k = os.path.join("test_output", f"{file_name}.k")

        # =========================================================
        # GRID GENERATION
        # =========================================================
        x = np.linspace(0, L, nx)
        y = np.linspace(0, L, ny)
        z = np.linspace(0, L, nz)

        X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
        points = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])

        hexes = voxel_to_hex(nx, ny, nz)
        hex_nodes = points[hexes]
        centroids = hex_nodes.mean(axis=1)

        num_hexes = len(hexes)

        sn_mask = np.zeros(
            num_hexes,
            dtype=bool
        )

        sn_hexes = np.empty(
            (0, 8),
            dtype=int
        )

        # =========================================================
        # MATRIX STRUCTURE EVALUATION
        # =========================================================
        pts_r = points @ R_inv.T

        if structure_type == "dendritic":

            # -----------------------------------------------
            # DENDRITIC Al + INTERDENDRITIC Sn
            # -----------------------------------------------

            print(
                "Generating dendritic Al-Sn structure..."
            )

            best_n_dendrites, best_vf = find_best_n_dendrites(
                points=centroids,
                L=L,
                target_volume_fraction=dendritic_volume_fraction,

                dendrite_length_mean=dendrite_length_mean,
                dendrite_length_cv=dendrite_length_cv,

                dendrite_radius_mean=dendrite_radius_mean,
                dendrite_radius_cv=dendrite_radius_cv,

                n_primary=dendrite_n_primary,
                n_secondary=dendrite_n_secondary,

                secondary_length_fraction=
                dendrite_secondary_length_fraction,

                branch_angle_deg=
                dendrite_branch_angle_deg,

                radius_decay=
                dendrite_radius_decay,

                n_min=n_dendrites_min,
                n_max=n_dendrites_max,

                vf_tolerance=conv_tolerance
            )

            # Генерируем финальную структуру с найденным количеством

            F, surface_distance = dendritic_structure(
                points=centroids,
                L=L,
                n_dendrites=best_n_dendrites,

                dendrite_length_mean=dendrite_length_mean,
                dendrite_length_cv=dendrite_length_cv,

                dendrite_radius_mean=dendrite_radius_mean,
                dendrite_radius_cv=dendrite_radius_cv,

                n_primary=dendrite_n_primary,
                n_secondary=dendrite_n_secondary,

                secondary_length_fraction=
                dendrite_secondary_length_fraction,

                branch_angle_deg=
                dendrite_branch_angle_deg,

                radius_decay=
                dendrite_radius_decay,

                return_surface_distance=True,
            )

            # -----------------------------------------------------
            # CLASSIFY DENDRITIC PHASES
            # -----------------------------------------------------

            # Полный исходный дендритный каркас
            dendrite_mask = surface_distance <= 0.0

            if use_dendrite_boundaries:
                # Граничная фаза вырезается ИЗ дендритов:
                # от поверхности внутрь на заданную толщину
                boundary_mask = (
                        dendrite_mask
                        & (
                                surface_distance
                                >= -dendrite_boundary_width
                        )
                )

                # Алюминиевая сердцевина — остаток дендритов
                solid_mask = (
                        dendrite_mask
                        & ~boundary_mask
                )
            else:
                boundary_mask = np.zeros(
                    num_hexes,
                    dtype=bool
                )

                solid_mask = dendrite_mask.copy()

            # Sn — всё пространство вне исходного дендритного каркаса
            sn_mask = ~dendrite_mask

            # Для дендритного режима обычные поры
            # и прежняя интерфейсная фаза отсутствуют
            pore_mask = np.zeros(
                num_hexes,
                dtype=bool
            )

            interface_mask = np.zeros(
                num_hexes,
                dtype=bool
            )

            al_vf = np.mean(solid_mask)
            boundary_vf = np.mean(boundary_mask)
            sn_vf = np.mean(sn_mask)

            dendrite_vf = al_vf + boundary_vf

            print(f"Total dendrite VF = {dendrite_vf:.4f}")
            print(f"Sn VF       = {sn_vf:.4f}")

            print(
                f"Dendritic structure: "
                f"Al VF = {al_vf:.4f}, "
                f"Boundary VF = {boundary_vf:.4f}, "
                f"Sn VF = {sn_vf:.4f}, "
                f"n_dendrites = {best_n_dendrites}, "
                f"boundary width = "
                f"{dendrite_boundary_width:.5f}"
            )

            assert not np.any(solid_mask & boundary_mask)
            assert not np.any(solid_mask & sn_mask)
            assert not np.any(boundary_mask & sn_mask)

            assert np.all(
                solid_mask | boundary_mask | sn_mask
            )

        elif use_pores and structure_type != "none":

            # 1. Если используются непрерывные поля TPMS или волокна
            if structure_type in ["gyroid", "grid", "fibers", "closed_pores"]:
                if structure_type == "gyroid":
                    F = gyroid(scale * pts_r[:, 0], scale * pts_r[:, 1], scale * pts_r[:, 2])
                elif structure_type == "grid":
                    F = orthogonal_grid(scale * pts_r[:, 0], scale * pts_r[:, 1], scale * pts_r[:, 2])
                elif structure_type == "fibers":
                    F = fiber_structure(points, fiber_points, fiber_dirs, fiber_radii)
                elif structure_type == "closed_pores":
                    F = closed_pores(points, pore_centers, pore_radii)
                    F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0)

                F = (F - np.mean(F)) / (np.std(F) + 1e-12)

                # Подбор порога
                thresholds = np.linspace(F.min(), F.max(), 300)
                best_t, best_err = 0, 1e9
                for t in thresholds:
                    por = 1 - np.mean(F > t)
                    err = abs(por - target_porosity)
                    if err < best_err:
                        best_t = t
                        best_err = err

                threshold = best_t

                # Smooth Interface
                epsilon = interface_width * (F.max() - F.min())
                raw = F - threshold
                field_scale = np.percentile(np.abs(raw), 90) + 1e-12
                w = 1.0 / (1.0 + np.exp(-(raw / field_scale) / epsilon))
                w_hex = w[hexes].mean(axis=1)

                if structure_type == "fibers":
                    center = np.mean(w_hex)
                    margin = 0.1 * np.std(w_hex)
                    solid_mask = w_hex > (center + margin)
                    pore_mask = w_hex < (center - margin)
                    print(pore_mask)
                else:
                    solid_mask = w_hex > 0.55
                    pore_mask = w_hex < 0.45

                interface_mask = ~(solid_mask | pore_mask)

            # 2. ПОЛИЭДРИЧЕСКИЕ ПОРЫ (Геометрическая генерация как тип матрицы)
            elif structure_type == "polyhedral_pores":
                print("Generating polyhedral matrix pores...")
                pore_mask = random_polyhedra_hexes(centroids, pore_centers, pore_radii)
                solid_mask = ~pore_mask
                interface_mask = np.zeros(num_hexes, dtype=bool)

            else:
                raise ValueError(f"Unknown structure_type: {structure_type}")

        else:
            # Если поры отключены или structure_type == "none"
            print("Matrix porosity is DISABLED. Generating solid matrix...")
            solid_mask = np.ones(num_hexes, dtype=bool)
            pore_mask = np.zeros(num_hexes, dtype=bool)
            interface_mask = np.zeros(num_hexes, dtype=bool)

        # =========================================================
        # PROCESS MULTI-FEATURE INCLUSIONS AND DISCRETE PORES
        # =========================================================
        part_masks = {}

        occupied_feature_mask = np.zeros(
            num_hexes,
            dtype=bool
        )

        boundary_mask = (
            boundary_mask
            if structure_type == "dendritic"
               and use_dendrite_boundaries
            else np.zeros(num_hexes, dtype=bool)
        )

        for feat in features_config:
            print(feat)
            count = feat.get("count", 0)
            if count <= 0:
                continue

            print(f"Generating feature: {feat['name']} (Count: {count})...")

            radii = lognormal_from_mean_std(
                feat["radius_mean"], feat["radius_cv"], count
            )
            centers = np.random.rand(count, 3) * L

            shape = feat["shape"]
            if shape == "polyhedra":
                mask = random_polyhedra_hexes(centroids, centers, radii)
            elif shape == "flake":
                aspect_ratio = feat.get("aspect_ratio_range", (3, 10))
                mask = random_flake_hexes(
                    centroids, centers, radii, aspect_ratio_range=aspect_ratio
                )
            elif shape == "fiber":

                lengths = lognormal_from_mean_std(
                    feat["length_mean"],
                    feat["length_cv"],
                    count
                )

                directions = np.random.randn(
                    count,
                    3
                )

                directions /= (
                        np.linalg.norm(
                            directions,
                            axis=1
                        )[:, None]
                        + 1e-12
                )

                mask = random_fiber_hexes(
                    centroids,
                    centers,
                    directions,
                    radii,
                    lengths,

                    bend_step=feat.get("bend_step", 0.05),
                    turn_sigma_deg=feat.get("turn_sigma_deg", 12.0),
                    max_turn_deg=feat.get("max_turn_deg", 35.0),
                    spline_subdivisions=feat.get("spline_subdivisions", 4),

                    use_multiprocessing=use_multiprocessing,
                    parallel_workers=parallel_workers,
                    parallel_chunk_size=parallel_chunk_size,
                    parallel_min_points=parallel_min_points,
                )
            else:
                raise ValueError(f"Unsupported shape type: {shape}")
            # Не допускаем перекрытия разных features
            mask &= ~occupied_feature_mask
            mask &= ~pore_mask

            if feat["is_pore"]:
                # Добавляем в общую маску пор
                pore_mask[mask] = True
                solid_mask[mask] = False
                interface_mask[mask] = False
                boundary_mask[mask] = False
            else:
                # Вырезаем из матрицы и классифицируем под соответствующий part_id
                solid_mask[mask] = False
                sn_mask[mask] = False
                pore_mask[mask] = False
                interface_mask[mask] = False
                boundary_mask[mask] = False

                pid = feat["part_id"]
                if pid not in part_masks:
                    part_masks[pid] = np.zeros(num_hexes, dtype=bool)
                part_masks[pid] |= mask

            # После любой feature резервируем занятое пространство
            occupied_feature_mask |= mask

        # Проверка взаимной исключительности основных фаз
        base_masks = [
            solid_mask,
            pore_mask,
            interface_mask,
            sn_mask,
            boundary_mask,
        ]

        for i in range(len(base_masks)):
            for j in range(i + 1, len(base_masks)):
                overlap = np.count_nonzero(
                    base_masks[i] & base_masks[j]
                )

                if overlap > 0:
                    raise ValueError(
                        f"Overlapping phase masks: "
                        f"{i} and {j}, elements = {overlap}"
                    )
    with measure_stage("Interface smoothing"):
        # =========================================================
        # BUILD ELEMENT PID ARRAY FOR INTERFACE SMOOTHING
        # =========================================================

        element_pids = np.zeros(num_hexes, dtype=np.int32)

        element_pids[solid_mask] = 1
        element_pids[pore_mask] = 2
        element_pids[interface_mask] = 3

        if structure_type == "dendritic":
            element_pids[sn_mask] = 6

        if structure_type == "dendritic" and use_dendrite_boundaries:
            element_pids[boundary_mask] = dendrite_boundary_part_id

        for feat in features_config:
            pid = feat.get("part_id")

            if pid is None:
                continue

            # part_masks содержит итоговые маски включений,
            # сгруппированные по Part ID.
            if pid in part_masks:
                element_pids[part_masks[pid]] = pid

        # Проверяем, что каждому элементу назначен Part ID.
        if np.any(element_pids == 0):
            raise ValueError(
                f"Unassigned elements: {np.sum(element_pids == 0)}"
            )

        # =========================================================
        # OPTIONAL INTERFACE SMOOTHING
        # =========================================================

        if use_interface_smoothing:

            points = smooth_interface_mesh(
                points=points,
                hexes=hexes,
                element_pids=element_pids,

                iterations=smoothing_iterations,
                lam=smoothing_lambda,
                mu=smoothing_mu,

                max_move_fraction=smoothing_max_move,

                freeze_outer_boundary=smoothing_freeze_outer,
            )

    with measure_stage("Mesh reindexing"):
        # =========================================================
        # MESH REINDEXING & EXPORT
        # =========================================================
        solid_hexes = hexes[solid_mask]
        pore_hexes = hexes[pore_mask]
        int_hexes = hexes[interface_mask]
        boundary_hexes = hexes[boundary_mask]
        if structure_type == "dendritic":
            sn_hexes = hexes[sn_mask]

        feature_hexes_by_part = {
            pid: hexes[mask] for pid, mask in part_masks.items()
        }

        all_arrays = [solid_hexes.reshape(-1)]
        if len(pore_hexes) > 0:
            all_arrays.append(pore_hexes.reshape(-1))
        if len(int_hexes) > 0:
            all_arrays.append(int_hexes.reshape(-1))
        if structure_type == "dendritic" and len(sn_hexes) > 0:
            all_arrays.append(
                sn_hexes.reshape(-1)
            )
        if len(boundary_hexes) > 0:
            all_arrays.append(
                boundary_hexes.reshape(-1)
            )

        for p_hexes in feature_hexes_by_part.values():
            if len(p_hexes) > 0:
                all_arrays.append(p_hexes.reshape(-1))

        all_hex_nodes = np.concatenate(all_arrays)
        used_nodes = np.unique(all_hex_nodes.astype(np.int64))

        node_map = {old: i + 1 for i, old in enumerate(used_nodes)}
        new_points = points[used_nodes]


        def remap_hexes(hex_array):
            if len(hex_array) == 0:
                return np.empty((0, 8), dtype=int)
            return np.array(
                [[node_map[n] for n in h] for h in hex_array], dtype=int
            )


        solid_hexes = remap_hexes(solid_hexes)
        pore_hexes = remap_hexes(pore_hexes)
        int_hexes = remap_hexes(int_hexes)
        boundary_hexes = remap_hexes(
            boundary_hexes
        )

        sn_hexes = remap_hexes(
            sn_hexes
        )

        remapped_feature_hexes = {
            pid: remap_hexes(p_hexes)
            for pid, p_hexes in feature_hexes_by_part.items()
        }

        if len(boundary_hexes) > 0:
            remapped_feature_hexes[
                dendrite_boundary_part_id
            ] = boundary_hexes

    with measure_stage("Keyword export"):
        # =========================================================
        # EXPORT TO FILE
        # =========================================================
        os.makedirs("test_output", exist_ok=True)

        write_k(
            out_k,
            new_points,
            solid_hexes,
            pore_hexes,
            int_hexes,
            remapped_feature_hexes,
            sn_hexes=sn_hexes
        )
