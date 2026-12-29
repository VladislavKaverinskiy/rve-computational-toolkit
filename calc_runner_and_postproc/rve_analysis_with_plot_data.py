import configparser
from pathlib import Path

from pathlib import Path
import shutil
import numpy as np
import matplotlib.pyplot as plt
from openpyxl import Workbook, load_workbook

from lasso.dyna import D3plot


# ============================================================
# SETTINGS
# ============================================================

def load_job_config(config_file):
    """
        Load and validate the analysis job configuration from an INI file.

        Read the configuration file, verify the presence of required sections
        and parameters, convert values to their appropriate data types, and
        assemble a configuration dictionary for subsequent analysis.

        Relative paths specified in the configuration file are resolved
        against the directory containing the configuration file.

        The returned configuration includes:
            - Input cases directory.
            - Results directory and summary Excel file path.
            - Part identifiers for the top and bottom loading surfaces.
            - Material phase identifiers and their corresponding names.
            - Analysis parameters controlling contact detection,
              avalanche identification, and plateau evaluation.
            - Plot display settings.

        Args:
            config_file (str or pathlib.Path):
                Path to the INI configuration file.

        Returns:
            dict:
                Validated analysis configuration containing the following keys:
                    - cases_dir (pathlib.Path):
                        Directory containing simulation cases.
                    - results_dir (pathlib.Path):
                        Root directory for analysis results.
                    - xlsx_file (pathlib.Path):
                        Path to the summary Excel workbook.
                    - part_config (dict):
                        Part and material identification settings, including
                        top and bottom surface identifiers and material mapping.
                    - contact_tolerance (float):
                        Tolerance used for identifying contact surface nodes.
                    - avalanche_threshold (float):
                        Relative threshold for identifying damage avalanches.
                    - plateau_fraction (float):
                        Fraction of the final simulation interval used for
                        plateau evaluation.
                    - show_plots (bool):
                        Whether to display generated plots.

        Raises:
            FileNotFoundError:
                If the configuration file cannot be found or the specified
                cases directory does not exist.
            ValueError:
                If required sections or parameters are missing, material
                definitions are absent, part identifiers are invalid,
                or numerical parameters fall outside their allowed ranges.
            configparser.Error:
                If the configuration file contains invalid INI syntax
                or parameter values cannot be converted to the requested types.
    """
    parser = configparser.ConfigParser(
        interpolation=None
    )

    if not parser.read(config_file, encoding="utf-8"):
        raise FileNotFoundError(
            f"Job configuration file not found: {config_file}"
        )

    required_sections = [
        "Paths",
        "Parts",
        "Materials",
        "Analysis",
        "Plotting"
    ]

    for section in required_sections:

        if not parser.has_section(section):
            raise ValueError(
                f"Missing configuration section: [{section}]"
            )

    cases_dir = Path(
        parser.get("Paths", "cases_dir")
    )

    results_dir = Path(
        parser.get(
            "Paths",
            "results_dir",
            fallback=str(cases_dir.parent / "results")
        )
    )

    config_dir = Path(config_file).resolve().parent

    if not cases_dir.is_absolute():
        cases_dir = config_dir / cases_dir

    if not results_dir.is_absolute():
        results_dir = config_dir / results_dir

    summary_file = parser.get(
        "Paths",
        "summary_file",
        fallback="properties.xlsx"
    )

    materials = {
        int(pid): name.strip()
        for pid, name in parser.items("Materials")
    }

    if not materials:
        raise ValueError(
            "No material phases specified in [Materials]."
        )

    top_part = parser.getint(
        "Parts",
        "top",
        fallback=None
    )

    bottom_part = parser.getint(
        "Parts",
        "bottom",
        fallback=None
    )

    if top_part is None or bottom_part is None:
        raise ValueError(
            "Both top and bottom Parts must be specified."
        )

    if top_part == bottom_part:
        raise ValueError(
            "Top and bottom Parts must be different."
        )

    config = {

        "cases_dir": cases_dir,

        "results_dir": results_dir,

        "xlsx_file": results_dir / summary_file,

        "part_config": {
            "materials": materials,
            "top": top_part,
            "bottom": bottom_part
        },

        "contact_tolerance": parser.getfloat(
            "Analysis",
            "contact_tolerance"
        ),

        "avalanche_threshold": parser.getfloat(
            "Analysis",
            "avalanche_threshold"
        ),

        "plateau_fraction": parser.getfloat(
            "Analysis",
            "plateau_fraction"
        ),

        "show_plots": parser.getboolean(
            "Plotting",
            "show_plots",
            fallback=False
        )
    }

    if not config["cases_dir"].is_dir():
        raise FileNotFoundError(
            f"Cases directory does not exist: {cases_dir}"
        )

    if not 0 < config["avalanche_threshold"]:
        raise ValueError(
            "avalanche_threshold must be positive."
        )

    if not 0 < config["plateau_fraction"] <= 1:
        raise ValueError(
            "plateau_fraction must be in the interval (0, 1]."
        )

    if config["contact_tolerance"] < 0:
        raise ValueError(
            "contact_tolerance must be non-negative."
        )

    return config


def identify_parts_from_data(data, part_config):
    """
    Identify and validate material and loading Parts in the input data.

    Extract the available Part IDs from the input dataset and verify
    that all material and loading Parts specified in the configuration
    are present.

    Material Parts are defined by the ``materials`` mapping, while
    the upper and lower loading Parts are specified by the ``top``
    and ``bottom`` configuration entries, respectively.

    Args:
        data (dict):
            Input data dictionary containing the ``part_index`` array,
            which stores the Part ID associated with each element.

        part_config (dict):
            Part configuration dictionary containing the following keys:
                - materials (dict):
                    Mapping of material Part IDs to their corresponding
                    material names.
                - top (int or None):
                    Part ID of the upper loading plate.
                - bottom (int or None):
                    Part ID of the lower loading plate.

    Returns:
        tuple:
            A tuple containing:
                - materials (dict):
                    Mapping of material Part IDs to their names.
                - rve_parts (list of int):
                    Part IDs associated with the configured RVE materials.
                - top_part (int or None):
                    Part ID of the upper loading plate.
                - bottom_part (int or None):
                    Part ID of the lower loading plate.

    Raises:
        ValueError:
            If no Parts are found in the input data, if any configured
            material Part is absent, or if a specified loading Part
            cannot be found in the available Part IDs.

    Notes:
        Available Part IDs are extracted from ``data["part_index"]``,
        sorted, converted to Python integers, and used to validate
        the configuration.

        The function does not automatically assign material identities
        or infer loading plate positions. All Part assignments are
        taken directly from the supplied configuration.
    """

    part_ids = np.sort(
        np.unique(
            data["part_index"]
        )
    )

    part_ids = [int(pid) for pid in part_ids]

    if not part_ids:
        raise ValueError(
            "No Parts found in data."
        )

    available = set(part_ids)

    materials = part_config.get("materials", {})

    top_part = part_config.get("top")
    bottom_part = part_config.get("bottom")

    rve_parts = list(materials.keys())

    unknown = set(rve_parts) - available

    if unknown:
        raise ValueError(
            f"Configured material Parts not found in data: "
            f"{sorted(unknown)}. "
            f"Available Part IDs: {part_ids}"
        )

    for name, pid in {
        "top": top_part,
        "bottom": bottom_part,
    }.items():

        if pid is not None and pid not in available:
            raise ValueError(
                f"Configured {name} Part {pid} not found. "
                f"Available Part IDs: {part_ids}"
            )

    return (
        materials,
        rve_parts,
        top_part,
        bottom_part
    )


# ============================================================
# LOAD DATA
# ============================================================

def load_data(case):
    """
    Load LS-DYNA d3plot data and extract arrays required for analysis.

    Reads the ``d3plot`` file located in the specified case directory
    and extracts the stress, plastic strain, element status, nodal
    displacement, nodal coordinates, element connectivity, Part IDs,
    and simulation time arrays.

    If the effective plastic strain array has three dimensions,
    its first component is selected to obtain a two-dimensional
    array suitable for subsequent analysis.

    Parameters
    ----------
    case : pathlib.Path
        Path to the directory containing the LS-DYNA simulation
        results. The directory must contain a ``d3plot`` file.

    Returns
    -------
    dict
        Dictionary containing the extracted simulation data:

        - ``stress`` : numpy.ndarray
            Solid element stress tensor data
            (``element_solid_stress``).
        - ``plastic`` : numpy.ndarray
            Solid element effective plastic strain data
            (``element_solid_effective_plastic_strain``).
            If the original array is three-dimensional, only its
            first component is retained.
        - ``alive`` : numpy.ndarray
            Solid element status indicating whether elements are alive
            (``element_solid_is_alive``).
        - ``disp`` : numpy.ndarray
            Nodal displacement data (``node_displacement``).
        - ``coords`` : numpy.ndarray
            Nodal coordinates (``node_coordinates``).
        - ``conn`` : numpy.ndarray
            Solid element connectivity represented by node indexes
            (``element_solid_node_indexes``).
        - ``part_index`` : numpy.ndarray
            Part indexes associated with solid elements
            (``element_solid_part_indexes``).
        - ``time`` : numpy.ndarray
            Simulation time values for the available result states
            (``timesteps``).

    Notes
    -----
    The function extracts the arrays directly from the LS-DYNA
    ``d3plot`` file using the ``D3plot`` reader.

    No additional filtering or transformation is applied to the
    extracted arrays, except for the dimensionality adjustment
    of the effective plastic strain data.
    """

    d3 = D3plot(str(case / "d3plot"))

    data = {
        "stress": d3.arrays["element_solid_stress"],

        "plastic":
            d3.arrays[
                "element_solid_effective_plastic_strain"
            ],

        "alive":
            d3.arrays["element_solid_is_alive"],

        "disp":
            d3.arrays["node_displacement"],

        "coords":
            d3.arrays["node_coordinates"],

        "conn":
            d3.arrays["element_solid_node_indexes"],

        "part_index":
            d3.arrays["element_solid_part_indexes"],

        "time":
            d3.arrays["timesteps"]
    }

    if data["plastic"].ndim == 3:
        data["plastic"] = data["plastic"][:, :, 0]

    return data


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

def prepare_output(
    case,
    results_dir
):
    """
    Create output directory using the full name
    of the keyword (.k) file belonging to the case.
    """

    k_files = list(case.glob("*.k"))

    if not k_files:
        raise FileNotFoundError(
            f"No .k file found in case directory: {case}"
        )

    if len(k_files) > 1:
        raise ValueError(
            f"Multiple .k files found in case directory: {case}\n"
            f"Files: {[f.name for f in k_files]}"
        )

    case_name = k_files[0].stem

    results_dir = results_dir / case_name

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    return results_dir


# ============================================================
# STRAIN
# ============================================================

def calculate_strain(
    data,
    top_part,
    bottom_part,
    contact_tolerance
):
    """
    Calculate engineering compressive strain from the relative
    displacement of the upper and lower loading plate contact surfaces.

    Identify the solid elements belonging to the upper and lower
    loading plates, extract their nodal connectivity, and determine
    the nodes located on the respective contact surfaces using
    their initial Z-coordinates and the specified contact tolerance.

    The initial specimen height is calculated from the mean initial
    Z-coordinates of the upper and lower contact surfaces. The relative
    displacement of these surfaces is evaluated at each simulation
    time step, with its initial value subtracted to establish a
    zero-displacement reference state.

    The current specimen height is obtained by adding the corrected
    relative displacement to the initial height. Engineering
    compressive strain is then calculated relative to the initial
    specimen height.

    Args:
        data (dict):
            Dictionary containing the LS-DYNA simulation data.
            The following entries are required:
                - part_index (numpy.ndarray):
                    Part IDs associated with solid elements.
                - conn (numpy.ndarray):
                    Solid element connectivity represented by node indexes.
                - coords (numpy.ndarray):
                    Initial nodal coordinates.
                - disp (numpy.ndarray):
                    Nodal displacement data for all simulation time steps.

        top_part (int):
            Part ID of the upper loading plate.

        bottom_part (int):
            Part ID of the lower loading plate.

        contact_tolerance (float):
            Geometric tolerance used to identify nodes belonging
            to the upper and lower contact surfaces, based on their
            initial Z-coordinates.

    Returns:
        tuple:
            A tuple containing:
                - strain (numpy.ndarray):
                    Engineering compressive strain at each simulation
                    time step, calculated as:

                    .. math::

                        \\varepsilon(t) =
                        \\frac{H_0 - H(t)}{H_0}

                    where :math:`H_0` is the initial specimen height
                    and :math:`H(t)` is the current specimen height.

                - H0 (float):
                    Initial specimen height, determined from the
                    difference between the mean initial Z-coordinates
                    of the upper and lower contact surfaces.

    Raises:
        ValueError:
            If the calculated initial specimen height is non-positive,
            or if no nodes are found on either contact surface.

    Notes:
        The upper and lower loading plates are identified using
        the explicitly supplied ``top_part`` and ``bottom_part``
        identifiers.

        Contact surface nodes are selected from the corresponding
        plate nodes using their initial Z-coordinates:

            - Upper contact surface: nodes located within
              ``contact_tolerance`` of the minimum Z-coordinate
              of the upper plate.
            - Lower contact surface: nodes located within
              ``contact_tolerance`` of the maximum Z-coordinate
              of the lower plate.

        The initial specimen height is calculated as:

        .. math::

            H_0 =
            \\overline{Z}_{\\mathrm{top}} -
            \\overline{Z}_{\\mathrm{bottom}}

        The relative displacement of the contact surfaces is:

        .. math::

            \\Delta H(t) =
            \\overline{u}_{z,\\mathrm{top}}(t) -
            \\overline{u}_{z,\\mathrm{bottom}}(t)

        To establish the initial configuration as the zero-strain
        reference state, the initial relative displacement is subtracted:

        .. math::

            \\Delta H_{\\mathrm{corr}}(t) =
            \\Delta H(t) - \\Delta H(0)

        The current specimen height is then calculated as:

        .. math::

            H(t) = H_0 + \\Delta H_{\\mathrm{corr}}(t)

        Positive strain corresponds to compression, while negative
        strain corresponds to extension.

        The function assumes that the selected contact surface nodes
        adequately represent the specimen loading direction and that
        the first recorded simulation state is used as the reference
        configuration for strain calculation.
    """

    part_index = data["part_index"]
    conn = data["conn"]
    coords = data["coords"]
    disp = data["disp"]

    top_elements = (
            part_index == top_part
    )

    bottom_elements = (
            part_index == bottom_part
    )

    top_nodes = np.unique(
        conn[top_elements]
    )

    bottom_nodes = np.unique(
        conn[bottom_elements]
    )

    top_z = coords[top_nodes, 2]
    bottom_z = coords[bottom_nodes, 2]

    top_contact = top_nodes[
        top_z < top_z.min()
        + contact_tolerance
        ]

    bottom_contact = bottom_nodes[
        bottom_z > bottom_z.max()
        - contact_tolerance
        ]

    # Initial specimen height
    # Initial specimen height
    H0 = (
            coords[top_contact, 2].mean()
            -
            coords[bottom_contact, 2].mean()
    )

    if H0 <= 0:
        raise ValueError(
            f"Invalid initial specimen height: {H0}"
        )

    # Relative displacement of the contact surfaces
    delta_H = (
            disp[:, top_contact, 2].mean(axis=1)
            -
            disp[:, bottom_contact, 2].mean(axis=1)
    )

    # Correct displacement increment relative to the initial state
    delta_H -= delta_H[0]

    # Current specimen height
    H = H0 + delta_H

    # Engineering compressive strain
    strain = (H0 - H) / H0

    if len(top_contact) == 0:
        raise ValueError(
            "No nodes found on the upper contact surface."
        )

    if len(bottom_contact) == 0:
        raise ValueError(
            "No nodes found on the lower contact surface."
        )

    return strain, H0


# ============================================================
# GLOBAL STRESS
# ============================================================

def calculate_global_stress(data, rve_parts):
    """
    Calculate the global compressive stress of all selected RVE elements.

    Identify solid elements belonging to the specified RVE Parts using
    their Part IDs and extract the corresponding normal stress component
    along the loading direction (Z-axis).

    The global compressive stress is calculated as the arithmetic mean
    of the selected element stress values at each simulation time step.
    Since compressive stresses in LS-DYNA are represented by negative
    values, the sign is reversed to obtain positive values for
    compressive loading.

    Args:
        data (dict):
            Dictionary containing the LS-DYNA simulation data.
            The following entries are required:
                - stress (numpy.ndarray):
                    Solid element stress tensor data.
                - part_index (numpy.ndarray):
                    Part IDs associated with solid elements.

        rve_parts (list or array-like):
            Part IDs of the material phases included in the RVE.
            Only elements belonging to these Parts are used
            to calculate the global stress.

    Returns:
        tuple:
            A tuple containing:
                - sigma (numpy.ndarray):
                    Arithmetic mean compressive stress of all selected
                    RVE elements at each simulation time step.
                    Positive values correspond to compression.
                - sigma_rve (numpy.ndarray):
                    Extracted normal stress component along the Z-axis
                    for each selected RVE element and simulation time step,
                    retaining the original LS-DYNA sign convention.
                - rve_mask (numpy.ndarray):
                    Boolean mask identifying elements belonging
                    to the specified RVE Parts.

    Notes:
        RVE elements are selected using ``np.isin`` and the Part IDs
        supplied through the ``rve_parts`` argument.

        The extracted stress component is:

            ``stress[:, rve_mask, 0, 2]``

        The global compressive stress is calculated using the arithmetic
        mean:

        .. math::

            \\sigma(t) =
            -\\frac{1}{N}
            \\sum_{i=1}^{N} \\sigma_{zz}^{(i)}(t)

        where :math:`N` is the number of selected RVE elements and
        :math:`\\sigma_{zz}^{(i)}(t)` is the extracted normal stress
        component of the :math:`i`-th element at time :math:`t`.

        No element-volume weighting is applied; all selected elements
        contribute equally to the average.

        The function does not perform volume averaging or infer
        material Part IDs automatically. The selection is determined
        entirely by the supplied ``rve_parts`` argument.
    """

    stress = data["stress"]
    part_index = data["part_index"]

    rve_mask = np.isin(
        part_index,
        rve_parts
    )

    sigma_rve = (
        stress[:, rve_mask, 0, 2]
    )

    # LS-DYNA compression is negative.
    sigma = -sigma_rve.mean(axis=1)

    return (
        sigma,
        sigma_rve,
        rve_mask
    )


# ============================================================
# ALIVE STRESS
# ============================================================

def calculate_alive_stress(
    sigma_rve,
    alive,
    rve_mask
):
    """
    Calculate the mean compressive stress considering only surviving
    RVE elements at each simulation time step.

    Filters the element status array to include only RVE elements
    and calculates the mean compressive stress using the stress
    values of elements that remain alive at each time step.

    Elements are considered active if their status value is equal
    to 1. The LS-DYNA stress sign convention is reversed so that
    compressive stress is represented by positive values.

    Parameters
    ----------
    sigma_rve : numpy.ndarray
        Normal stress component along the loading direction for all
        RVE elements at each simulation time step, retaining the
        original LS-DYNA sign convention.
    alive : numpy.ndarray
        Element status array indicating whether each solid element
        is alive at each simulation time step.
    rve_mask : numpy.ndarray
        Boolean mask identifying elements belonging to the RVE Parts.

    Returns
    -------
    tuple
        A tuple containing:

        - sigma_alive : numpy.ndarray
            Mean compressive stress calculated using only surviving
            RVE elements at each simulation time step. Positive
            values correspond to compression. If no surviving
            elements are present at a given time step, the
            corresponding value is ``NaN``.
        - alive_rve : numpy.ndarray
            Element status array restricted to the RVE elements.

    Notes
    -----
    The stress average is calculated independently for each
    simulation time step:

    .. math::

        \\sigma_{\\mathrm{alive}}(t) =
        -\\frac{1}{N_{\\mathrm{alive}}(t)}
        \\sum_{i \\in \\mathcal{A}(t)} \\sigma_{zz}^{(i)}(t)

    where :math:`\\mathcal{A}(t)` is the set of surviving RVE
    elements at time step :math:`t`, and
    :math:`N_{\\mathrm{alive}}(t)` is their number.

    Only elements with an alive status equal to 1 are included
    in the calculation. If no elements satisfy this condition,
    the corresponding average stress is left undefined (``NaN``).

    No element-volume weighting is applied; all surviving elements
    contribute equally to the arithmetic mean.
    """

    alive_rve = alive[:, rve_mask]

    sigma_alive = np.full(
        len(alive),
        np.nan
    )

    for i in range(len(alive)):

        mask = (
            alive_rve[i] == 1
        )

        if np.any(mask):

            sigma_alive[i] = (
                -sigma_rve[i, mask].mean()
            )

    return (
        sigma_alive,
        alive_rve
    )


# ============================================================
# DAMAGE
# ============================================================

def calculate_damage(
    alive_rve,
    time,
    strain
):
    """
    Calculate global damage and its rates with respect to time
    and engineering strain.

    Determines the global damage at each simulation time step as
    the fraction of RVE elements that are no longer alive. The
    damage evolution rates are then calculated numerically using
    the simulation time and engineering strain arrays.

    Parameters
    ----------
    alive_rve : numpy.ndarray
        Element status array restricted to the RVE elements.
        A status value of 1 indicates a surviving element, whereas
        a value of 0 indicates a failed or deleted element.
        Expected shape: (n_timesteps, n_rve_elements).
    time : numpy.ndarray
        Simulation time values corresponding to the available
        result states.
    strain : numpy.ndarray
        Engineering strain values corresponding to the simulation
        time steps.

    Returns
    -------
    dict
        Dictionary containing the following arrays:

        - ``damage`` : numpy.ndarray
            Global damage at each simulation time step, defined
            as the fraction of failed RVE elements:

            .. math::

                D(t) = \\frac{N_{\\mathrm{failed}}(t)}
                {N_{\\mathrm{RVE}}}

        - ``damage_rate_time`` : numpy.ndarray
            Numerical derivative of global damage with respect
            to simulation time:

            .. math::

                \\dot{D}(t) = \\frac{dD}{dt}

        - ``damage_rate_strain`` : numpy.ndarray
            Numerical derivative of global damage with respect
            to engineering strain:

            .. math::

                \\frac{dD}{d\\varepsilon}

    Notes
    -----
    Global damage is calculated as the arithmetic mean of the
    Boolean condition ``alive_rve == 0`` along the element axis.
    Consequently, its values range from 0 (no failed elements)
    to 1 (all RVE elements failed).

    Both damage evolution rates are calculated using
    ``numpy.gradient``, which estimates numerical derivatives
    with respect to the supplied coordinate arrays.

    The calculation assumes that the time and strain arrays
    correspond to the same simulation states as the rows of
    ``alive_rve``.

    No smoothing or additional filtering is applied to the
    calculated damage evolution rates.
    """

    damage = np.mean(
        alive_rve == 0,
        axis=1
    )

    damage_rate_time = np.gradient(
        damage,
        time
    )

    damage_rate_strain = np.gradient(
        damage,
        strain
    )

    return {
        "damage": damage,
        "damage_rate_time":
            damage_rate_time,
        "damage_rate_strain":
            damage_rate_strain
    }


# ============================================================
# DAMAGE BY MATERIAL
# ============================================================

def calculate_damage_by_material(data, materials):
    """
    Calculate damage evolution separately for each material phase.

    Determine the fraction of failed elements independently for each
    material phase specified in the supplied material configuration.
    At each simulation time step, damage is calculated as the fraction
    of elements belonging to the corresponding Part whose alive status
    is equal to zero.

    Args:
        data (dict):
            Dictionary containing the LS-DYNA simulation data.
            The following entries are required:
                - alive (numpy.ndarray):
                    Element status array for all solid elements at each
                    simulation time step. A value of 1 indicates a
                    surviving element, whereas a value of 0 indicates
                    a failed or deleted element.
                - part_index (numpy.ndarray):
                    Part IDs associated with solid elements.

        materials (dict):
            Mapping of material Part IDs to their corresponding names.
            Each entry consists of a Part ID as the key and a material
            phase name as the value.

    Returns:
        dict:
            Dictionary mapping material phase names to their damage
            evolution arrays. Each array contains the fraction of failed
            elements in the corresponding material phase at every
            simulation time step.

            If a material Part specified in ``materials`` is not present
            in the input data, its damage array is filled with ``NaN``
            values.

    Notes:
        Material phases are identified using the ``materials`` dictionary,
        which maps Part IDs to material names.

        For each material phase, damage is calculated as:

        .. math::

            D_j(t) =
            \\frac{N_{\\mathrm{failed},j}(t)}
            {N_{\\mathrm{elements},j}}

        where :math:`N_{\\mathrm{failed},j}(t)` is the number of elements
        with an alive status equal to zero in material phase :math:`j`
        at time :math:`t`, and :math:`N_{\\mathrm{elements},j}` is the
        total number of elements assigned to that phase.

        The calculation is performed independently for each material
        phase using the element status values at each simulation time
        step. No volume weighting or additional filtering is applied.

        Missing material Parts are retained in the output dictionary
        with ``NaN`` values to preserve the correspondence with the
        configured material phases.
    """

    alive = data["alive"]
    part_index = data["part_index"]

    damage_parts = {}

    for pid, name in materials.items():

        mask = part_index == pid

        if not np.any(mask):

            damage_parts[name] = np.full(
                alive.shape[0],
                np.nan
            )

            continue

        damage_parts[name] = np.mean(
            alive[:, mask] == 0,
            axis=1
        )

    return damage_parts


# ============================================================
# FIRST DELETION
# ============================================================

def find_first_deletion(damage):
    """Return first timestep where at least one element is deleted."""

    inds = np.where(
        damage > 0
    )[0]

    if len(inds):
        return inds[0]

    return None


def find_first_deletion_by_material(
    damage_parts
):
    """Find first deletion separately for each phase."""

    result = {}

    for name, values in damage_parts.items():

        inds = np.where(
            values > 0
        )[0]

        result[name] = (
            inds[0]
            if len(inds)
            else None
        )

    return result


# ============================================================
# ULTIMATE STRESS
# ============================================================

def calculate_ultimate(
    sigma,
    strain,
    time
):
    """Find maximum compressive stress."""

    imax = np.nanargmax(
        sigma
    )

    return {
        "step": imax,
        "stress": sigma[imax],
        "strain": strain[imax],
        "time": time[imax]
    }


# ============================================================
# AVALANCHE
# ============================================================

def find_avalanche(
    damage_rate,
    damage,
    strain,
    time,
    threshold_fraction
):
    """
    Identify the catastrophic damage evolution region (damage avalanche).

    Detects the peak damage evolution rate and determines the
    boundaries of the associated avalanche region using a threshold
    defined as a fraction of the maximum damage rate. The avalanche
    interval is identified by searching backward and forward from
    the peak until the damage rate falls below the specified threshold.

    Parameters
    ----------
    damage_rate : numpy.ndarray
        Damage evolution rate with respect to simulation time,
        typically obtained from the numerical derivative dD/dt.
    damage : numpy.ndarray
        Global damage values at each simulation time step.
    strain : numpy.ndarray
        Engineering strain values corresponding to the simulation
        time steps.
    time : numpy.ndarray
        Simulation time values corresponding to the damage and
        damage rate arrays.
    threshold_fraction : float
        Fraction of the maximum damage rate used to define the
        avalanche boundaries. The threshold is calculated as
        ``threshold_fraction * peak_rate``.

    Returns
    -------
    dict
        Dictionary containing the peak damage evolution rate,
        the corresponding failure state, and the avalanche
        boundaries:

        - ``peak_step`` : int
            Index of the time step at which the maximum damage
            evolution rate occurs.
        - ``peak_rate`` : float
            Maximum damage evolution rate.
        - ``failure_step`` : int
            Time step corresponding to the peak damage evolution
            rate. Identical to ``peak_step``.
        - ``failure_time`` : float
            Simulation time at the peak damage evolution rate.
        - ``failure_strain`` : float
            Engineering strain at the peak damage evolution rate.
        - ``failure_damage`` : float
            Global damage at the peak damage evolution rate.
        - ``start_step`` : int
            First time step of the identified avalanche interval.
        - ``end_step`` : int
            Last time step of the identified avalanche interval.
        - ``start_time`` : float
            Simulation time at the beginning of the avalanche.
        - ``end_time`` : float
            Simulation time at the end of the avalanche.
        - ``start_strain`` : float
            Engineering strain at the beginning of the avalanche.
        - ``end_strain`` : float
            Engineering strain at the end of the avalanche.
        - ``duration`` : float
            Duration of the avalanche interval.
        - ``strain_interval`` : float
            Engineering strain interval covered by the avalanche.

    Notes
    -----
    The peak damage evolution rate is identified as:

    .. math::

        \\dot{D}_{\\mathrm{peak}} =
        \\max_t \\left(\\frac{dD}{dt}\\right)

    The threshold defining the avalanche boundaries is:

    .. math::

        \\dot{D}_{\\mathrm{threshold}} =
        f_{\\mathrm{threshold}} \\dot{D}_{\\mathrm{peak}}

    where :math:`f_{\\mathrm{threshold}}` is specified by
    ``threshold_fraction``.

    The avalanche interval is defined as the continuous sequence
    of time steps containing the peak step for which the damage
    evolution rate remains greater than or equal to the threshold.

    The function searches backward and forward from the peak step
    independently. Consequently, other threshold-exceeding regions
    disconnected from the peak are not included.

    The failure state is associated with the maximum damage
    evolution rate, rather than with the beginning or end of
    the avalanche interval.

    The calculation assumes that all input arrays correspond
    to the same simulation time steps.
    """

    peak_step = np.argmax(
        damage_rate
    )

    peak_rate = damage_rate[
        peak_step
    ]

    threshold = (
        threshold_fraction
        * peak_rate
    )

    above = (
        damage_rate >= threshold
    )

    start = peak_step

    while (
        start > 0
        and above[start - 1]
    ):
        start -= 1

    end = peak_step

    while (
        end < len(time) - 1
        and above[end + 1]
    ):
        end += 1

    return {
        "peak_step": peak_step,

        "peak_rate": peak_rate,

        "failure_step": peak_step,

        "failure_time":
            time[peak_step],

        "failure_strain":
            strain[peak_step],

        "failure_damage":
            damage[peak_step],

        "start_step": start,

        "end_step": end,

        "start_time": time[start],

        "end_time": time[end],

        "start_strain": strain[start],

        "end_strain": strain[end],

        "duration":
            time[end] - time[start],

        "strain_interval":
            strain[end] - strain[start]
    }


# ============================================================
# PLATEAU
# ============================================================

def calculate_plateau(
    sigma,
    damage,
    time,
    strain,
    fraction
):
    """
    Calculate the final plateau state of the simulated material response.

    Identifies the final portion of the simulation history using
    a specified fraction of the total number of time steps and
    calculates the mean stress, damage, time, and engineering strain
    over this interval.

    The number of time steps included in the plateau region is
    determined by the specified fraction, with a minimum of three
    time steps.

    Parameters
    ----------
    sigma : numpy.ndarray
        Global compressive stress values at each simulation
        time step.
    damage : numpy.ndarray
        Global damage values at each simulation time step.
    time : numpy.ndarray
        Simulation time values corresponding to the available
        result states.
    strain : numpy.ndarray
        Engineering strain values corresponding to the simulation
        time steps.
    fraction : float
        Fraction of the total number of simulation time steps
        used to define the final plateau interval.

    Returns
    -------
    dict
        Dictionary containing the plateau interval and the
        corresponding mean response values:

        - ``slice`` : slice
            Python slice object defining the selected final
            time-step interval.
        - ``stress`` : float
            Mean global compressive stress over the plateau interval,
            calculated using ``numpy.nanmean``.
        - ``damage`` : float
            Mean global damage over the plateau interval.
        - ``time`` : float
            Mean simulation time over the plateau interval.
        - ``strain`` : float
            Mean engineering strain over the plateau interval.

    Notes
    -----
    The number of time steps included in the plateau interval
    is calculated as:

    .. math::

        N_{\\mathrm{plateau}} =
        \\max\\left(3,\\,
        \\operatorname{int}(f N)\\right)

    where :math:`f` is the specified ``fraction`` and
    :math:`N` is the total number of simulation time steps.

    The selected interval consists of the last
    :math:`N_{\\mathrm{plateau}}` simulation states.

    The plateau values are calculated as arithmetic means over
    the selected interval. For stress, ``numpy.nanmean`` is used,
    so NaN values are excluded from the averaging operation.
    For damage, time, and strain, ordinary arithmetic means
    (``numpy.mean``) are used.

    The function characterizes the final simulation response
    using a statistical average over the selected interval.
    It does not explicitly check whether the response has reached
    a stationary state or whether the selected interval represents
    a physically established plateau.
    """

    n_plateau = min(
        len(time),
        max(3, int(fraction * len(time)))
    )

    plateau_slice = slice(
        len(time) - n_plateau,
        len(time)
    )

    return {
        "slice": plateau_slice,

        "stress":
            np.nanmean(
                sigma[plateau_slice]
            ),

        "damage":
            np.mean(
                damage[plateau_slice]
            ),

        "time":
            np.mean(
                time[plateau_slice]
            ),

        "strain":
            np.mean(
                strain[plateau_slice]
            )
    }


# ============================================================
# CAPACITY LOSS
# ============================================================

def calculate_capacity_loss(
    plateau_stress,
    sigma_max
):
    """Calculate loss of load-bearing capacity."""

    loss = (
        1.0
        -
        plateau_stress
        / sigma_max
    )

    return np.clip(
        loss,
        0.0,
        1.0
    )


# ============================================================
# MAXIMUM PLASTIC STRAIN
# ============================================================

def calculate_max_plastic(data, materials):
    """
    Identify the maximum effective plastic strain and the corresponding
    element, simulation time step, and material phase.

    Search the effective plastic strain array for its maximum non-NaN
    value and determine the corresponding simulation time step and
    element index. The material phase is identified using the Part ID
    associated with the selected element and the supplied material
    configuration.

    Args:
        data (dict):
            Dictionary containing the LS-DYNA simulation data.
            The following entries are required:
                - plastic (numpy.ndarray):
                    Effective plastic strain values for all solid elements
                    at each simulation time step. Expected shape:
                    (n_timesteps, n_elements).
                - part_index (numpy.ndarray):
                    Part IDs associated with solid elements.

        materials (dict):
            Mapping of material Part IDs to their corresponding names.
            Used to identify the material phase associated with the
            element exhibiting the maximum effective plastic strain.

    Returns:
        dict:
            Dictionary containing the maximum plastic strain and
            the corresponding element information:
                - strain (float):
                    Maximum effective plastic strain found in the dataset.
                - step (int):
                    Index of the simulation time step at which the maximum
                    plastic strain occurs.
                - element (int):
                    Index of the element associated with the maximum
                    plastic strain.
                - material (str):
                    Name of the material phase associated with the selected
                    element. If the corresponding Part ID is not found
                    in ``materials``, a fallback label in the form
                    ``"part <PID>"`` is returned.

    Notes:
        The maximum plastic strain is identified using
        ``numpy.nanargmax``, which ignores NaN values when searching
        for the maximum.

        The corresponding time step and element indexes are recovered
        using ``numpy.unravel_index``.

        Material identification is based on the supplied ``materials``
        dictionary, which maps Part IDs to material names.

        The element index returned by this function refers to the
        element position in the input arrays, rather than its original
        LS-DYNA element ID.

        The function identifies the maximum value across all elements
        and simulation time steps without restricting the search
        to a particular material phase or simulation interval.
    """

    plastic = data["plastic"]
    part_index = data["part_index"]

    step, elem = np.unravel_index(
        np.nanargmax(plastic),
        plastic.shape
    )

    pmax = plastic[
        step,
        elem
    ]

    material_id = part_index[elem]

    material_name = materials.get(
        material_id,
        f"part {material_id}"
    )

    return {
        "strain": pmax,
        "step": step,
        "element": elem,
        "material": material_name
    }


# ============================================================
# PHASE ANALYSIS
# ============================================================

def analyze_phase(
    pid,
    data,
    strain,
    time,
    plateau_slice,
    avalanche_threshold
):
    """
    Perform stress and damage analysis for a single material phase.

    Extract the elements belonging to the specified Part and evaluate
    their stress response, element-based damage evolution, damage rates,
    avalanche-like damage accumulation interval, final plateau stress,
    capacity loss, and maximum effective plastic strain.

    Args:
        pid (int):
            Part ID (PID) identifying the material phase to be analyzed.

        data (dict):
            Dictionary containing the LS-DYNA simulation data.
            The following entries are required:
                - stress (numpy.ndarray):
                    Solid element stress tensor data.
                - plastic (numpy.ndarray):
                    Effective plastic strain values for all solid elements
                    at each simulation time step.
                - alive (numpy.ndarray):
                    Element status array, where 1 indicates a surviving
                    element and 0 indicates a failed or deleted element.
                - part_index (numpy.ndarray):
                    Part IDs associated with solid elements.

        strain (numpy.ndarray):
            Global engineering strain values corresponding to the
            simulation time steps. Used to calculate the damage rate
            with respect to strain.

        time (numpy.ndarray):
            Simulation time values corresponding to the data snapshots.
            Used to calculate the damage rate with respect to time and
            to determine the avalanche interval.

        plateau_slice (slice):
            Slice defining the time-step interval used to calculate
            the phase-specific final plateau stress.

        avalanche_threshold (float):
            Relative threshold used to identify the avalanche interval.
            The threshold is calculated as a fraction of the maximum
            phase-specific damage rate.

    Returns:
        dict:
            Dictionary containing the following phase-specific analysis
            results:
                - stress (numpy.ndarray):
                    Mean compressive stress of the phase at each time step,
                    calculated as the negative arithmetic mean of the
                    selected stress component over all phase elements.

                - damage (numpy.ndarray):
                    Element-based damage fraction within the phase at
                    each time step, defined as the fraction of elements
                    whose alive status is equal to zero.

                - damage_rate (numpy.ndarray):
                    Time derivative of the phase damage fraction,
                    calculated using ``numpy.gradient`` with respect
                    to ``time``.

                - damage_rate_strain (numpy.ndarray):
                    Derivative of the phase damage fraction with respect
                    to engineering strain, calculated using
                    ``numpy.gradient``.

                - first (int or None):
                    Index of the first time step at which the phase damage
                    fraction becomes greater than zero. Returns ``None``
                    if no element deletion is detected.

                - imax (int):
                    Index of the time step at which the phase stress
                    reaches its maximum value, determined using
                    ``numpy.nanargmax``.

                - peak_rate (int):
                    Index of the time step corresponding to the maximum
                    phase damage rate, determined using ``numpy.argmax``.

                - avalanche_start (int):
                    Index of the beginning of the contiguous interval
                    around the maximum damage-rate point during which
                    the damage rate remains at or above the specified
                    relative threshold.

                - avalanche_end (int):
                    Index of the end of the contiguous interval around
                    the maximum damage-rate point during which the damage
                    rate remains at or above the specified relative
                    threshold.

                - plateau_stress (float):
                    Mean phase stress over the interval specified by
                    ``plateau_slice``, calculated using ``numpy.nanmean``.

                - capacity_loss (float):
                    Capacity loss calculated from the final plateau stress
                    and the maximum phase stress using
                    ``calculate_capacity_loss``.

                - pmax (float):
                    Maximum effective plastic strain among all elements
                    belonging to the phase and over all available time
                    steps, calculated using ``numpy.nanmax``.

    Notes:
        Phase membership is determined exclusively by matching
        ``part_index`` against ``pid``.

        The phase stress is calculated as an arithmetic mean over
        the phase elements, without volume weighting. The sign is
        reversed to represent compressive stress as positive:

        .. math::

            \\sigma_j(t) =
            -\\frac{1}{N_j}
            \\sum_{i=1}^{N_j} \\sigma_{zz}^{(i)}(t)

        where :math:`N_j` is the number of elements in the selected
        material phase.

        The damage fraction is based on element deletion status rather
        than a continuous constitutive damage variable:

        .. math::

            D_j(t) =
            \\frac{N_{\\mathrm{failed},j}(t)}
            {N_{\\mathrm{elements},j}}

        The first deletion index identifies the first snapshot at which
        at least one element in the phase has been deleted.

        Damage rates are calculated independently with respect to
        simulation time and engineering strain using
        ``numpy.gradient``.

        The avalanche interval is the contiguous threshold-exceeding
        interval containing the global maximum of the phase damage rate.
        Its threshold is defined as:

        .. math::

            R_{\\mathrm{threshold}} =
            \\alpha R_{\\mathrm{max}}

        where :math:`\\alpha` is the supplied ``avalanche_threshold``
        and :math:`R_{\\mathrm{max}}` is the maximum phase damage rate.

        The final plateau stress is an arithmetic mean over the
        user-specified slice, with NaN values ignored. The function
        does not independently assess whether the selected interval
        represents a physically stabilized response.

        The capacity loss is evaluated using the maximum phase stress
        and the final plateau stress.

        The maximum plastic strain is determined independently of
        the stress maximum and avalanche interval.

        The function assumes that the selected phase contains at least
        one element and that the corresponding arrays and input vectors
        are compatible in their dimensions. Empty phases and arrays
        containing only NaN values are not explicitly handled in
        operations involving ``numpy.nanargmax`` or ``numpy.nanmax``.
    """

    stress = data["stress"]
    plastic = data["plastic"]
    alive = data["alive"]
    part_index = data["part_index"]

    mask = (
        part_index == pid
    )

    phase_alive = alive[:, mask]

    phase_stress_raw = (
        stress[:, mask, 0, 2]
    )

    phase_stress = (
        -np.mean(
            phase_stress_raw,
            axis=1
        )
    )

    phase_damage = np.mean(
        phase_alive == 0,
        axis=1
    )

    phase_rate = np.gradient(
        phase_damage,
        time
    )

    phase_rate_strain = np.gradient(
        phase_damage,
        strain
    )

    # First deletion
    inds = np.where(
        phase_damage > 0
    )[0]

    first = (
        inds[0]
        if len(inds)
        else None
    )

    # Maximum stress
    imax = np.nanargmax(
        phase_stress
    )

    # Avalanche
    peak = np.argmax(
        phase_rate
    )

    peak_rate = phase_rate[
        peak
    ]

    threshold = (
        avalanche_threshold
        * peak_rate
    )

    above = (
        phase_rate >= threshold
    )

    start = peak

    while (
        start > 0
        and above[start - 1]
    ):
        start -= 1

    end = peak

    while (
        end < len(time) - 1
        and above[end + 1]
    ):
        end += 1

    # Plateau
    plateau_stress = np.nanmean(
        phase_stress[plateau_slice]
    )

    capacity_loss = (
        calculate_capacity_loss(
            plateau_stress,
            phase_stress[imax]
        )
    )

    # Maximum plastic strain
    phase_plastic = plastic[:, mask]

    pmax = np.nanmax(
        phase_plastic
    )

    return {
        "stress": phase_stress,
        "damage": phase_damage,
        "damage_rate": phase_rate,
        "damage_rate_strain":
            phase_rate_strain,

        "first": first,

        "imax": imax,

        "peak_rate": peak,

        "avalanche_start": start,
        "avalanche_end": end,

        "plateau_stress":
            plateau_stress,

        "capacity_loss":
            capacity_loss,

        "pmax":
            pmax
    }


def analyze_all_phases(
    data,
    strain,
    time,
    plateau_slice,
    materials,
    avalanche_threshold
):
    """
    Analyze all defined material phases.

    Parameters
    ----------
    data : dict
        Dictionary containing the simulation data required for
        phase-specific analysis.

    strain : numpy.ndarray
        Global engineering strain history.

    time : numpy.ndarray
        Simulation time history.

    plateau_slice : slice
        Slice defining the time interval used for plateau
        stress calculation.

    materials : dict
        Dictionary mapping material part IDs to their names.
        Each entry has the form ``{PID: material_name}``.

    avalanche_threshold : float
        Relative threshold used to identify the avalanche interval
        in the phase-specific damage rate history.

    Returns
    -------
    dict
        Dictionary containing the analysis results for each material
        phase, indexed by material name.

    Notes
    -----
    Each material phase is analyzed independently using
    ``analyze_phase``. The material part ID and name are passed
    explicitly to the phase-specific analysis function.

    The function does not access or modify global configuration
    variables.
    """

    results = {}

    for pid, name in materials.items():

        results[name] = analyze_phase(
            pid,
            data,
            strain,
            time,
            plateau_slice,
            avalanche_threshold
        )

    return results


# ============================================================
# BASIC CONSOLE OUTPUT
# ============================================================

def print_basic_data(
    data,
    strain,
    sigma,
    H0,
    rve_mask
):

    print()
    print("=" * 60)
    print("BASIC DATA")
    print("=" * 60)

    print(
        "Number of timesteps:",
        len(data["time"])
    )

    print(
        "RVE elements:",
        np.sum(rve_mask)
    )

    print(
        "Initial height:",
        H0
    )

    print(
        "Initial strain:",
        strain[0]
    )

    print(
        "Final strain:",
        strain[-1]
    )

    print(
        "Stress range:",
        np.nanmin(sigma),
        np.nanmax(sigma)
    )


# ============================================================
# CONSOLE RESULTS
# ============================================================

def print_results(
    sigma,
    strain,
    time,
    first_deleted,
    damage,
    ultimate,
    avalanche,
    plateau,
    capacity_loss,
    max_plastic,
    phase_results,
    damage_parts,
    first_by_material
):

    print()
    print("=" * 60)
    print("EFFECTIVE PROPERTIES")
    print("=" * 60)

    print(
        "sigma_max        =",
        ultimate["stress"]
    )

    print(
        "epsilon_max      =",
        ultimate["strain"]
    )

    print(
        "time at sigma_max =",
        ultimate["time"]
    )

    print(
        "failure_step     =",
        avalanche["failure_step"]
    )

    print(
        "failure_time     =",
        avalanche["failure_time"]
    )

    print(
        "failure_strain   =",
        avalanche["failure_strain"]
    )

    print(
        "failure_damage   =",
        avalanche["failure_damage"]
    )

    print()
    print("=" * 60)
    print("FIRST DELETION")
    print("=" * 60)

    if first_deleted is not None:

        print(
            "step   =",
            first_deleted
        )

        print(
            "time   =",
            time[first_deleted]
        )

        print(
            "strain =",
            strain[first_deleted]
        )

        print(
            "D      =",
            damage[first_deleted]
        )

    else:

        print(
            "No element deletion"
        )

    print()
    print("=" * 60)
    print("CATASTROPHIC DAMAGE / AVALANCHE")
    print("=" * 60)

    print(
        "start step       =",
        avalanche["start_step"]
    )

    print(
        "start time       =",
        avalanche["start_time"]
    )

    print(
        "start strain     =",
        avalanche["start_strain"]
    )

    print(
        "peak-rate step   =",
        avalanche["peak_step"]
    )

    print(
        "peak-rate time   =",
        avalanche["failure_time"]
    )

    print(
        "peak-rate strain =",
        avalanche["failure_strain"]
    )

    print(
        "max dD/dt        =",
        avalanche["peak_rate"]
    )

    print(
        "end step         =",
        avalanche["end_step"]
    )

    print(
        "end time         =",
        avalanche["end_time"]
    )

    print(
        "end strain       =",
        avalanche["end_strain"]
    )

    print(
        "duration         =",
        avalanche["duration"]
    )

    print(
        "strain interval  =",
        avalanche["strain_interval"]
    )

    print()
    print("=" * 60)
    print("PLATEAU")
    print("=" * 60)

    print(
        "plateau time     =",
        plateau["time"]
    )

    print(
        "plateau strain   =",
        plateau["strain"]
    )

    print(
        "plateau stress   =",
        plateau["stress"]
    )

    print(
        "plateau damage   =",
        plateau["damage"]
    )

    print(
        "capacity loss    =",
        capacity_loss
    )

    print()
    print("=" * 60)
    print("MAXIMUM PLASTIC STRAIN")
    print("=" * 60)

    print(
        "plastic strain   =",
        max_plastic["strain"]
    )

    print(
        "step             =",
        max_plastic["step"]
    )

    print(
        "time             =",
        time[max_plastic["step"]]
    )

    print(
        "global element   =",
        max_plastic["element"]
    )

    print(
        "material         =",
        max_plastic["material"]
    )

    print()
    print("=" * 60)
    print("PROPERTIES BY MATERIAL")
    print("=" * 60)

    for name, r in phase_results.items():

        print()
        print(name)
        print("-" * 40)

        if r["imax"] is None:

            print(
                "phase is absent"
            )

            continue

        i = r["imax"]

        print(
            "maximum phase stress =",
            r["stress"][i]
        )

        print(
            "strain at max stress =",
            strain[i]
        )

        if r["first"] is not None:

            i_first = r["first"]

            print(
                "first deletion       = "
                f"step {i_first}, "
                f"t={time[i_first]:.8g}, "
                f"eps={strain[i_first]:.8g}"
            )

        else:

            print(
                "first deletion       = none"
            )

        print(
            "max dD/dt            =",
            r["damage_rate"][
                r["peak_rate"]
            ]
        )

        print(
            "max-rate time        =",
            time[r["peak_rate"]]
        )

        print(
            "max-rate strain      =",
            strain[r["peak_rate"]]
        )

        print(
            "avalanche start      =",
            time[r["avalanche_start"]]
        )

        print(
            "avalanche end        =",
            time[r["avalanche_end"]]
        )

        print(
            "avalanche duration   =",
            time[r["avalanche_end"]]
            -
            time[r["avalanche_start"]]
        )

        print(
            "strain interval      =",
            strain[r["avalanche_end"]]
            -
            strain[r["avalanche_start"]]
        )

        print(
            "plateau stress       =",
            r["plateau_stress"]
        )

        print(
            "capacity loss        =",
            r["capacity_loss"]
        )

        print(
            "maximum plastic strain =",
            r["pmax"]
        )


# ============================================================
# EXCEL ROW
# ============================================================

def create_excel_row(
    case,
    sigma,
    strain,
    time,
    damage,
    first_deleted,
    ultimate,
    avalanche,
    plateau,
    capacity_loss,
    max_plastic,
    damage_parts,
    first_by_material,
    phase_results
):
    """
        Create a dictionary containing global and phase-specific simulation
        results for export as a single Excel spreadsheet row.

        The function combines previously calculated mechanical response,
        damage evolution, failure, avalanche, plateau, and plastic strain
        characteristics. It also adds first-deletion information for each
        material phase and phase-specific mechanical properties.

        Parameters
        ----------
        case : pathlib.Path
            Path to the simulation case directory. The case identifier is
            obtained from the stem of the first ``.k`` file found in this
            directory.
        sigma : ndarray
            Global stress history. Included in the function interface but
            not directly used to construct the output row.
        strain : ndarray
            Global engineering strain history corresponding to the
            simulation time steps.
        time : ndarray
            Simulation time history corresponding to the data snapshots.
        damage : ndarray
            Global element-based damage fraction history.
        first_deleted : int or None
            Index of the first time step at which element deletion is
            detected in the RVE.
        ultimate : dict
            Global maximum stress data, containing ``stress``, ``strain``,
            and ``time``.
        avalanche : dict
            Global avalanche characteristics, including failure point,
            avalanche interval boundaries, duration, and strain interval.
        plateau : dict
            Global final plateau characteristics, including mean time,
            strain, stress, and damage.
        capacity_loss : float
            Global capacity loss calculated from the maximum and plateau
            stress values.
        max_plastic : dict
            Maximum effective plastic strain data, containing ``strain``,
            ``step``, ``element``, and ``material``.
        damage_parts : dict
            Dictionary mapping material phase names to their respective
            element-based damage fraction histories.
        first_by_material : dict
            Dictionary mapping material phase names to the time-step index
            of their first element deletion, or ``None`` if no deletion
            is detected in the corresponding phase.
        phase_results : dict
            Dictionary containing the analysis results for individual
            material phases. Each entry is expected to contain phase stress,
            damage-rate, avalanche, plateau, capacity loss, and maximum
            plastic strain data, as returned by ``analyze_phase``.

        Returns
        -------
        dict
            Dictionary representing one Excel spreadsheet row. The output
            contains the following groups of fields:

            **Global response and failure characteristics**

            - ``case`` : Simulation case identifier.
            - ``sigma_max`` : Maximum global stress.
            - ``epsilon_max`` : Strain at maximum global stress.
            - ``time_sigma_max`` : Time at maximum global stress.
            - ``failure_step`` : Global failure time-step index.
            - ``failure_time`` : Time corresponding to the global failure
              point.
            - ``failure_strain`` : Strain corresponding to the global
              failure point.
            - ``failure_damage`` : Global damage fraction at the failure
              point.

            **Global first-deletion characteristics**

            - ``first_deletion_step`` : Time-step index of the first
              detected element deletion.
            - ``first_deletion_time`` : Time of the first deletion.
            - ``first_deletion_strain`` : Strain at the first deletion.
            - ``first_deletion_D`` : Global damage fraction at the first
              deletion.

            If no deletion is detected, these values are set to NaN.

            **Global avalanche characteristics**

            - ``avalanche_start_time`` : Start time of the global avalanche
              interval.
            - ``avalanche_start_strain`` : Strain at the avalanche start.
            - ``avalanche_peak_rate`` : Maximum global damage rate.
            - ``avalanche_peak_time`` : Time at the maximum damage rate.
            - ``avalanche_peak_strain`` : Strain at the maximum damage rate.
            - ``avalanche_end_time`` : End time of the avalanche interval.
            - ``avalanche_end_strain`` : Strain at the avalanche end.
            - ``avalanche_duration`` : Duration of the global avalanche
              interval.
            - ``avalanche_strain_interval`` : Strain interval covered by
              the global avalanche.

            **Global plateau and capacity characteristics**

            - ``plateau_time`` : Mean time over the selected final plateau
              interval.
            - ``plateau_strain`` : Mean strain over the selected final
              plateau interval.
            - ``plateau_stress`` : Mean global stress over the selected
              final plateau interval.
            - ``plateau_damage`` : Mean global damage fraction over the
              selected final plateau interval.
            - ``capacity_loss`` : Global capacity loss.

            **Global maximum plastic strain characteristics**

            - ``maximum_plastic_strain`` : Maximum effective plastic strain.
            - ``maximum_plastic_strain_time`` : Time at which the maximum
              plastic strain occurs.
            - ``maximum_plastic_strain_element`` : Element array index
              associated with the maximum plastic strain.
            - ``maximum_plastic_strain_material`` : Material name associated
              with the maximum plastic strain.

            **First-deletion characteristics by material**

            For each material phase, four fields are generated using its
            name as a prefix:

            - ``<phase>_first_deletion_step``
            - ``<phase>_first_deletion_time``
            - ``<phase>_first_deletion_strain``
            - ``<phase>_first_deletion_D``

            If no deletion is detected in a phase, all four values are set
            to NaN.

            **Phase-specific mechanical properties**

            For each material phase, the following fields are generated
            using its name as a prefix:

            - ``<phase>_maximum_stress`` : Maximum phase stress.
            - ``<phase>_strain_at_max_stress`` : Strain at maximum phase
              stress.
            - ``<phase>_max_dD_dt`` : Maximum phase damage rate with
              respect to time.
            - ``<phase>_max_rate_time`` : Time at maximum phase damage rate.
            - ``<phase>_max_rate_strain`` : Strain at maximum phase damage
              rate.
            - ``<phase>_avalanche_start`` : Time at the beginning of the
              phase-specific avalanche interval.
            - ``<phase>_avalanche_end`` : Time at the end of the
              phase-specific avalanche interval.
            - ``<phase>_avalanche_duration`` : Duration of the phase-specific
              avalanche interval.
            - ``<phase>_avalanche_strain_interval`` : Strain interval
              covered by the phase-specific avalanche.
            - ``<phase>_plateau_stress`` : Final plateau stress of the phase.
            - ``<phase>_capacity_loss`` : Capacity loss of the phase.
            - ``<phase>_maximum_plastic_strain`` : Maximum effective
              plastic strain of the phase.

            If ``r["imax"]`` is ``None`` for a phase, all phase-specific
            mechanical property fields listed above are set to NaN.

        Notes
        -----
        - The function assembles results into a flat dictionary suitable
          for conversion into a row of a pandas DataFrame or an Excel
          spreadsheet.
        - Material-specific column names are generated dynamically from
          the keys of ``first_by_material`` and ``phase_results``.
        - Global and phase-specific first-deletion indices are converted
          into corresponding time, strain, and damage values using the
          supplied histories.
        - The phase-specific avalanche duration and strain interval are
          recalculated from the corresponding start and end indices rather
          than taken directly from the phase result dictionary.
        - The maximum plastic strain element identifier is an array index,
          not necessarily the original LS-DYNA element ID.
        - The ``sigma`` argument is included in the function signature but
          is not directly accessed in the current implementation.
        - The function does not write an Excel file; it only prepares and
          returns the dictionary representing one spreadsheet row.
    """

    row = {

        "case":
            next(case.glob("*.k")).stem,

        "sigma_max":
            ultimate["stress"],

        "epsilon_max":
            ultimate["strain"],

        "time_sigma_max":
            ultimate["time"],

        "failure_step":
            avalanche["failure_step"],

        "failure_time":
            avalanche["failure_time"],

        "failure_strain":
            avalanche["failure_strain"],

        "failure_damage":
            avalanche["failure_damage"],

        "first_deletion_step":
            (
                first_deleted
                if first_deleted is not None
                else np.nan
            ),

        "first_deletion_time":
            (
                time[first_deleted]
                if first_deleted is not None
                else np.nan
            ),

        "first_deletion_strain":
            (
                strain[first_deleted]
                if first_deleted is not None
                else np.nan
            ),

        "first_deletion_D":
            (
                damage[first_deleted]
                if first_deleted is not None
                else np.nan
            ),

        "avalanche_start_time":
            avalanche["start_time"],

        "avalanche_start_strain":
            avalanche["start_strain"],

        "avalanche_peak_rate":
            avalanche["peak_rate"],

        "avalanche_peak_time":
            avalanche["failure_time"],

        "avalanche_peak_strain":
            avalanche["failure_strain"],

        "avalanche_end_time":
            avalanche["end_time"],

        "avalanche_end_strain":
            avalanche["end_strain"],

        "avalanche_duration":
            avalanche["duration"],

        "avalanche_strain_interval":
            avalanche["strain_interval"],

        "plateau_time":
            plateau["time"],

        "plateau_strain":
            plateau["strain"],

        "plateau_stress":
            plateau["stress"],

        "plateau_damage":
            plateau["damage"],

        "capacity_loss":
            capacity_loss,

        "maximum_plastic_strain":
            max_plastic["strain"],

        "maximum_plastic_strain_time":
            time[max_plastic["step"]],

        "maximum_plastic_strain_element":
            max_plastic["element"],

        "maximum_plastic_strain_material":
            max_plastic["material"]
    }

    # --------------------------------------------------------
    # First deletion by material
    # --------------------------------------------------------

    for name, i in first_by_material.items():

        prefix = name

        if i is not None:

            row[
                f"{prefix}_first_deletion_step"
            ] = i

            row[
                f"{prefix}_first_deletion_time"
            ] = time[i]

            row[
                f"{prefix}_first_deletion_strain"
            ] = strain[i]

            row[
                f"{prefix}_first_deletion_D"
            ] = damage_parts[name][i]

        else:

            row[
                f"{prefix}_first_deletion_step"
            ] = np.nan

            row[
                f"{prefix}_first_deletion_time"
            ] = np.nan

            row[
                f"{prefix}_first_deletion_strain"
            ] = np.nan

            row[
                f"{prefix}_first_deletion_D"
            ] = np.nan

    # --------------------------------------------------------
    # Phase properties
    # --------------------------------------------------------

    for name, r in phase_results.items():

        prefix = name

        if r["imax"] is None:
            row[
                f"{prefix}_maximum_stress"
            ] = np.nan

            row[
                f"{prefix}_strain_at_max_stress"
            ] = np.nan

            row[
                f"{prefix}_max_dD_dt"
            ] = np.nan

            row[
                f"{prefix}_max_rate_time"
            ] = np.nan

            row[
                f"{prefix}_max_rate_strain"
            ] = np.nan

            row[
                f"{prefix}_avalanche_start"
            ] = np.nan

            row[
                f"{prefix}_avalanche_end"
            ] = np.nan

            row[
                f"{prefix}_avalanche_duration"
            ] = np.nan

            row[
                f"{prefix}_avalanche_strain_interval"
            ] = np.nan

            row[
                f"{prefix}_plateau_stress"
            ] = np.nan

            row[
                f"{prefix}_capacity_loss"
            ] = np.nan

            row[
                f"{prefix}_maximum_plastic_strain"
            ] = np.nan

            continue

        i = r["imax"]

        row[
            f"{prefix}_maximum_stress"
        ] = r["stress"][i]

        row[
            f"{prefix}_strain_at_max_stress"
        ] = strain[i]

        row[
            f"{prefix}_max_dD_dt"
        ] = r["damage_rate"][
            r["peak_rate"]
        ]

        row[
            f"{prefix}_max_rate_time"
        ] = time[
            r["peak_rate"]
        ]

        row[
            f"{prefix}_max_rate_strain"
        ] = strain[
            r["peak_rate"]
        ]

        row[
            f"{prefix}_avalanche_start"
        ] = time[
            r["avalanche_start"]
        ]

        row[
            f"{prefix}_avalanche_end"
        ] = time[
            r["avalanche_end"]
        ]

        row[
            f"{prefix}_avalanche_duration"
        ] = (
            time[r["avalanche_end"]]
            -
            time[r["avalanche_start"]]
        )

        row[
            f"{prefix}_avalanche_strain_interval"
        ] = (
            strain[r["avalanche_end"]]
            -
            strain[r["avalanche_start"]]
        )

        row[
            f"{prefix}_plateau_stress"
        ] = r["plateau_stress"]

        row[
            f"{prefix}_capacity_loss"
        ] = r["capacity_loss"]

        row[
            f"{prefix}_maximum_plastic_strain"
        ] = r["pmax"]

    return row


# ============================================================
# SAVE EXCEL
# ============================================================

def save_excel(
    xlsx_file,
    row
):
    """Append one calculation to properties.xlsx."""

    if xlsx_file.exists():

        wb = load_workbook(
            xlsx_file
        )

        ws = wb.active

        headers = [
            cell.value
            for cell in ws[1]
        ]

        for key in row:

            if key not in headers:

                ws.cell(
                    row=1,
                    column=ws.max_column + 1,
                    value=key
                )

                headers.append(key)

    else:

        wb = Workbook()

        ws = wb.active

        ws.title = "Properties"

        headers = list(
            row.keys()
        )

        for col, header in enumerate(
            headers,
            start=1
        ):

            ws.cell(
                row=1,
                column=col,
                value=header
            )

    new_row = ws.max_row + 1

    for col, header in enumerate(
        headers,
        start=1
    ):

        value = row.get(
            header,
            np.nan
        )

        if isinstance(
            value,
            np.generic
        ):
            value = value.item()

        ws.cell(
            row=new_row,
            column=col,
            value=value
        )

    wb.save(
        xlsx_file
    )


# ============================================================
# PLOT HELPER
# ============================================================

def save_plot(
    fig,
    results_dir,
    filename
):
    """Save figure to results directory."""

    fig.tight_layout()

    fig.savefig(
        results_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )



# ============================================================
# EXPORT PLOT DATA
# ============================================================

def save_plot_data_excel(
    results_dir,
    strain,
    time,
    sigma,
    sigma_alive,
    damage,
    damage_rate_time,
    damage_rate_strain,
    damage_parts,
    phase_results,
    avalanche,
    plateau,
    ultimate
):
    """
    Save the numerical data used by every plot to a separate
    Excel workbook. Each plot has its own worksheet.

    Every curve is stored as a pair of columns (X, Y), so
    curves with different X coordinates can coexist on one sheet.
    Plot annotations (vertical/horizontal reference lines and
    the ultimate-stress marker) are stored on a separate sheet.
    """

    output_file = results_dir / "plot_data.xlsx"

    wb = Workbook()
    ws = wb.active
    ws.title = "README"

    ws.append(["Plot data workbook"])
    ws.append(["Each numbered worksheet contains the data series used in the corresponding PNG plot."])
    ws.append(["For each curve, X and Y values are stored in adjacent columns."])
    ws.append(["Reference lines and individual markers are listed on the Annotations worksheet."])
    ws.append(["Strain: engineering strain; time: calculation time; stress: same units as the LS-DYNA model."])

    annotations = wb.create_sheet("Annotations")
    annotations.append([
        "Plot", "Type", "Label",
        "X1", "Y1", "X2", "Y2"
    ])

    def add_plot_sheet(sheet_name, series):
        sheet = wb.create_sheet(sheet_name)

        max_len = max(
            (len(np.asarray(x).reshape(-1)) for _, x, _ in series),
            default=0
        )

        headers = []
        columns = []

        for label, x_values, y_values in series:
            x_values = np.asarray(x_values).reshape(-1)
            y_values = np.asarray(y_values).reshape(-1)

            if len(x_values) != len(y_values):
                raise ValueError(
                    f"X/Y length mismatch in {sheet_name}, series {label}: "
                    f"{len(x_values)} != {len(y_values)}"
                )

            headers.extend([f"{label} - X", f"{label} - Y"])
            columns.extend([x_values, y_values])

        sheet.append(headers)

        for i in range(max_len):
            row = []
            for col in columns:
                value = col[i] if i < len(col) else None
                if value is None:
                    row.append(None)
                elif isinstance(value, (np.integer,)):
                    row.append(int(value))
                elif isinstance(value, (np.floating,)):
                    row.append(
                        float(value) if np.isfinite(value) else None
                    )
                else:
                    row.append(value)
            sheet.append(row)

        sheet.freeze_panes = "A2"
        sheet.auto_filter.ref = sheet.dimensions

    # 01. Stress-strain
    add_plot_sheet("01_stress_strain", [
        ("RVE stress-strain", strain, sigma)
    ])
    annotations.append([
        "01_stress_strain", "Point", "Maximum stress",
        float(ultimate["strain"]), float(ultimate["stress"]),
        None, None
    ])
    for label, x in [
        ("Avalanche start", avalanche["start_strain"]),
        ("Avalanche end", avalanche["end_strain"]),
        ("Failure", avalanche["failure_strain"])
    ]:
        annotations.append([
            "01_stress_strain", "Vertical line", label,
            float(x), None, float(x), None
        ])
    annotations.append([
        "01_stress_strain", "Horizontal line", "Plateau",
        None, float(plateau["stress"]), None, float(plateau["stress"])
    ])

    # 02. Damage-strain
    add_plot_sheet("02_damage_strain", [
        ("RVE damage", strain, damage)
    ])

    # 03. Damage rate-strain
    add_plot_sheet("03_damage_rate_strain", [
        ("RVE dD/depsilon", strain, damage_rate_strain)
    ])

    # 04. Damage by material
    series = [
        (name, strain, values)
        for name, values in damage_parts.items()
    ]
    series.append(("RVE", strain, damage))
    add_plot_sheet("04_damage_by_material", series)

    # 05. Stress-strain
    add_plot_sheet("05_stress_strain", [
        ("RVE stress", strain, sigma)
    ])

    # 06. Stress of surviving elements
    add_plot_sheet("06_stress_alive", [
        ("Alive elements stress", strain, sigma_alive)
    ])

    # 07. Stress and alive stress
    add_plot_sheet("07_stress_vs_alive", [
        ("All RVE elements", strain, sigma),
        ("Alive elements", strain, sigma_alive)
    ])

    # 08. Damage-time
    add_plot_sheet("08_damage_time", [
        ("RVE damage", time, damage)
    ])

    # 09. Damage-time by material
    series = [
        (name, time, values)
        for name, values in damage_parts.items()
    ]
    series.append(("RVE", time, damage))
    add_plot_sheet("09_damage_time_by_material", series)

    # 10. Damage rate-time
    add_plot_sheet("10_damage_rate_time", [
        ("RVE dD/dt", time, damage_rate_time)
    ])
    for label, x in [
        ("Avalanche start", avalanche["start_time"]),
        ("Avalanche end", avalanche["end_time"])
    ]:
        annotations.append([
            "10_damage_rate_time", "Vertical line", label,
            float(x), None, float(x), None
        ])

    # 11. Damage rate-time by material
    series = [
        (name, time, result["damage_rate"])
        for name, result in phase_results.items()
    ]
    series.append(("RVE", time, damage_rate_time))
    add_plot_sheet("11_damage_rate_time_by_mat", series)

    # 12. Damage rate-strain by material
    series = [
        (name, strain, result["damage_rate_strain"])
        for name, result in phase_results.items()
    ]
    add_plot_sheet("12_damage_rate_strain", series)

    # 13. Stress-damage
    add_plot_sheet("13_stress_damage", [
        ("Stress versus damage", damage, sigma)
    ])

    # Improve readability without changing numerical values.
    for sheet in wb.worksheets:
        for column_cells in sheet.columns:
            values = [
                len(str(cell.value))
                for cell in column_cells
                if cell.value is not None
            ]
            if values:
                width = min(max(max(values) + 2, 12), 32)
                sheet.column_dimensions[
                    column_cells[0].column_letter
                ].width = width

    wb.save(output_file)
    print(f"Plot data saved: {output_file}")


# ============================================================
# PLOTS
# ============================================================

def create_plots(
    results_dir,
    strain,
    time,
    sigma,
    sigma_alive,
    damage,
    damage_rate_time,
    damage_rate_strain,
    damage_parts,
    phase_results,
    avalanche,
    plateau,
    ultimate
):
    """
    Export the numerical data used for plotting to a structured Excel
    workbook.

    The function creates a separate worksheet for each plot, storing
    the corresponding numerical data as pairs of X and Y columns.
    This layout allows multiple curves with different X coordinates
    and lengths to be stored independently within the same worksheet.
    Plot annotations, including reference lines and individual markers,
    are collected in a dedicated worksheet.

    Parameters
    ----------
    results_dir : pathlib.Path
        Directory in which the Excel workbook is saved. The output
        file is named ``plot_data.xlsx``.
    strain : ndarray
        Global engineering strain history used as the X-coordinate
        array for strain-dependent plots.
    time : ndarray
        Simulation time history used as the X-coordinate array for
        time-dependent plots.
    sigma : ndarray
        Global RVE stress history.
    sigma_alive : ndarray
        Mean stress history calculated using only surviving RVE
        elements.
    damage : ndarray
        Global element-based damage fraction history.
    damage_rate_time : ndarray
        Time derivative of the global damage fraction.
    damage_rate_strain : ndarray
        Derivative of the global damage fraction with respect to
        engineering strain.
    damage_parts : dict
        Dictionary mapping material phase names to their respective
        damage fraction histories.
    phase_results : dict
        Dictionary containing phase-specific analysis results.
        Each entry must provide ``damage_rate`` and
        ``damage_rate_strain`` arrays.
    avalanche : dict
        Dictionary containing global avalanche characteristics,
        including start and end times, start and end strains, and
        the failure strain.
    plateau : dict
        Dictionary containing global final plateau characteristics,
        including the mean plateau stress.
    ultimate : dict
        Dictionary containing global maximum stress characteristics,
        including the corresponding stress and strain values.

    Returns
    -------
    None
        The function does not return a value. It saves the workbook
        to ``results_dir / "plot_data.xlsx"`` and prints the output
        file path.

    Raises
    ------
    ValueError
        If the X and Y arrays of any plotted data series have different
        lengths.
    OSError
        If the output workbook cannot be saved, for example because
        the destination directory does not exist or is not writable.

    Notes
    -----
    The generated workbook contains the following worksheets:

    - ``README`` : Description of the workbook structure and the
      conventions used for the stored numerical data.
    - ``Annotations`` : Plot reference lines and individual markers,
      represented by plot name, annotation type, label, and endpoint
      coordinates.
    - ``01_stress_strain`` : Global RVE stress versus engineering strain,
      including the maximum-stress marker, avalanche boundaries,
      failure marker, and plateau reference line.
    - ``02_damage_strain`` : Global damage fraction versus strain.
    - ``03_damage_rate_strain`` : Global damage rate with respect
      to strain.
    - ``04_damage_by_material`` : Damage fraction versus strain
      for individual material phases and the complete RVE.
    - ``05_stress_strain`` : Global RVE stress versus strain.
    - ``06_stress_alive`` : Stress response of surviving RVE elements.
    - ``07_stress_vs_alive`` : Comparison of stress calculated using
      all RVE elements and surviving elements only.
    - ``08_damage_time`` : Global damage fraction versus simulation time.
    - ``09_damage_time_by_material`` : Damage fraction versus time
      for individual material phases and the complete RVE.
    - ``10_damage_rate_time`` : Global damage rate with respect
      to time, including avalanche start and end reference lines.
    - ``11_damage_rate_time_by_mat`` : Damage rate with respect
      to time for individual material phases and the complete RVE.
    - ``12_damage_rate_strain`` : Damage rate with respect to strain
      for individual material phases.
    - ``13_stress_damage`` : Global stress versus global damage fraction.

    Each plot worksheet stores every data series as two adjacent
    columns: ``<label> - X`` and ``<label> - Y``. Different series
    can therefore have independent X-coordinate arrays and lengths.
    Shorter series are padded with empty cells rather than extrapolated
    or interpolated.

    NumPy arrays are flattened before export. NumPy integer and
    floating-point scalar values are converted to native Python
    numeric types. Non-finite floating-point values, including NaN
    and positive or negative infinity, are stored as empty Excel
    cells.

    The ``Annotations`` worksheet uses the columns ``Plot``,
    ``Type``, ``Label``, ``X1``, ``Y1``, ``X2``, and ``Y2``.
    Vertical and horizontal reference lines are represented by
    their endpoint coordinates, while individual markers are
    represented by a single coordinate pair.

    The function also applies basic worksheet formatting by freezing
    the first row, enabling autofilters on plot data worksheets, and
    adjusting column widths according to the contents. These
    operations do not modify the numerical data.

    The workbook is intended to preserve the numerical data underlying
    the generated plots for subsequent inspection, replotting, and
    independent analysis.
    """

    figures = []

    # --------------------------------------------------------
    # 1. Stress-strain
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(8, 6)
    )

    plt.plot(
        strain,
        sigma,
        lw=2,
        label="RVE"
    )

    plt.scatter(
        ultimate["strain"],
        ultimate["stress"],
        s=70,
        label=r"$\sigma_{max}$"
    )

    plt.axvline(
        avalanche["start_strain"],
        ls="--",
        label="Avalanche start"
    )

    plt.axvline(
        avalanche["end_strain"],
        ls="--",
        label="Avalanche end"
    )

    plt.axvline(
        avalanche["failure_strain"],
        ls=":",
        label="Failure"
    )

    plt.axhline(
        plateau["stress"],
        ls=":",
        label="Plateau"
    )

    plt.xlabel(
        "Engineering strain"
    )

    plt.ylabel(
        "Compressive stress"
    )

    plt.title(
        "Effective stress-strain response"
    )

    plt.grid(True)
    plt.legend()

    save_plot(
        fig,
        results_dir,
        "01_stress_strain.png"
    )

    figures.append(fig)

    # --------------------------------------------------------
    # 2. Original damage-strain
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(8, 6)
    )

    plt.plot(
        strain,
        damage,
        lw=2
    )

    plt.xlabel(
        "Engineering strain"
    )

    plt.ylabel(
        "Deleted fraction D"
    )

    plt.title(
        "Damage evolution"
    )

    plt.grid(True)

    save_plot(
        fig,
        results_dir,
        "02_damage_strain.png"
    )

    figures.append(fig)

    # --------------------------------------------------------
    # 3. Original damage rate
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(8, 6)
    )

    plt.plot(
        strain,
        damage_rate_strain,
        lw=2
    )

    plt.xlabel(
        "Engineering strain"
    )

    plt.ylabel(
        r"$dD/d\varepsilon$"
    )

    plt.title(
        "Damage rate"
    )

    plt.grid(True)

    save_plot(
        fig,
        results_dir,
        "03_damage_rate_strain.png"
    )

    figures.append(fig)

    # --------------------------------------------------------
    # 4. Damage by material
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(8, 6)
    )

    for name, values in damage_parts.items():

        plt.plot(
            strain,
            values,
            lw=2,
            label=name
        )

    plt.plot(
        strain,
        damage,
        "--",
        lw=2,
        label="RVE"
    )

    plt.xlabel(
        "Engineering strain"
    )

    plt.ylabel(
        "Deleted fraction D"
    )

    plt.title(
        "Damage evolution by material"
    )

    plt.grid(True)
    plt.legend()

    save_plot(
        fig,
        results_dir,
        "04_damage_by_material.png"
    )

    figures.append(fig)

    # --------------------------------------------------------
    # 5. Stress of all elements
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(8, 6)
    )

    plt.plot(
        strain,
        sigma,
        lw=2
    )

    plt.xlabel(
        "Engineering strain"
    )

    plt.ylabel(
        "Compressive stress"
    )

    plt.title(
        "RVE stress-strain response"
    )

    plt.grid(True)

    save_plot(
        fig,
        results_dir,
        "05_stress_strain.png"
    )

    figures.append(fig)

    # --------------------------------------------------------
    # 6. Stress of alive elements
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(8, 6)
    )

    plt.plot(
        strain,
        sigma_alive,
        lw=2
    )

    plt.xlabel(
        "Engineering strain"
    )

    plt.ylabel(
        "Compressive stress"
    )

    plt.title(
        "Stress of surviving elements"
    )

    plt.grid(True)

    save_plot(
        fig,
        results_dir,
        "06_stress_alive.png"
    )

    figures.append(fig)

    # --------------------------------------------------------
    # 7. Stress + alive stress
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(8, 6)
    )

    plt.plot(
        strain,
        sigma,
        lw=2,
        label="All RVE elements"
    )

    plt.plot(
        strain,
        sigma_alive,
        lw=2,
        label="Alive elements"
    )

    plt.xlabel(
        "Engineering strain"
    )

    plt.ylabel(
        "Compressive stress"
    )

    plt.title(
        "Stress and stress of surviving elements"
    )

    plt.grid(True)
    plt.legend()

    save_plot(
        fig,
        results_dir,
        "07_stress_vs_alive.png"
    )

    figures.append(fig)

    # --------------------------------------------------------
    # 8. Damage-time
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(8, 6)
    )

    plt.plot(
        time,
        damage,
        lw=2
    )

    plt.xlabel("Time")
    plt.ylabel("Deleted fraction D")

    plt.title(
        "Damage evolution in time"
    )

    plt.grid(True)

    save_plot(
        fig,
        results_dir,
        "08_damage_time.png"
    )

    figures.append(fig)

    # --------------------------------------------------------
    # 9. Damage-time by material
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(8, 6)
    )

    for name, values in damage_parts.items():

        plt.plot(
            time,
            values,
            lw=2,
            label=name
        )

    plt.plot(
        time,
        damage,
        "--",
        lw=2,
        label="RVE"
    )

    plt.xlabel("Time")
    plt.ylabel("Deleted fraction D")

    plt.title(
        "Damage evolution by material"
    )

    plt.grid(True)
    plt.legend()

    save_plot(
        fig,
        results_dir,
        "09_damage_time_by_material.png"
    )

    figures.append(fig)

    # --------------------------------------------------------
    # 10. dD/dt
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(8, 6)
    )

    plt.plot(
        time,
        damage_rate_time,
        lw=2,
        label="RVE"
    )

    plt.axvline(
        avalanche["start_time"],
        ls="--",
        label="Avalanche start"
    )

    plt.axvline(
        avalanche["end_time"],
        ls="--",
        label="Avalanche end"
    )

    plt.xlabel("Time")
    plt.ylabel(r"$dD/dt$")

    plt.title(
        "Damage rate"
    )

    plt.grid(True)
    plt.legend()

    save_plot(
        fig,
        results_dir,
        "10_damage_rate_time.png"
    )

    figures.append(fig)

    # --------------------------------------------------------
    # 11. dD/dt by material
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(8, 6)
    )

    for name, r in phase_results.items():

        plt.plot(
            time,
            r["damage_rate"],
            lw=2,
            label=name
        )

    plt.plot(
        time,
        damage_rate_time,
        "--",
        lw=2,
        label="RVE"
    )

    plt.xlabel("Time")
    plt.ylabel(r"$dD/dt$")

    plt.title(
        "Damage rate by material"
    )

    plt.grid(True)
    plt.legend()

    save_plot(
        fig,
        results_dir,
        "11_damage_rate_time_by_material.png"
    )

    figures.append(fig)

    # --------------------------------------------------------
    # 12. dD/de by material
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(8, 6)
    )

    for name, r in phase_results.items():

        plt.plot(
            strain,
            r["damage_rate_strain"],
            lw=2,
            label=name
        )

    plt.xlabel(
        "Engineering strain"
    )

    plt.ylabel(
        r"$dD/d\varepsilon$"
    )

    plt.title(
        "Damage rate with respect to strain"
    )

    plt.grid(True)
    plt.legend()

    save_plot(
        fig,
        results_dir,
        "12_damage_rate_strain_by_material.png"
    )

    figures.append(fig)

    # --------------------------------------------------------
    # 13. Stress-damage
    # --------------------------------------------------------

    fig = plt.figure(
        figsize=(8, 6)
    )

    plt.plot(
        damage,
        sigma,
        lw=2
    )

    plt.xlabel(
        "Deleted fraction D"
    )

    plt.ylabel(
        "Compressive stress"
    )

    plt.title(
        "Stress versus damage"
    )

    plt.grid(True)

    save_plot(
        fig,
        results_dir,
        "13_stress_damage.png"
    )

    figures.append(fig)

    return figures


def process_case(case, config):
    """
    Process a single LS-DYNA simulation case, perform global and
    phase-specific analysis, generate plots, and export the results.

    Coordinate the complete post-processing workflow for one LS-DYNA
    simulation case. Load the simulation data, identify the material
    phases and loading Parts, calculate global and phase-specific
    mechanical and damage characteristics, generate plots, and export
    the numerical and summary results.

    All user-defined analysis parameters and output paths are supplied
    through the ``config`` dictionary. Material and Part identifiers
    are obtained from the simulation data and the corresponding
    Part configuration.

    Plot generation and numerical plot-data export are performed
    in a temporary output directory. After successful completion
    of the output operations, this directory is renamed to the
    final results directory.

    Args:
        case (pathlib.Path):
            Path to the directory containing the LS-DYNA simulation
            results, including the ``d3plot`` file and the corresponding
            ``.k`` input file.

        config (dict):
            Analysis configuration dictionary loaded from the job
            configuration file. The dictionary must contain the
            following entries:
                - part_config (dict):
                    Configuration used to identify material phases
                    and loading plates. Contains the material PID
                    mapping and the top and bottom loading plate IDs.

                - results_dir (pathlib.Path):
                    Root directory under which the output directory
                    for the simulation case is created.

                - xlsx_file (pathlib.Path):
                    Path to the summary Excel workbook.

                - contact_tolerance (float):
                    Geometric tolerance used to identify the loading
                    plate contact surfaces.

                - avalanche_threshold (float):
                    Relative threshold used to identify the avalanche
                    interval.

                - plateau_fraction (float):
                    Fraction of the final simulation interval used
                    to calculate the plateau response.

                - show_plots (bool):
                    If True, displays the generated plots. Otherwise,
                    closes the generated Matplotlib figures after
                    processing.

    Returns:
        None:
            The function does not return a value. Results are reported
            to the console and exported to the configured output
            locations.

    Notes:
        The processing workflow consists of the following stages:

        1. **Data loading and Part identification**
            - Loads the simulation data using ``load_data``.
            - Identifies material phases and loading plates using
              ``identify_parts_from_data`` and
              ``config["part_config"]``.
            - Stores the material mapping, RVE Part identifiers,
              and loading plate identifiers as local variables.

        2. **Global mechanical response**
            - Calculates engineering strain using the identified
              loading plates and the configured contact tolerance.
            - Calculates the global RVE stress response using
              ``calculate_global_stress``.
            - Evaluates the stress response of surviving elements
              using ``calculate_alive_stress``.

        3. **Global damage analysis**
            - Calculates the global element-based damage fraction
              and its derivatives with respect to time and strain.
            - Calculates damage evolution separately for individual
              material phases using ``calculate_damage_by_material``.
            - Determines the first element deletion step for the
              complete RVE and individual material phases.
            - Evaluates the global avalanche characteristics.

        4. **Global mechanical and failure characteristics**
            - Determines the maximum global stress and its
              corresponding time and strain using
              ``calculate_ultimate``.
            - Calculates the final plateau response using
              ``calculate_plateau``.
            - Evaluates the global capacity loss using the maximum
              and plateau stress values.
            - Determines the maximum effective plastic strain and
              its associated element and material phase using
              ``calculate_max_plastic``.

        5. **Phase-specific analysis**
            - Evaluates stress, damage evolution, damage rates,
              avalanche intervals, plateau stress, capacity loss,
              and maximum effective plastic strain for individual
              material phases using ``analyze_all_phases``.

        6. **Console reporting and summary data preparation**
            - Prints basic simulation information and calculated
              results.
            - Creates a dictionary containing global and
              phase-specific results using ``create_excel_row``.

        7. **Temporary output directory preparation**
            - Determines the final case results directory using
              ``prepare_output``.
            - Creates a temporary directory by appending ``_tmp``
              to the name of the final results directory.
            - Removes an existing temporary directory, if present,
              before creating a new one.

        8. **Plot generation and numerical data export**
            - Generates plots using ``create_plots`` and saves
              them in the temporary output directory.
            - Exports the numerical data underlying the plots
              to ``plot_data.xlsx`` using ``save_plot_data_excel``.

        9. **Summary workbook update and output commit**
            - Appends the case-level results to the summary Excel
              workbook using ``save_excel`` and ``config["xlsx_file"]``.
            - Removes the existing final results directory, if present.
            - Renames the temporary directory to the final results
              directory after successful completion of the preceding
              output operations.

        The function does not modify global configuration variables.
        All configuration values are accessed through ``config``,
        while simulation-specific Part identifiers and material
        mappings remain local to the current case.

        The temporary output directory is created by appending
        ``_tmp`` to the name of the final results directory.
        If a directory with that name already exists, it is removed
        before the new temporary directory is created.

        Exception handling for the output stage covers plot generation,
        numerical plot-data export, summary workbook update, and final
        output directory replacement. If an exception occurs within
        this stage, the temporary directory is removed, if it exists,
        and the exception is re-raised.

        The simulation data loading, mechanical and damage analysis,
        console reporting, summary row preparation, and temporary
        directory initialization take place before the output-stage
        exception handler.

        The summary Excel workbook is updated before the temporary
        directory is renamed to the final results directory.
        Therefore, failure during the final directory replacement
        may occur after the summary workbook has already been modified.

        The existing final results directory is removed before the
        temporary directory is renamed. Consequently, if the rename
        operation fails, the previous results directory may already
        have been lost.

        Plot display and figure cleanup are handled in the ``finally``
        block. If ``config["show_plots"]`` is True, the generated plots
        are displayed using ``plt.show()``. Otherwise, the individual
        figures and all remaining Matplotlib figures are closed.
    """

    # --------------------------------------------------------
    # Load simulation data and identify parts
    # --------------------------------------------------------

    data = load_data(case)

    (
        materials,
        rve_parts,
        top_part,
        bottom_part
    ) = identify_parts_from_data(
        data,
        config["part_config"]
    )

    # --------------------------------------------------------
    # Prepare output paths
    # --------------------------------------------------------

    results_dir = prepare_output(
        case,
        config["results_dir"]
    )

    # --------------------------------------------------------
    # Global mechanical response
    # --------------------------------------------------------

    strain, H0 = calculate_strain(
        data,
        top_part,
        bottom_part,
        config["contact_tolerance"]
    )

    sigma, sigma_rve, rve_mask = (
        calculate_global_stress(
            data,
            rve_parts
        )
    )

    sigma_alive, alive_rve = (
        calculate_alive_stress(
            sigma_rve,
            data["alive"],
            rve_mask
        )
    )

    # --------------------------------------------------------
    # Global damage
    # --------------------------------------------------------

    damage_data = calculate_damage(
        alive_rve,
        data["time"],
        strain
    )

    damage = damage_data["damage"]

    damage_rate_time = (
        damage_data["damage_rate_time"]
    )

    damage_rate_strain = (
        damage_data["damage_rate_strain"]
    )

    # --------------------------------------------------------
    # Damage by material
    # --------------------------------------------------------

    damage_parts = (
        calculate_damage_by_material(
            data,
            materials
        )
    )

    # --------------------------------------------------------
    # First deletion
    # --------------------------------------------------------

    first_deleted = (
        find_first_deletion(
            damage
        )
    )

    first_by_material = (
        find_first_deletion_by_material(
            damage_parts
        )
    )

    # --------------------------------------------------------
    # Ultimate stress
    # --------------------------------------------------------

    ultimate = calculate_ultimate(
        sigma,
        strain,
        data["time"]
    )

    # --------------------------------------------------------
    # Avalanche
    # --------------------------------------------------------

    avalanche = find_avalanche(
        damage_rate_time,
        damage,
        strain,
        data["time"],
        config["avalanche_threshold"]
    )

    # --------------------------------------------------------
    # Plateau
    # --------------------------------------------------------

    plateau = calculate_plateau(
        sigma,
        damage,
        data["time"],
        strain,
        config["plateau_fraction"]
    )

    capacity_loss = (
        calculate_capacity_loss(
            plateau["stress"],
            ultimate["stress"]
        )
    )

    # --------------------------------------------------------
    # Maximum plastic strain
    # --------------------------------------------------------

    max_plastic = (
        calculate_max_plastic(
            data,
            materials
        )
    )

    # --------------------------------------------------------
    # Phase analysis
    # --------------------------------------------------------

    phase_results = (
        analyze_all_phases(
            data,
            strain,
            data["time"],
            plateau["slice"],
            materials,
            config["avalanche_threshold"]
        )
    )

    # --------------------------------------------------------
    # Console
    # --------------------------------------------------------

    print_basic_data(
        data,
        strain,
        sigma,
        H0,
        rve_mask
    )

    print_results(
        sigma,
        strain,
        data["time"],
        first_deleted,
        damage,
        ultimate,
        avalanche,
        plateau,
        capacity_loss,
        max_plastic,
        phase_results,
        damage_parts,
        first_by_material
    )

    row = create_excel_row(
        case,
        sigma,
        strain,
        data["time"],
        damage,
        first_deleted,
        ultimate,
        avalanche,
        plateau,
        capacity_loss,
        max_plastic,
        damage_parts,
        first_by_material,
        phase_results
    )

    # --------------------------------------------------------
    # Temporary output directory
    # --------------------------------------------------------

    temp_results_dir = results_dir.with_name(
        results_dir.name + "_tmp"
    )

    if temp_results_dir.exists():
        shutil.rmtree(temp_results_dir)

    temp_results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    figures = []

    try:

        # ----------------------------------------------------
        # Create plots into temporary directory
        # ----------------------------------------------------

        figures = create_plots(
            temp_results_dir,
            strain,
            data["time"],
            sigma,
            sigma_alive,
            damage,
            damage_rate_time,
            damage_rate_strain,
            damage_parts,
            phase_results,
            avalanche,
            plateau,
            ultimate
        )

        # ----------------------------------------------------
        # Export numerical data used to build the plots
        # ----------------------------------------------------

        save_plot_data_excel(
            temp_results_dir,
            strain,
            data["time"],
            sigma,
            sigma_alive,
            damage,
            damage_rate_time,
            damage_rate_strain,
            damage_parts,
            phase_results,
            avalanche,
            plateau,
            ultimate
        )

        # ----------------------------------------------------
        # Save Excel
        # ----------------------------------------------------

        save_excel(
            config["xlsx_file"],
            row
        )

        # ----------------------------------------------------
        # Commit plots
        # ----------------------------------------------------

        if results_dir.exists():
            shutil.rmtree(results_dir)

        temp_results_dir.rename(
            results_dir
        )

    except Exception:

        if temp_results_dir.exists():
            shutil.rmtree(
                temp_results_dir
            )

        raise

    finally:

        if config["show_plots"]:

            plt.show()

        else:

            for fig in figures:
                plt.close(fig)

            plt.close("all")


# ============================================================
# MAIN
# ============================================================

def main():

    config = load_job_config(
        Path(__file__).with_name("analysis_job.txt")
    )

    cases_dir = config["cases_dir"]

    cases = sorted(
        p.parent
        for p in cases_dir.rglob("d3plot")
        if p.is_file()
        and len(list(p.parent.glob("*.k"))) == 1
    )

    if not cases:

        print("No cases with d3plot found in:")
        print(cases_dir)

        return

    print()
    print("=" * 60)
    print("BATCH ANALYSIS")
    print("=" * 60)

    print(
        "Cases found:",
        len(cases)
    )

    for number, case in enumerate(
        cases,
        start=1
    ):

        print()
        print("=" * 60)
        print(
            f"CASE {number}/{len(cases)}: "
            f"{case.name}"
        )
        print("=" * 60)

        try:

            process_case(
                case,
                config
            )

        except Exception as exc:

            print()
            print(
                f"ERROR in case {case.name}:"
            )

            print(exc)

            continue

    print()
    print("=" * 60)
    print("BATCH ANALYSIS FINISHED")
    print("=" * 60)

    print(
        "Excel:",
        config["xlsx_file"]
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
