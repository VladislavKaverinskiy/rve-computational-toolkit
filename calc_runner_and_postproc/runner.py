
import argparse
import subprocess
from pathlib import Path


def calculation_finished(work_dir):
    """
    Check whether an LS-DYNA calculation has terminated normally.

    Searches for message files (mes*) in the specified working directory
    and checks their contents for LS-DYNA normal termination markers.

    Parameters
    ----------
    work_dir : pathlib.Path
        Directory containing the LS-DYNA message files.

    Returns
    -------
    bool
        True if at least one message file contains a normal termination
        marker, False otherwise.
    """

    message_files = sorted(work_dir.glob("mes*"))

    if not message_files:
        return False

    termination_markers = (
        "Normal termination",
        "NORMAL TERMINATION",
        "N o r m a l    t e r m i n a t i o n",
    )

    for message_file in message_files:

        try:
            text = message_file.read_text(errors="ignore")
        except Exception:
            continue

        if any(marker in text for marker in termination_markers):
            return True

    return False


def positive_int(value):
    """Parse a strictly positive integer command-line argument."""

    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"Invalid integer value: {value}"
        )

    if number <= 0:
        raise argparse.ArgumentTypeError(
            "Value must be greater than zero."
        )

    return number


def parse_arguments():
    """
    Parse command-line arguments controlling LS-DYNA calculations.

    Returns
    -------
    argparse.Namespace
        Parsed command-line parameters.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Run LS-DYNA calculations for all input files "
            "found recursively in the specified directory."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--root-dir",
        type=Path,
        default=Path(r"E:\LS_projects\ML_RVE\rve_it_3"),
        help="Root directory for recursive search of LS-DYNA input files.",
    )

    parser.add_argument(
        "--lsrun-bat",
        type=Path,
        default=Path(
            r"E:\Program Files\ansys\v231\ansys\bin\winx64"
            r"\lsprepost48\LS-Run 1.0\lsdynamsvar.bat"
        ),
        help="Path to the LS-DYNA environment initialization batch file.",
    )

    parser.add_argument(
        "--solver",
        type=Path,
        default=Path(
            r"E:\Program Files\ansys\v231\ansys\bin\winx64"
            r"\lsdyna_mpp_sp_msmpi.exe"
        ),
        help="Path to the LS-DYNA solver executable.",
    )

    parser.add_argument(
        "--ncpu",
        type=positive_int,
        default=64,
        help="Number of MPI processes.",
    )

    parser.add_argument(
        "--memory",
        type=str,
        default="200m",
        help="Memory allocation parameter passed to LS-DYNA.",
    )

    parser.add_argument(
        "--pattern",
        type=str,
        default="*.k",
        help="File pattern used to search for LS-DYNA input files.",
    )

    return parser.parse_args()


def main():

    args = parse_arguments()

    root_dir = args.root_dir.resolve()
    lsrun_bat = args.lsrun_bat.resolve()
    solver = args.solver.resolve()

    # =========================================================
    # VALIDATION
    # =========================================================

    if not root_dir.is_dir():
        raise FileNotFoundError(
            f"Root directory does not exist: {root_dir}"
        )

    if not lsrun_bat.is_file():
        raise FileNotFoundError(
            f"LS-DYNA batch file does not exist: {lsrun_bat}"
        )

    if not solver.is_file():
        raise FileNotFoundError(
            f"LS-DYNA solver executable does not exist: {solver}"
        )

    # =========================================================
    # FIND INPUT FILES
    # =========================================================

    k_files = sorted(
        root_dir.rglob(args.pattern)
    )

    print(
        f"Found {len(k_files)} LS-DYNA input files "
        f"in {root_dir}."
    )

    if not k_files:
        raise RuntimeError(
            f"No input files matching '{args.pattern}' "
            f"found in {root_dir}."
        )

    # =========================================================
    # RUN CALCULATIONS
    # =========================================================

    for i, input_file in enumerate(k_files, 1):

        work_dir = input_file.parent

        if calculation_finished(work_dir):

            print(
                f"SKIP: calculation already finished: "
                f"{input_file}"
            )

            continue

        print()
        print("=" * 80)
        print(f"[{i}/{len(k_files)}]")
        print(f"Input : {input_file}")
        print(f"Work  : {work_dir}")
        print(f"CPUs  : {args.ncpu}")
        print(f"Memory: {args.memory}")
        print("=" * 80)

        command = (
            f'call "{lsrun_bat}" '
            f'&& mpiexec '
            f'-np {args.ncpu} '
            f'-aa '
            f'-a "{solver}" '
            f'i="{input_file.name}" '
            f'memory={args.memory}'
        )

        print("Running:")
        print(command)

        result = subprocess.run(
            command,
            cwd=work_dir,
            shell=True,
        )

        if result.returncode != 0:

            print(
                f"!!! ERROR: {input_file.name} "
                f"returned code {result.returncode}"
            )

        elif calculation_finished(work_dir):

            print(
                f"Finished successfully: {input_file.name}"
            )

        else:

            print(
                f"WARNING: {input_file.name} "
                f"returned code 0, but normal termination "
                f"was not detected."
            )

    print("\nAll calculations processed.")


if __name__ == "__main__":
    main()
