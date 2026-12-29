import os
import argparse

# =========================================================
# 1. AUXILIARY FUNCTIONS FOR COMMENT-ACCOUNTABLE PARSE
# =========================================================

def read_k_blocks(filepath):
    """Splits .k file into blocks by keywords (*KEYWORD)."""
    blocks = []
    current_kw = None
    current_lines = []

    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith('*') and not stripped.startswith('*$'):
                if current_kw is not None:
                    blocks.append((current_kw, current_lines))
                current_kw = stripped.split()[0].upper()
                current_lines = [line]
            else:
                if current_kw is not None:
                    current_lines.append(line)
        if current_kw is not None:
            blocks.append((current_kw, current_lines))

    return blocks


def get_non_comment_lines(lines):
    """Returns the block lines without comments and empty lines."""
    return [l for l in lines[1:] if l.strip() and not l.strip().startswith('$')]


def parse_part_info(lines):
    """Extracts PID, SECID, MID from the *PART block, ignoring comments."""
    nc = get_non_comment_lines(lines)
    if not nc:
        return None

    card_line = nc[0]
    if len(nc) >= 2:
        test_str = nc[1].replace(',', ' ').strip()
        tokens = test_str.split()
        if tokens and tokens[0].isdigit():
            card_line = nc[1]

    try:
        if ',' in card_line:
            parts = [p.strip() for p in card_line.split(',')]
            pid = int(parts[0])
            secid = int(parts[1]) if len(parts) > 1 and parts[1] else 1
            mid = int(parts[2]) if len(parts) > 2 and parts[2] else 1
        else:
            pid = int(card_line[:10].strip())
            secid = int(card_line[10:20].strip()) if len(card_line) >= 20 and card_line[10:20].strip() else 1
            mid = int(card_line[20:30].strip()) if len(card_line) >= 30 and card_line[20:30].strip() else 1
        return {'pid': pid, 'secid': secid, 'mid': mid}
    except ValueError:
        return None


def parse_mat_mid(lines):
    """Extracts MID from *MAT_* card."""
    kw = lines[0].strip().upper()
    nc = get_non_comment_lines(lines)
    if not nc:
        return None

    data_line = nc[1] if kw.endswith('_TITLE') and len(nc) > 1 else nc[0]

    try:
        val = data_line.split(',')[0].strip() if ',' in data_line else data_line[:10].strip()
        return int(val)
    except ValueError:
        return None


def parse_element_pid_and_nodes(line):
    line = line.strip()

    if not line or line.startswith('$'):
        return None, None, []

    try:
        # Support for comma-separated entries
        if ',' in line:
            parts = [p.strip() for p in line.split(',')]
            parts = [p for p in parts if p]

        # Records with fixed-width fields,
        # in which there are spaces between values
        else:
            parts = line.split()

        if len(parts) < 3:
            return None, None, []

        eid = int(parts[0])
        pid = int(parts[1])
        nids = [int(p) for p in parts[2:]]

        return eid, pid, nids

    except (ValueError, IndexError):
        return None, None, []


# =========================================================
# 2. BASIC FILE PROCESSING PROCESS
# =========================================================

def process_batch(input_folder, master_filepath, output_folder, buffer_pid=None):
    os.makedirs(output_folder, exist_ok=True)

    print(f"--> Reading the reference file: {master_filepath}")
    master_blocks = read_k_blocks(master_filepath)

    # Lists of blocks from the standard
    control_blocks = []
    database_blocks = []
    boundary_blocks = []
    contact_blocks = []
    curve_blocks = []
    section_blocks = []
    master_set_nodes = []  # *SET_NODE_* (top_nodes, bottom_nodes, etc.) are automatically collected here.

    master_parts = {}  # pid -> (lines, secid, mid)
    master_mats = {}  # mid -> lines

    plate_pids = set()
    buffer_pids = set()

    # All additional elements and nodes extracted from Master
    extra_elem_lines = []
    extra_nids = set()

    # First pass: collecting PART and MAT
    for kw, lines in master_blocks:
        if kw.startswith('*MAT_'):
            mid = parse_mat_mid(lines)
            if mid is not None:
                master_mats[mid] = lines

        elif kw.startswith('*PART'):
            pinfo = parse_part_info(lines)
            if pinfo:
                master_parts[pinfo['pid']] = (
                    lines, pinfo['secid'], pinfo['mid']
                )

    # We define the last two PARTs in Master - plates
    master_part_ids = sorted(master_parts.keys())

    if len(master_part_ids) < 2:
        raise ValueError(
            "The Master file must contain at least two PARTs to define the slabs."
        )

    plate_pids = set(master_part_ids[-2:])

    print("--> Automatically identified slabs:")
    print(f"    Top plate: PID {master_part_ids[-2]}")
    print(f"    Bottom plate: PID {master_part_ids[-1]}")

    # Determine the PID of the buffer zone
    if buffer_pid is not None:
        if buffer_pid not in master_parts:
            raise ValueError(
                f"Buffer zone PID {buffer_pid} missing from Master file."
            )

        if buffer_pid in plate_pids:
            raise ValueError(
                f"Buffer zone PID {buffer_pid} matches the PID of one of the plates."
            )

        buffer_pids.add(buffer_pid)

        print(f"--> Buffer zone: PID {buffer_pid}")
    else:
        print("--> Buffer zone is not specified.")

    # All PIDs for which geometry needs to be extracted from Master
    extra_pids = plate_pids.union(buffer_pids)

    # Second pass: collect the remaining cards and extract the slab elements
    for kw, lines in master_blocks:
        if kw.startswith('*CONTROL_'):
            control_blocks.append(lines)
        elif kw.startswith('*DATABASE_'):
            database_blocks.append(lines)
        elif kw.startswith('*BOUNDARY_'):
            boundary_blocks.append(lines)
        elif kw.startswith('*CONTACT_'):
            contact_blocks.append(lines)
        elif kw.startswith('*DEFINE_CURVE'):
            curve_blocks.append(lines)
        elif kw.startswith('*SECTION_'):
            section_blocks.append(lines)
        elif kw.startswith('*SET_NODE'):
            master_set_nodes.append(lines)


        elif kw.startswith('*ELEMENT_'):

            elem_chunk = [lines[0]]

            has_extra_elems = False

            for l in lines[1:]:

                eid, pid, nids = parse_element_pid_and_nodes(l)

                if pid in extra_pids:
                    elem_chunk.append(l)

                    extra_nids.update(nids)

                    has_extra_elems = True

            if has_extra_elems:
                extra_elem_lines.append(elem_chunk)

    # Extracting slab nodes from the Master file
    plate_node_lines = []

    for kw, lines in master_blocks:
        if kw == '*NODE':
            for l in lines[1:]:
                if l.strip() and not l.strip().startswith('$'):
                    try:
                        nid = (
                            int(l.split(',')[0].strip())
                            if ',' in l
                            else int(l[:8].strip())
                        )

                        if nid in extra_nids:
                            plate_node_lines.append(l)

                    except ValueError:
                        pass

    print("--> Diagnostics of slab extraction:")
    print(f"    PID of the plates: {sorted(plate_pids)}")
    print(f"    PID of the buffer zone: {sorted(buffer_pids)}")
    print(f"    Total additional PID: {sorted(extra_pids)}")
    print(f"    Additional element blocks: {len(extra_elem_lines)}")
    print(f"    Additional nodes found: {len(extra_nids)}")
    print(
        f"    Additional element rows: "
        f"{sum(len(block) - 1 for block in extra_elem_lines)}"
    )
    print(f"    Extracted lines NODE: {len(plate_node_lines)}")

    print("\n--> Checking element recognition:")

    for kw, lines in master_blocks:
        if kw.startswith('*ELEMENT_'):
            print(f"\nCard: {kw}")

            parsed_count = 0
            matched_count = 0

            for l in lines[1:]:
                if not l.strip() or l.lstrip().startswith('$'):
                    continue

                eid, pid, nids = parse_element_pid_and_nodes(l)

                if pid is not None:
                    parsed_count += 1

                if pid in plate_pids:
                    matched_count += 1

                if parsed_count <= 3:
                    print(f"  Original string: {l.rstrip()!r}")
                    print(f"  Result: EID={eid}, PID={pid}, NODES={nids}")

            print(f"  Elements recognized: {parsed_count}")
            print(f"  Plate elements: {matched_count}")


    # Search for RVE files
    rve_files = [f for f in os.listdir(input_folder) if f.endswith('.k') and f != os.path.basename(master_filepath)]
    print(f"--> RVE files found: {len(rve_files)}")

    for fname in rve_files:
        in_path = os.path.join(input_folder, fname)
        out_path = os.path.join(output_folder, fname)

        target_blocks = read_k_blocks(in_path)

        target_nodes = []
        target_elements = []
        target_seg_sets = []
        active_rve_pids = set()

        for kw, lines in target_blocks:
            if kw == '*NODE':
                target_nodes.append(lines)
            elif kw.startswith('*ELEMENT_'):
                target_elements.append(lines)
                for l in lines[1:]:
                    _, pid, _ = parse_element_pid_and_nodes(l)
                    if pid is not None:
                        active_rve_pids.add(pid)
            elif kw.startswith('*SET_SEGMENT'):
                target_seg_sets.append(lines)

        all_active_pids = active_rve_pids.union(extra_pids)

        used_mids = set()
        part_blocks_to_write = []

        for pid in sorted(all_active_pids):
            if pid in master_parts:
                part_lines, secid, mid = master_parts[pid]
                part_blocks_to_write.append(part_lines)
                used_mids.add(mid)
            else:
                print(f"  Attention [{fname}]: PID {pid} missing from Master!")

        # Writing the resulting file
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write("*KEYWORD\n*TITLE\nEnriched RVE Assembly\n")

            # 1. System cards from Master
            for blk in control_blocks + database_blocks + curve_blocks + boundary_blocks:
                f.writelines(blk)

            # 2. Segments from RVE + Node sets (top_nodes/bottom_nodes) from Master + Contacts + Sections
            for blk in target_seg_sets + master_set_nodes + contact_blocks + section_blocks:
                f.writelines(blk)

            # 3. Material cards
            for mid in sorted(used_mids):
                if mid in master_mats:
                    f.writelines(master_mats[mid])
                else:
                    print(f"  Error [{fname}]: Material MID {mid} not found in the Master!")

            # 4. PART cards (RVE + Plates 6 и 7)
            for blk in part_blocks_to_write:
                f.writelines(blk)

            # 5. Nodes (RVE + Plates)
            for blk in target_nodes:
                f.writelines(blk)
            if plate_node_lines:
                f.write("*NODE\n")
                f.writelines(plate_node_lines)

            # 6. Elements (RVE + Plates + Buffer Zone)
            for blk in target_elements:
                f.writelines(blk)

            for blk in extra_elem_lines:
                f.writelines(blk)

            f.write("*END\n")

        print(f" [Successfully]: {fname} -> {out_path}")


# =========================================================
# 3. ENTRY POINT
# =========================================================

def main():
    """Parse command-line arguments and run batch RVE assembly."""

    parser = argparse.ArgumentParser(
        description=(
            "Assemble LS-DYNA RVE models using a master keyword file. "
            "Adds plate geometry and an optional buffer region."
        )
    )

    parser.add_argument(
        "--input-dir",
        type=str,
        default="./input",
        help="Directory containing source RVE .k files."
    )

    parser.add_argument(
        "--master",
        type=str,
        default="./RVE_master.k",
        help="Path to the master LS-DYNA keyword file."
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="./out",
        help="Directory for assembled output files."
    )

    parser.add_argument(
        "--buffer-pid",
        type=int,
        default=None,
        help="PID of the optional buffer region in the master file."
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed element parsing diagnostics."
    )

    args = parser.parse_args()

    try:
        process_batch(
            input_folder=args.input_dir,
            master_filepath=args.master,
            output_folder=args.output_dir,
            buffer_pid=args.buffer_pid
        )

    except (FileNotFoundError, ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

