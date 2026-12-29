from multiprocessing import freeze_support
from rve_generator import RVEGenerator


def main():

    # =========================================================
    # TEST 1: DENDRITIC STRUCTURE
    # =========================================================

    config = {

        "file_name": "dendritic_none_75_p4_100",

        "L": 1.05,
        "cell_size": 0.35,

        "nx": 75,
        "ny": 74,
        "nz": 75,

        "structure_type": "dendritic",

        "use_pores": False,

        "dendritic_volume_fraction": 0.25,

        "use_dendrite_boundaries": False,

        "n_dendrites_min": 100,
        "n_dendrites_max": 1000,

        "use_interface_smoothing": True,

        "smoothing_iterations": 30,

        "seed": 42,

    }

    generator = RVEGenerator(config)
    generator.run()


    # =========================================================
    # TEST 2: GYROID STRUCTURE (CONFIG IN CONSTRUCTOR)
    # =========================================================

    generator = RVEGenerator({

        "file_name": "gyroid_sample",

        "L": 1.05,

        "nx": 100,
        "ny": 100,
        "nz": 100,

        "structure_type": "gyroid",

        "use_pores": True,
        "target_porosity": 0.35,

    })

    generator.run()


    # =========================================================
    # TEST 3: GYROID STRUCTURE (SET_PARAMETERS)
    # =========================================================

    generator = RVEGenerator()

    generator.set_parameters(
        structure_type="gyroid",
        use_pores=True,
        target_porosity=0.35,
    )

    generator.run()


if __name__ == "__main__":
    freeze_support()
    main()



