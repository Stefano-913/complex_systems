import json

from ..handle_config_file import build_config_file

""" Test helper functions to simulate configuration and matrix files.

    In a temporary directory ("tmp_path"), these functions create the
    configuration file and the matrix files that the functions under
    test are expected to read.

    Functions
    ---------
    write_matrix_files
        Write matrix files and reference them in the configuration.

    save_config
        Save the configuration parameters to a JSON file.

    setup_seeds
        Setup individual matrix seeds in the configuration file.

    simulate_config_file
        Create both the configuration file and the matrix files.
"""


def write_matrix_files(matrix_dict, matrices_directory, config_params):
    """ Saves a matrix in a file and points at said file in the
        configuration file ('config_params').

        Parameters
        ----------
        matrix_dict : dict[str, str]
            Dictionary that links each file name to the string version
            of the matrix it contains.
            String version is expected to be in Python's list format
            e.g. {"adjacency": "[[1, 2], [3, 4]]"}

        matrices_directory : pathlib.Path
            Directory where the matrix files are written (reated if missing).

        config_params : dict
            Configuration dictionary where the name of each matrix file is
            written (under the
            `config_params["matrices"][matrix_name]["file_name"]` entry).

        Returns
        -------
        None
            config_params is modified in place.
    """

    matrices_directory.mkdir(parents=True, exist_ok=True)

    for matrix_name, matrix in matrix_dict.items():
        file_name = f"{matrix_name}.json"
        (matrices_directory / file_name).write_text(matrix)
        config_params["matrices"][matrix_name]["file_name"] = file_name


def save_config(config_params, config_directory, file_name):
    """ Save configuration parameters to a JSON file.

        'config_params' is expected to contain
        "mtx_files_directory" as key containing the
        path to the matrix files' directory .

        Parameters
        ----------
        config_params : dict
            Configuration file.

        config_directory : pathlib.Path
            Directory in which the configuration file is saved.

        file_name : str
            Name of the JSON file to write.

        Returns
        -------
        None
    """
    # Since the JSON format is incompatible with Paths, one
    # needs to convert the Paths to string before the save

    matrices_directory = config_params["mtx_files_directory"]

    if matrices_directory is None:
        config_params_for_json = config_params
    else:
        config_params_for_json = {
            **config_params,
            "mtx_files_directory": str(matrices_directory)
            }

    with open(config_directory / file_name, "w") as f:
        json.dump(config_params_for_json, f)


def setup_seeds(seeds_dict, config_params):
    """ Sets the seed of each matrix in the configuration file.

        If a seed in 'seeds_dict' is None, the corresponding matrix
        will be skipped and the default value of its seed will be left.

        'config_params' is expected to follow the given structure:

        { ....
            { "matrices":
                {<matrix_name>:
                    {"params":
                        {"seed": <seed_value, default=None>
                        }
                    }
                }
            }
        }

        Parameters
        ----------
        seeds_dict : dict[str, int | None]
            Dictionary that links each matrix name to its seed.

        config_params : dict
            Configuration dictionary, modified in place.

        Returns
        -------
        None
    """
    for matrix, seed in seeds_dict.items():
        if seed is None:
            continue

        config_params["matrices"][matrix]["params"]["seed"] = seed


def simulate_config_file(tmp_path,
                         matrix_dict,
                         no_of_nodes=None,
                         file_name="matrix_config.json",
                         seeds_dict={}):

    """ Create a configuration file and matrix files in tmp_path
        so that they can later be recovered from the functions to test.
        Config_file will be created under tmp_path/file, while the
        matrix files will be under tmp_path/matrices next to it.

        Directory layout created is the following:

        tmp_path/
        ├── file/
        │   └── <config_param>.json
        └── matrices/
            └── <matrix_file>.json

        Parameters
        ----------
        tmp_path : pathlib.Path
            Temporary path (e.g. pytest's "tmp_path") where the
            files will be located.

        matrix_dict : dict[str, str]
            Dictionary that links each file name to the string version
            of the matrix it contains.
            String version is expected to be in Python's list format
            e.g. {"adjacency": "[[1, 2], [3, 4]]"}

        no_of_nodes : int, default=0
            Entry to be put in the configuration file in
            'config_params["number_of_nodes"]`.

        file_name : str, default="matrix_config.json"
            Name of the configuration file to be created.

        Returns
        -------
        config_params : dict
            The final version of the configuration file.

        matrices_directory : pathlib.Path
            The directory containing the matrix files.

        Returns (config_params, matrices_directory) for better testing.
    """

    config_directory = tmp_path / "file"
    build_config_file(file_name=file_name, relative_path=config_directory)

    with open(config_directory / file_name) as f:
        config_params = json.load(f)

        matrices_directory = tmp_path / "matrices"
        config_params["mtx_files_directory"] = matrices_directory

        write_matrix_files(matrix_dict, matrices_directory, config_params)
        setup_seeds(seeds_dict, config_params)

        if no_of_nodes is not None:
            config_params["number_of_nodes"] = no_of_nodes

    save_config(config_params, config_directory, file_name)

    return config_params, matrices_directory
