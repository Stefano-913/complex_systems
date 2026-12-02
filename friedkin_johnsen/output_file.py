""" Write results of simulation to separate file.

    The following function is thought as the main output after
    a run of simulations ended.

    .. rubric:: Functions

    write_output_file
        Writes the results of the simulations as a nested dictionary in
        a JSON file.
        If possible, it avoids overwriting previously existing
        files and can create directories to host the results.
"""

import json
from pathlib import Path

import numpy as np


def output_file_name(output_path: Path,
                     max_index: int = 999) -> Path:
    """ Return a valid file path that avoids accidental overwrites
        of pre-existing files.

        If 'output_path' already holds a file, the destination name is
        changed to:
        <stem>_<i><suffix>, with "i" the first available index

        (e.g. "name.json" -> "name_1.json").

        Parameters
        ----------
        output_path : Path
            Desired path of the output file.

        max_index : int, default=999
            Highest index reachable before error, expected to be a
            positive integer.

        Returns
        -------
        Path
            An available Path for saving a file without risk of
            overwriting.

        Raises
        ------
        FileExistsError
            If every version of <stem>_<i>.<suffix> up to i='max_index'
            already exist.
        ValueError
            If 'max_index' isn't a positive integer.
    """
    if not isinstance(max_index, int) or not max_index > 0:
        raise ValueError("Maximum indexing of files to avoid overwritting "
                         "should be a positive integer, given value being: "
                         f"{max_index}.")

    path = output_path

    i = 0
    while path.exists():
        i += 1

        if i > max_index:
            file_stem = output_path.stem
            suffix = output_path.suffix
            raise FileExistsError("All output file names up to "
                                  f"'{file_stem}_{max_index}{suffix}' "
                                  f"already exist in '{output_path.parent}'")

        path = output_path.with_name(
            f"{output_path.stem}_{i}{output_path.suffix}"
            )

    return path


def write_output_file(
        output_path: Path,
        sim_results: list[dict[int, np.ndarray]],
        max_index: int = 999
        ) -> Path:
    """ Write simulation results to a JSON file.

        In case of repeated file creation with the same name, to avoid
        overwriting previous results, the file name gets indexed with the
        first number available up to a set maximum ('max_index').

        (e.g. "name.json" -> "name_1.json" -> "name_2.json").

        If needed, the parent directory of output_path is created.

        Parameters
        ----------
        output_path : Path
            Path of the output file.

        sim_results : list[dict[int, np.ndarray]]
            List of the results of the various simulations.
            Each simulation gives a dictionary that links the
            step to its opinion state, an np.ndarray of shape
            (no_users, no_opinions).

        max_index : int
            Maximum possible index used to discern files that would
            otherwise overwrite each other, expected to be a positive
            integer.

        Returns
        -------
        Path
            Path of the file written.

        Raises
        ------
        FileExistsError
            If there is already an existing version of the file for every
            available index up to 'max_index'.
        ValueError
            If 'max_file_index' isn't a positive integer.

        Note
        ----
        It's worth noting that the way opinion states are written in
        the file differs according to their shape:

        - (no_users, no_opinions) -> list of lists, unchanged
        - (no_users, 1) -> a single flattened list

        See Also
        --------
        ~friedkin_johnsen.simulation.run_simulations_parallel
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_file = output_file_name(output_path=output_path,
                                   max_index=max_index)

    simulations = {}
    for sim_index, simulation in enumerate(sim_results):
        simulations[sim_index] = {step: opinions.squeeze().tolist()
                                  for step, opinions in simulation.items()}

    output_file.write_text(json.dumps(simulations, indent=4))

    return output_file
