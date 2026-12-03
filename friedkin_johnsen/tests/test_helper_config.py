import json

from .helper_config import simulate_config_file


def test_simulate_config_file(tmp_path, subtests):
    sim_adjacency = "[[0, 1], [1, 0]]"
    sim_prejudice = "[0.2, 0.5]"
    no_of_nodes = 5

    config_params, matrices_dir = simulate_config_file(
        tmp_path,
        {"adjacency": sim_adjacency, "prejudice": sim_prejudice},
        no_of_nodes=no_of_nodes,
        seeds_dict={"adjacency": 3, "prejudice": 1, "susceptibility": None}
        )

    sim_file_path = tmp_path / "file" / "matrix_config.json"
    sim_file = json.loads((sim_file_path).read_text())

    with subtests.test(msg="correct simulated matrix files"):
        assert matrices_dir == tmp_path / "matrices"
        assert (matrices_dir/"adjacency.json").read_text() == sim_adjacency
        assert (matrices_dir/"prejudice.json").read_text() == sim_prejudice

    with subtests.test(msg="correct config entries"):
        assert sim_file["number_of_nodes"] == no_of_nodes
        assert sim_file["mtx_files_directory"] == str(matrices_dir)

    with subtests.test(msg="correct setup of seeds"):
        assert sim_file["matrices"]["adjacency"]["params"]["seed"] == 3
        assert sim_file["matrices"]["prejudice"]["params"]["seed"] == 1
        assert sim_file["matrices"]["susceptibility"]["params"]["seed"] is None
