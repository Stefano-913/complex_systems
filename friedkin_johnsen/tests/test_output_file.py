import json

import numpy as np
import pytest

from ..output_file import output_file_name, write_output_file


class TestOutputFileName():

    def test_existing_file_is_not_overwritten(self, tmp_path):
        # GIVEN: a simulation already written in a file
        # WHEN: output_file_name is called on that same
        #       file
        # THEN: the file name changes slightly not to
        #       overwrite it

        output_path = tmp_path / "output.json"
        first = output_file_name(output_path)
        first.write_text("'output.json' file name is now occupied")

        second = output_file_name(output_path)

        assert first == output_path
        assert second == tmp_path / "output_1.json"

    def test_takes_first_available_name(self, tmp_path):
        # GIVEN: a pletora of files in the form or <file_name>_<i>.json
        # WHEN: output_file_name is called on <file_name>
        # THEN: then file <file_name>_<i+1> is created

        (tmp_path / "output.json").write_text("file_content")
        (tmp_path / "output_1.json").write_text("file_content")

        result = output_file_name(tmp_path / "output.json")
        assert result == tmp_path / "output_2.json"

    @pytest.mark.parametrize("max_index", [10, 100, 1000])
    def test_file_index_up_to_max_index(self, tmp_path, max_index):
        # GIVEN: a pletora of files in the form or <file_name>_<i>.json
        #       for <i> up to 'max_index'-1
        # WHEN: output_file_name is called on <file_name>
        # THEN: <file_name>_<max_index> is created

        (tmp_path / "output.json").write_text("file_content")
        for i in range(1, max_index):
            (tmp_path / f"output_{i}.json").write_text("file_content")

        result = output_file_name(tmp_path / "output.json",
                                  max_file_index=max_index)

        assert result == tmp_path / f"output_{max_index}.json"

    @pytest.mark.parametrize("max_index", [10, 100, 1000])
    def test_raises_after_max_index(self, tmp_path, max_index):
        # GIVEN: a pletora of files in the form or <file_name>_<i>.json
        #       for <i> up to 'max_index'
        # WHEN: output_file_name is called on <file_name>
        # THEN: raises error

        (tmp_path / "output.json").write_text("file_content")
        for i in range(1, max_index+1):
            (tmp_path / f"output_{i}.json").write_text("file_content")

        with pytest.raises(FileExistsError):
            output_file_name(tmp_path / "output.json",
                             max_file_index=max_index)

    @pytest.mark.parametrize("wrong_index",
                             [1., -1, [1], bool, {}, np.pi])
    def test_raises_if_wrong_max_index(self, tmp_path, wrong_index):
        # GIVEN: a 'max_index' argument either non-int or non-positive
        # WHEN: output_file_name is given that as argument
        # THEN: raises error

        with pytest.raises(ValueError, match="should be a positive integer"):
            output_file_name(tmp_path / "output.json",
                             max_file_index=wrong_index)


class TestWriteOutputFile():
    def test_creates_parent_directory(self, tmp_path):
        output_path = tmp_path / "new_dir" / "output.json"
        write_output_file(output_path, [{"0": np.array([0, 1])}])

        assert output_path.parent.is_dir()

    @pytest.mark.parametrize("sims, expected_result", [
        ([{"0": np.array([[1], [2], [3], [4]])}],
         {"0": {"0": [1, 2, 3, 4]}}),

        # ---
        ([{0: np.array([[1], [2], [3], [4]]),
           1: np.array([[5], [6], [7], [8]]),
           2: np.array([[9], [10], [11], [12]])},

          {0: np.array([[13], [14], [15], [16]]),
           1: np.array([[17], [18], [19], [20]]),
           2: np.array([[21], [22], [23], [24]])}],

         {"0": {"0": [1, 2, 3, 4],
                "1": [5, 6, 7, 8],
                "2": [9, 10, 11, 12]},
          "1": {"0": [13, 14, 15, 16],
                "1": [17, 18, 19, 20],
                "2": [21, 22, 23, 24]}})
    ])
    def test_correct_output(self, tmp_path, sims, expected_result):
        # GIVEN: a simulation of type dict{int | str, np.array}
        # WHEN: called write_output_file
        # THEN: it's written as expected

        result = write_output_file(tmp_path / "output.json", sims)
        assert json.loads(result.read_text()) == expected_result

    @pytest.mark.parametrize("sims, expected_result", [
        ([{"0": np.array([[1, 2], [3, 4]]),
           "1": np.array([[5, 6], [7, 8]])}],
         {"0": {"0": [[1, 2], [3, 4]],
                "1": [[5, 6], [7, 8]]}}),

        # ----
        ([{0: np.array([[1, 2], [3, 4]]),
           1: np.array([[5, 6], [7, 8]]),
           2: np.array([[9, 10], [11, 12]])},

          {0: np.array([[13, 14], [15, 16]]),
           1: np.array([[17, 18], [19, 20]]),
           2: np.array([[21, 22], [23, 24]])}],

         {"0": {"0": [[1, 2], [3, 4]],
                "1": [[5, 6], [7, 8]],
                "2": [[9, 10], [11, 12]]},
          "1": {"0": [[13, 14], [15, 16]],
                "1": [[17, 18], [19, 20]],
                "2": [[21, 22], [23, 24]]}})
    ])
    def test_correct_given_multi_topic(self, tmp_path, sims, expected_result):
        # GIVEN: a multi-topic simulation of type dict{int | str, np.array}
        # WHEN: called write_output_file
        # THEN: it's written as expected

        result = write_output_file(tmp_path / "output.json", sims)
        assert json.loads(result.read_text()) == expected_result

    def test_empty_simulations(self, tmp_path):
        result = write_output_file(tmp_path / "output.json", [])
        assert json.loads(result.read_text()) == {}
