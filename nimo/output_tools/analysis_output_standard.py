import csv
import time
import os

from ..ai_tools._selection_io import check_paths, positive_count
from .analysis_output_update import Update


class Standard():
    """Class of Standard

    This class can perform analysis of outputs from robot.

    """

    def __init__(self, input_file, output_file, num_objectives, output_folder):
        """Constructor
        
        This function do not depend on robot.

        Args:
            input_file (str): the file for proposals from MI algorithm
            output_file (str): the file for candidates which will be updated in this script
            num_objectives (int): the number of objectives
            output_folder (str): the folder where the output files are stored by robot

        """

        self.input_file = input_file
        self.output_file = output_file
        self.num_objectives = num_objectives
        self.output_folder = os.fspath(output_folder)



    def perform(self):
        """Wait for the completion marker and register the results in proposal order."""
        print("Start analysis output!")
        count = positive_count(self.num_objectives, "num_objectives")
        check_paths([self.input_file, os.path.join(self.output_folder, "results.csv"),
                     os.path.join(self.output_folder, "outputend.txt")], [self.output_file])
        ok, proposals = self.load_data(self.input_file)
        if not ok or len(proposals) < 2:
            raise ValueError("STAN requires a proposal CSV with at least one proposal.")
        if not self.recieve_exit_message(self.output_folder):
            raise OSError("Could not receive the STAN completion signal.")
        ok, results = self.extract_objectives(count, self.output_folder, proposals)
        if not ok:
            raise ValueError("STAN results.csv needs one row per proposal with all property columns.")
        self.update_candidate_file(count, self.output_file, results)
        print("Finish analysis output!")
        return "True"

    def load_data(self, input_file):
        """Loading proposals

        This function do not depend on robot.

        Args:
            input_file (str): the file for proposals from MI algorithm

        Returns:
            res (bool): True for success, False otherwise.
            p_List (list[float]): list of proposals

        """

        p_List = []

        try:
            with open(input_file, newline="", encoding="utf-8-sig") as inf:
                reader = csv.reader(inf)
                p_List = [row for row in reader]
                
            res = True

        except:
            res = False

        return res, p_List 



    def recieve_exit_message(self,output_folder):
        """Recieving exit message from machine

        This function DEPENDS on robot.

        Args:
            output_folder (str): the folder where the results by machine are stored

        Returns:
            res (bool): True for success, False otherwise.

        """

        try:
            filepath = output_folder + "/outputend.txt"

            while not(os.path.isfile(filepath)):
                time.sleep(10)

            os.remove(filepath)

            res = True


        except:
            res = False

        return res



    def extract_objectives(self, num_objectives, output_folder, p_List):
        """Read the first num_objectives columns of each headerless result row."""
        with open(os.path.join(output_folder, "results.csv"), newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.reader(stream, strict=True))
        if len(rows) != len(p_List) - 1 or any(len(row) < num_objectives for row in rows):
            return False, []
        results = [[proposal[0], row[:num_objectives]] for proposal, row in zip(p_List[1:], rows)]
        return True, results

    def update_candidate_file(self, num_objectives, output_file, o_List):
        """Validate the entire batch and preserve measured values for blank cells."""
        actions = [["actions"]] + [[action] for action, _ in o_List]
        values = [measurements for _, measurements in o_List]
        Update(actions, output_file, num_objectives, values).perform()
        return True
