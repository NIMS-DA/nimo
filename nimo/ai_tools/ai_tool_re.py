from ._selection_io import ProcessConstraints, split_candidates, report_proposals
import numpy as np
import random


class RE():
    """Class of RE

    This class can select the next candidates by random exploration.

    """

    def __init__(self, input_file, output_file, num_objectives, num_proposals, process_X, re_seed,
                 *, repropose_partial=True):
        """Constructor
        
        This function do not depend on robot.

        Args:
            input_file (str): the file for candidates for MI algorithm
            output_file (str): the file for proposals from MI algorithm
            num_objectives (int): the number of objectives
            num_proposals (int): the number of proposals
            process_X (list or dict): shared descriptor indices or a mapping from
                indices to fixed values. None lets the method choose a shared value.
            re_seed (int): seed of random number

        """

        self.input_file = input_file
        self.output_file = output_file
        self.num_objectives = num_objectives
        self.num_proposals = num_proposals
        self.repropose_partial = repropose_partial
        self.process_X = process_X
        self._process = ProcessConstraints(process_X)
        self.seed = re_seed


    def load_data(self):
        """Split by the observation status of all selected properties."""
        return split_candidates(
            self.input_file, self.num_objectives, repropose_partial=self.repropose_partial)

    def calc_ai(self, t_train, X_all, train_actions, test_actions):
        """Calculating the proposals by AI algorithm

        This function is for RE.
        This function do not depend on robot.
        If the new AI algorithm is developed, this function is only changed.
        
        Args:
            t_train (list[float]): the list where observed objectives are stored
            X_all (list[float]): the list where all descriptors are stored
            train_actions (list[float]): the list where observed actions are stored
            test_actions (list[float]): the list where test actions are stored

        Returns:
            actions (list[int]): the list where the selected actions are stored

        """

        if self.seed is not None:
            random.seed(self.seed)
        eligible = self._process.eligible(X_all, test_actions, self.num_proposals)
        actions = random.sample(eligible, self.num_proposals)
        if self._process.shared:
            first = actions[0]
            process = X_all[first][self._process.shared]
            group = [i for i in eligible if i != first and np.array_equal(process, X_all[i][self._process.shared])]
            actions = [first] + random.sample(group, self.num_proposals - 1)
        return actions


    def select(self):
        """Selecting the proposals by MI algorithm

        This function do not depend on robot.

        Returns:
            Proposal rows for output_file=None, otherwise 'True'.

        """

        print("Start selection of proposals by RE!")

        t_train, X_all, train_actions, test_actions = self.load_data()

        actions = self.calc_ai(t_train = t_train, X_all = X_all, 
        train_actions = train_actions, test_actions = test_actions)

        return report_proposals(self.input_file, self.output_file,
                                self.num_objectives, actions, X_all)
