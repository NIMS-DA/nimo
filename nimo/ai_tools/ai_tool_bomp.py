
from ._selection_io import ProcessConstraints, candidate_header, split_candidates, report_proposals, select_complete_policy
import numpy as np
import csv

import physbo


class BOMP():
    """Class of BOMP

    This class can select the next candidates by Bayesian optimization based on PHYSBO package.

    """

    def __init__(self, input_file, output_file, num_objectives, num_proposals, physbo_score, minimization, process_X, output_res, training_res,
                 *, repropose_partial=True):
        """Constructor
        
        This function do not depend on robot.

        Args:
            input_file (str): the file for candidates for MI algorithm
            output_file (str): the file for proposals from MI algorithm
            num_objectives (int): the number of objectives
            num_proposals (int): the number of proposals
            physbo_score (str): 'TS', 'EI', 'PI'
            process_X (list or dict): shared descriptor indices or a mapping from
                indices to fixed values. None lets the method choose a shared value.
            output_res (str): True or False to export prediction results

        """

        self.input_file = input_file
        self.output_file = output_file
        self.num_objectives = num_objectives
        self.num_proposals = num_proposals
        self.repropose_partial = repropose_partial
        self.score = physbo_score
        self.minimization = minimization
        self.process_X = process_X
        self._process = ProcessConstraints(process_X)
        self.output_res = output_res
        self.training_res = training_res

        if self.num_objectives == 1:
            
            if self.score == None:
                self.score = 'EI'

            if self.score == 'TS':
                self.num_rand_basis = 1000

            if self.score == 'EI' or self.score == 'PI':
                self.num_rand_basis = 0

        else:

            if self.score == None:
                self.score = 'TS'

        if self.minimization == None:
            self.minimization = False

    def load_data(self):
        """Split by the observation status of all selected properties."""
        targets, features, train, candidates = split_candidates(
            self.input_file, self.num_objectives, repropose_partial=self.repropose_partial)
        if self.minimization:
            targets = -targets
        return targets, features, train, candidates

    def calc_ai(self, t_train, X_all, train_actions, test_actions):
        """Calculating the proposals by AI algorithm

        This function is for PHYSBO.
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

        X = physbo.misc.centering(X_all)
        targets = np.asarray(t_train)
        if self.num_objectives == 1:
            targets = targets.ravel()

        def search(descriptors, train_ids, count):
            initial = [train_ids, targets]
            options = {}
            if self.num_objectives == 1:
                policy = physbo.search.discrete.Policy(test_X=descriptors, initial_data=initial)
                options["num_rand_basis"] = self.num_rand_basis
            else:
                policy = physbo.search.discrete_multi.Policy(
                    test_X=descriptors, num_objectives=self.num_objectives, initial_data=initial)
            policy.set_seed(0)
            selected = policy.bayes_search(
                max_num_probes=1, num_search_each_probe=count, simulator=None,
                score=self.score, interval=0, **options)
            return policy, selected

        # Fixed values already restrict the proposal pool. Only free process
        # columns need a first search to choose their common batch values.
        shared = self._process.shared
        if shared:
            _, first = search(X, train_actions, 1)
            group = np.all(X_all[:, shared] == X_all[first[0], shared], axis=1)
            group[train_actions] = True  # Keep all observations in both searches.
            ids = np.flatnonzero(group)
            policy, selected = search(X[ids], np.searchsorted(ids, train_actions), self.num_proposals)
            actions = ids[selected].tolist()
        else:
            policy, actions = search(X, train_actions, self.num_proposals)

        if self.num_objectives == 1:
            #Output prediction results
            if self.output_res == True:

                res_tot = []

                header = candidate_header(self.input_file)

                header.append('variance')
                header.append('acquisition')

                res_tot.append(header)

                X_test = X[test_actions]
                X_test_original = X_all[test_actions]

                mean = policy.get_post_fmean(X_test)
                var = policy.get_post_fcov(X_test)
                score = policy.get_score(mode = self.score, xs = X_test)


                for ii in range(len(X_test)):

                    res_each = []

                    for jj in range(X_test_original.shape[1]):
                        res_each.append(X_test_original[ii][jj])

                    if self.minimization == False:
                        res_each.append(mean[ii])
                    else:
                        res_each.append(- mean[ii])
                    res_each.append(var[ii])
                    res_each.append(score[ii])

                    res_tot.append(res_each)


                with open('output_res.csv', 'w', newline="") as f:
                    writer = csv.writer(f)
                    writer.writerows(res_tot)

            #Training results
            if self.training_res == True:

                res_tot = []

                header = candidate_header(self.input_file)

                header.append('variance')
                header.append('acquisition')

                res_tot.append(header)

                X_test = X[train_actions]
                X_test_original = X_all[train_actions]

                mean = policy.get_post_fmean(X_test)
                var = policy.get_post_fcov(X_test)
                score = policy.get_score(mode = self.score, xs = X_test)


                for ii in range(len(X_test)):

                    res_each = []

                    for jj in range(X_test_original.shape[1]):
                        res_each.append(X_test_original[ii][jj])

                    if self.minimization == False:
                        res_each.append(mean[ii])
                    else:
                        res_each.append(- mean[ii])
                    res_each.append(var[ii])
                    res_each.append(score[ii])

                    res_tot.append(res_each)


                with open('training_res.csv', 'w', newline="") as f:
                    writer = csv.writer(f)
                    writer.writerows(res_tot)


            return actions



        if self.num_objectives > 1:
            #Output prediction results
            if self.output_res == True:

                res_tot = []

                header = candidate_header(self.input_file)

                for ii in range(self.num_objectives):
                    header.append('variance' + str(int(ii)))

                res_tot.append(header)

                X_test = X[test_actions]
                X_test_original = X_all[test_actions]

                mean = policy.get_post_fmean(X_test)
                var = policy.get_post_fcov(X_test)

                for ii in range(len(X_test)):

                    res_each = []

                    for jj in range(X_test_original.shape[1]):
                        res_each.append(X_test_original[ii][jj])

                    if self.minimization == False:
                        for jj in range(self.num_objectives):
                            res_each.append(mean[ii][jj])
                    else:
                        for jj in range(self.num_objectives):
                            res_each.append(- mean[ii][jj])
                    
                    for jj in range(self.num_objectives):
                        res_each.append(var[ii][jj])

                    res_tot.append(res_each)


                with open('output_res.csv', 'w', newline="") as f:
                    writer = csv.writer(f)
                    writer.writerows(res_tot)


            #Training results
            if self.training_res == True:

                res_tot = []

                header = candidate_header(self.input_file)

                for ii in range(self.num_objectives):
                    header.append('variance' + str(int(ii)))

                res_tot.append(header)

                X_test = X[train_actions]
                X_test_original = X_all[train_actions]

                mean = policy.get_post_fmean(X_test)
                var = policy.get_post_fcov(X_test)

                for ii in range(len(X_test)):

                    res_each = []

                    for jj in range(X_test_original.shape[1]):
                        res_each.append(X_test_original[ii][jj])

                    if self.minimization == False:
                        for jj in range(self.num_objectives):
                            res_each.append(mean[ii][jj])
                    else:
                        for jj in range(self.num_objectives):
                            res_each.append(- mean[ii][jj])
                    
                    for jj in range(self.num_objectives):
                        res_each.append(var[ii][jj])

                    res_tot.append(res_each)


                with open('training_res.csv', 'w', newline="") as f:
                    writer = csv.writer(f)
                    writer.writerows(res_tot)


            return actions



    def select(self):
        """Main function to select the proposals by AI algorithm

        This function do not depend on robot.

        Returns:
            Proposal rows for output_file=None, otherwise 'True'.

        """

        print("Start selection of proposals by PHYSBO!")

        t_train, X_all, train_actions, test_actions = self.load_data()

        if self.process_X is None and self.num_proposals > 1:
            raise ValueError("Specify process_X for a BOMP batch or use PHYSBO without constraints.")
        test_actions = self._process.eligible(X_all, test_actions, self.num_proposals)
        actions = select_complete_policy(self.calc_ai, t_train, X_all, train_actions,
                                         test_actions, self.num_proposals)

        return report_proposals(self.input_file, self.output_file,
                                self.num_objectives, actions, X_all)
