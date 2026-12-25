from ._selection_io import require_candidates, candidate_header, split_candidates, report_proposals
import numpy as np
import csv
import physbo
from scipy.stats import norm

class PTR():
    """Class of PTR

    This class can select the next candidates by joint target-range probability.

    """

    def __init__(self, input_file, output_file, num_objectives, num_proposals, ptr_ranges, output_res,
                 *, repropose_partial=True, partial_observations=False):
        """Constructor
        
        This function do not depend on robot.

        Args:
            input_file (str): the file for candidates for MI algorithm
            output_file (str): the file for proposals from MI algorithm
            num_objectives (int): the number of objectives
            num_proposals (int): the number of proposals
            ptr_ranges (list): the ranges for PTR
            output_res (str): True or False to export prediction results

        """

        self.input_file = input_file
        self.output_file = output_file
        self.num_objectives = num_objectives
        self.num_proposals = num_proposals
        self.repropose_partial = repropose_partial
        self.partial_observations = partial_observations
        self.ranges = ptr_ranges
        self.output_res = output_res


    def load_data(self):
        """Split by the observation status of all selected properties."""
        return split_candidates(
            self.input_file, self.num_objectives, repropose_partial=self.repropose_partial,
            partial_observations=self.partial_observations)

    def calc_ai(self, t_train, X_all, train_actions, test_actions):
        """Calculating the proposals by AI algorithm

        This function is for PTR.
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

        values = np.full((len(X_all), self.num_objectives), np.nan)
        values[train_actions] = t_train
        if not np.isfinite(values).any(axis=0).all():
            raise ValueError("PTR needs observations for each selected objective.")
        if self.ranges is None or len(self.ranges) != self.num_objectives:
            raise ValueError("Supply one ptr_ranges interval per selected objective.")
        ranges = []
        for j, bounds in enumerate(self.ranges):
            limits = {"min": np.nanmin(t_train[:, j]), "max": np.nanmax(t_train[:, j])}
            try:
                low, high = (float(limits.get(value, value)) for value in bounds)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid ptr_ranges interval at index {j}.") from exc
            if not low <= high:
                raise ValueError(f"ptr_ranges[{j}] must have lower bound <= upper bound.")
            ranges.append((low, high))

        actions = []
        for kk in range(self.num_proposals):
            X_test = X_all[test_actions]
            tot_mean = []
            scores = np.ones(len(test_actions))
            for j, (lower, upper) in enumerate(ranges):
                observed = np.isfinite(values[:, j])
                X_train, y_train = X_all[observed], values[observed, j]
                gp = physbo.gp.Model(lik=physbo.gp.lik.Gauss(), mean=physbo.gp.mean.Const(),
                                     cov=physbo.gp.cov.Gauss(X_train.shape[1], ard=True))
                gp.fit(X_train, y_train, physbo.misc.SetConfig())
                gp.prepare(X_train, y_train)
                mean = gp.get_post_fmean(X_train, X_test)
                std = np.sqrt(np.maximum(gp.get_post_fcov(X_train, X_test), 0))
                if not (np.isfinite(mean).all() and np.isfinite(std).all()):
                    raise ValueError(f"Non-finite PTR prediction for objective {j}.")
                # A measured value is fixed. Only missing entries need a probability.
                known = values[test_actions, j]
                estimate = np.where(np.isfinite(known), known, mean)
                tot_mean.append(estimate)
                prob = ((lower <= estimate) & (estimate <= upper)).astype(float)
                uncertain = np.isnan(known) & (std > 0)
                mu, sigma = mean[uncertain], std[uncertain]
                prob[uncertain] = (norm.cdf((upper - mu) / sigma)
                                   - norm.cdf((lower - mu) / sigma))
                scores *= prob

            index = scores.argsort()[::-1]

            #Output prediction results
            if kk == 0 and self.output_res == True:

                res_tot = []

                header = candidate_header(self.input_file)

                header.append('acquisition')

                res_tot.append(header)

                for ii in range(len(X_test)):

                    res_each = []

                    for jj in range(len(X_test[0])):
                        res_each.append(X_test[ii][jj])

                    for jj in range(len(tot_mean)):
                        res_each.append(tot_mean[jj][ii])
      
                    res_each.append(scores[ii])

                    res_tot.append(res_each)


                with open('output_res.csv', 'w', newline="") as f:
                    writer = csv.writer(f)
                    writer.writerows(res_tot)


            best = index[0]
            action = test_actions.pop(best)
            actions.append(action)
            values[action] = [column[best] for column in tot_mean]

        return actions



    def select(self):
        """Selecting the proposals by MI algorithm

        This function do not depend on robot.

        Returns:
            Proposal rows for output_file=None, otherwise 'True'.

        """

        print("Start selection of proposals by PTR!")

        t_train, X_all, train_actions, test_actions = self.load_data()

        require_candidates(test_actions, self.num_proposals)
        actions = self.calc_ai(t_train = t_train, X_all = X_all, 
        train_actions = train_actions, test_actions = test_actions)

        return report_proposals(self.input_file, self.output_file,
                                self.num_objectives, actions, X_all)
