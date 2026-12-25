from ._selection_io import require_candidates, candidate_header, split_candidates, report_proposals
import numpy as np
import csv

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV


class BLOX():
    """Class of BLOX

    This class selects candidates that expand the observed property space.

    """

    def __init__(self, input_file, output_file, num_objectives, num_proposals, output_res,
                 batch_mode="fixed",
                 *, repropose_partial=True, partial_observations=False):
        """Constructor
        
        This function do not depend on robot.

        Args:
            input_file (str): the file for candidates for MI algorithm
            output_file (str): the file for proposals from MI algorithm
            num_objectives (int): the number of objectives
            num_proposals (int): the number of proposals
            output_res (str): True or False to export prediction results
            batch_mode (str): "fixed" fits each objective model once per batch;
                "refit" retrains with predicted observations after each selection.
                Both modes update Stein novelty using each selected prediction.

        """

        if batch_mode not in ("fixed", "refit"):
            raise ValueError('BLOX batch_mode must be "fixed" or "refit".')
        self.batch_mode = batch_mode

        self.input_file = input_file
        self.output_file = output_file
        self.num_objectives = num_objectives
        self.num_proposals = num_proposals
        self.repropose_partial = repropose_partial
        self.partial_observations = partial_observations
        
        self.output_res = output_res


    def load_data(self):
        """Split by the observation status of all selected properties."""
        return split_candidates(
            self.input_file, self.num_objectives, repropose_partial=self.repropose_partial,
            partial_observations=self.partial_observations)

    def calc_ai(self, t_train, X_all, train_actions, test_actions):
        """Calculating the proposals by AI algorithm

        This function is for BLOX.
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

        prediction_model = "RF"

        #train prediction models
        def build_model(prediction_model, x_train, y_train):
            """Building prediction model

            This function do not depend on robot.

            Args:
                prediction_model (str): "RF"
                x_train (list[float]): the list of training features
                y_train (list[float]): the list of training labels

            Returns:
                model: the prediction model

            """

            if prediction_model == 'RF': 
                # R-squared needs two test points in each of the three folds.
                if len(y_train) < 6:
                    return RandomForestRegressor().fit(x_train, y_train)
                params = {'n_estimators':[10, 50, 100]}
                gridsearch = GridSearchCV(RandomForestRegressor(), param_grid = params, cv = 3, scoring = "r2", n_jobs = 1, verbose = 1)
                gridsearch.fit(x_train,y_train)
                model =  RandomForestRegressor(n_estimators = gridsearch.best_params_['n_estimators'])
                model.fit(x_train, y_train)
                return model


        #stein novelty calculation
        def hesgau(x, y, sigma):
            """Calculating hesgau

            This function do not depend on robot.

            Args:
                x (list[float]): the list of target 1
                y (list[float]): the list of target 2
                sigma (int): the variance of Gaussian distribution

            Returns:
                the value of hesgau

            """

            dim = len(x)
            dist = np.sum(np.power(x - y, 2))
            return (dim / sigma - dist / sigma**2) * np.exp(- dist / (2*sigma))


        def stein_novelty(point, data_list, sigma):
            """Calculating stein_novelty

            This function do not depend on robot.

            Args:
                point (list[float]): the list of testing data
                data_list (list[float]): the list of training data
                sigma (int): the variance of Gaussian distribution

            Returns:
                the score of stein novelty

            """

            n = len(data_list)
            score = 0
            score = np.sum([hesgau(point, data_list[k,:], sigma) for k in range(n)])
            score = score / (n * (n + 1) /2)
            return - score



        # Keep one row per original action. A batch prediction fills missing
        # entries in this private table only, without duplicating known labels.
        values = np.full((len(X_all), self.num_objectives), np.nan)
        values[train_actions] = t_train
        complete = np.isfinite(values).all(axis=1)
        if not complete.any():
            raise ValueError("BLOX needs a fully measured candidate for Stein novelty.")
        features_unchecked = X_all[test_actions]
        scaled = StandardScaler().fit(X_all[train_actions]).transform(X_all)
        sc_property = StandardScaler().fit(t_train)
        reference = sc_property.transform(values[complete])
        training_order = train_actions.tolist()
        actions = []

        for i in range(self.num_proposals):
            if i == 0 or self.batch_mode == "refit":
                predictions = []
                ids = np.asarray(training_order)
                for d in range(self.num_objectives):
                    observed = ids[np.isfinite(values[ids, d])]
                    model = build_model(prediction_model, scaled[observed], values[observed, d])
                    predictions.append(model.predict(scaled[test_actions]))
                known = values[test_actions]
                predicted_properties_list = np.where(np.isfinite(known), known, np.column_stack(predictions))

            scaled_predictions = sc_property.transform(predicted_properties_list)
            sn_data = [stein_novelty(point, reference, sigma=0.1) for point in scaled_predictions]

            #Output prediction results
            if i == 0 and self.output_res == True:
        
                res_tot = []

                header = candidate_header(self.input_file)

                header.append('acquisition')

                res_tot.append(header)

                for ii in range(len(features_unchecked)):

                    res_each = []

                    for jj in range(len(features_unchecked[0])):
                        res_each.append(features_unchecked[ii][jj])

                    for jj in range(len(predicted_properties_list[0])):
                        res_each.append(predicted_properties_list[ii][jj])
          
                    res_each.append(sn_data[ii])

                    res_tot.append(res_each)


                with open('output_res.csv', 'w', newline="") as f:
                    writer = csv.writer(f)
                    writer.writerows(res_tot)

            
            best = np.argsort(sn_data)[-1]
            action = test_actions.pop(best)
            actions.append(action)
            if not np.isfinite(values[action]).any():
                training_order.append(action)
            values[action] = predicted_properties_list[best]
            reference = np.vstack([reference, scaled_predictions[best]])
            if self.batch_mode == "fixed":
                predicted_properties_list = np.delete(predicted_properties_list, best, axis=0)

        return actions



    def select(self):
        """Selecting the proposals by MI algorithm

        This function do not depend on robot.

        Returns:
            Proposal rows for output_file=None, otherwise 'True'.

        """

        print("Start selection of proposals by BLOX!")

        t_train, X_all, train_actions, test_actions = self.load_data()

        require_candidates(test_actions, self.num_proposals)
        actions = self.calc_ai(t_train = t_train, X_all = X_all, 
        train_actions = train_actions, test_actions = test_actions)

        return report_proposals(self.input_file, self.output_file,
                                self.num_objectives, actions, X_all)
