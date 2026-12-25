from ._selection_io import require_candidates, split_candidates, report_proposals
import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import MinMaxScaler, PolynomialFeatures
from scipy.spatial.distance import cdist
from pyDOE3 import lhs


class DOE():
    """Select a batch in descriptor space using the chosen experimental design criterion."""

    def __init__(self, input_file, output_file, num_objectives, num_proposals, mode, max_iter,
                 *, repropose_partial=True):
        """Constructor
        
        This function do not depend on robot.

        Args:
            input_file (str): the file for candidates for MI algorithm
            output_file (str): the file for proposals from MI algorithm
            num_objectives (int): the number of objectives
            num_proposals (int): the number of proposals
            mode (str): "greedy", "distance", or "d-optimal"
            max_iter (int) : number of iteration in exchange method

        """

        self.input_file = input_file
        self.output_file = output_file
        self.num_objectives = num_objectives
        self.num_proposals = num_proposals
        self.repropose_partial = repropose_partial
        self.mode = mode
        self.max_iter = max_iter

        if self.mode == None:
            self.mode = 'distance'

        if self.mode == "d-optimal":
            self.mode = "d_optimal"
        if self.mode not in ("greedy", "distance", "d_optimal", "lhs"):
            raise ValueError("DOE mode must be greedy, distance, d_optimal or lhs.")

        if self.max_iter == None:
            self.max_iter = 1000


    def load_data(self):
        """Split by the observation status of all selected properties."""
        return split_candidates(
            self.input_file, self.num_objectives, repropose_partial=self.repropose_partial, design=True)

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

        pool_array = X_all[test_actions]

        if len(train_actions) == 0:
            existing_array = []
        else:
            existing_array = X_all[train_actions]

        pool = np.array(pool_array)
        if len(existing_array) == 0:
            existing = np.empty((0, pool.shape[1]))
        else:
            existing = np.array(existing_array)

        scaler = MinMaxScaler(feature_range = (-1, 1))
        combined = np.vstack([pool, existing]) if existing.size > 0 else pool
        scaler.fit(combined)
    
        pool_scaled = scaler.transform(pool)
        existing_scaled = scaler.transform(existing) if existing.size > 0 else existing
   
        #score
        poly = PolynomialFeatures(degree = 2)
        def get_score(indices):
            current = pool_scaled[indices]
            if existing_scaled.size > 0:
                current = np.vstack([existing_scaled, current])
        
            if self.mode == "distance":
                if len(current) < 2: return 0
                d = pairwise_distances(current)
                np.fill_diagonal(d, np.inf)
                return np.min(d)

            if self.mode == "d_optimal":
                X = poly.fit_transform(current)
                if X.shape[0] < X.shape[1]: return -np.inf
                _, logdet = np.linalg.slogdet(X.T @ X)
                return logdet

        #greedy sampling
        if self.mode == "greedy":

            #Initial by Greedy sampling
            selected_indices = []
        
            if existing_scaled.size == 0:
                first_idx = np.random.choice(len(pool_scaled))
                selected_indices.append(first_idx)
                current_design = pool_scaled[first_idx].reshape(1, -1)
            else:
                current_design = existing_scaled

            while len(selected_indices) < self.num_proposals:
                dists = pairwise_distances(pool_scaled, current_design)
                min_dists = np.min(dists, axis = 1)
                
                for idx in selected_indices:
                    min_dists[idx] = - 1.0
            
                best_idx = np.argmax(min_dists)
                selected_indices.append(best_idx)
                current_design = np.vstack([current_design, pool_scaled[best_idx]])

        #exchange sampling
        if self.mode == "distance" or self.mode == "d_optimal":

            #Initial by Greedy sampling
            selected_indices = []
        
            if existing_scaled.size == 0:
                first_idx = np.random.choice(len(pool_scaled))
                selected_indices.append(first_idx)
                current_design = pool_scaled[first_idx].reshape(1, -1)
            else:
                current_design = existing_scaled

            while len(selected_indices) < self.num_proposals:
                dists = pairwise_distances(pool_scaled, current_design)
                min_dists = np.min(dists, axis = 1)
                
                for idx in selected_indices:
                    min_dists[idx] = - 1.0
            
                best_idx = np.argmax(min_dists)
                selected_indices.append(best_idx)
                current_design = np.vstack([current_design, pool_scaled[best_idx]])
        

            #Exchange Algorithm
            current_score = get_score(selected_indices)
            for _ in range(self.max_iter):
                idx_in_set = np.random.randint(0, len(selected_indices))
                idx_in_pool = np.random.randint(0, len(pool))
        
                if idx_in_pool in selected_indices: continue
        
                new_indices = list(selected_indices)
                new_indices[idx_in_set] = idx_in_pool
                new_score = get_score(new_indices)
        
                if new_score > current_score:
                    selected_indices = new_indices
                    current_score = new_score


        #LHS sampling
        if self.mode == "lhs":

            #ideal LHS generation
            total_needed = len(existing_scaled) + self.num_proposals
            if total_needed == 1:
                return [test_actions[np.argmin(np.linalg.norm(pool_scaled, axis=1))]]
            ideal_lhs = lhs(len(pool_scaled[0]), samples = total_needed, criterion = 'maximin')

            scaler = MinMaxScaler(feature_range = (-1, 1))
            scaler.fit(ideal_lhs)
    
            ideal_lhs_scaled = scaler.transform(ideal_lhs)

            # Match each existing point to a distinct LHS target. Repeated
            # descriptors must not leave extra targets in the requested batch.
            from scipy.optimize import linear_sum_assignment
            if len(existing_scaled):
                used, _ = linear_sum_assignment(cdist(ideal_lhs_scaled, existing_scaled))
                ideal_lhs_scaled = np.delete(ideal_lhs_scaled, used, axis=0)
            _, selected_indices = linear_sum_assignment(cdist(ideal_lhs_scaled, pool_scaled))

        actions = np.array(test_actions)[selected_indices]

        return actions


    def select(self):
        """Selecting the proposals by MI algorithm

        This function do not depend on robot.

        Returns:
            Proposal rows for output_file=None, otherwise 'True'.

        """

        print("Start selection of proposals by DOE!")

        t_train, X_all, train_actions, test_actions = self.load_data()

        require_candidates(test_actions, self.num_proposals)
        actions = self.calc_ai(t_train = t_train, X_all = X_all, 
        train_actions = train_actions, test_actions = test_actions)

        return report_proposals(self.input_file, self.output_file,
                                self.num_objectives, actions, X_all)
