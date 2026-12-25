import numpy as np
import csv
import nimo.ai_tools
import nimo.input_tools
import nimo.output_tools
from .ai_tools._selection_io import (
    check_paths, positive_count, project_objectives, validate_candidates, validate_objective_indices,
)


class selection():
    """Class of selection

    Select proposals from a candidate CSV or a list of rows including headers.
    Use objective_indices to select zero-based positions within the last
    num_objectives columns. By default all objective columns are used.
    Pass output_file=None to receive a list starting with ['actions', ...].
    With a CSV destination, the call still returns a selection instance.

    """

    available_methods = ["RE", "PHYSBO", "PDC", "BLOX", "PTR", "SLESA", "BOMP",
                         "ES", "COMBI", "NTS", "RSVM", "DOE", "LLMEP", "LSE", "BALD"]

    def __new__(cls, method, input_file, output_file, num_objectives, num_proposals,
                 re_seed = None,
                 ptr_ranges = None,
                 slesa_beta_max = None, slesa_beta_num = None,
                 physbo_score = None, minimization = None,
                 pdc_estimation = None, pdc_sampling = None,
                 process_X = None,
                 combi_ranges = None, spread_elements = None,
                 sample_mode = None,
                 other_datasets = None,
                 mode = None, max_iter = None,
                 output_res = None, training_res = None,
                 prompt_file = None, system_prompt_file = None,
                 llm_model = None, num_runs = None,
                 log_file = None, api_key = None, max_tokens = None,
                 lse_threshold = None, lse_epsilon = None,
                 bald_samples = 4096, bald_lengthscale = 0.25,
                 bald_prior_sd = 2.0, bald_num_centers = 21, bald_scaling = None,
                 bald_seed = 0, bald_log_file = None,
                 use_web_search = False, web_search_tool_version = "web_search_20250305",
                 max_web_searches = 5, llmep_tie_seed = 0,
                 blox_batch_mode = "fixed", objective_indices = None,
                 partial_observations=False, repropose_partial=True):

        """Constructor
        
        This function do not depend on robot.

        Args:
            method (str): one of selection.available_methods.
            input_file (str, Path or list): candidate CSV path or rows including a header.
            output_file (str, Path or None): proposal CSV path or None to return rows.
            num_objectives (int): total number of trailing objective columns.
            objective_indices (list[int], optional): positions within those columns,
                starting at zero. The order determines the order of the targets.
            partial_observations (bool): train BLOX and PTR on available values
                per objective, including rows missing other objectives.
            repropose_partial (bool): allow partially observed candidates to be
                proposed again (default True). Set False to allow only rows
                with all selected objectives missing.
            num_proposals (int): the number of proposals
            re_seed (int): the value of seed
            ptr_ranges (list): the target ranges in PTR method
            slesa_beta_max (float): the value of beta max in SLESA method
            slesa_beta_num (int): the number of beta in SLESA method
            physbo_score (str): the acquisition function in PHYSBO method
            minimization (str): True or False for minimize or maximize
            pdc_estimation (str): estimation methods: 'LP' or 'LS' in PDC method
            pdc_sampling (str): sampling methods: 'LC' ,'MS', 'EA' in PDC method
            process_X (list or dict): For RE and BOMP, give zero-based descriptor
                indices to share across a batch or map indices to fixed values.
                With {1: 100, 2: None}, column 1 is fixed at 100 and the method
                chooses one value for column 2. Fixed values use an absolute
                tolerance of 1e-10. BOMP trains on all complete rows.
            combi_ranges (list[float]): the ranges for each element in COMBI method
            spread_elements (list[int]): the list of spread elements in COMBI method
            sample_mode (str): mode for nts algorithm
            other_datasets (list[str]): the list of csv files used as additional training data in RSVM method
            mode (str): mode for DOE
            max_iter (int): max iteration for DOE
            output_res (str): True or False to output res file
            training_res (str): True or False to training res file
            prompt_file (str): path to the Markdown file describing the experimental context
            system_prompt_file (str): path to a file containing the system prompt.
            llm_model (str): Anthropic model ID to use
            num_runs (int): number of alternative proposals in one LLM response; Python aggregates when >1
            log_file (str): if provided, save the full selection log as Markdown
            api_key (str): Anthropic API key. If None, reads from ANTHROPIC_API_KEY env variable.
            max_tokens (int): maximum number of tokens in the LLM response (default: 8192).
            lse_threshold (float): fixed level-set threshold in original objective units.
            lse_epsilon (float): full tolerance width; None uses automatic width (L=5, confidence=0.99).
            bald_samples (int): number of posterior draws (default: 4096).
            bald_lengthscale (float): RBF length scale in transformed feature coordinates.
            bald_prior_sd (float): Gaussian weight prior standard deviation.
            bald_num_centers (int): maximum number of candidate-based RBF centers.
            bald_scaling (str): 'minmax' or 'none'; None defaults to minmax.
            bald_seed (int): posterior/fallback seed; None uses nondeterministic draws.
            bald_log_file (str): diagnostic JSON path. With a proposal CSV,
                defaults to output_file + '.bald.json'. Otherwise defaults to no log.
            use_web_search (bool): enable LLMEP Web search (default: False).
            web_search_tool_version (str): Anthropic Web search tool identifier.
            max_web_searches (int): maximum Web searches per LLMEP request.
            llmep_tie_seed (int): seed for tied Python vote counts when num_runs > 1.
            blox_batch_mode (str): "fixed" fits BLOX models once per batch (default);
                "refit" retrains with each selected prediction. Both update novelty.

        """

        # __new__ allows list output while preserving the instance for CSV callers.
        self = super().__new__(cls)
        num_objectives = positive_count(num_objectives, "num_objectives")
        num_proposals = positive_count(num_proposals, "num_proposals")
        if objective_indices is not None:
            objective_indices = validate_objective_indices(objective_indices, num_objectives)
        self.objective_indices = objective_indices
        for name, flag in (("partial_observations", partial_observations),
                           ("repropose_partial", repropose_partial)):
            if not isinstance(flag, (bool, np.bool_)):
                raise ValueError(f"{name} must be a boolean.")
        self.partial_observations = partial_observations
        self.repropose_partial = repropose_partial

        self.bald_options = dict(samples=bald_samples,
            lengthscale=bald_lengthscale, prior_sd=bald_prior_sd,
            num_centers=bald_num_centers, scaling=bald_scaling,
            seed=bald_seed, log_file=bald_log_file)
        self.lse_options = dict(lse_threshold=lse_threshold, lse_epsilon=lse_epsilon)
        self.method = method
        self.input_file = input_file
        self.output_file = output_file
        self.num_objectives = num_objectives
        self.num_proposals = num_proposals

        self.blox_batch_mode = blox_batch_mode
        self.re_seed = re_seed
        self.ptr_ranges = ptr_ranges
        self.slesa_beta_max = slesa_beta_max
        self.slesa_beta_num = slesa_beta_num
        self.physbo_score = physbo_score
        self.minimization = minimization
        self.pdc_estimation = pdc_estimation
        self.pdc_sampling = pdc_sampling
        
        self.process_X = process_X

        self.combi_ranges = combi_ranges
        self.spread_elements = spread_elements

        self.sample_mode = sample_mode

        self.other_datasets = other_datasets

        self.mode = mode
        self.max_iter = max_iter

        self.output_res = output_res
        self.training_res = training_res


        self.prompt_file = prompt_file
        self.system_prompt_file = system_prompt_file
        self.llm_model = llm_model
        self.num_runs = num_runs
        self.log_file = log_file
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.llmep_options = dict(use_web_search=use_web_search,
            web_search_tool_version=web_search_tool_version,
            max_web_searches=max_web_searches, tie_seed=llmep_tie_seed)

        result = self.module_selection()
        return result if output_file is None else self

    def _selection_args(self):
        """Build the common arguments without changing the original candidate table."""
        count = self.num_objectives if self.objective_indices is None else len(self.objective_indices)
        if count != 1 and self.method in ("PDC", "BALD", "LSE", "NTS", "SLESA", "COMBI", "RSVM"):
            raise ValueError(f"{self.method} requires exactly one selected objective.")
        if self.method not in self.available_methods:
            raise ValueError(f"Unknown method for selection: {self.method!r}. "
                             f"Available methods are {', '.join(self.available_methods)}.")

        inputs = [] if isinstance(self.input_file, list) else [self.input_file]
        if count == 1 and self.method in ("PHYSBO", "BOMP", "COMBI"):
            scores = ("EI", "PI", "TS", "RE") if self.method == "COMBI" else ("EI", "PI", "TS")
            if self.physbo_score is not None and self.physbo_score not in scores:
                raise ValueError(f"Invalid physbo_score for {self.method}. Choose from {scores}.")
        if count > 1 and self.method in ("PHYSBO", "BOMP") and isinstance(self.physbo_score, str):
            if self.physbo_score not in ("TS", "EHVI", "HVPI"):
                raise ValueError(f"Invalid multi-objective physbo_score for {self.method}. "
                                 "Choose TS, EHVI or HVPI.")
        outputs = [self.output_file]
        if self.method == "BALD":
            log = self.bald_options["log_file"]
            if log is None and self.output_file is not None:
                log = str(self.output_file) + ".bald.json"
            outputs.append(log)
        if self.method == "LLMEP":
            inputs.extend([self.prompt_file, self.system_prompt_file])
            log = str(self.log_file) if self.log_file is not None else "log"
            outputs.extend([log, log + ".json"])
            outputs.extend(f"{log}.attempt_{i}.json" for i in range(1, 4))
        if self.method == "SLESA":
            outputs.extend(["slesa_log_e.csv", "slesa_log_index.csv"])
        if self.method == "RSVM" and self.other_datasets is not None:
            inputs.extend(self.other_datasets)
        if self.output_res and self.method in (
            "LSE", "PHYSBO", "BOMP", "BLOX", "PTR", "RSVM", "PDC", "SLESA", "NTS"
        ):
            outputs.append(self.output_res if self.method == "LSE" and self.output_res is not True
                           else "output_res.csv")
            if self.method == "PDC":
                outputs.append("output_res_classes.csv")
        if self.training_res and self.method in ("PHYSBO", "BOMP"):
            outputs.append("training_res.csv")
        check_paths(inputs, outputs)

        rows = self.input_file
        validate_candidates(rows, self.num_objectives)
        if self.objective_indices is not None:
            rows = project_objectives(rows, self.num_objectives, self.objective_indices)
        return rows, self.output_file, count, self.num_proposals

    def module_selection(self):
        """Run the method with descriptors and the active objective columns."""
        args = self._selection_args()
        if self.partial_observations and args[2] > 1 and self.method in ("PHYSBO", "BOMP"):
            raise ValueError(f"{self.method} requires complete training rows. "
                             "Use partial_observations=False.")
        eligibility = dict(repropose_partial=self.repropose_partial)
        if self.method == "RE":
            return nimo.ai_tools.ai_tool_re.RE(*args, self.process_X, self.re_seed, **eligibility).select()

        if self.method == "PHYSBO":
            return nimo.ai_tools.ai_tool_physbo.PHYSBO(
                *args, self.physbo_score, self.minimization, self.output_res, self.training_res,
                **eligibility,
            ).select()

        if self.method == "LSE":
            return nimo.ai_tools.ai_tool_lse.LSE(
                *args, output_res=self.output_res, **self.lse_options
            ).select()

        if self.method == "BALD":
            return nimo.ai_tools.ai_tool_bald.BALD(*args, **self.bald_options).select()

        if self.method == "PDC":
            return nimo.ai_tools.ai_tool_pdc.PDC(
                *args, self.pdc_estimation, self.pdc_sampling, self.output_res
            ).select()

        if self.method == "BLOX":
            return nimo.ai_tools.ai_tool_blox.BLOX(
                *args, self.output_res, batch_mode=self.blox_batch_mode,
                partial_observations=self.partial_observations, **eligibility,
            ).select()

        if self.method == "PTR":
            return nimo.ai_tools.ai_tool_ptr.PTR(
                *args, self.ptr_ranges, self.output_res,
                partial_observations=self.partial_observations, **eligibility,
            ).select()

        if self.method == "SLESA":
            return nimo.ai_tools.ai_tool_slesa.SLESA(
                *args, self.slesa_beta_max, self.slesa_beta_num, self.re_seed, self.output_res
            ).select()

        if self.method == "BOMP":
            return nimo.ai_tools.ai_tool_bomp.BOMP(
                *args,
                self.physbo_score,
                self.minimization,
                self.process_X,
                self.output_res,
                self.training_res,
                **eligibility,
            ).select()

        if self.method == "ES":
            return nimo.ai_tools.ai_tool_es.ES(*args, **eligibility).select()

        if self.method == "COMBI":
            return nimo.ai_tools.ai_tool_combi.COMBI(
                *args, self.physbo_score, self.minimization, self.combi_ranges, self.spread_elements
            ).select()

        if self.method == "NTS":
            self.use_dpp = False
            return nimo.ai_tools.ai_tool_nts.NTS(
                *args,
                self.sample_mode,
                self.minimization,
                self.use_dpp,
                self.re_seed,
                self.output_res,
            ).select()

        if self.method == "RSVM":
            return nimo.ai_tools.ai_tool_rsvm.RSVM(
                *args, self.other_datasets, self.minimization, self.output_res
            ).select()

        if self.method == "DOE":
            return nimo.ai_tools.ai_tool_doe.DOE(*args, self.mode, self.max_iter, **eligibility).select()

        if self.method == "LLMEP":
            return nimo.ai_tools.ai_tool_llmep.LLMEP(
                *args,
                self.prompt_file,
                self.system_prompt_file,
                self.llm_model,
                self.num_runs,
                self.log_file,
                self.api_key,
                self.max_tokens,
                **eligibility,
                **self.llmep_options,
            ).select()

        raise ValueError(
            "Unknown method for selection: '%s'. Available methods are %s."
            % (self.method, ", ".join(self.available_methods))
        )


def _require_stan(machine):
    if machine != "STAN":
        raise ValueError(
            f"Unsupported machine {machine!r}. NIMO includes only 'STAN'. "
            "See examples/instruments/ in the NIMO repository for device-specific examples."
        )


class preparation_input:
    """Prepare one experiment from a proposal CSV using the STAN example.

    Args:
        machine (str): "STAN".
        input_file (str): Proposal CSV.
        input_folder (str): Directory for the input CSV and inputend.txt.
    """

    def __init__(self, machine, input_file, input_folder):
        self.machine = machine
        self.input_file = input_file
        self.input_folder = input_folder
        self.module_selection()

    def module_selection(self):
        """Write the STAN input and notify the instrument."""
        _require_stan(self.machine)
        return nimo.input_tools.preparation_input_standard.Standard(
            self.input_file, self.input_folder
        ).perform()


class analysis_output:
    """Read STAN results and update the candidate CSV.

    Args:
        machine (str): "STAN".
        input_file (str): Proposal CSV.
        output_file (str): Candidate CSV to update.
        num_objectives (int): Number of property columns in the candidate CSV.
        output_folder (str): Directory containing results.csv and outputend.txt.
        objectives_info: Retained for compatibility. STAN ignores this argument.
    """

    def __init__(self, machine, input_file, output_file, num_objectives, output_folder,
                 objectives_info=None):
        self.machine = machine
        self.input_file = input_file
        self.output_file = output_file
        self.num_objectives = num_objectives
        self.output_folder = output_folder
        self.objectives_info = objectives_info
        self.module_selection()

    def module_selection(self):
        """Wait for the STAN completion signal and register the results."""
        _require_stan(self.machine)
        return nimo.output_tools.analysis_output_standard.Standard(
            self.input_file, self.output_file, self.num_objectives, self.output_folder
        ).perform()


class output_update:
    """Register measurements in proposal order using zero-based action IDs.

    input_file is a proposal CSV path or list with a header. output_file is
    the existing candidate CSV path or list with a header. A candidate list
    is updated in place and returned. CSV calls return an output_update instance.

    num_objectives counts all trailing property columns. Supply one row of
    objective_values per proposal in objective_indices order (default all).
    Missing values preserve existing cells. Set overwrite=False to fill gaps only.
    """

    def __new__(cls, input_file, output_file, num_objectives, objective_values,
                objective_indices=None, overwrite=True):
        result = nimo.output_tools.analysis_output_update.Update(
            input_file, output_file, num_objectives, objective_values, objective_indices, overwrite
        ).perform()
        if isinstance(output_file, list):
            return result
        self = super().__new__(cls)
        self.input_file = input_file
        self.output_file = output_file
        self.num_objectives = num_objectives
        self.objective_values = objective_values
        self.objective_indices = objective_indices
        self.overwrite = overwrite
        return self


class insert_objectives:
    """Register measurements by matching numeric descriptors (default 5 decimals).

    input_file is a CSV path or list with a header, all descriptors followed
    by measurements in objective_indices order. Omit indices to supply all
    num_objectives properties. Missing values preserve existing cells.
    Set overwrite=False to fill gaps only.

    output_file is the existing candidate CSV path or list with a header.
    A candidate list is updated in place and returned. CSV calls return an
    insert_objectives instance. Each input row must match one unique candidate.
    """

    def __new__(cls, input_file, output_file, num_objectives, ndigits=None,
                objective_indices=None, overwrite=True):
        result = nimo.output_tools.analysis_output_insert.Insert(
            input_file, output_file, num_objectives, ndigits, objective_indices, overwrite
        ).perform()
        if isinstance(output_file, list):
            return result
        self = super().__new__(cls)
        self.input_file = input_file
        self.output_file = output_file
        self.num_objectives = num_objectives
        self.ndigits = ndigits
        self.objective_indices = objective_indices
        self.overwrite = overwrite
        return self


def proposed_conditions(input_file):
    """Read numeric descriptors from a proposal CSV, excluding the header and action IDs.

    Args:
        input_file (str or Path): Proposal CSV from selection.

    Returns:
        list: One list of floating-point descriptors per proposal in file order.
    """

    conditions = []

    with open(input_file) as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            conditions.append([float(row[i + 1]) for i in range(len(row) - 1)])

    return conditions




def history(input_file, num_objectives, itt = None, history_file = None):
    """Track numeric candidate rows whose final property is observed.

    Args:
        input_file (str or Path): Candidate CSV.
        num_objectives (int): Number of trailing property columns.
        itt (int): Zero-based cycle number when extending a history.
        history_file (list): Existing history to update. Omit to start at cycle zero.

    Returns:
        list: Entries of the form ``[cycle, descriptors, properties]``.
            Later calls append only previously unseen descriptor combinations.
    """

    if history_file is None:

        arr = np.genfromtxt(input_file, skip_header=1, delimiter=',')
        arr_train = arr[~np.isnan(arr[:, - 1]), :]

        X_train = arr_train[:, : - num_objectives].tolist()
        t_train = arr_train[:, - num_objectives:].tolist()

        history_file = []

        if len(X_train) != 0:

            for i in range(len(X_train)):
                history_file.append([0, X_train[i], t_train[i]])

    else:

        obs_X = []

        for i in range(len(history_file)):
            obs_X.append(history_file[i][1])

        arr = np.genfromtxt(input_file, skip_header=1, delimiter=',')
        arr_train = arr[~np.isnan(arr[:, - 1]), :]

        X_train = arr_train[:, : - num_objectives].tolist()
        t_train = arr_train[:, - num_objectives:].tolist()

        for i in range(len(X_train)):

            if X_train[i] not in obs_X:
                history_file.append([itt+1, X_train[i], t_train[i]])

    return history_file



class analysis():
    """Analyze SLESA logs with ``method="WAM"`` and the matching candidate CSV."""

    def __init__(self, method, input_file, output_file = None, num_objectives = None, 
                 num_discretize = None, y_plot_range = None):
        """Constructor
        
        This function do not depend on robot.

        Args:
            method (str): "RE" or "BO"or "BLOX" or "PDC"
            input_file (str): the file for candidates for AI algorithm
            output_file (str): the file for proposals from AI algorithm
            num_objectives (int): the number of objectives

        """

        self.method = method
        self.input_file = input_file
        self.output_file = output_file
        self.num_objectives = num_objectives

        self.num_discretize = num_discretize
        self.y_plot_range = y_plot_range
        
        res = self.module_selection()
        


    def module_selection(self):
        """Run the selected analysis."""
        res = 'False'
        if self.method == "WAM":
            res = nimo.ai_tools.ai_tool_slesa_WAM.SLESA_WAM(self.input_file, 
            self.num_discretize, self.y_plot_range).calculation()
            return res


