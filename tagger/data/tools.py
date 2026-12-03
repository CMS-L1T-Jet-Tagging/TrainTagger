# Python
import gc
import json
import os
import shutil
from pathlib import Path

import awkward as ak

# Third party
import numpy as np
import uproot
import yaml
from tqdm import tqdm

# Dataset configuration
from .config import EXTRA_FIELDS, FILTER_PATTERN, INPUT_TAG, JET_NN_FIELDS, N_PARTICLES

gc.set_threshold(0)

# >>>>>>>>>>>>>>>>>>>PRIVATE FUNCTIONS<<<<<<<<<<<<<<<<<<<<<<

def _add_response_vars(data):
    data['jet_ptUncorr_div_ptGen'] = ak.nan_to_num(
        data['jet_pt_phys'] / data['jet_genmatch_pt'], copy=True, nan=0.0, posinf=0.0, neginf=0.0
    )
    data['jet_ptCorr_div_ptGen'] = ak.nan_to_num(
        data['jet_pt_corr'] / data['jet_genmatch_pt'], copy=True, nan=0.0, posinf=0.0, neginf=0.0
    )
    data['jet_ptRaw_div_ptGen'] = ak.nan_to_num(
        data['jet_pt_raw'] / data['jet_genmatch_pt'], copy=True, nan=0.0, posinf=0.0, neginf=0.0
    )

def _split_flavor(data):
    """
    Splits data by particle flavor and applies conditions for each category. Also creates the pT target.

    Parameters:
        data (awkward array): The input data to split.

    Returns:
        dict: A dictionary containing the split data by label.
    """

    genmatch_pt_base = data['jet_genmatch_pt'] > 0

    # Define conditions for each label
    conditions = {
        "b": (
            genmatch_pt_base
            & (data['jet_muflav'] == 0)
            & (data['jet_tauflav'] == 0)
            & (data['jet_elflav'] == 0)
            & (data['jet_genmatch_hflav'] == 5)
        ),  # Bottom
        "charm": (
            genmatch_pt_base
            & (data['jet_muflav'] == 0)
            & (data['jet_tauflav'] == 0)
            & (data['jet_elflav'] == 0)
            & (data['jet_genmatch_hflav'] == 4)
        ),  # Charm
        "light": (
            genmatch_pt_base
            & (data['jet_muflav'] == 0)
            & (data['jet_tauflav'] == 0)
            & (data['jet_elflav'] == 0)
            & (data['jet_genmatch_hflav'] == 0)
            & (
                (abs(data['jet_genmatch_pflav']) == 0)
                | (abs(data['jet_genmatch_pflav']) == 1)
                | (abs(data['jet_genmatch_pflav']) == 2)
                | (abs(data['jet_genmatch_pflav']) == 3)
            )
        ),  # uds
        "gluon": (
            genmatch_pt_base
            & (data['jet_muflav'] == 0)
            & (data['jet_tauflav'] == 0)
            & (data['jet_elflav'] == 0)
            & (data['jet_genmatch_hflav'] == 0)
            & (data['jet_genmatch_pflav'] == 21)
        ),  # Gluon
        "taup": (
            genmatch_pt_base
            & (data['jet_muflav'] == 0)
            & (data['jet_tauflav'] == 1)
            & (data['jet_taucharge'] > 0)
            & (data['jet_elflav'] == 0)
        ),  # Tau +
        "taum": (
            genmatch_pt_base
            & (data['jet_muflav'] == 0)
            & (data['jet_tauflav'] == 1)
            & (data['jet_taucharge'] < 0)
            & (data['jet_elflav'] == 0)
        ),  # Tau -
        "muon": (
            genmatch_pt_base & (data['jet_muflav'] == 1) & (data['jet_tauflav'] == 0) & (data['jet_elflav'] == 0)
        ),  # muon
        "electron": (
            genmatch_pt_base & (data['jet_muflav'] == 0) & (data['jet_tauflav'] == 0) & (data['jet_elflav'] == 1)
        ),  # electron
    }

    # Automatically generate class labels based on the order of keys in conditions
    class_labels = {label: idx for idx, label in enumerate(conditions)}
    pileup_idx = len(class_labels)
    class_labels['pileup'] = pileup_idx

    # Initialize the new array in data for numeric labels with default for pileup entries
    data['class_label'] = ak.full_like(data['jet_genmatch_pt'], pileup_idx)

    # Assign numeric values based on conditions using awkward's where function
    for label, condition in conditions.items():
        data['class_label'] = ak.where(condition, class_labels[label], data['class_label'])

    # Set pt regression target
    hadrons = conditions["b"] | conditions["charm"] | conditions["light"] | conditions["gluon"]
    leptons = conditions["taup"] | conditions["taum"] | conditions["muon"] | conditions["electron"]

    hadron_pt_ratio = ak.nan_to_num(data["jet_genmatch_pt"] / data["jet_pt_phys"], nan=0, posinf=0, neginf=0)
    lepton_pt_ratio = ak.nan_to_num((data["jet_genmatch_lep_vis_pt"] / data["jet_pt_phys"]), nan=0, posinf=0, neginf=0)

    hadron_pt = ak.nan_to_num(data["jet_genmatch_pt"], nan=0, posinf=0, neginf=0)
    lepton_pt = ak.nan_to_num((data["jet_genmatch_lep_vis_pt"]), nan=0, posinf=0, neginf=0)

    data['target_pt'] = np.clip(hadrons * hadron_pt_ratio + leptons * lepton_pt_ratio, 0.3, 2)
    data['target_pt_phys'] = hadrons * hadron_pt + leptons * lepton_pt

    # Set pt correction target of pileup jets to 1.0
    data['target_pt'] = ak.where(data['class_label'] == pileup_idx, -1., data['target_pt']) # set target pt to -1 for pileup jets, replced in loss, served as indicator pu punishment factor
    data['target_pt_phys'] = ak.where(data['class_label'] == pileup_idx, data['jet_pt_phys'], data['target_pt_phys'])

    # Apply pt_cut
    jet_ptmin_gen = data['target_pt_phys'] > 5.0
    for key in conditions:
        conditions[key] = conditions[key] & jet_ptmin_gen

    # Sanity check for data consistency
    split_data_sum = sum(sum(conditions[label]) for label, condition in conditions.items())
    matched_entries =  data['class_label'] != pileup_idx
    if split_data_sum != len(data[jet_ptmin_gen & matched_entries]):
        raise ValueError(
            f"""Data splitting error: Total matched entries ({split_data_sum})
            do not match the filtered data length ({len(data[jet_ptmin_gen])})."""
        )

    return data[jet_ptmin_gen], class_labels

def _get_puppicand_fields(tag):

    # Get the directory of the current file (tools.py)
    current_dir = os.path.dirname(__file__)

    # Construct the path to puppicand_fields.yml relative to tools.py
    puppicand_fields_path = os.path.join(current_dir, "puppicand_fields.yml")

    # Load the YAML file as a dictionary
    with open(puppicand_fields_path, "r") as file:
        puppicand_fields = yaml.safe_load(file)
    return puppicand_fields[tag]


def _pad_fill(array, target):
    '''
    pad an array to target length and then fill it with 0s
    '''
    return ak.fill_none(ak.pad_none(array, target, axis=1, clip=True), 0)

def _make_nn_inputs(data_split, tag, jet_fields, n_parts):

    features = _get_puppicand_fields(tag)
    # Concatenate all the inputs
    inputs_list = []

    # Vertically stacked them to create input sets
    # https://awkward-array.org/doc/main/user-guide/how-to-restructure-concatenate.html
    # Also pad and fill them with 0 to the number of constituents we are using (nconstit)
    for field in features:
        field_array = data_split["jet_puppicand"][field]

        padded_filled_array = _pad_fill(field_array, n_parts)
        inputs_list.append(padded_filled_array[:, :, np.newaxis])

    # batch_size, n_particles, n_features
    inputs = ak.concatenate(inputs_list, axis=2)
    data_split['nn_inputs'] = inputs

    # jet inputs
    jet_fields = _get_puppicand_fields(jet_fields)
    inputs_jets = ak.concatenate([data_split[jet_field][:, np.newaxis] for jet_field in jet_fields], axis=1)
    data_split['nn_jet_features'] = inputs_jets

    return

def _save_chunk_metadata(metadata_file, chunk, entries, outfile):

    chunk_info = {"chunk": chunk, "entries": entries, "file": outfile}

    # Load existing metadata or start a new list
    if os.path.exists(metadata_file):
        with open(metadata_file, "r") as f:
            content = f.read()
            metadata = json.loads(content) if content.strip() else []
    else:
        metadata = []

    metadata.append(chunk_info)

    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=4)

    return

def _save_dataset_metadata(outdir, class_labels, tag, jet_fields, extras):

    dataset_metadata_file = os.path.join(outdir, 'variables.json')

    metadata = {
        "outputs": class_labels,
        "inputs": _get_puppicand_fields(tag),
        "jet_fields": _get_puppicand_fields(jet_fields),
        "extras": _get_puppicand_fields(extras),
    }

    with open(dataset_metadata_file, "w") as f:
        json.dump(metadata, f, indent=4)

    return

def _uproot_source(infile, tree):
    """
    Creates a dictionary with
    {filepath/*/*.root: "outnano/Jets",} structure for uproot.iterate()
    """
    inputs = [infile] if isinstance(infile, (str, bytes, os.PathLike)) else infile
    sources = {}

    for item in inputs:
        item = os.fsdecode(os.fspath(item))
        if os.path.isdir(item):
            files = sorted(Path(item).rglob("*.root"))
            if not files:
                raise FileNotFoundError(f"No ROOT files found in {item}")
            for path in files:
                sources[str(path)] = tree
        else:
            sources[item] = tree

    return sources

def _process_chunk(data_split, tag, jet_fields, extras, n_parts, chunk, outdir):
    """
    Process chunk of data_split to save/parse it for training datasets
    """

    # Create the NN inputs
    _make_nn_inputs(data_split, tag, jet_fields, n_parts)
    extra_features = _get_puppicand_fields(extras)

    # Save them to a root file
    save_fields = ['nn_inputs', 'nn_jet_features', 'class_label', 'target_pt', 'target_pt_phys'] + extra_features

    # Filter the data_split to only include save_fields
    filtered_data = {field: data_split[field] for field in save_fields}

    # Save chunk to files
    outfile = os.path.join(outdir, f'data_chunk_{chunk}.root')
    with uproot.recreate(outfile) as f:
        f["data"] = filtered_data

    # Log metadata
    metadata_file = os.path.join(outdir, "metadata.json")
    _save_chunk_metadata(metadata_file, chunk, len(data_split), outfile)  # Chunk, Entries, Outfile

    del data_split, filtered_data, outfile
    # Delete the variables to save memory
    gc.collect()

    return


# >>>>>>FUNCTIONS THAT SHOULD BE USED EXTERNALLY!<<<<<<<


def extract_array(tree, field, entry_stop):
    """
    Extracts an array from the tree with a limit on the number of entries.
    """
    return tree[field].array(entry_stop=entry_stop)


def extract_nn_inputs(data, input_vars, jet_vars, n_parts=16, n_entries=None):
    """
    Extract nn inputs based on the input_vars list
    """

    # Concatenate all the inputs
    inputs_list = []

    for field in input_vars:

        field_array = extract_array(data, f"jet_puppicand_{field}", n_entries)

        padded_filled_array = _pad_fill(field_array, n_parts)
        inputs_list.append(padded_filled_array[:, :, np.newaxis])

    # batch_size, n_particles, n_features
    inputs = ak.concatenate(inputs_list, axis=2)

    # Jet Inputs
    jet_inputs_list = []
    for jet_field in jet_vars:
        jet_array = extract_array(data, jet_field, n_entries)
        jet_inputs_list.append(jet_array[:, np.newaxis])

    jet_inputs = ak.concatenate(jet_inputs_list, axis=1) if jet_inputs_list else ak.Array(np.empty((0, 0)))

    return inputs, jet_inputs


def sort_arrays(sorting_val, *arrays):
    '''
    Sort arrays in descending order of sorting_val, along the last axis
    '''

    sort_index = ak.argsort(sorting_val, ascending=False)
    arrays_sorted = [arr[sort_index] for arr in arrays]

    return arrays_sorted


def group_id_values(event_id, *arrays, num_elements=2, ordering_var=None):
    '''
    Group values according to event id.
    Filter out events that have fewer than num_elements entries.
    If ordering_var is provided, sort each group (in all arrays) in
    descending order of ordering_var.
    Zero-length arrays are passed through unchanged.
    '''
    event_id = ak.to_numpy(event_id)

    # Stable sort so entries keep their original relative order within an event
    order = np.argsort(event_id, kind="stable")
    sorted_id = event_id[order]

    _, counts = np.unique(sorted_id, return_counts=True)

    # Drop small events *before* grouping, so nothing is built and then discarded
    keep_event = counts >= num_elements
    keep_entry = np.repeat(keep_event, counts)

    idx = order[keep_entry]
    counts = counts[keep_event]

    grouped_id = ak.unflatten(event_id[idx], counts)

    grouped_arrays = []
    for arr in arrays:
        if len(arr) == 0:
            # Nothing to sort/filter/group: keep it as an empty array
            grouped_arrays.append(arr)
        else:
            grouped_arrays.append(ak.unflatten(arr[idx], counts))

    if ordering_var is not None and len(ordering_var) > 0:
        grouped_ordering = ak.unflatten(ordering_var[idx], counts)
        # Per-event permutation, largest ordering_var first
        sort_idx = ak.argsort(grouped_ordering, axis=1, ascending=False)
        grouped_arrays = [
            arr if len(arr) == 0 else arr[sort_idx]
            for arr in grouped_arrays
        ]

    return grouped_id, grouped_arrays



def to_ML(data, class_labels):
    """
    Take in the data from make_data (loaded by load_data) and make them ready for training.
    """
    X = np.asarray(data['nn_inputs'])
    jet_features = np.asarray(data['nn_jet_features'])
    labels = np.asarray(data["class_label"], dtype=int)
    y = np.eye(len(class_labels), dtype=np.float32)[labels] # one-hot encoding
    pt_target = np.asarray(data['target_pt'])
    truth_pt = np.asarray(data['target_pt_phys'])
    jet_pt_phys = np.asarray(data['jet_pt_phys'])

    return X, jet_features, y, pt_target, truth_pt, jet_pt_phys


def constituents_mask(x, features_dim):
    x = ak.to_numpy(x)

    # 1 if the entire constituent feature vector is zero
    all_zero = np.all(x == 0, axis=-1, keepdims=True)

    # 1 for real constituents, 0 for zero-padded constituents
    mask = (~all_zero).astype(x.dtype)

    # Broadcast to all features
    mask = np.broadcast_to(
        mask,
        (mask.shape[0], mask.shape[1], features_dim)
    )

    return mask

def load_data(outdir, percentage, model, test_ratio=0.1, fields=None, save_seed=False, shuffle=True):
    """
    Load a specified percentage of the dataset using uproot.concatenate.

    Parameters:
        outdir (str): The output directory containing the data chunks.
        percentage (float): The percentage of TOTAL data to load (0-100).
        test_ratio (float): how much of the total data would be used for testing (0-1)
        fields (list, optional): Specific fields to load. If None, load all fields.
        shuffle (bool): shuffle the jets before the split; False keeps the file order.

    Returns:
        awkward.Array: Concatenated data arrays from selected chunks.
    """

    print("Loading data from: ", outdir)
    print("Loading percentage: ", percentage)
    print("With test ratio of: ", test_ratio)

    # Load metadata to determine chunks to load
    metadata_file = os.path.join(outdir, "metadata.json")
    print("Loading metadata from: ", metadata_file)
    with open(metadata_file, "r") as f:
        metadata = json.load(f)

    total_chunks = len(metadata)
    chunks_to_load = int(np.ceil((percentage / 100) * total_chunks))

    seed = np.random.randint(2**32 - 1)
    print("my data loading seed is:", seed)
    if save_seed:
        model.results_dict['data_seed'] = seed
    # Collect the file paths for the chunks to load
    rng = np.random.default_rng(seed)
    sel = np.sort(rng.choice(total_chunks, chunks_to_load, replace=False))
    chunk_files = [f"{metadata[i]['file']}:data" for i in sel]

    # Use uproot.concatenate to load and combine data from multiple files
    data = uproot.concatenate(
        [f"{file}" for file in chunk_files],
        filter_name=fields,
        library="ak"
    )

    # Load corresponding metadata for classlabels/input variables
    data_metadata_file = os.path.join(outdir, "variables.json")
    with open(data_metadata_file, "r") as f:
        variables = json.load(f)
        class_labels = variables['outputs']
        input_vars = variables['inputs']
        jet_vars = variables['jet_fields']
        extra_vars = variables['extras']

    # Pile up masking and basic input configuration filtering based on model config
    pu_mask = (data['class_label'] == class_labels['pileup'])

    # remove unwanted basic input variables
    remove_basic_fields = [i for i, x in enumerate(input_vars) if x not in model.input_config['basic_input_config']]
    data['nn_inputs'] = np.delete(data['nn_inputs'], remove_basic_fields, axis=2)

    # remove unwanted jet features
    remove_jet_fields = [i for i, x in enumerate(jet_vars) if x not in model.input_config['jet_features']]
    data['nn_jet_features'] = np.delete(data['nn_jet_features'], remove_jet_fields, axis=1)

    # pileup masking if not training on pileup
    if not model.training_config['pileup']:
        class_labels.pop('pileup', None)  # Remove pileup from class_labels if not training on it
        data = data[~pu_mask]

    # Shuffle the data indices
    total_data_len = len(data)
    indices = np.arange(total_data_len)
    if shuffle:
        np.random.shuffle(indices)

    # Split indices based on test_ratio
    split_index = int((1 - test_ratio) * total_data_len)
    train_indices, test_indices = indices[:split_index], indices[split_index:]

    # Split the data into training and testing sets
    train_data = data[train_indices]
    test_data = data[test_indices]

    return train_data, test_data, class_labels, input_vars, jet_vars, extra_vars

def make_data(
    infile='/eos/cms/store/cmst3/group/l1tr/sewuchte/l1teg/fp_jettuples_220926_170X_v0.1/All200_part0.root',
    outdir='training_data/',
    tag=INPUT_TAG,
    jet_fields=JET_NN_FIELDS,
    extras=EXTRA_FIELDS,
    n_parts=N_PARTICLES,
    ratio=1.0,
    step_size="100MB",
    tree="outnano/jets",
    num_workers=8
):
    """
    Process the data set in chunks from the input ntuples file.

    Parameters:
        infile (str): infile (str or iterable): ROOT file(s), folder(s), or wildcard pattern(s).
        outdir (str): The output directory.
        tag (str): Input tags to use from puppicands, defined in puppicand_fields.yml.
        jet_fields (list): List of jet NN fields to use for training.
        extras (str): Extra fields to store for plotting, defined in puppicand_fields.yml
        n_parts (int): Number of constituent particles to use for tagging.
        fraction (float) : fraction from (0-1) of data to process for training/testing
        step_size (str): Step size for uproot iteration.
    """

    # Count entries over the same sources that Uproot will iterate.
    data_sources = _uproot_source(infile, tree)
    num_entries = sum(
        entry[-1] if isinstance(entry, tuple) else entry
        for entry in uproot.num_entries(data_sources)
    )
    if num_entries == 0:
        raise ValueError(f"No entries found in input: {infile}")
    print('Number of entries: ',num_entries)
    # Check if output dir already exists, remove if so
    if os.path.exists(outdir):
        confirm = input(f"The directory '{outdir}' already exists. Do you want to delete it and continue? [y/n]: ")
        if confirm.lower() == 'y':
            shutil.rmtree(outdir)
            print(f"Deleted existing directory: {outdir}")
        else:
            print("Exiting without making changes.")
            return

    # Create output training dataset
    os.makedirs(outdir, exist_ok=True)
    print("Output directory:", outdir)


    num_entries_done = 0
    chunk = 0

    for data in (pbar := tqdm(uproot.iterate(data_sources, filter_name=FILTER_PATTERN, how="zip", step_size=step_size, num_workers=num_workers))):
        pbar.set_description(f'Processing chunk {chunk}')

        num_entries_done += len(data)  # count before cuts

        # Define jet kinematic cuts
        jet_cut = (data['jet_pt_phys'] > 15) & (np.abs(data['jet_eta_phys']) < 2.4) & (data['jet_reject'] == 0)
        data = data[jet_cut]

        # Add additional response variables
        # _add_response_vars(data)
        # Split data into all the training classes
        data_split, class_labels = _split_flavor(data)

        # If first chunk then save metadata of the dataset
        if chunk == 0:
            _save_dataset_metadata(outdir, class_labels, tag, jet_fields, extras)

        # Process and save training data for a given feature set
        _process_chunk(data_split, tag=tag, jet_fields=jet_fields, extras=extras, n_parts=n_parts, chunk=chunk, outdir=outdir)

        # Number of chunk for indexing files
        chunk += 1
        if num_entries_done / num_entries >= ratio:
            break
