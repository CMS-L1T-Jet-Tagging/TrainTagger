"""Jet Tag Model base class and additional functionality for model registering

Written 28/05/2025, cebrown@cern.ch
"""

import functools
import json
import os
from abc import ABC, abstractmethod

import numpy as np
import numpy.typing as npt
import yaml
from schema import Schema, And, Use, Optional

from tagger.plot.basic import loss_history
from tagger.data.tools import constituents_mask

import importlib
from tagger.model.model_modules import MODEL_MODULES


class JetTagModel(ABC):
    """Parent Class for Jet Tag Models

    Abstract Base Class not for use directly
    """

    def __init__(self, output_dir: str):
        """
        Args:
            output_dir (str): Saving directory for model artefacts
        """
        self.output_directory = output_dir

        self.jet_model = None
        self.hls_jet_model = None

        self.particle_input_vars = []
        self.jet_input_vars = []
        self.extra_vars = []
        self.class_labels = []

        self.run_config = {}
        self.model_config = {}
        self.quantization_config = {}
        self.training_config = {}
        self.firmware_config = {}
        self.inputs = {}

        self.results_dict = {}

        self.output_id_name = 'jet_id_output'
        self.output_pt_name = 'pT_output'
        self.loss_name = ''

        self.callbacks = []

        self.history = None

    # Name of the layer with one pT weight per constituent, None if the model has none
    output_pt_weights_name = None

    run_schema ={"verbose" : And(int, lambda s: s in [1,2,3]),
                  "debug": bool,
                  "num_threads" : And(int, lambda s: 1 <= s <= 128),
                 }

    def load_yaml(self, yaml_path: str):
        """Load config dictionaries

        Args:
            yaml_path (str): Path to yaml file
        """

        with open(yaml_path, 'r') as stream:
            yaml_dict = yaml.safe_load(stream)

        self.run_config = yaml_dict['run_config']
        self.model_config = yaml_dict['model_config']
        self.quantization_config = yaml_dict['quantization_config']
        self.training_config = yaml_dict['training_config']
        self.input_config = yaml_dict['input_config']
        if "firmware_config" in yaml_dict:
            self.firmware_config = yaml_dict['firmware_config']

    @abstractmethod
    def build_model(self, **kwargs):
        """
        Build the model layers, must be written for child class
        """

    @abstractmethod
    def compile_model(self, **kwargs):
        """
        Compile the model, adding loss function and callbacks
        Must be written for child class
        """

    @abstractmethod
    def fit(self, **kwargs):
        """
        Fit the model to the training data
        Must be written for child class
        """

    def firmware_convert(self, **kwargs):
        """
        Convert the model for firmware
        Must be written for child class if you want to run the synthesis steps
        """

    def predict(self, X_test, verbose="auto") -> tuple:
        """Predict method for model

        Args:
            particle_features_test (npt.NDArray[np.float64]): Input X test
            verbose (int or "auto"): Keras verbosity of the prediction, 0 for silent

        Returns:
            tuple: (class_predictions , pt_ratio_predictions)
        """

        if type(X_test) == dict:
            prepared_inputs = self.prepare_inputs(X_test)[0]
        else:
            prepared_inputs = X_test

        model_outputs = self.jet_model.predict(prepared_inputs, verbose=verbose)
        class_predictions = model_outputs[0]
        pt_ratio_predictions = model_outputs[1].flatten()
        return (class_predictions, pt_ratio_predictions)


    def save_results_dict(self,out_dir : str = "None"):
        if out_dir == "None":
            out_dir = self.output_directory
        with open(os.path.join(out_dir, "results_dict.json"), "w") as f:
            json.dump(self.results_dict,f, indent=4)

    def load_results_dict(self,out_dir : str = "None"):
        if out_dir == "None":
            out_dir = self.output_directory
        with open(os.path.join(out_dir, "results_dict.json"), "r") as f:
                self.results_dict = json.load(f)

    def save_decorator(save_func):
        """Decorator used to include additional
        saving functionality for child classes
        """

        @functools.wraps(save_func)
        def wrapper(self, out_dir: str = "None"):
            """Wrapper adding saving functionality

            Args:
                out_dir (str): Where to save the model. Defaults to
                None but overridden to output_directory.
            """
            if out_dir == "None":
                out_dir = self.output_directory
            # Save additional jsons associated with model
            # Dump input variables
            with open(os.path.join(out_dir, "particle_input_vars.json"), "w") as f:
                json.dump(self.particle_input_vars, f, indent=4)
            # Dump jet variables
            with open(os.path.join(out_dir, "jet_input_vars.json"), "w") as f:
                json.dump(self.jet_input_vars, f, indent=4)
            # Dump extra variables
            with open(os.path.join(out_dir, "extra_vars.json"), "w") as f:
                json.dump(self.extra_vars, f, indent=4)
            # Dump class variables
            with open(os.path.join(out_dir, "class_labels.json"), "w") as f:
                json.dump(self.class_labels, f, indent=4)

            with open(os.path.join(out_dir, "results_dict.json"), "w") as f:
                json.dump(self.results_dict,f, indent=4)

            # Do the rest of the saving, defined in child class
            save_func(self, out_dir)

        return wrapper

    def load_decorator(load_func):
        """Decorator used to include additional
        loading functionality for child classes
        """

        @functools.wraps(load_func)
        def wrapper(self, out_dir: str = "None"):
            """Wrapper adding loading functionality

            Args:
                out_dir (str): Where to load the model from. Defaults to
                None but overridden to output_directory.
            """
            if out_dir == "None":
                out_dir = self.output_directory
            # Save additional jsons associated with model
            # Dump input variables
            with open(os.path.join(out_dir, "particle_input_vars.json"), "r") as f:
                self.particle_input_vars = json.load(f)
            # Dump jet variables
            with open(os.path.join(out_dir, "jet_input_vars.json"), "r") as f:
                self.jet_input_vars = json.load(f)
            # Dump extra variables
            with open(os.path.join(out_dir, "class_labels.json"), "r") as f:
                self.class_labels = json.load(f)
            # Dump class variables
            with open(os.path.join(out_dir, "extra_vars.json"), "r") as f:
                self.extra_vars = json.load(f)
            # Load results dict
            with open(os.path.join(out_dir, "results_dict.json"), "r") as f:
                self.results_dict = json.load(f)
            # Do the rest of the loading, defined in child class
            load_func(self, out_dir)

        return wrapper

    def set_labels(self, particle_input_vars: str, jet_input_vars: str, extra_vars: str, class_labels: str):
        """Set internal labels

        Args:
            particle_input_vars (str): Input variable names
            jet_input_vars (str): Jet variable names
            extra_vars (str): Extra variable names
            class_labels (str): Class label names
        """
        self.particle_input_vars = particle_input_vars
        self.jet_input_vars = jet_input_vars
        self.extra_vars = extra_vars
        self.class_labels = class_labels

    def plot_loss(self):
        """Plot the loss of the model to the output directory"""
        out_dir = self.output_directory
        # Produce some basic plots with the training for diagnostics
        plot_path = os.path.join(out_dir, "plots/training")
        os.makedirs(plot_path, exist_ok=True)

        # Plot history
        loss_history(plot_path, [self.loss_name + self.output_id_name, self.loss_name + self.output_pt_name], self.history)

    def prepare_inputs(self, raw_inputs: dict) -> dict:
        """Prepare the input dictionary for the model from a list of arrays

        Args:
            raw_inputs: Dictionary of all possible input arrays (currently requires basic_input, jet_pt and jet_eta)

        Returns:
            dict: Dictionary of required input arrays
        """

        # get relevant feature indices
        pt_rel_idx = self.particle_input_vars.index("pt_rel")

        # build all possible inputs, add here if ever in need of new ones
        input_dict = {
            'basic_input': raw_inputs['basic_input'],
            'basic_mask': constituents_mask(raw_inputs['basic_input'], 10),
            'pt_mask': constituents_mask(raw_inputs['basic_input'], 10)[:, :, 0],
            'constituent_fraction': raw_inputs['basic_input'][:, :, pt_rel_idx],
        }

        # remove unused inputs
        for key in list(input_dict.keys()):
            if key not in self.input_config['basic_features']:
                del input_dict[key]

        # add jet features if specified in model config
        if len(self.input_config['jet_features']) > 0:
            input_dict['jet_features'] = raw_inputs['jet_features']

        input_shapes = {k: v.shape[1:] for k, v in input_dict.items()}

        return input_dict, input_shapes

class JetModelFactory:
    """The factory class for creating Jet Tag Models"""

    registry = {}
    """ Internal registry for available Jet Tag Models """



    @classmethod
    def register(cls, name: str):
        """Decorator for registering new jet tag models

        Args:
            name (str): Name of the model
        """

        def inner_wrapper(wrapped_class: JetTagModel):
            if name in cls.registry:
                print(f'Jet Tagger Model {name} already exists. Will replace it')
            cls.registry[name] = wrapped_class
            return wrapped_class

        return inner_wrapper

    @classmethod
    def create_JetTagModel(cls, name: str, folder: str, **kwargs) -> 'JetTagModel':
        """Factory command to create the Jet Tag Model"""

        if name not in cls.registry:
            if name not in MODEL_MODULES:
                available = sorted(set(cls.registry) | set(MODEL_MODULES))
                raise ValueError(f"Unknown model '{name}'. Available: {available}")
            importlib.import_module(MODEL_MODULES[name])

        jettag_class = cls.registry[name]
        model = jettag_class(folder, **kwargs)

        return model
