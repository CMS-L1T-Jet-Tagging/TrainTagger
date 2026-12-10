import json
import os
from schema import Schema, And, Use, Optional
import scipy

import keras
import numpy as np
import numpy.typing as npt
from keras.layers import BatchNormalization, Input, Activation, GlobalAveragePooling1D, AveragePooling1D, Flatten
from hgq.layers import QConv1D, QDense, QMeanPow2,QBatchNormalization, QSoftmax,QLayerBaseSingleInput,QLayerBaseMultiInputs,  QEinsumDenseBatchnorm, QGlobalAveragePooling1D
from hgq.config import LayerConfigScope, QuantizerConfigScope, QuantizerConfig
from hgq.regularizers import MonoL1
from hgq.constraints import MinMax
from hgq.utils.sugar import FreeEBOPs, BetaScheduler, PieceWiseSchedule,EarlyStoppingWithEbopsThres,BetaPID
import hgq

from alkaid.converter import trace_model
from alkaid.trace import FVArray, trace
from alkaid.codegen import RTLModel

from keras.models import load_model
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tagger.data.tools import load_data, to_ML
from tagger.model.JetTagModel import JetModelFactory, JetTagModel
from tagger.model.common import cosine_decay_restarts

class HGQ2Model(JetTagModel):


    input_config = {"basic_input_config": list,
                    "basic_features": list,
                    "jet_features": list}

    training_config = { "weight_method": And(
                                        list,
                                        lambda lst: len(lst) == 2,
                                        lambda lst: all(x in ["none", "ptref", "onlyclass"] for x in lst)
                                            ),
                        "validation_split" : And(float, lambda s: s > 0.0),
                        "epochs" : And(int, lambda s: s >= 1),
                        "batch_size" : And(int, lambda s: s >= 1),
                        "learning_rate": And(float, lambda s: s > 0.0),
                        "loss_weights" : And(list, lambda s: len(s) == 2),
                        "target_ebops" : int,
                        "pileup": And(bool),
                        }

    firmware_config = { "input_precision" : dict,
                        "class_precision" : list,
                        "reg_precision": list,
                        "clock_period" : And(float, lambda s: 0.0 < s <= 10),
                        "fpga_part" : str,
                        "project_name" : str,
                        }
    
    def set_precision(self):

        self.inp_kif_basic = QuantizerConfig(q_type='kif', place='datalane',
                                k0 = self.firmware_config['input_precision']['basic_input'][0], 
                                i0 = self.firmware_config['input_precision']['basic_input'][1],
                                f0 = self.firmware_config['input_precision']['basic_input'][2],
                                round_mode='RND', overflow_mode='WRAP', trainable=False)
            
        self.soft_kif = QuantizerConfig(q_type='kif', place='datalane',
                                k0 = self.firmware_config['class_precision'][0],
                                i0 = self.firmware_config['class_precision'][1],
                                f0 = self.firmware_config['class_precision'][2],
                                round_mode='RND', overflow_mode='SAT', trainable=False)
            
        self.reg_kif = QuantizerConfig(q_type='kif', place='datalane',
                                k0 = self.firmware_config['reg_precision'][0],
                                i0 = self.firmware_config['reg_precision'][1],
                                f0 = self.firmware_config['reg_precision'][2],
                                round_mode='RND', overflow_mode='SAT', trainable=False)

        self.output_id_name = 'jet_id_logits'

    # Redefine save and load for HGQ due to needing h5 format
    @JetTagModel.save_decorator
    def save(self, out_dir):
        # Export the model
        os.makedirs(os.path.join(out_dir, 'model'), exist_ok=True)
        export_path = os.path.join(out_dir, "model/saved_model.keras")
        self.jet_model.save(export_path)
        print(f"Model saved to {export_path}")

    @JetTagModel.load_decorator
    def load(self, out_dir=None):
        # Load model
        self.jet_model = load_model(f"{out_dir}/model/saved_model.keras")
        self.set_precision()

    def predict(self, X_test) -> tuple:
        
        if type(X_test) == dict:
            prepared_inputs = self.prepare_inputs(X_test)[0]
        else:
            prepared_inputs = X_test
        model_outputs = self.jet_model.predict(prepared_inputs)
        class_predictions = model_outputs[0]
        pt_ratio_predictions = model_outputs[1].flatten()

        return (class_predictions, pt_ratio_predictions)

    def compile_model(self, num_samples: int):

        """compile the model generating callbacks and loss function
        Args:
            num_samples (int): Number of samples in the training set used for scheduling
        """

        scheduler = keras.callbacks.LearningRateScheduler(schedule = lambda epoch : cosine_decay_restarts(epoch,
                                                                                                          initial_learning_rate=self.training_config['learning_rate'],
                                                                                                          max_epochs=self.training_config['epochs']))

        es = EarlyStoppingWithEbopsThres(monitor="val_loss",
                                         patience=150,
                                         verbose=1,
                                         mode="min",
                                         restore_best_weights=True,
                                         start_from_epoch=75,
                                         ebops_threshold=self.training_config['target_ebops'] + 100000
                                        )
        terminate_on_nan = keras.callbacks.TerminateOnNaN()

        ebops_tracker = FreeEBOPs()
        ebops_scheduler = BetaPID(
            p=1, i=0.1, d=0,
            target_ebops=self.training_config['target_ebops'],
            init_beta=1e-10, warmup=10,
            max_beta=5e-6, damp_beta_on_target=0.5
        )
        # Define the callbacks using hyperparameters in the config
        self.callbacks = [
            scheduler,
            ebops_tracker,
            terminate_on_nan,
            ebops_scheduler,
            es

        ]
        # compile the tensorflow model setting the loss and metrics
        self.jet_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.training_config['learning_rate']),
            loss={
                self.loss_name + self.output_id_name: keras.losses.CategoricalCrossentropy(from_logits=True),
                self.loss_name + self.output_pt_name: keras.losses.Huber(),
            },
            loss_weights=self.training_config['loss_weights'],
            metrics={
                self.loss_name + self.output_id_name: 'categorical_accuracy',
                self.loss_name + self.output_pt_name: ['mae', 'mean_squared_error'],
            },
            weighted_metrics={
                self.loss_name + self.output_id_name: 'categorical_accuracy',
                self.loss_name + self.output_pt_name: ['mae', 'mean_squared_error'],
            }
        )

    def fit(
        self,
        X_train: npt.NDArray[np.float64],
        y_train: npt.NDArray[np.float64],
        pt_target_train: npt.NDArray[np.float64],
        sample_weight: npt.NDArray[np.float64],
    ):
        """Fit the model to the training dataset
        Args:
            X_train (npt.NDArray[np.float64]): X train dataset
            y_train (npt.NDArray[np.float64]): y train classification targets
            pt_target_train (npt.NDArray[np.float64]): y train pt regression targets
            sample_weight (npt.NDArray[np.float64]): sample weighting
        """
        keras.config.disable_traceback_filtering()

        # Train the model using hyperparameters in yaml config
        history = self.jet_model.fit(
            {'basic_input': X_train},
            [y_train,pt_target_train],
            sample_weight = [sample_weight[0], sample_weight[1]],
            epochs=self.training_config['epochs'],
            batch_size=self.training_config['batch_size'],
            verbose=self.run_config['verbose'],
            validation_split=self.training_config['validation_split'],
            callbacks=self.callbacks,
            shuffle=True,
        )
        
        logits, pt = self.jet_model.outputs
    
        probs = QSoftmax(name='jet_id_output',iq_conf=self.soft_kif, oq_conf=self.soft_kif,enable_iq=True,enable_oq=True,
                        exp_iq_conf = QuantizerConfig(q_type='kif', place='datalane',
                                                      k0 = 1, i0 = 1,f0 = 8,
                                                      round_mode='RND', overflow_mode='SAT', trainable=False),
                        exp_oq_conf = QuantizerConfig(q_type='kif', place='datalane',
                                                      k0 = 1, i0 = 1,f0 = 12,
                                                      round_mode='RND', overflow_mode='SAT', trainable=False) ,
                        inv_iq_conf = QuantizerConfig(q_type='kif', place='datalane',
                                                      k0 = 0, i0 = 3,f0 = 7,
                                                      round_mode='RND', overflow_mode='SAT', trainable=False) ,
                        inv_oq_conf = QuantizerConfig(q_type='kif', place='datalane',
                                                      k0 = 0, i0 = 3,f0 = 9,
                                                      round_mode='RND', overflow_mode='SAT', trainable=False) )(logits)
        
        
        #probs = keras.layers.Softmax(name='jet_id_output')(logits)
        #probs = Activation('softmax', name='jet_id_output')(logits)
        self.jet_model = keras.Model(self.jet_model.inputs, [probs, pt])

        self.history = history.history

        self.results_dict['best_loss'] = np.min(history.history['loss'])
        self.results_dict['best_val_loss'] = np.min(history.history['val_loss'])
        self.results_dict['best_jet_id_loss'] = np.min(history.history['jet_id_logits_loss'])
        self.results_dict['best_pT_output_loss'] = np.min(history.history['pT_output_loss'])


    def get_keras_trace_model(self):
        # Create a sub-model that outputs all intermediate layers and get keras trace
        layer_outputs = [layer.output for layer in self.jet_model.layers]
        keras_trace_model = keras.Model(inputs=self.jet_model.input, outputs=layer_outputs)
        return keras_trace_model

    def get_branch_model(self, output_name):
        output_tensor = self.jet_model.get_layer(output_name).output
        input_layers = self._get_branch_inputs(output_tensor)
        return keras.Model(input_layers, outputs=output_tensor)

    @staticmethod
    def _get_branch_inputs(output_tensor):
        # Keras 3: walk the graph via operation/node API
        visited = set()
        inputs = {}
        stack = [output_tensor]

        while stack:
            t = stack.pop()
            if id(t) in visited:
                continue
            visited.add(id(t))

            kh = t._keras_history          # still exists in Keras 3
            op = kh.operation              # NOTE: 'operation', not 'layer'
            node_index = kh.node_index

            if isinstance(op, keras.layers.InputLayer):
                inputs[op.name] = op.output
                continue

            node = op._inbound_nodes[node_index]
            stack.extend(node.arguments.keras_tensors)   # replaces node.input_tensors

        return list(inputs.values())
    
    def firmware_convert(self, firmware_dir: str, build: bool = False):
            """Run the hls4ml model conversion
            Args:
                firmware_dir (str): Where to save the firmware
                build (bool, optional): Run the full hls4ml build? Or just create the project. Defaults to False.
            """

            # Load the testing data
            test_dict = np.load(f"{self.output_directory}/testing_data/test_dict.npz", allow_pickle=False)
            test_dict = {k: test_dict[k] for k in test_dict.files}
            prepared_inputs = self.prepare_inputs(test_dict)[0]
            hgq.utils.minmax_trace.trace_minmax(self.jet_model, prepared_inputs['basic_input'],verbose=2)

            # Remove the old directory if it exists
            hls4ml_outdir = firmware_dir + '/' + self.firmware_config['project_name']
            os.system(f'rm -rf {hls4ml_outdir}')
            
            inp, out = trace_model(self.jet_model)
            self.fw_jet_model = trace(inp, out)
            
            self.fw_jet_model.save(self.output_directory + '/model/' + self.firmware_config['project_name'] +'.json')
            
            rtl = RTLModel(self.fw_jet_model, path=hls4ml_outdir, flavor='vhdl',clock_period=self.firmware_config['clock_period'])
            rtl.write()
            
            rtl = RTLModel(self.fw_jet_model, path=hls4ml_outdir, flavor='vhdl',clock_period=self.firmware_config['clock_period'],n_stages=53,latency_cutoff=-1)
            rtl.write()
            
            


