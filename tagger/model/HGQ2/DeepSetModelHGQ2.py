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

from keras.models import load_model
import hls4ml
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tagger.data.tools import load_data, to_ML
from tagger.model.HGQ2.HGQ2Model import HGQ2Model
from tagger.model.JetTagModel import JetModelFactory, JetTagModel
from tagger.model.common import initialise_tensorflow

@JetModelFactory.register('DeepSetModelHGQ2')
class DeepSetModelHGQ2(HGQ2Model):

    schema = Schema(
            {
                "model": str,
                ## generic run config coniguration
                "run_config" : JetTagModel.run_schema,
                "model_config" : {"name" : str,
                                  "conv1d_layers" : list,
                                  "conv1d_parallelisation_factor" : list,
                                  "classification_layers" : list,
                                  "classification_parallelisation_factor" : list,
                                  "regression_layers" : list,
                                  "regression_parallelisation_factor" : list,
                                  "beta": And(float, lambda s: 1.0 >= s >= 0.0),
                                  },

                "input_config" : HGQ2Model.input_config,

                "training_config" :  HGQ2Model.training_config,

                "firmware_config" : HGQ2Model.firmware_config,

                "quantization_config" : None
            }
    )

    def build_model(self, inputs_shape, outputs_shape):
        
        self.set_precision()

        self.results_dict['model_seed'] = initialise_tensorflow(self.run_config['num_threads'])

        scope0 = QuantizerConfigScope(default_q_type='kbi',
                                      b0=7,
                                      overflow_mode='wrap',
                                      i0=0,
                                      fr=MonoL1(1.e-8),
                                      ir=MonoL1(1.e-8),
                                    )

        scope1 = QuantizerConfigScope(default_q_type='kif',
                                      place='datalane',
                                      overflow_mode='wrap',
                                      f0=7,
                                      fr=MonoL1(1.e-8),
                                      ic=MinMax(0, 12),
                                    )
        heterogeneous_axis = None

        scope2 = LayerConfigScope(enable_ebops=True, heterogeneous_axis=heterogeneous_axis,beta0=1e-8)

        with scope0, scope1, scope2:

                N_constituents = inputs_shape['basic_input'][0]
                n_features = inputs_shape['basic_input'][1]

                inputs = Input(shape=(N_constituents,n_features), name='basic_input')
                main = inputs
                # Per-constituent "Conv1D, kernel_size=1" == einsum over the feature axis
                for iconv1d, depthconv1d in enumerate(self.model_config['conv1d_layers']):
                    main = QEinsumDenseBatchnorm(
                        'bnf,fh->bnh',
                        (N_constituents, depthconv1d),
                        bias_axes='h',
                        activation='relu',
                        name='Conv1D_' + str(iconv1d + 1),
                        iq_conf=self.inp_kif_basic if iconv1d == 0 else None,
                        enable_iq=True,
                    )(main)
                main = QGlobalAveragePooling1D(name='avgpool')(main)

                #jetID branch, 3 layer MLP

                # jetID branch
                jet_id = main
                for iclass, depthclass in enumerate(self.model_config['classification_layers']):
                    jet_id = QEinsumDenseBatchnorm(
                        'bf,fh->bh',
                        depthclass,
                        bias_axes='h',
                        activation='relu',
                        name='Dense_' + str(iclass + 1) + '_jetID',
                    )(jet_id)
                jet_id = QEinsumDenseBatchnorm('bc,cC->bC', outputs_shape[0], bias_axes='C',name='jet_id_logits',oq_conf=self.soft_kif,enable_oq=True,)(jet_id)
                
                pt_regress = main
                for ireg, depthreg in enumerate(self.model_config['regression_layers']):
                    pt_regress = QEinsumDenseBatchnorm(
                        'bf,fh->bh',
                        depthreg,
                        bias_axes='h',
                        activation='relu',
                        name='Dense_' + str(ireg + 1) + '_pT',
                    )(pt_regress)
                pt_regress = QEinsumDenseBatchnorm('bc,cC->bC', 1, bias_axes='C',name='pT_output',oq_conf=self.reg_kif,enable_oq=True,)(pt_regress)

                #Define the model using both branches
                self.jet_model = keras.Model(inputs = inputs, outputs = [jet_id, pt_regress])

                # Define the model using both branches

                print(self.jet_model.summary())

                self.results_dict['num_parameters'] = self.jet_model.count_params()