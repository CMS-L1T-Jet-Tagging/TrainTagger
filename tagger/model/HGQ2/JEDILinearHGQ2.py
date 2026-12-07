import json
import os
from schema import Schema, And, Use, Optional
from math import log2

import numpy.typing as npt
import keras
import numpy as np
from keras.layers import BatchNormalization, Input, Activation, GlobalAveragePooling1D, AveragePooling1D, Flatten,Rescaling

import hgq
from hgq.layers import QConv1D, QDense, QMeanPow2,QBatchNormalization, QSoftmax,QLayerBaseSingleInput,QLayerBaseMultiInputs,  QEinsumDenseBatchnorm, QGlobalAveragePooling1D, QAdd,QSum, QMultiply
from hgq.layers.activation import QUnaryFunctionLUT
from hgq.config import LayerConfigScope, QuantizerConfigScope, QuantizerConfig
from hgq.regularizers import MonoL1
from hgq.constraints import MinMax
from hgq.utils.sugar import FreeEBOPs, BetaScheduler,PieceWiseSchedule,EarlyStoppingWithEbopsThres,BetaPID

from keras.models import load_model
import hls4ml
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tagger.data.tools import load_data, to_ML
from tagger.model.HGQ2.HGQ2Model import HGQ2Model
from tagger.model.JetTagModel import JetModelFactory, JetTagModel
from tagger.model.common import initialise_tensorflow

@JetModelFactory.register('JEDILinearHGQ2')
class JEDILinearHGQ2(HGQ2Model):

    schema = Schema(
            {
                "model": str,
                ## generic run config coniguration
                "run_config" : JetTagModel.run_schema,
                "model_config" : {"name" : str,
                                  "embedding_layers" : list,
                                  "classification_layers" : list,
                                  "classification_parallelisation_factor" : list,
                                  "regression_layers" : list,
                                  "regression_parallelisation_factor" : list,
                                  "beta": And(float, lambda s: 1.0 >= s >= 0.0),
                                  },

                "training_config" : HGQ2Model.training_config,

                "input_config" : HGQ2Model.input_config,

                "firmware_config" : HGQ2Model.firmware_config,

                "quantization_config" : None
            }
    )

    def build_model(self, inputs_shape, outputs_shape):

        self.set_precision()
        self.results_dict['model_seed'] = initialise_tensorflow(self.run_config['num_threads'])

        scope0 = QuantizerConfigScope(default_q_type='kbi',
                                      k0=1,
                                      b0=8,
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

            with (
                QuantizerConfigScope(place=('weight', 'bias'), overflow_mode='SAT_SYM'),
                QuantizerConfigScope(place='datalane', heterogeneous_axis=heterogeneous_axis)):
                inp = keras.layers.Input((N_constituents, n_features),name='basic_input')

                x = QEinsumDenseBatchnorm('bnc,cC->bnC', (N_constituents, self.model_config['embedding_layers'][0]), bias_axes='C', activation='relu',iq_conf=self.inp_kif_basic)(inp)
                s = QEinsumDenseBatchnorm('bnc,cC->bnC', (N_constituents, self.model_config['embedding_layers'][1]), bias_axes='C', activation='relu', )(x)

                s2 = AveragePooling1D(N_constituents)(x)

                d = QEinsumDenseBatchnorm( 'bnc,cC->bnC', (1, self.model_config['embedding_layers'][2]), bias_axes='C', activation='relu')(s2)

                x = QAdd()([s, d])

                x = QEinsumDenseBatchnorm('bnc,cC->bnC',
                                          (N_constituents, self.model_config['embedding_layers'][3]),
                                          bias_axes='C',
                                          activation='relu',
                                        )(x)
                x = GlobalAveragePooling1D()(x)

                jet_id = QEinsumDenseBatchnorm('bc,cC->bC',self.model_config['classification_layers'][0], bias_axes='C', activation='relu', )(x)
                jet_id = QEinsumDenseBatchnorm('bc,cC->bC',self.model_config['classification_layers'][1], bias_axes='C', activation='relu', )(jet_id)
                jet_id = QEinsumDenseBatchnorm('bc,cC->bC', outputs_shape[0], bias_axes='C',name='jet_id_logits')(jet_id)

                pt_regress = QEinsumDenseBatchnorm('bc,cC->bC', self.model_config['regression_layers'][0], bias_axes='C', activation='relu', )(x)
                pt_regress = QEinsumDenseBatchnorm('bc,cC->bC', self.model_config['regression_layers'][1], bias_axes='C', activation='relu', )(pt_regress)
                pt_regress = QEinsumDenseBatchnorm('bc,cC->bC', 1, bias_axes='C',name='pT_output',oq_conf=self.reg_kif)(pt_regress)

                #Define the model using both branches
                self.jet_model = keras.Model(inputs = inp, outputs = [jet_id, pt_regress])
                print(self.jet_model.summary())
                self.results_dict['num_parameters'] = self.jet_model.count_params()
