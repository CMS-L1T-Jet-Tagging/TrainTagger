import json
import os
from schema import Schema, And, Use, Optional
from math import log2

import numpy.typing as npt
import keras
import numpy as np
from keras.layers import BatchNormalization, Input, Activation, GlobalAveragePooling1D, AveragePooling1D, Flatten,Rescaling
import hgq
from hgq.layers import QConv1D, QDense, QMeanPow2,QBatchNormalization, QSoftmax,QLayerBaseSingleInput,QLayerBaseMultiInputs,  QEinsumDenseBatchnorm, QGlobalAveragePooling1D, QAdd,QSum, QMultiply,QLinformerAttention
from hgq.layers.activation import QUnaryFunctionLUT
from hgq.config import LayerConfigScope, QuantizerConfigScope, QuantizerConfig
from hgq.regularizers import MonoL1
from hgq.constraints import MinMax
from hgq.utils.sugar import FreeEBOPs, BetaScheduler,PieceWiseSchedule,EarlyStoppingWithEbopsThres,BetaPID

from keras.models import load_model
import hls4ml
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tagger.data.tools import load_data, to_ML
from tagger.model.JetTagModel import JetModelFactory, JetTagModel
from tagger.model.HGQ2.HGQ2Model import HGQ2Model
from tagger.model.common import initialise_tensorflow


@JetModelFactory.register('LinformerHGQ2')
class LinformerHGQ2(HGQ2Model):

    schema = Schema(
            {
                "model": str,
                ## generic run config coniguration
                "run_config" : JetTagModel.run_schema,
                "model_config" : {"name" : str,
                                  "feedforward_dim" : int,
                                  "projection_k" : int,
                                  "num_heads" : int,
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

        scope0 = QuantizerConfigScope(k0=1, b0=8, i0=1, br=MonoL1(1e-8), overflow_mode='WRAP')

        scope1 = QuantizerConfigScope(place='datalane', k0=1, f0=6, fr=MonoL1(1e-8), ir=MonoL1(1e-8))
        betascope = LayerConfigScope(beta0=self.model_config['beta'])
        
        # Linformer Attention Config
        mhaconfig = QuantizerConfigScope(
            k0=1, i0=1, f0=6, round_mode='RND', overflow_mode='SAT',
            bc=MinMax(1, 8)
        )

        FF_DIM = self.model_config['feedforward_dim']
        NUM_PARTICLES = inputs_shape['basic_input'][0]
        NUM_FEATURES = inputs_shape['basic_input'][1]
        PROJ_K = self.model_config['projection_k']
        numheads = self.model_config['num_heads']

        with betascope, scope0, scope1:
                qkv = keras.layers.Input((NUM_PARTICLES, NUM_FEATURES),name='basic_input')
                emb = QBatchNormalization(name='norm_input',iq_conf=self.inp_kif_basic)(qkv)
                emb = QDense(FF_DIM, activation='relu')(emb)
                emb = QDense(FF_DIM, activation='relu')(emb)

                q_in = keras.layers.Activation('linear', name='attn_q_in')(emb)
                k_in = keras.layers.Activation('linear', name='attn_k_in')(emb)
                v_in = keras.layers.Activation('linear', name='attn_v_in')(emb)

                with mhaconfig:
                    x = QLinformerAttention(numheads, key_dim=FF_DIM // numheads,
                            lin_kv_proj_dim=PROJ_K, name='attention1', dropout=0)(q_in, k_in, v_in)

                res = QAdd()([x, emb])
                x = QDense(FF_DIM * 2, activation='relu')(res)
                x = QDense(FF_DIM, activation='relu')(x)
                res = QAdd()([x, res])

                x = QDense(FF_DIM * 2, activation='relu')(res)
                x = QDense(FF_DIM, activation='relu')(x)
                lo2 = QAdd()([x, res])

                x = GlobalAveragePooling1D()(lo2)

                #jetID branch, 3 layer MLP

                jet_id = QEinsumDenseBatchnorm('bc,cC->bC',self.model_config['classification_layers'][0], bias_axes='C', activation='relu', )(x)
                jet_id = QEinsumDenseBatchnorm('bc,cC->bC',self.model_config['classification_layers'][1], bias_axes='C', activation='relu', )(jet_id)
                jet_id = QEinsumDenseBatchnorm('bc,cC->bC', outputs_shape[0], bias_axes='C',name='jet_id_logits')(jet_id)

                pt_regress = QEinsumDenseBatchnorm('bc,cC->bC', self.model_config['regression_layers'][0], bias_axes='C', activation='relu', )(x)
                pt_regress = QEinsumDenseBatchnorm('bc,cC->bC', self.model_config['regression_layers'][1], bias_axes='C', activation='relu', )(pt_regress)
                pt_regress = QEinsumDenseBatchnorm('bc,cC->bC', 1, bias_axes='C',name='pT_output',oq_conf=self.reg_kif)(pt_regress)

                #Define the model using both branches
                self.jet_model = keras.Model(inputs = qkv, outputs = [jet_id, pt_regress])
                print(self.jet_model.summary())
                self.results_dict['num_parameters'] = self.jet_model.count_params()

