"""Write JetTaggerModel.h, the adapter between an hls4ml jet tagger and the L1 seeded-cone JetTagger firmware.

The firmware (correlator-common jetmet/seededcone/firmware/JetTagger.cpp) computes the constituent and jet
features of the CMSSW emulator (L1Trigger/Phase2L1ParticleFlow L1TSC4NGJet.cc) and needs to know, for the
model it is built with: which inputs exist, their C++ types and sizes, how many class scores there are and the
name of the top function. All of that is known here at conversion time, so it is written down here, once, and
the firmware does no parsing or editing of the generated C++. The header also carries the model top function,
adapted to run as a pipelined sub-function of the firmware (no INTERFACE pragmas, DATAFLOW -> INLINE).

Contract with the firmware and the CMSSW emulator (checked below, by name):
  * basic_input           N_CONSTITUENTS x F, the first F of FIRMWARE_FEATURES, in that order
  * constituent_fraction  optional, N_CONSTITUENTS values of 'pt_rel'
  * jet_features          optional, the first J of FIRMWARE_JET_FEATURES, in that order
  * pt_mask               optional, N_CONSTITUENTS values of 'isfilled'
  * jet_id_output         class scores (at most CMSSW_MAX_CLASSES); the first FIRMWARE_CLASSES are written to the
                          jet word in that order
  * pT_output             one pt-regression value
"""

import os
import re

import numpy as np

from tagger.data.config import N_PARTICLES

# Feature order of L1TSC4NGJetID::setVectors (CMSSW). Written to the header as enum jettagger_model::Feature
# (F_<name>), which the firmware uses by name.
FIRMWARE_FEATURES = [
    "pt", "pt_rel", "pt_log", "deta", "dphi", "mass",
    "isPhoton", "isElectronPlus", "isElectronMinus", "isMuonPlus", "isMuonMinus",
    "isNeutralHadron", "isChargedHadronPlus", "isChargedHadronMinus",
    "z0", "dxy", "isfilled", "puppiweight", "emid", "quality", "eta",
]
FIRMWARE_JET_FEATURES = ["jet_eta", "jet_pt_log"]
# Jet tag fields of the GT jet word, in order (l1ct::JetTagClassHandler): b, c, uds, g, tau+, tau-, mu, e
FIRMWARE_CLASSES = ["b", "charm", "light", "gluon", "taup", "taum", "muon", "electron"]
# Size of the class-score buffer of the CMSSW emulator (L1TSC4NGJetID::N_model_class_outputs_max)
CMSSW_MAX_CLASSES = 16

# hls4ml input layer name -> argument of the generated predict()
INPUT_ROLES = ["basic_input", "constituent_fraction", "jet_features", "pt_mask"]
CLASS_OUTPUT, REGRESSION_OUTPUT = "jet_id_output", "pT_output"

HEADER = "JetTaggerModel.h"


def _require_prefix(used, available, what):
    if list(used) != available[: len(used)]:
        raise ValueError(
            f"{what} {list(used)} must be the first {len(used)} of the firmware/CMSSW list {available}"
        )


def _check_contract(model, inputs, outputs):
    unknown = set(inputs) - set(INPUT_ROLES)
    if unknown or "basic_input" not in inputs:
        raise ValueError(f"model inputs {list(inputs)} must be 'basic_input' plus any of {INPUT_ROLES[1:]}")
    if set(outputs) != {CLASS_OUTPUT, REGRESSION_OUTPUT}:
        raise ValueError(f"model outputs {list(outputs)} must be {CLASS_OUTPUT} and {REGRESSION_OUTPUT}")

    features = model.input_config['basic_input_config']
    _require_prefix(features, FIRMWARE_FEATURES, "constituent features")
    jet_features = model.input_config.get('jet_features', [])
    _require_prefix(jet_features, FIRMWARE_JET_FEATURES, "jet features")
    classes = sorted(model.class_labels, key=model.class_labels.get)
    _require_prefix(classes[: len(FIRMWARE_CLASSES)], FIRMWARE_CLASSES, "class labels")

    n_const, n_feat = inputs["basic_input"].shape
    if n_feat != len(features) or n_const != N_PARTICLES:
        raise ValueError(f"basic_input shape {inputs['basic_input'].shape} != ({N_PARTICLES}, {len(features)})")
    for name in ("constituent_fraction", "pt_mask"):
        if name in inputs and _size(inputs[name]) != n_const:
            raise ValueError(f"{name} has {_size(inputs[name])} values, expected {n_const}")
    n_jet = _size(inputs["jet_features"]) if "jet_features" in inputs else 0
    if n_jet != len(jet_features):
        raise ValueError(f"jet_features input has {n_jet} values for the jet features {jet_features}")
    if _size(outputs[REGRESSION_OUTPUT]) != 1:
        raise ValueError(f"{REGRESSION_OUTPUT} must have one value")
    if _size(outputs[CLASS_OUTPUT]) != len(classes):
        raise ValueError(f"{CLASS_OUTPUT} has {_size(outputs[CLASS_OUTPUT])} values for {len(classes)} classes")
    if len(classes) > CMSSW_MAX_CLASSES:
        raise ValueError(f"{len(classes)} classes: the CMSSW emulator takes at most {CMSSW_MAX_CLASSES}")
    return n_const, n_feat, n_jet


def _size(var):
    return int(np.prod(var.shape))


def _top_for_firmware(path):
    """The model top source, as a pipelined sub-function of the firmware top: its block-level/port interface
    pragmas would apply to the firmware top's ports, and a DATAFLOW region cannot be inlined into a pipeline."""
    with open(path) as f:
        src = f.read()
    src = re.sub(r"^[ \t]*#pragma HLS INTERFACE.*\n", "", src, flags=re.M)
    return src.replace("#pragma HLS DATAFLOW", "#pragma HLS INLINE")


def write_jettagger_adapter(model, hls_model=None):
    """Write <hls4ml project>/firmware/JetTaggerModel.h for the converted model; returns its path.

    Args:
        model: the JetTagModel after firmware_convert (input_config, class_labels, hls_jet_model)
        hls_model: the hls4ml ModelGraph, default model.hls_jet_model
    """
    hls_model = hls_model or model.hls_jet_model
    inputs = {v.name: v for v in hls_model.get_input_variables()}  # in the order of the top function arguments
    # hls4ml may name the output layer after a split-off activation (e.g. pT_output_linear)
    out_names = [next((r for r in (CLASS_OUTPUT, REGRESSION_OUTPUT) if name.startswith(r)), name)
                 for name in hls_model.outputs]
    outputs = dict(zip(out_names, hls_model.get_output_variables()))
    n_const, n_feat, n_jet = _check_contract(model, inputs, outputs)

    name = hls_model.config.get_project_name()
    namespace = hls_model.config.get_writer_config().get('Namespace')
    firmware_dir = os.path.join(hls_model.config.get_output_dir(), "firmware")

    def typedef(role, alias):
        if role in inputs:
            return f"typedef {inputs[role].type.name} {alias};"
        return f"typedef ap_uint<1> {alias};  // not a model input"

    # The model's own argument order: inputs, then outputs
    args = ", ".join(list(inputs) + ["classes" if o == CLASS_OUTPUT else "regression" for o in out_names])
    feature_enum = ",\n".join(
        "    " + ", ".join(f"F_{f}" for f in FIRMWARE_FEATURES[i : i + 6]) for i in range(0, len(FIRMWARE_FEATURES), 6)
    )
    unused = "".join(f"    (void){role};  // not a model input\n" for role in INPUT_ROLES if role not in inputs)
    text = f"""// Generated by TrainTagger tagger/firmware/jettagger_adapter.py for {name}: do not edit.
// Interface of the hls4ml model for the seeded-cone JetTagger firmware (correlator-common).
#ifndef JETTAGGER_MODEL_H_
#define JETTAGGER_MODEL_H_

// ---- model top function, from {name}.cpp (INTERFACE pragmas removed, DATAFLOW -> INLINE) ----
{_top_for_firmware(os.path.join(firmware_dir, name + ".cpp"))}
// ---- end of model top function ----

namespace jettagger_model {{
{f"using namespace ::{namespace};" if namespace else ""}
static constexpr const char *NAME = "{name}";

// Constituent features, in the order of the CMSSW emulator (L1TSC4NGJetID::setVectors)
enum Feature {{
{feature_enum},
    N_FIRMWARE_FEATURES
}};

static constexpr int N_CONSTITUENTS = {n_const};
static constexpr int N_FEATURES = {n_feat};          // features F_<first N_FEATURES> per constituent
static constexpr int N_JET_FEATURES = {n_jet};      // first N_JET_FEATURES of: jet eta, jet log(pt)
static constexpr bool HAS_FRACTION = {str("constituent_fraction" in inputs).lower()};  // input of pt_rel per constituent
static constexpr bool HAS_PT_MASK = {str("pt_mask" in inputs).lower()};   // input of isfilled per constituent
static constexpr int N_CLASSES = {_size(outputs[CLASS_OUTPUT])};

{typedef("basic_input", "basic_t")}
{typedef("constituent_fraction", "fraction_t")}
{typedef("jet_features", "jet_feature_t")}
{typedef("pt_mask", "pt_mask_t")}
typedef {outputs[CLASS_OUTPUT].type.name} class_t;
typedef {outputs[REGRESSION_OUTPUT].type.name} regression_t;

inline void predict(basic_t basic_input[N_CONSTITUENTS * N_FEATURES],
                    fraction_t constituent_fraction[N_CONSTITUENTS],
                    jet_feature_t jet_features[N_JET_FEATURES > 0 ? N_JET_FEATURES : 1],
                    pt_mask_t pt_mask[N_CONSTITUENTS],
                    class_t classes[N_CLASSES],
                    regression_t regression[1]) {{
    #pragma HLS INLINE
{unused}    {f"::{namespace}::" if namespace else "::"}{name}({args});
}}

}}  // namespace jettagger_model

#endif
"""
    path = os.path.join(firmware_dir, HEADER)
    with open(path, "w") as f:
        f.write(text)
    return path
