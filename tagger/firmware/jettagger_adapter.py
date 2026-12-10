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
import json
import os
import re
import shutil
from types import SimpleNamespace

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

RTL_HOOK = "JetTaggerModel_rtl.tcl"  # run_JetTagger.tcl sources it after csynth when present
RTL_WRAPPER = "JetTaggerModel_rtl.vhd"
RTL_DIR = "rtl"
# Name of the HLS top in correlator-common run_JetTagger.tcl: prefix of the stand-in's VHDL entity
FIRMWARE_TOP = "JetTagger"
# Widest ap_uint the firmware can use: AP_INT_MAX_W is not raised there (ap_int.h comes first in JetTagger.cpp)
MAX_HLS_WORD = 1024

PREDICT_SIGNATURE = """inline void predict(basic_t basic_input[N_CONSTITUENTS * N_FEATURES],
                    fraction_t constituent_fraction[N_CONSTITUENTS],
                    jet_feature_t jet_features[N_JET_FEATURES > 0 ? N_JET_FEATURES : 1],
                    pt_mask_t pt_mask[N_CONSTITUENTS],
                    class_t classes[N_CLASSES],
                    regression_t regression[1])"""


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

def _output_role(name):
    """Contract role of a model output; the output layer may be named after a split-off activation
    (e.g. hls4ml pT_output_linear)."""
    return next((r for r in (CLASS_OUTPUT, REGRESSION_OUTPUT) if name.startswith(r)), name)


def _interface_constants(name, n_const, n_feat, n_jet, inputs, n_classes):
    feature_enum = ",\n".join(
        "    " + ", ".join(f"F_{f}" for f in FIRMWARE_FEATURES[i : i + 6]) for i in range(0, len(FIRMWARE_FEATURES), 6)
    )
    return f"""static constexpr const char *NAME = "{name}";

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
static constexpr int N_CLASSES = {n_classes};"""


def _unused_inputs(inputs):
    return "".join(f"    (void){role};  // not a model input\n" for role in INPUT_ROLES if role not in inputs)


def write_jettagger_adapter(model, firmware_dir=None):
    """Write the firmware adapter of a converted model; returns the path of JetTaggerModel.h.

    Args:
        model: the JetTagModel after firmware_convert
        firmware_dir: the firmware_convert output directory; needed for Alkaid conversions, whose project is
            <firmware_dir>/<firmware_config['project_name']>
    """
    if model.hls_jet_model is not None:
        return write_hls4ml_adapter(model)
    if firmware_dir is None:
        raise ValueError("an Alkaid conversion needs the firmware_convert output directory")
    return write_alkaid_adapter(model, os.path.join(firmware_dir, model.firmware_config['project_name']))


# ---------------------------------------------------------------------------------------------------------------
# hls4ml
# ---------------------------------------------------------------------------------------------------------------

def _top_for_firmware(path):
    """The model top source, as a pipelined sub-function of the firmware top: its block-level/port interface
    pragmas would apply to the firmware top's ports, and a DATAFLOW region cannot be inlined into a pipeline."""
    with open(path) as f:
        src = f.read()
    src = re.sub(r"^[ \t]*#pragma HLS INTERFACE.*\n", "", src, flags=re.M)
    return src.replace("#pragma HLS DATAFLOW", "#pragma HLS INLINE")


def write_hls4ml_adapter(model, hls_model=None):
    """Write <hls4ml project>/firmware/JetTaggerModel.h for the converted model; returns its path.

    Args:
        model: the JetTagModel after firmware_convert (input_config, class_labels, hls_jet_model)
        hls_model: the hls4ml ModelGraph, default model.hls_jet_model
    """
    hls_model = hls_model or model.hls_jet_model
    inputs = {v.name: v for v in hls_model.get_input_variables()}  # in the order of the top function arguments
    out_names = [_output_role(name) for name in hls_model.outputs]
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
    text = f"""// Generated by TrainTagger tagger/firmware/jettagger_adapter.py for {name}: do not edit.
// Interface of the hls4ml model for the seeded-cone JetTagger firmware (correlator-common).
#ifndef JETTAGGER_MODEL_H_
#define JETTAGGER_MODEL_H_

// ---- model top function, from {name}.cpp (INTERFACE pragmas removed, DATAFLOW -> INLINE) ----
{_top_for_firmware(os.path.join(firmware_dir, name + ".cpp"))}
// ---- end of model top function ----

namespace jettagger_model {{
{f"using namespace ::{namespace};" if namespace else ""}
{_interface_constants(name, n_const, n_feat, n_jet, inputs, _size(outputs[CLASS_OUTPUT]))}

{typedef("basic_input", "basic_t")}
{typedef("constituent_fraction", "fraction_t")}
{typedef("jet_features", "jet_feature_t")}
{typedef("pt_mask", "pt_mask_t")}
typedef {outputs[CLASS_OUTPUT].type.name} class_t;
typedef {outputs[REGRESSION_OUTPUT].type.name} regression_t;

{PREDICT_SIGNATURE} {{
    #pragma HLS INLINE
{_unused_inputs(inputs)}    {f"::{namespace}::" if namespace else "::"}{name}({args});
}}

}}  // namespace jettagger_model

#endif
"""
    path = os.path.join(firmware_dir, HEADER)
    with open(path, "w") as f:
        f.write(text)
    return path




# ---------------------------------------------------------------------------------------------------------------
# Alkaid RTL
# ---------------------------------------------------------------------------------------------------------------


def _kif_type(kif):
    """ap_[u]fixed type of an Alkaid (keep sign, integer bits, fractional bits) precision."""
    k, i, f = (int(x) for x in kif)
    if k + i + f <= 0:
        return "ap_uint<1>"
    return f"ap_fixed<{k + i + f}, {k + i}>" if k else f"ap_ufixed<{i + f}, {i}>"


def _alkaid_sources(src_dir, name, stages):
    """Model VHDL in compile order (as Alkaid's build_vivado_prj.tcl): static library, tables, the pipeline
    stages of this conversion (FSM logic blocks; src/ may hold stale stages of an earlier one), the top.
    The *_wrapper.vhd (I/O realignment for the Verilator binder) is not used."""
    static = sorted(os.path.join("static", f) for f in os.listdir(os.path.join(src_dir, "static")) if f.endswith(".vhd"))
    tables = [f"{name}_tables.vhd"] if os.path.exists(os.path.join(src_dir, f"{name}_tables.vhd")) else []
    sources = static + tables + [f"{stage}.vhd" for stage in stages] + [f"{name}.vhd"]
    missing = [f for f in sources if not os.path.exists(os.path.join(src_dir, f))]
    if missing:
        raise ValueError(f"{src_dir}: missing {missing}")
    return sources


def _pack_words(kifs):
    """Split the packed elements (element 0 at bit 0) into words of at most MAX_HLS_WORD bits that hold whole
    elements; returns [(width, [(element, low bit in word, width)])]."""
    words, cur, used = [], [], 0
    for e, kif in enumerate(kifs):
        w = int(sum(kif))
        if w == 0:
            continue
        if w > MAX_HLS_WORD:
            raise ValueError(f"element {e} is {w} bits wide, more than {MAX_HLS_WORD}")
        if used + w > MAX_HLS_WORD:
            words.append((used, cur))
            cur, used = [], 0
        cur.append((e, used, w))
        used += w
    if cur:
        words.append((used, cur))
    return words


def _vector(width):
    return f"STD_LOGIC_VECTOR ({width - 1} downto 0)"


def write_alkaid_adapter(model, project_dir):
    """Write the firmware adapter of an Alkaid RTL conversion into <project_dir>/firmware; returns the path of
    JetTaggerModel.h.

    <project_dir> is the RTLModel output (metadata.json, model/fsm.json.gz, src/). Written to
    <project_dir>/firmware (everything the firmware needs, as the model tarball carries only <project>/firmware):
      JetTaggerModel.h       interface + HLS stand-in of the model (same ports and latency)
      JetTaggerModel_rtl.vhd the stand-in's entity around the Alkaid top
      JetTaggerModel_rtl.tcl replaces the stand-in after csynth, lists rtl/ in JetTagger.dep
      rtl/                   the model VHDL
    """
    from alkaid.stateful import FSM

    with open(os.path.join(project_dir, "metadata.json")) as f:
        metadata = json.load(f)
    if metadata.get("flavor") != "vhdl":
        raise ValueError(f"{project_dir}: the firmware takes the VHDL flavor of RTLModel, not {metadata.get('flavor')}")
    name = metadata["top_module"]
    fsm = FSM.load(os.path.join(project_dir, "model", "fsm.json.gz"))
    if len(fsm.inp_signals) != 1 or len(fsm.out_signals) != 1:
        raise ValueError(f"{name}: expected one input and one output port, got {len(fsm.inp_signals)}, {len(fsm.out_signals)}")
    inp, out = fsm.inp_signals[0], fsm.out_signals[0]
    if (inp.name, out.name) != ("model_inp", "model_out"):
        raise ValueError(f"{name}: unexpected port names {inp.name}, {out.name}")
    if inp.schedule is None or out.schedule is None or not out.reg:
        raise ValueError(f"{name} is not pipelined: convert with RTLModel(latency_cutoff=... or n_stages=...)")
    if inp.schedule.period != 1 or out.schedule.period != 1:
        raise ValueError(f"{name} must accept a new input every clock (schedule period 1)")
    # Clock cycles from the input to the registered output (cycle t -> cycle t + latency)
    latency = out.schedule.bias - inp.schedule.bias
    if latency < 1:
        raise ValueError(f"{name}: latency {latency}, expected a clocked pipeline")

    # The traced model flattens and concatenates the keras inputs and outputs in order
    jet_model = model.jet_model
    inputs = {t.name: SimpleNamespace(shape=tuple(t.shape[1:])) for t in jet_model.inputs}
    out_names = [_output_role(n) for n in jet_model.output_names]
    outputs = {n: SimpleNamespace(shape=tuple(t.shape[1:])) for n, t in zip(out_names, jet_model.outputs)}
    n_const, n_feat, n_jet = _check_contract(model, inputs, outputs)
    in_kif = np.asarray(inp.precisions, dtype=int).reshape(-1, 3)
    out_kif = np.asarray(out.precisions, dtype=int).reshape(-1, 3)
    for sig, kif, sizes in ((inp, in_kif, inputs), (out, out_kif, outputs)):
        if len(kif) != sum(_size(v) for v in sizes.values()) or int(kif.sum()) != sig.width:
            raise ValueError(f"{name}: {sig.name} ({len(kif)} elements, {sig.width} bits) does not match the keras "
                             f"{'inputs' if sig is inp else 'outputs'} {[(n, v.shape) for n, v in sizes.items()]}")
    if out.width > MAX_HLS_WORD:
        raise ValueError(f"{name}: {out.width} output bits, the firmware stand-in returns at most {MAX_HLS_WORD}")

    # element -> (C++ array, index) and per-role element ranges
    def roles(sizes):
        spans, start = {}, 0
        for role, v in sizes.items():
            spans[role] = (start, start + _size(v))
            start += _size(v)
        return spans

    in_spans, out_spans = roles(inputs), roles(outputs)
    in_src = {e: f"{role}[{e - a}]" for role, (a, b) in in_spans.items() for e in range(a, b)}

    def padded(kif, span):
        a, b = span
        return _kif_type(kif[a:b].max(axis=0))

    def typedef(role, alias):
        if role in inputs:
            return f"typedef {padded(in_kif, in_spans[role])} {alias};"
        return f"typedef ap_uint<1> {alias};  // not a model input"

    words = _pack_words(in_kif)
    standin = f"{name}_rtl"
    params = ", ".join(f"ap_uint<{w}> in{k}" for k, (w, _) in enumerate(words))
    fold = "".join(
        f"    fold ^= ap_uint<{out.width}>(in{k}({min(lo + out.width, w) - 1}, {lo}));\n"
        for k, (w, _) in enumerate(words) for lo in range(0, w, out.width)
    )
    pack = "".join(f"    ap_uint<{w}> in{k};\n" for k, (w, _) in enumerate(words)) + "".join(
        f"    in{k}.range({lo + ew - 1}, {lo}) = {_kif_type(in_kif[e])}({in_src[e]}).range();\n"
        for k, (_, elems) in enumerate(words) for e, lo, ew in elems
    )
    unpack, lo = "", 0
    for role, (a, b) in out_spans.items():
        array = "classes" if role == CLASS_OUTPUT else "regression"
        for e in range(a, b):
            ew = int(out_kif[e].sum())
            if ew == 0:
                unpack += f"    {array}[{e - a}] = 0;  // pruned output\n"
                continue
            unpack += (f"    {{ {_kif_type(out_kif[e])} v; v.range() = out.range({lo + ew - 1}, {lo}); "
                       f"{array}[{e - a}] = v; }}\n")
            lo += ew

    header = f"""// Generated by TrainTagger tagger/firmware/jettagger_adapter.py for {name}: do not edit.
// Interface of the Alkaid RTL model for the seeded-cone JetTagger firmware (correlator-common).
// The model is VHDL (rtl/). {standin} below is its HLS stand-in: same ports, same latency
// ({latency} cycles of the model + 1 output register). After csynth, {RTL_HOOK} (sourced by
// run_JetTagger.tcl) replaces the stand-in's VHDL with {RTL_WRAPPER}, the same entity around the model.
#ifndef JETTAGGER_MODEL_H_
#define JETTAGGER_MODEL_H_

#include "ap_fixed.h"
#ifndef __SYNTHESIS__
#include <cstdio>
#include <cstdlib>
#endif

// Inputs: model_inp packed in words of whole elements (element 0 at bit 0); returns model_out.
// The body only gives HLS a datapath that uses every input bit and drives every output bit.
ap_uint<{out.width}> {standin}({params}) {{
    #pragma HLS INLINE off
    #pragma HLS PIPELINE II=1
    #pragma HLS LATENCY min={latency} max={latency}
#ifndef __SYNTHESIS__
    std::fprintf(stderr, "{name} is an RTL model (Alkaid VHDL) without a C model: no csim\\n");
    std::abort();
#endif
    ap_uint<{out.width}> fold = 0;
{fold}    return fold;
}}

namespace jettagger_model {{

{_interface_constants(name, n_const, n_feat, n_jet, inputs, _size(outputs[CLASS_OUTPUT]))}

{typedef("basic_input", "basic_t")}
{typedef("constituent_fraction", "fraction_t")}
{typedef("jet_features", "jet_feature_t")}
{typedef("pt_mask", "pt_mask_t")}
typedef {padded(out_kif, out_spans[CLASS_OUTPUT])} class_t;
typedef {padded(out_kif, out_spans[REGRESSION_OUTPUT])} regression_t;

{PREDICT_SIGNATURE} {{
    #pragma HLS INLINE
{_unused_inputs(inputs)}{pack}    const ap_uint<{out.width}> out = ::{standin}({", ".join(f"in{k}" for k in range(len(words)))});
{unpack}}}

}}  // namespace jettagger_model

#endif
"""

    # VHDL entity of the stand-in as Vitis HLS writes it (ports in its order), around the Alkaid top
    entity = f"{FIRMWARE_TOP}_{standin}"
    ports = [("ap_clk", "IN", "STD_LOGIC"), ("ap_rst", "IN", "STD_LOGIC")]
    ports += [(f"in{k}", "IN", _vector(w)) for k, (w, _) in enumerate(words)]
    ports += [("ap_return", "OUT", _vector(out.width)), ("ap_ce", "IN", "STD_LOGIC")]
    port_decl = ";\n".join(f"    {p} : {d} {t}" for p, d, t in ports)
    concat = " & ".join(f"in{k}" for k in reversed(range(len(words))))
    wrapper = f"""-- Generated by TrainTagger tagger/firmware/jettagger_adapter.py for {name}: do not edit.
-- Replaces the VHDL of the HLS stand-in {standin} after csynth ({RTL_HOOK}): same entity, the Alkaid
-- model inside. Latency as the stand-in: {latency} cycles of the model pipeline + this output register.
-- The model pipeline runs every clock; ap_ce only holds the output register. The firmware runs JetTagger
-- with ap_start = '1' (JetTaggerWrapped.vhd), so its pipeline, and ap_ce, never stall.
library ieee;
use ieee.std_logic_1164.all;

entity {entity} is
port (
{port_decl} );
end;

architecture rtl of {entity} is
    signal model_inp : std_logic_vector({inp.width - 1} downto 0);
    signal model_out : std_logic_vector({out.width - 1} downto 0);
    signal model_out_reg : std_logic_vector({out.width - 1} downto 0) := (others => '0');
begin
    model_inp <= {concat};

    model : entity work.{name} port map(
        clk => ap_clk,
        model_inp => model_inp,
        model_out => model_out
    );

    process(ap_clk) begin
        if rising_edge(ap_clk) then
            if ap_ce = '1' then
                model_out_reg <= model_out;
            end if;
        end if;
    end process;
    ap_return <= model_out_reg;
end architecture rtl;
"""

    sources = _alkaid_sources(os.path.join(project_dir, "src"), name, list(fsm.logic))
    flat = [os.path.basename(s) for s in sources]
    if len(set(flat)) != len(flat):
        raise ValueError(f"{name}: VHDL file names collide between src/ and src/static/: {sources}")
    def port_pattern(p, d, t):
        if t == "STD_LOGIC":
            return rf"\m{p}\s*:\s*{d}\s+STD_LOGIC\s*[;)]"
        width = int(t.split("(")[1].split()[0]) + 1
        return rf"\m{p}\s*:\s*{d}\s+STD_LOGIC_VECTOR\s*\(\s*{width - 1}\s+downto\s+0\s*\)"

    port_checks = "\n".join(f"    {p} {{{port_pattern(p, d, t)}}}" for p, d, t in ports)
    hook = rf"""# Generated by TrainTagger tagger/firmware/jettagger_adapter.py for {name}: do not edit.
# Sourced by correlator-common jetmet/seededcone/run_JetTagger.tcl after csynth_design (uses its target_dir and
# model_dir): puts the Alkaid RTL model in place of its HLS stand-in {standin} and lists the model
# sources (VHDL-2008) in JetTagger.dep, ahead of the HLS files that run_JetTagger.tcl appends.
set standin_vhd JetTagger/solution/impl/vhdl/{entity}.vhd
if {{![file exists $standin_vhd]}} {{
    error "$standin_vhd not found: Vitis HLS named the stand-in of {name} differently"
}}
set fh [open $standin_vhd]; set standin [read $fh]; close $fh
if {{![regexp {{entity\s+{entity}\s+is.*?\nend;}} $standin entity_decl]}} {{
    error "$standin_vhd: no entity {entity}"
}}
# {RTL_WRAPPER} reproduces exactly these ports...
set expected {{
{port_checks}
}}
if {{[llength [regexp -all -inline {{\m\w+\s*:\s*(?:IN|OUT)\M}} $entity_decl]] != [llength $expected] / 2}} {{
    error "$standin_vhd: the stand-in has other ports than {RTL_WRAPPER}"
}}
foreach {{port pattern}} $expected {{
    if {{![regexp $pattern $entity_decl]}} {{ error "$standin_vhd: port $port differs from {RTL_WRAPPER}" }}
}}
# ...and its pipeline: inputs registered, then {latency} stages (Vitis HLS 2024.1 with LATENCY min=max={latency})
set last 0
foreach {{- n}} [regexp -all -inline {{_pp0_iter(\d+)_reg\M}} $standin] {{ if {{$n > $last}} {{ set last $n }} }}
if {{![regexp {{_int_reg\s*<=}} $standin] || $last != {latency - 1}}} {{
    error "$standin_vhd: the stand-in pipeline is not input register + {latency} stages: the latency of {RTL_WRAPPER} would differ"
}}
file copy -force $model_dir/{RTL_WRAPPER} $standin_vhd

file mkdir $target_dir/hdl $target_dir/cfg
set rtl_dir ../[string range $model_dir [string length $target_dir/] end]/{RTL_DIR}
set dep [open $target_dir/cfg/JetTagger.dep w]
foreach src {{{" ".join(flat)}}} {{
    file link $target_dir/hdl/$src $rtl_dir/$src
    puts $dep "src --vhdl2008 -l JetTagger $src"
}}
close $dep
puts "INFO: jet tagger model {name}: Alkaid RTL in place of the HLS stand-in {standin}"
"""

    firmware_dir = os.path.join(project_dir, "firmware")
    shutil.rmtree(firmware_dir, ignore_errors=True)
    os.makedirs(os.path.join(firmware_dir, RTL_DIR))
    for src, dst in zip(sources, flat):
        # copies: a later RTLModel.write rewrites src/ in place, which would change hard links too
        shutil.copy2(os.path.join(project_dir, "src", src), os.path.join(firmware_dir, RTL_DIR, dst))
    for fname, text in ((HEADER, header), (RTL_WRAPPER, wrapper), (RTL_HOOK, hook)):
        with open(os.path.join(firmware_dir, fname), "w") as f:
            f.write(text)
    return os.path.join(firmware_dir, HEADER)
