"""Emulation collection on toy jets: the model versions (network,
hls4ml, CMSSW emulator), evaluate and draw."""

import os
import tempfile

import numpy as np
import toy
from tagger.eval import config as config_mod
from tagger.eval.inputs import resolve_model
from tagger.eval.utils.cli import evaluate
from tagger.plot.cli import draw, ModelResults, specs_for
from tagger.plot.registry import load_all


class ToyEmulationSources(toy.ToySources):
    """The same toy jets for every version; hls4ml and the emulator get
    their scores rounded to 1/128, the emulator also its pT correction,
    so that they agree on part of the jets.
    """

    def __init__(self, pseudo=""):
        super().__init__()
        self.pseudo = pseudo

    def emulation_jets(self):
        j = toy.jets(1000, seed=3)
        if self.pseudo:
            j.y_pred = np.round(j.y_pred * 128) / 128
        if self.pseudo == "emulator":
            j.pt_ratio = np.round(j.pt_ratio, 2)
        return j


def test_resolve_model_versions():
    cfg = config_mod.load()
    assert resolve_model("output/m", cfg) == ("output/m", "", "output/m")
    assert resolve_model("hls4ml:output/m", cfg) == (
        os.path.join("output/m", "hls4ml"),
        "hls4ml",
        "output/m",
    )
    assert resolve_model("emulator:output/m", cfg) == (
        os.path.join("output/m", "emulator"),
        "emulator",
        "output/m",
    )
    assert resolve_model("cmssw", cfg)[1:] == ("cmssw", None)


def test_on_emulation_reads_the_emulation_jets():
    run = toy.run(ToyEmulationSources())
    j = run.sources.emulation_jets()
    counts = run.get("onEmulation(scoreHist(b))")["counts"]
    assert counts.sum() == len(j) and not np.array_equal(
        counts, run.get("scoreHist(b)")["counts"]
    )
    response = j.reco_pt * j.pt_ratio / j.truth_pt
    assert np.isclose(
        run.get("onEmulation(responseMedian(all))"), np.median(response)
    )
    assert np.isclose(
        run.get("onEmulation(responseRms(all))"), np.sqrt(np.mean(response**2))
    )
    assert np.array_equal(
        run.get("onEmulation(jetOutputs)")["taup"],
        j.y_pred[:, toy.CLASSES["taup"]],
    )


def test_emulation_collection_evaluates_and_draws():
    load_all()
    with tempfile.TemporaryDirectory() as d:
        cfg = config_mod.load()
        model = os.path.join(d, "m")
        evaluate(model, ["emulation"], cfg, sources=ToyEmulationSources())
        one = [ModelResults(model, "m", ["emulation"])]
        n_specs = len(specs_for("emulation", one[0]))
        # without the other versions only the network series are drawn;
        # the per-jet comparisons are skipped, and the response plot
        # too: its network curve carries the emulator's numbers (swapped
        # labels)
        assert (
            draw("emulation", one, os.path.join(d, "alone"))
            == n_specs - 1 - len(toy.CLASSES) - 1 - 1
        )
        for version in ("hls4ml", "emulator"):
            evaluate(
                os.path.join(model, version),
                ["emulation"],
                cfg,
                sources=ToyEmulationSources(version),
            )
        one = [ModelResults(model, "m", ["emulation"])]
        assert draw("emulation", one, os.path.join(d, "plots")) == n_specs
        text = (
            open(os.path.join(d, "plots", "emulation", "bit_accuracy.txt"))
            .read()
            .splitlines()
        )
        hls, emu, net = (
            ToyEmulationSources(v).emulation_jets()
            for v in ("hls4ml", "emulator", "")
        )
        # pT correction on the emulator grid: 12 fractional bits
        on_grid = np.floor(np.clip(hls.pt_ratio, 0, 1024) * 4096) / 4096
        expected = 100 * np.mean(on_grid == emu.pt_ratio)
        assert text[0].endswith(
            f"hls4ml for regression (on the emulator output grid) is"
            f" {expected:.4f} %"
        )
        delta = np.abs(net.pt_ratio - emu.pt_ratio)
        assert text[3].startswith(
            "Regression agreement |CMSSW - Tensorflow| within 0.001:"
            f" {100 * np.mean(delta <= 1e-3):.4f} % (meanabs"
            f" {np.mean(delta):.6g}, max {np.max(delta):.6g})"
        )
        assert text[4] == (
            "Percent bit accuracy between CMSSW emulator and hls4ml for b"
            " classification is 100.0000 %"
        )
        assert len(text) == 4 + len(toy.CLASSES)
