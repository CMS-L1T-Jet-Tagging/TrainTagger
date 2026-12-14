"""
Script to plot all di-taus related physics performance plot
"""
import os, json
from argparse import ArgumentParser

import awkward as ak
import numpy as np
import uproot
import hist
from hist import Hist

import matplotlib.pyplot as plt
import matplotlib
import mplhep as hep
import tagger.plot.style as style

style.set_style()

#Interpolation of working point
from scipy.interpolate import interp1d

#Imports from other modules
from tagger.data.tools import extract_array, extract_nn_inputs, group_id_values, sort_arrays,_nano_to_jet_records
from tagger.model.common import fromFolder
from common import MINBIAS_RATE, TAU_ETA_CUT, WPs_CMSSW, find_rate, plot_ratio, delta_r, eta_region_selection, get_bar_patch_data, pileup_score, x_vs_y

def tau_score(preds, class_labels):
    tau_index = [class_labels['taup'], class_labels['taum']]

    tau = sum([preds[:,idx] for idx in tau_index] )
    bkg = preds[:,class_labels['gluon']] + preds[:,class_labels['light']] + pileup_score(preds, class_labels)

    return x_vs_y(tau, bkg)



def pick_and_plot_ditau(rate_list, pt_list, nn_list, model, target_rate = 28, RateRange = 1.0):
    """
    Pick the working points and plot
    """

    plot_dir = os.path.join(model.output_directory, 'plots/physics/tautau')
    os.makedirs(plot_dir, exist_ok=True)

    fig,ax = plt.subplots(1,1,figsize=style.FIGURE_SIZE)
    hep.cms.label(llabel=style.CMSHEADER_LEFT,rlabel=style.CMSHEADER_RIGHT,ax=ax,fontsize=style.MEDIUM_SIZE-2)
    im = ax.scatter(nn_list, pt_list, c=rate_list, s=500, marker='s',
                    cmap='Spectral_r',
                    linewidths=0,
                    norm=matplotlib.colors.LogNorm())

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(r'Di-tau rate [kHZ]')

    ax.set_ylabel(r"Min L1 $p_T$ [GeV]")
    ax.set_xlabel(r"Min Tau NN ($\tau^{+} + \tau^{-}$) Score")

    ax.set_xlim([0,0.4])
    ax.set_ylim([10,100])

    #Find the target rate points, plot them and print out some info as well
    target_rate_idx = find_rate(rate_list, target_rate = target_rate, RateRange=RateRange)

    #Get the coordinates
    target_rate_NN = [nn_list[i] for i in target_rate_idx] # NN cut dimension
    target_rate_PT = [pt_list[i] for i in target_rate_idx] # HT cut dimension

    # Create an interpolation function
    interp_func = interp1d(target_rate_PT, target_rate_NN, kind='linear', fill_value='extrapolate')

    # Interpolate the NN value for the desired HT
    working_point_NN = interp_func(WPs_CMSSW['tau_l1_pt']) #+ 0.02 #WP looks a bit too loose for taus using interpolation so just a quick hack

    # Export the working point
    working_point = {"PT": WPs_CMSSW['tau_l1_pt'], "NN": float(working_point_NN)}

    with open(os.path.join(plot_dir, "working_point.json"), "w") as f:
        json.dump(working_point, f, indent=4)

    # Generate 100 points spanning the entire pT range visible on the plot.
    pT_full = np.linspace(ax.get_ylim()[0], ax.get_ylim()[1], 100)

    # Evaluate the interpolation function to obtain NN values for these pT points.
    NN_full = interp_func(pT_full)
    ax.plot(NN_full, pT_full, linewidth=style.LINEWIDTH, color ='firebrick', label = r"${} \pm {}$ kHz".format(target_rate, RateRange))

    #Just plot the points instead of the interpolation
    #ax.plot(target_rate_NN, target_rate_PT, linewidth=style.LINEWIDTH, color ='firebrick', label = r"${} \pm {}$ kHz".format(target_rate, RateRange))

    ax.legend(loc='upper right', fontsize=style.MEDIUM_SIZE)
    plt.savefig(f"{plot_dir}/tautau_WPs.pdf", bbox_inches='tight')
    plt.savefig(f"{plot_dir}/tautau_WPs.png", bbox_inches='tight')

def derive_diTaus_WPs(model, minbias_path, target_rate=28, n_entries=100, tree='jetntuple/Jets'):
    """
    Derive the di-tau rate.
    Seed definition can be found here (2024 Annual Review):

    https://indico.cern.ch/event/1380964/contributions/5852368/attachments/2841655/4973190/AnnualReview_2024.pdf

    Double Puppi Tau Seed, same NN cut and pT (52 GeV) on both taus to give 28 kHZ based on the definition above.
    """

    #Load the minbias data
    minbias = uproot.open(minbias_path)['Events']
    minbias = _nano_to_jet_records(minbias)

    raw_event_id = extract_array(minbias, 'event', n_entries)
    raw_jet_pt = extract_array(minbias, 'jet_pt', n_entries)
    raw_jet_eta = extract_array(minbias, 'jet_eta_phys', n_entries)
    raw_jet_phi = extract_array(minbias, 'jet_phi_phys', n_entries)
    raw_inputs, raw_jet_inputs = extract_nn_inputs(minbias, model.particle_input_vars, model.jet_input_vars, n_entries=n_entries)


    #Count number of total event
    n_events = len(np.unique(raw_event_id))
    print("Total number of minbias events: ", n_events)

    #Evaluate the model on every jet up front, the tau candidates are picked from these below
    raw_inputs, raw_jet_inputs = np.asarray(raw_inputs), np.asarray(raw_jet_inputs)
    raw_inputs_dict = {
        'basic_input': raw_inputs,
        'jet_features': raw_jet_inputs if model.jet_input_vars else None,
    }
    raw_pred_score, raw_pt_correction = model.predict(model.prepare_inputs(raw_inputs_dict)[0])

    raw_tau_score = tau_score(raw_pred_score, model.class_labels)
    raw_corrected_jet_pt = raw_jet_pt * raw_pt_correction.flatten()

    #Group these attributes by event id, and filter out groups that don't have at least 2 elements
    event_id, grouped_arrays  = group_id_values(raw_event_id, raw_corrected_jet_pt, raw_jet_eta, raw_jet_phi, raw_tau_score, num_elements=2)

    # Extract the grouped arrays
    jet_pt, jet_eta, jet_phi, jet_tau_score = grouped_arrays

    # Additional cuts recommended here:
    # https://indico.cern.ch/event/1380964/contributions/5852368/attachments/2841655/4973190/AnnualReview_2024.pdf
    # Slide 7
    #Jets outside the tau acceptance can never be tau candidates, so drop their score
    jet_tau_score = ak.where(np.abs(jet_eta) > TAU_ETA_CUT, 0., jet_tau_score)

    #Define the histograms (pT edge and NN Score edge)
    pT_edges = list(np.arange(20,100,2)) + [1500] #Make sure to capture everything
    NN_edges = list([round(i,3) for i in np.arange(0, 1.01, 0.005)])

    RateHist = Hist(hist.axis.Variable(pT_edges, name="pt", label="pt"),
                    hist.axis.Variable(NN_edges, name="nn", label="nn"))

    #Derive the rate
    rate_list = []
    pt_list = []
    nn_list = []

    #Loop through the edges and integrate.
    #The seed takes the two highest tau score jets that pass the pT threshold, so the pair of tau
    #candidates depends on the threshold and the rate histogram is refilled for each one. The score
    #zeroing below accumulates across the loop, which is what we want as the thresholds only increase.
    for pt in pT_edges[:-1]:

        #Zero the score of jets below the threshold so that they are never picked as candidates
        jet_tau_score = ak.where(jet_pt < pt, 0., jet_tau_score)

        #Sort by tau score and take the two leading jets as the tau candidates
        jet_tau_sorted, jet_pt_sorted, jet_eta_sorted, jet_phi_sorted = sort_arrays(jet_tau_score, jet_tau_score, jet_pt, jet_eta, jet_phi)

        #calculate delta_r
        eta1, eta2 = jet_eta_sorted[:, 0], jet_eta_sorted[:, 1]
        phi1, phi2 = jet_phi_sorted[:, 0], jet_phi_sorted[:, 1]
        delta_r_values = delta_r(eta1, phi1, eta2, phi2)

        cuts = (np.abs(eta1) < TAU_ETA_CUT) & (np.abs(eta2) < TAU_ETA_CUT) & (delta_r_values > 0.5)

        #min pT of the two tau candidates
        pt1, pt2 = np.asarray(jet_pt_sorted[:,0][cuts]), np.asarray(jet_pt_sorted[:,1][cuts])
        pt_min = np.min(np.vstack([pt1, pt2]).transpose(), axis=1)

        #min NN score of the two tau candidates
        score1, score2 = np.asarray(jet_tau_sorted[:,0][cuts]), np.asarray(jet_tau_sorted[:,1][cuts])
        NN_score_min = np.min(np.vstack([score1, score2]).transpose(), axis=1)

        #Fill the histogram for this choice of tau candidates
        RateHist.reset()
        RateHist.fill(pt = pt_min, nn = NN_score_min)

        for NN in NN_edges[:-1]:

            #Calculate the rate
            rate = RateHist[{"pt": slice(pt*1j, None, sum)}][{"nn": slice(NN*1.0j, None, sum)}]/n_events
            rate_list.append(rate*MINBIAS_RATE)

            #Append the results
            pt_list.append(pt)
            nn_list.append(NN)

    #Pick target rate and plot it
    pick_and_plot_ditau(rate_list, pt_list, nn_list, model, target_rate=target_rate)

    return

def plot_bkg_rate_ditau(model, minbias_path, n_entries=500000, tree='jetntuple/Jets' ):
    """
    Plot the background (mimbias) rate w.r.t pT cuts.
    """

    pt_cuts = list(np.arange(0,250,10))

    #Load the minbias data
    minbias = uproot.open(minbias_path)['Events']
    minbias = _nano_to_jet_records(minbias)

    #Impose eta cuts
    jet_eta =  extract_array(minbias, 'jet_eta_phys', n_entries).to_numpy()
    jet_pt =  extract_array(minbias, 'jet_pt_phys', n_entries).to_numpy()
    jet_pt_hw = extract_array(minbias, 'jet_pt', n_entries).to_numpy()
    eta_selection = np.abs(jet_eta) < 2.5

    #
    nn_inputs, raw_jet_inputs = extract_nn_inputs(minbias, model.particle_input_vars, model.jet_input_vars, n_entries=n_entries)
    nn_inputs, raw_jet_inputs = np.asarray(nn_inputs), np.asarray(raw_jet_inputs)

    #Get the NN predictions
    selected_nn_inputs = nn_inputs[eta_selection]
    selected_jet_inputs = raw_jet_inputs[eta_selection] if model.jet_input_vars else None
    raw_inputs_dict = {
        'basic_input': selected_nn_inputs,
        'jet_features': selected_jet_inputs,
    }
    pred_score, ratio = model.predict(model.prepare_inputs(raw_inputs_dict)[0])
    model_tau = tau_score(pred_score, model.class_labels )

    #Emulator tau score
    cmssw_tau = extract_array(minbias, 'jet_tauscore', n_entries)[eta_selection]

    #Use event id to track which jets belong to which event.
    event_id = extract_array(minbias, 'event', n_entries)[eta_selection]
    event_id_cmssw = event_id[cmssw_tau > WPs_CMSSW["tau"]]

    #Load the working point from json file
    #Check if the working point have been derived
    WP_path = os.path.join(model.output_directory, "plots/physics/tautau/working_point.json")

    #Get derived working points
    if os.path.exists(WP_path):
        with open(WP_path, "r") as f:  WPs = json.load(f)
        tautau_wp = WPs['NN']
        tautau_pt_wp = WPs['PT']
    else:
        raise Exception("Working point does not exist. Run with --deriveWPs first.")

    event_id_model = event_id[model_tau > tautau_wp]

    #Cut on jet pT to extract the rate
    jet_pt = extract_array(minbias, 'jet_pt', n_entries)[eta_selection]


    jet_pt_cmssw = extract_array(minbias, 'jet_taupt', n_entries)[eta_selection][cmssw_tau > WPs_CMSSW["tau"]]
    jet_pt_model = (jet_pt*ratio.flatten())[model_tau > tautau_wp]

    #Total number of unique event
    n_event = len(np.unique(event_id))
    minbias_rate_no_nn = []
    minbias_rate_cmssw = []
    minbias_rate_model = []

    # Initialize lists for uncertainties (Poisson)
    uncertainty_no_nn = []
    uncertainty_cmssw = []
    uncertainty_model = []

    for pt_cut in pt_cuts:

        print("pT Cut: ", pt_cut)
        n_pass_no_nn = len(np.unique(event_id[jet_pt > pt_cut]))
        n_pass_cmssw = len(np.unique(event_id_cmssw[jet_pt_cmssw > pt_cut]))
        n_pass_model = len(np.unique(event_id_model[jet_pt_model > pt_cut]))
        print('------------')

        minbias_rate_no_nn.append((n_pass_no_nn/n_event)* MINBIAS_RATE)
        minbias_rate_cmssw.append((n_pass_cmssw/n_event)* MINBIAS_RATE)
        minbias_rate_model.append((n_pass_model/n_event)* MINBIAS_RATE)

        # Poisson uncertainty is sqrt(N) where N is the number of events passing the cut
        uncertainty_no_nn.append(np.sqrt(n_pass_no_nn) / n_event * MINBIAS_RATE)
        uncertainty_cmssw.append(np.sqrt(n_pass_cmssw) / n_event * MINBIAS_RATE)
        uncertainty_model.append(np.sqrt(n_pass_model) / n_event * MINBIAS_RATE)

    fig, ax = plt.subplots(1, 1, figsize=style.FIGURE_SIZE)
    hep.cms.label(llabel=style.CMSHEADER_LEFT,rlabel=style.CMSHEADER_RIGHT,ax=ax,fontsize=style.MEDIUM_SIZE)

    # Plot the trigger rates
    ax.plot([],[], linestyle='none', label=r'$|\eta| < 2.5$')
    ax.plot(pt_cuts, minbias_rate_no_nn, c=style.color_cycle[2], label=r'No ID/$p_T$ correction', linewidth=style.LINEWIDTH)
    ax.plot(pt_cuts, minbias_rate_cmssw, c=style.color_cycle[0], label=r'CMSSW PuppiTau Emulator', linewidth=style.LINEWIDTH)
    ax.plot(pt_cuts, minbias_rate_model, c=style.color_cycle[1],label=r'SeedCone Tau', linewidth=style.LINEWIDTH)

    # Add uncertainty bands
    ax.fill_between(pt_cuts,
                    np.array(minbias_rate_no_nn) - np.array(uncertainty_no_nn),
                    np.array(minbias_rate_no_nn) + np.array(uncertainty_no_nn),
                    color=style.color_cycle[2],
                    alpha=0.3)
    ax.fill_between(pt_cuts,
                    np.array(minbias_rate_cmssw) - np.array(uncertainty_cmssw),
                    np.array(minbias_rate_cmssw) + np.array(uncertainty_cmssw),
                    color=style.color_cycle[0],
                    alpha=0.3)
    ax.fill_between(pt_cuts,
                    np.array(minbias_rate_model) - np.array(uncertainty_model),
                    np.array(minbias_rate_model) + np.array(uncertainty_model),
                    color=style.color_cycle[1],
                    alpha=0.3)

    # Set plot properties
    ax.set_yscale('log')
    ax.set_ylabel(r"$\tau_h$ trigger rate [kHz]")
    ax.set_xlabel(r"L1 $p_T$ [GeV]")
    ax.legend(loc='upper right', fontsize=style.MEDIUM_SIZE)

    # Save the plot
    plot_dir = os.path.join(model.output_directory, 'plots/physics/tautau')
    fig.savefig(os.path.join(plot_dir, "tautau_BkgRate.pdf"), bbox_inches='tight')
    fig.savefig(os.path.join(plot_dir, "tautau_BkgRate.png"), bbox_inches='tight')

    return

def eff_ditau(model, signal_path, eta_region='barrel', tree='jetntuple/Jets', n_entries=10000, inc_seeded_cone=False ):
    """
    Plot the single tau efficiency for signal in signal_path w.r.t pt
    eta range for barrel: |eta| < 1.5
    eta range for endcap: 1.5 < |eta| < 2.5
    """

    plot_dir = os.path.join(model.output_directory, 'plots/physics/tautau')

    #Check if the working point have been derived
    WP_path = os.path.join(model.output_directory, "plots/physics/tautau/working_point.json")

    #Get derived working points
    if os.path.exists(WP_path):
        with open(WP_path, "r") as f:  WPs = json.load(f)
        model_NN_WP = WPs['NN']
        model_pt_WP = WPs['PT']
    else:
        raise Exception("Working point does not exist. Run with --deriveWPs first.")

    pT_egdes = [0,10,15,20,25,30,35,40,45,50,55,60,70,80,100,125,150,175,200]

    signal = uproot.open(signal_path)['Events']
    signal = _nano_to_jet_records(signal)


    #Select out the taus
    tau_flav = extract_array(signal, 'jet_tauflav', n_entries)
    gen_pt_raw = extract_array(signal, 'jet_genmatch_pt', n_entries)
    gen_eta_raw = extract_array(signal, 'jet_genmatch_eta', n_entries)
    gen_dr_raw = extract_array(signal, 'jet_genmatch_dR', n_entries)

    l1_pt_raw = extract_array(signal, 'jet_pt', n_entries).to_numpy()
    jet_taupt_raw= extract_array(signal, 'jet_taupt', n_entries)
    jet_tauscore_raw = extract_array(signal, 'jet_tauscore', n_entries)

    #Get the model prediction
    nn_inputs, jet_nn_inputs = extract_nn_inputs(signal, model.particle_input_vars, model.jet_input_vars, n_entries=n_entries)
    nn_inputs, jet_nn_inputs = np.asarray(nn_inputs), np.asarray(jet_nn_inputs)
    raw_inputs_dict = {
        'basic_input': nn_inputs,
        'jet_features': jet_nn_inputs,
    }
    pred_score, ratio = model.predict(model.prepare_inputs(raw_inputs_dict)[0])

    nn_tauscore_raw = tau_score(pred_score, model.class_labels)
    nn_taupt_raw = np.multiply(l1_pt_raw, ratio.flatten())

    #selecting the eta region
    gen_eta_selection = eta_region_selection(gen_eta_raw, eta_region)

    #Denominator & numerator selection for efficiency.
    #The gen matching requirement is part of the denominator: a gen tau that no jet was matched to
    #is a reconstruction inefficiency, not a trigger inefficiency, and counting it in the numerators
    #only would fold the two together.
    tau_deno = (tau_flav==1) & (gen_pt_raw > 1.) & (np.abs(gen_dr_raw) < 0.4) & gen_eta_selection
    tau_nume_seedcone = tau_deno & (nn_taupt_raw > model_pt_WP)
    tau_nume_nn = tau_deno & (nn_taupt_raw > model_pt_WP) & (nn_tauscore_raw > model_NN_WP)
    tau_nume_cmssw = tau_deno & (jet_taupt_raw > WPs_CMSSW['tau_l1_pt']) & (jet_tauscore_raw > WPs_CMSSW['tau'])


    #write out total eff to text file
    total_eff_nn = np.mean(tau_nume_nn) / np.mean(tau_deno)
    total_eff_seedcone = np.mean(tau_nume_seedcone) / np.mean(tau_deno)
    total_eff_cmssw = np.mean(tau_nume_cmssw) / np.mean(tau_deno)

    outname = plot_dir + "/TotalEff_%s.txt" % eta_region
    with open(outname, "w") as outfile:
        outfile.write("Total diTau Eff \n")
        outfile.write("SeededCone + pt regression, no ID cut (Multiclass limit) %.4f \n" % total_eff_seedcone)
        outfile.write("Multiclass NN %.4f \n" % total_eff_nn)
        outfile.write("CMSSW  %.4f \n" % total_eff_cmssw)

    #Get the needed attributes
    #Basically we want to bin the selected truth pt and divide it by the overall count
    gen_pt = gen_pt_raw[tau_deno]
    seedcone_pt = gen_pt_raw[tau_nume_seedcone]
    cmssw_pt = gen_pt_raw[tau_nume_cmssw]
    nn_pt = gen_pt_raw[tau_nume_nn]

    #Constructing the histograms
    pT_axis = hist.axis.Variable(pT_egdes, name = r"$ \tau_h$ $p_T^{gen}$")

    all_tau = Hist(pT_axis)
    seedcone_tau = Hist(pT_axis)
    cmssw_tau = Hist(pT_axis)
    nn_tau = Hist(pT_axis)

    #Fill the histogram using the values above
    all_tau.fill(gen_pt)
    seedcone_tau.fill(seedcone_pt)
    cmssw_tau.fill(cmssw_pt)
    nn_tau.fill(nn_pt)

    #Plot and get the artist objects
    eff_seedcone = plot_ratio(all_tau, seedcone_tau)
    eff_cmssw = plot_ratio(all_tau, cmssw_tau)
    eff_nn = plot_ratio(all_tau, nn_tau)

    #Extract data from the artists
    sc_x, sc_y, sc_err = get_bar_patch_data(eff_seedcone)
    cmssw_x, cmssw_y, cmssw_err = get_bar_patch_data(eff_cmssw)
    nn_x, nn_y, nn_err = get_bar_patch_data(eff_nn)

    # Create figure and axis
    fig, ax = plt.subplots(1, 1, figsize=style.FIGURE_SIZE)
    hep.cms.label(llabel=style.CMSHEADER_LEFT,rlabel=style.CMSHEADER_RIGHT,ax=ax,fontsize=style.MEDIUM_SIZE)

    # Set the eta label if needed
    eta_label = r'Barrel ($|\eta| < 1.5$)' if eta_region == 'barrel' else r'EndCap (1.5 < $|\eta|$ < {})'.format(TAU_ETA_CUT)
    if eta_region != 'none':
        # Add an invisible plot to include the eta label in the legend
        ax.plot([], [], 'none', label=eta_label)

    # Plot errorbars for both sets of efficiencies
    if(inc_seeded_cone):
        #Bounds the multiclass tagger only: it is that tagger's own kinematic selection with the
        #ID cut removed. It is not a bound on the CMSSW emulator, which corrects the pT differently.
        ax.errorbar(sc_x, sc_y, yerr=sc_err, fmt='o', c=style.color_cycle[2], markersize=style.LINEWIDTH, linewidth=2, label=r'SeededCone + $p_T$ regression, no ID cut')
    ax.errorbar(cmssw_x, cmssw_y, yerr=cmssw_err, fmt='o', c=style.color_cycle[0], markersize=style.LINEWIDTH, linewidth=2, label=r'Tau CMSSW Emulator @ 28kHz')
    ax.errorbar(nn_x, nn_y, yerr=nn_err, fmt='o', c=style.color_cycle[1], markersize=style.LINEWIDTH, linewidth=2, label=r'SeededCone Tau Tagger @ 28kHz')

    # Plot a horizontal dashed line at y=1
    ax.axhline(1, xmin=0, xmax=150, linestyle='dashed', color='black', linewidth=3)

    # Set plot limits and labels
    ax.set_ylim([0., 1.1])
    ax.set_xlim([0, 150])
    ax.set_xlabel(r"$\tau_h$ $p_T^{gen}$ [GeV]")
    ax.set_ylabel(r"$\epsilon$ (VBF H $\rightarrow$ $\tau\tau$)")

    # Add legend
    ax.legend(loc='lower right', fontsize=style.LEGEND_WIDTH)

    # Save and show the plot
    figname = f'sc_and_tau_eff_{eta_region}'
    fig.savefig(f'{plot_dir}/{figname}.pdf', bbox_inches='tight')
    fig.savefig(f'{plot_dir}/{figname}.png', bbox_inches='tight')

    return

if __name__ == "__main__":
    """
    2 steps:

    1. Derive working points: python diTaus.py --deriveWPs
    2. Run efficiency based on the derived working points: python diTaus.py --eff
    """

    parser = ArgumentParser()
    parser.add_argument('-m','--model_dir', default='output/baseline', help = 'Input model')
    parser.add_argument('-v', '--vbf_sample', default='/eos/cms/store/cmst3/group/l1tr/sewuchte/l1teg/fp_jettuples_220926_170X_v0.1/VBFHToTauTau_PU200.root' , help = 'Signal sample for VBF -> ditaus')
    parser.add_argument('--minbias', default='/eos/cms/store/cmst3/group/l1tr/sewuchte/l1teg/fp_jettuples_220926_170X_v0.1/MinBias_PU200.root' , help = 'Minbias sample for deriving rates')

    #Different modes
    parser.add_argument('--deriveWPs', action='store_true', help='derive the working points for di-taus')
    parser.add_argument('--eff', action='store_true', help='plot efficiency for VBF-> tautau')
    parser.add_argument('--BkgRate', action='store_true', help='plot background rate for VBF->tautau')
    parser.add_argument('--seedcone_eff', action='store_true', help='Include the seeded cone eff on the plot')

    #Other controls
    parser.add_argument('-n','--n_entries', type=int, default=500000, help = 'Number of data entries in root file to run over, can speed up run time, set to None to run on all data entries')
    parser.add_argument('--tree', default='outnano/Jets', help='Tree within the ntuple containing the jets')

    args = parser.parse_args()

    model = fromFolder(args.model_dir)

    if args.deriveWPs:
        derive_diTaus_WPs(model, args.minbias, n_entries=args.n_entries, tree=args.tree)
    elif args.BkgRate:
        plot_bkg_rate_ditau(model, args.minbias, n_entries=args.n_entries, tree=args.tree)
    elif args.eff:
        eff_ditau(model, args.vbf_sample, n_entries=args.n_entries, eta_region='barrel', tree=args.tree, inc_seeded_cone=args.seedcone_eff)
        #tau_endcap, not endcap: the rate is derived with tau candidates restricted to TAU_ETA_CUT,
        #so measuring the efficiency out to 2.5 would not correspond to the same seed
        eff_ditau(model, args.vbf_sample, n_entries=args.n_entries, eta_region='tau_endcap', tree=args.tree, inc_seeded_cone=args.seedcone_eff)
