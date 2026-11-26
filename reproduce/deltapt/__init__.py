"""Shared code behind the figures of the deltaPT 3.0 papers.

General
    files          where data are read and figures written
    style          matplotlib settings of the long paper and of the letter
    colors         colour ramps and fixed colours
    conformal      conformal-time top axis

Background and catalogue (beta/H = 5 global catalogue)
    background     background cosmology, as the solver integrates it
    catalogue      bubble catalogue, arrival times, t_max and re-entry times
    kinetic        profile tables of the catalogue run

Curvature spectrum
    spectrum       spectrum tables, top-hat window and the fit of Eq. (eq:PR_fit)

Compaction, threshold and abundance
    threshold      collapse threshold from the profile shape (Escriva, Germani, Sheth)
    compaction     compaction at re-entry from the precise production
    largest_peaks  drawing of the compaction profiles of the largest peaks
    scale_bands    collapse-scale bands and smoothed densities
    tails          DeltaFit2 tail form
    collapse       critical-collapse weight of the PBH abundance
    survival       survival functions of the precise and fast estimates
    bounds         f_PBH, the bound on T_reh and the earlier bounds it is compared with
"""
