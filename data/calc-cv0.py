import sys
import time
import h5py
import numpy as np
import numpy.typing as npt
import pickle as pkl

import argparse
import openmm
from openmm import app
from openmm import unit

import mdtraj as md

from scipy.stats import gaussian_kde

from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation as R


def calc_disps(traj, iX, num_nbs_P, num_nbs_N):
    inds_P = traj.top.select('type P')
    inds_N = traj.top.select('type N')

    pairs_XP = np.array([[iX, j] for j in inds_P])
    pairs_XN = np.array([[iX, j] for j in inds_N])
    pairs_XP = pairs_XP[pairs_XP[:,0] != pairs_XP[:,1]]
    pairs_XN = pairs_XN[pairs_XN[:,0] != pairs_XN[:,1]]

    disps_XP = md.compute_displacements(traj, pairs_XP, periodic=True)[0]*10
    disps_XN = md.compute_displacements(traj, pairs_XN, periodic=True)[0]*10
    dists_XP = np.sqrt(np.sum(np.square(disps_XP), axis=-1))
    dists_XN = np.sqrt(np.sum(np.square(disps_XN), axis=-1))

    i_XP = np.argsort(dists_XP)[:num_nbs_P]
    i_XN = np.argsort(dists_XN)[:num_nbs_N]

    disps_XP = disps_XP[i_XP]
    disps_XN = disps_XN[i_XN]

    inds_P = pairs_XP[i_XP,1]
    inds_N = pairs_XN[i_XN,1]

    return disps_XP, disps_XN, inds_P, inds_N

def calc_envirsim_P(disps_PP_i, disps_PN_i, num_nbs_PP, num_nbs_PN, sigma_PP, sigma_PN):
    k_PP_i, k_PN_i = 0, 0
    max_j, max_k = 0, 0
    max_disps_PP, max_disps_PN = None, None
    disps_ref = np.vstack([disps_PP_ref1[0], disps_PP_ref1[2]])
    for j in range(num_nbs_PP):
        for k in range(num_nbs_PP):
            disps_i = np.vstack([disps_PP_i[j], disps_PP_i[k]])
            rot_i, rssd_i = R.align_vectors(disps_ref, disps_i, return_sensitivity=False)
            disps_PP_i_rot = rot_i.apply(disps_PP_i)
            disps_PN_i_rot = rot_i.apply(disps_PN_i)

            rdiff1_PP = cdist(disps_PP_ref1, disps_PP_i_rot, 'sqeuclidean')
            rdiff2_PP = cdist(disps_PP_ref2, disps_PP_i_rot, 'sqeuclidean')

            k_PP_1 = np.sum(np.exp(-rdiff1_PP/(2*sigma_PP**2)))/num_nbs_PP
            k_PP_2 = np.sum(np.exp(-rdiff2_PP/(2*sigma_PP**2)))/num_nbs_PP
            k_PP_ijk = max(k_PP_1, k_PP_2)
            if k_PP_1 > k_PP_2:
                k_PP_ijk = k_PP_1
                rdiff1_PN = cdist(disps_PN_ref1, disps_PN_i_rot, 'sqeuclidean')
                k_PN_ijk = np.sum(np.exp(-rdiff1_PN/(2*sigma_PN**2)))/num_nbs_PN
            else:
                k_PP_ijk = k_PP_2
                rdiff2_PN = cdist(disps_PN_ref2, disps_PN_i_rot, 'sqeuclidean')
                k_PN_ijk = np.sum(np.exp(-rdiff2_PN/(2*sigma_PN**2)))/num_nbs_PN

            if k_PP_ijk > k_PP_i:
                k_PP_i = k_PP_ijk
                k_PN_i = k_PN_ijk
                max_j = j
                max_k = k
                max_disps_PP = disps_PP_i_rot
                max_disps_PN = disps_PN_i_rot

    return k_PP_i, k_PN_i, max_j, max_k, max_disps_PP, max_disps_PN

def calc_envirsim_N(disps_NP_i, disps_NN_i, num_nbs_NP, num_nbs_NN, sigma_NP, sigma_NN):
    k_NP_i, k_NN_i = 0, 0
    max_j, max_k = 0, 0
    max_disps_NP, max_disps_NN = None, None
    disps_ref = np.vstack([disps_NP_ref[0], disps_NP_ref[1]])
    for j in range(num_nbs_NP):
        for k in range(num_nbs_NP):
            disps_i = np.vstack([disps_NP_i[j], disps_NP_i[k]])
            rot_i, rssd_i = R.align_vectors(disps_ref, disps_i, return_sensitivity=False)
            disps_NP_i_rot = rot_i.apply(disps_NP_i)
            disps_NN_i_rot = rot_i.apply(disps_NN_i)

            rdiff_NP = cdist(disps_NP_ref, disps_NP_i_rot, 'sqeuclidean')
            rdiff_NN = cdist(disps_NN_ref, disps_NN_i_rot, 'sqeuclidean')

            k_NP_ijk = np.sum(np.exp(-rdiff_NP/(2*sigma_NP**2)))/num_nbs_NP
            k_NN_ijk = np.sum(np.exp(-rdiff_NN/(2*sigma_NN**2)))/num_nbs_NN

            if k_NP_ijk > k_NP_i:
                k_NP_i = k_NP_ijk
                k_NN_i = k_NN_ijk
                max_j = j
                max_k = k
                max_disps_NP = disps_NP_i_rot
                max_disps_NN = disps_NN_i_rot

    return k_NP_i, k_NN_i, max_j, max_k, max_disps_NP, max_disps_NN


############ 


trajfile = sys.argv[1]
topfile = sys.argv[2]
refstructpath = sys.argv[3]
box_length = float(sys.argv[4])
outfilename = sys.argv[5]

traj = md.load(trajfile, top=topfile)

lattice = np.array([box_length/10.0, box_length/10.0, box_length/10.0])
angles = np.array([90.0, 90.0, 90.0])
unit_lengths = np.tile(lattice, (traj.n_frames,1))
unit_angles = np.tile(angles, (traj.n_frames,1))
traj.unitcell_lengths = unit_lengths
traj.unitcell_angles = unit_angles

inds_P = traj.top.select('type P')
inds_N = traj.top.select('type N')
inds_rev = np.zeros(len(inds_P)+len(inds_N), dtype=np.int64)
for i, iP in enumerate(inds_P):
    inds_rev[iP] = i
for i, iN in enumerate(inds_N):
    inds_rev[iN] = i

#### Th3P4 ####


disps_PP_ref1 = pkl.load(open(refstructpath + '/th3p4/reference_PP_1.p', 'rb'))
disps_PP_ref2 = pkl.load(open(refstructpath + '/th3p4/reference_PP_2.p', 'rb'))
disps_PN_ref1 = pkl.load(open(refstructpath + '/th3p4/reference_PN_1.p', 'rb'))
disps_PN_ref2 = pkl.load(open(refstructpath + '/th3p4/reference_PN_2.p', 'rb'))
disps_NN_ref = pkl.load(open(refstructpath + '/th3p4/reference_NN.p', 'rb'))
disps_NP_ref = pkl.load(open(refstructpath + '/th3p4/reference_NP.p', 'rb'))

sigma_PP = 64
sigma_PN = 32
num_nbs_PP = 11
num_nbs_PN = 6

k_PP = np.zeros((traj.n_frames, len(inds_P)))
k_PN = np.zeros((traj.n_frames, len(inds_P)))
nb_inds_PP = np.zeros((traj.n_frames, len(inds_P), num_nbs_PP))
nb_inds_PN = np.zeros((traj.n_frames, len(inds_P), num_nbs_PN))
start_time = time.time()
for iframe in range(traj.n_frames):
    for i,iP in enumerate(inds_P):
        disps_PP_i, disps_PN_i, inds_PP_i, inds_PN_i = calc_disps(traj[iframe], iP, num_nbs_PP, num_nbs_PN)
        k_PP_i, k_PN_i, max_j, max_k, _, _ = calc_envirsim_P(disps_PP_i, disps_PN_i, num_nbs_PP, num_nbs_PN, sigma_PP, sigma_PN)
        k_PP[iframe,i] = k_PP_i
        k_PN[iframe,i] = k_PN_i
        nb_inds_PP[iframe,i] = inds_PP_i
        nb_inds_PN[iframe,i] = inds_PN_i
    if iframe % 1 == 0:
        print('Frame %d/%d in %.3f secs' % (iframe, traj.n_frames, time.time()-start_time))
k_P = (k_PP + k_PN)/2

sigma_NN = 64
sigma_NP = 32
num_nbs_NN = 8
num_nbs_NP = 8

k_NN = np.zeros((traj.n_frames, len(inds_N)))
k_NP = np.zeros((traj.n_frames, len(inds_N)))
nb_inds_NN = np.zeros((traj.n_frames, len(inds_N), num_nbs_NN))
nb_inds_NP = np.zeros((traj.n_frames, len(inds_N), num_nbs_NP))
start_time = time.time()
for iframe in range(traj.n_frames):
    for i,iN in enumerate(inds_N):
        disps_NP_i, disps_NN_i, inds_NP_i, inds_NN_i = calc_disps(traj[iframe], iN, num_nbs_NP, num_nbs_NN)
        k_NP_i, k_NN_i, _, _, _, _ = calc_envirsim_N(disps_NP_i, disps_NN_i, num_nbs_NP, num_nbs_NN, sigma_NP, sigma_NN)

        k_NP[iframe,i] = k_NP_i
        k_NN[iframe,i] = k_NN_i
        nb_inds_NP[iframe,i] = inds_NP_i
        nb_inds_NN[iframe,i] = inds_NN_i
    if iframe % 1 == 0:
        print('Frame %d/%d in %.3f secs' % (iframe, traj.n_frames, time.time()-start_time))
k_N = (k_NN + k_NP)/2

k_PP_avg = np.zeros((traj.n_frames, len(inds_P)))
k_PN_avg = np.zeros((traj.n_frames, len(inds_P)))
for iframe in range(traj.n_frames):
    for i,iP in enumerate(inds_P):
        k_PP_avg[iframe,i] = k_P[iframe,i]
        k_PP_avg[iframe,i] += np.sum(k_P[iframe,inds_rev[nb_inds_PP[iframe,i].astype(np.int64)]])
        k_PP_avg[iframe,i] /= num_nbs_PP + 1

        k_PN_avg[iframe,i] += np.sum(k_N[iframe,inds_rev[nb_inds_PN[iframe,i].astype(np.int64)]])
        k_PN_avg[iframe,i] /= num_nbs_PN
k_P_avg = (k_PP_avg + k_PN_avg)/2

k_NP_avg = np.zeros((traj.n_frames, len(inds_N)))
k_NN_avg = np.zeros((traj.n_frames, len(inds_N)))
for iframe in range(traj.n_frames):
    for i,iN in enumerate(inds_N):
        k_NP_avg[iframe,i] += np.sum(k_P[iframe,inds_rev[nb_inds_NP[iframe,i].astype(np.int64)]])
        k_NP_avg[iframe,i] /= num_nbs_NP

        k_NN_avg[iframe,i] = k_N[iframe,i]
        k_NN_avg[iframe,i] += np.sum(k_N[iframe,inds_rev[nb_inds_NN[iframe,i].astype(np.int64)]])
        k_NN_avg[iframe,i] /= num_nbs_NN + 1
k_N_avg = (k_NP_avg + k_NN_avg)/2

cv0_refs = np.zeros((traj.n_frames, len(inds_P)+len(inds_N)))
for iframe in range(traj.n_frames):
    for i,iP in enumerate(inds_P):
        cv0_refs[iframe,iP] = k_P_avg[iframe,i]
    for i,iN in enumerate(inds_N):
        cv0_refs[iframe,iN] = k_N_avg[iframe,i]

pkl.dump(cv0_refs, open(outfilename, 'wb'))
