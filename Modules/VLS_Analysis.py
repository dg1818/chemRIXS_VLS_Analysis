import time
import h5py
import numpy as np
import random
import matplotlib.pyplot as plt
cmap = plt.cm.get_cmap('terrain').reversed()
import scipy.stats as st
from scipy.optimize import curve_fit
from scipy.ndimage import rotate 
from scipy.special import erf
import psutil
base_folder = '/sdf/data/lcls/ds/rix/'
import os
import sys
from configparser import ConfigParser
from utilities import eV2nm, nm2eV, gauss, subtract_bg_2D, subtract_bg



px = np.arange(2048)

def VLS_pixel_to_eV(pixel,pitch,order=1):
    ''' Convert VLS pixel and pitch to eV'''
    pitch_slope = -1466.92266991 # VLS pitch to pixel calibration

    calib_slope, calib_intercept = [-0.0008418513958945626, 3.1158698077916367] # nm to pixel calibration

    pitch_O = -1.75
    pitch_diff = pitch_O-pitch
    pixel_shift = pitch_slope*pitch_diff
    pixel_calibrated = pixel + pixel_shift
    nm_calibrated = (calib_slope*pixel_calibrated + calib_intercept)/order
    eV_calibrated = nm2eV(nm_calibrated)
    return eV_calibrated

def fit_spectrum(spec,plot = False):
    p0 = [np.max(spec),np.argmax(spec), 10,0]
    try:
        coeff,var = curve_fit(gauss,px,spec,p0 = p0)
    except:
        coeff = np.nan*np.ones(len(p0))
    if plot:
        
        plt.plot(px,spec)
        plt.plot(px,gauss(px,*coeff))
    return coeff

def merge_run_data(run_dats, runs):
    shot_keys = {'evc', 'pir', 'gmd', 'xgmd', 'andor_vls', 'step', 'x'}
    merged = {}
    keys = sorted(set().union(*[d.keys() for d in run_dats]))
    for key in keys:
        values = [d[key] for d in run_dats if key in d]
        if key in shot_keys:
            merged[key] = np.concatenate(values, axis=0)
            continue
        if len(values) == 1:
            merged[key] = values[0]
            continue
        if isinstance(values[0], np.ndarray) and all(np.array_equal(v, values[0]) for v in values):
            merged[key] = values[0]
            continue
        try:
            if all(v == values[0] for v in values):
                merged[key] = values[0]
                continue
        except Exception:
            pass
        merged[key] = np.array(values, dtype=object)
    merged['run_list'] = np.array(runs)
    return merged

def load_data(run, exp):
    if isinstance(run, np.ndarray):
        if run.ndim > 0:
            run_list = run.tolist()
        else:
            run = int(run)
            run_list = None
    elif isinstance(run, (list, tuple)):
        run_list = list(run)
    elif np.iterable(run) and not isinstance(run, (str, bytes)):
        run_list = list(run)
    else:
        run_list = None

    if run_list is not None:
        if len(run_list) == 0:
            raise ValueError('run list is empty')
        if len(run_list) == 1:
            run = int(run_list[0])
        else:
            run_dats = [load_data(int(r), exp) for r in run_list]
            return merge_run_data(run_dats, run_list)

    dat = {}
    fname = f'{base_folder}/{exp}/hdf5/smalldata/{exp}_Run{run:04d}.h5'
    fh = h5py.File(fname, 'r')
    timestamps = fh['timing/timestamp'][...]
    fkeys = list(fh.keys())
    keys_load = [('evc','timing/eventcodes'),
                 ('pir','fzp_piranha/full_area'),
                 ('gmd','gmd/energy'),
                 ('xgmd','xgmd/energy'),
                 ('andor_vls','andor_vls/full_area')]

    for name, key in keys_load:
        print(fkeys, name, key)
        try:
            dat[name] = fh[key][...].squeeze()
        except:
            print(f'Key {key} not found in file, filling with NaNs')
            dat[name] = np.nan * np.ones((len(timestamps)))

    if 'scan' in fkeys:
        step = fh['scan']['step_value'][...].squeeze()
        dat['step'] = step
        scan_key = list(fh['scan'].keys())[0]
        print(list(fh['scan'].keys()), scan_key)
        dat['x'] = fh['scan'][scan_key][...].squeeze()
    else:
        dat['step'] = np.nan * np.ones((len(timestamps)))
        dat['x'] = np.nan * np.ones((len(timestamps)))

    print('Data loaded, sorting by timestamp...')
    idx = np.argsort(timestamps)
    for k in dat.keys():
        dat[k] = dat[k][idx]

    dat['vls_pitch'] = fh['epics_archiver']['CRIX_VLS_CAM_MMS_PITCH.RBV'][...][0,1]
    print(fh['epics_archiver']['CRIX_VLS_CAM_MMS_PITCH.RBV'][...], dat['vls_pitch'])

    path_to_dark = '/sdf/data/lcls/ds/rix/rix101607226/results/Dougie/VLS_Analysis/Darks/dark_run_48.npz'
    andor_dark = np.load(path_to_dark)['dark']

    dat['andor_dark'] = andor_dark
    dat['energy'] = VLS_pixel_to_eV(px, dat['vls_pitch'], order=1)
    try:
        dat['andor_vls'] = dat['andor_vls'] - andor_dark[np.newaxis,:,:]
    except:
        print('Andor VLS data not found, skipping dark subtraction')
    return dat

def process_data(dat,gmd_thresh = 5e-3,scale = 1.553782523380531):
    #scale = 1.553782523380531 #SASE commissioning
    #scale = 3.15 #Young XLEAP N K edge
    if 'andor_vls' in dat:
        
        andor_thresh = dat['andor_vls'].copy()
        andor_thresh[andor_thresh<5] = np.nan
        andor_thresh[andor_thresh>63000] = np.nan
        dat['andor_thresh'] = andor_thresh
        
        # Perform any necessary processing on the Andor VLS data
        s0 = np.nansum(andor_thresh[:,:4,:],axis =1) # Zero order
        s1 = np.nansum(andor_thresh[:,4:,:],axis =1) # First order
        s0_norm = s0/np.nansum(s0[:,:],axis=(0,1))
        s1_norm = s1/np.nansum(s1[:,:],axis=(0,1))
        roll = -1
        s0_roll = np.roll(s0_norm, roll, axis=1)
        dat['s0'] = s0
        dat['s1'] = s1
        dat['s0_proc'] = np.roll(s0,roll, axis=1)
        dat['s1_proc'] = scale*s1
        dat['dOD_ss']  = -np.log10(dat['s0_proc']/dat['s1_proc'])
        plt.figure()
        plt.pcolormesh(np.nanmean(andor_thresh,axis = 0),cmap = cmap)
        plt.colorbar()
        plt.xlabel('pixel')
        plt.ylabel('pixel')
        plt.show()
        
    return dat

def bin_data(dat,m = None):

    thresh = 1           
    if m is None:
        m = (np.nansum(dat['s1_proc'],axis=1)>thresh)
    step_bins = scan_bins(dat['step'])
    step_bin_centers = centers(step_bins)
    xbin, bc = bin_data_1d(dat['x'][m],dat['step'][m],step_bins)
    dat['xbin'] = xbin/bc
    s0_bin, bc = bin_data_1d(dat['s0_proc'][m],dat['step'][m],step_bins, ts = px)
    dat['s_bin'] = s0_bin/bc[:,np.newaxis]
    s1_bin, bc = bin_data_1d(dat['s1_proc'][m],dat['step'][m],step_bins, ts = px)
    dat['sref_bin'] = s1_bin/bc[:,np.newaxis]
    dODss_bin = bin_data_1d(dat['dOD_ss'][m],dat['step'][m],step_bins, ts = px)[0]/bc[:,np.newaxis]
    dat['dOD_bin'] = np.nanmean(-np.log10(dat['s_bin']/dat['sref_bin']), axis = 0)
    dat['dOD'] = -np.log10(np.nanmean(dat['s_bin'],axis =0)/np.nanmean(dat['sref_bin'],axis=0)) 
    dat['bc'] = bc
    dat['total_shots'] = dat['andor_vls'].shape[0]
    dat['filtered_shots'] = np.sum(m)
    return dat