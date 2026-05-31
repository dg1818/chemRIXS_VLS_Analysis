import time
import h5py
import numpy as np
import random
import matplotlib.pyplot as plt
cmap = plt.cm.get_cmap('terrain').reversed()
import scipy.stats as st
from scipy.optimize import curve_fit
from scipy.ndimage import rotate 
import psutil
base_folder = '/sdf/data/lcls/ds/rix/'
import os
import sys
from configparser import ConfigParser
from SVD import * 
from utilities import *
#from chemRIXSCalibrations import *

def get_smd(run, exp, load_test = False, test_exp = None):
    '''
    Load small data file for run from experiment
    '''
    base_folder = '/sdf/data/lcls/ds/rix'
    if load_test:
        if test_exp is None:
            test_exp = exp
        fname = os.path.join(base_folder, f'{exp}/scratch/h5/{test_exp}_Run{run:04d}.h5')
    else:
        fname = f'{base_folder}/{exp}/hdf5/smalldata/{exp}_Run{run:04d}.h5'
    fh = h5py.File(fname, 'r')
    return fh
    
def get_cube(run,exp):
    base_folder = '/sdf/data/lcls/ds/rix/'
    fname = os.path.join(base_folder,f'{exp}/hdf5/smalldata/cube/cube_{exp}_r{run:04d}.h5')
    fh = h5py.File(fname, 'r')
    return fh

def get_premirror_pitch(dat, key_premirror = 'MONO_premirror_pitch'):
    try:
        return np.nanmean(myround(dat['epics'][key_premirror],1))
    except:
        # This needs improving
        print('Add SP1K1:MONO:MMS:M_PI.RBV to epics config')
        return 144506

# Integrated Detector Processind
def load_int_data(fh,prefix = '', load_ttfex = True,evc_laser_on = 272, evc_laser_off = 273,evc_laser_any=274, roll = True, int_detector_key=None,idx_scan_var = 0):
    data = {}
    ## This is for the small data structure for run 24 (at least up to date for May Cobalt experiment)
    if 'intg' in fh.keys():
        if int_detector_key is None:
            int_detector_key = 'intg/axis_svls'
            # int_detector_key = 'intg/andor_vls'
    
        keys_andor = [('intg/andor_dir',f'{prefix}full_area','dir'),
                ('intg/andor_vls',f'{prefix}full_area','vls'),
                ('intg/andor_vls',f'{prefix}hitfinder','vls_hitfound'),
                ('intg/andor_norm',f'{prefix}full_area','norm'),
                ('intg/axis_svls',f'{prefix}curve_corr_pj_ax_1_data','svls')
                # ,('intg/axis_svls',f'{prefix}curve_corr_corrected_projection','svls')
               ]

        keys_int = [(int_detector_key ,f'{prefix}det_rix_fim1_sum_full_area','fim1_wf'),
                    (int_detector_key ,f'{prefix}det_rix_fim0_sum_full_area','fim0_wf'),
                    (int_detector_key ,f'{prefix}det_crix_w8_sum_full_area','apd_wf'),
                    (int_detector_key ,f'{prefix}hsd_sum_full_hsd_1__ROI_wf','hsd1_wf'),
                    (int_detector_key ,f'{prefix}det_rix_fim1_sum_wfintegrate','fim1_sum'),
                    (int_detector_key ,f'{prefix}det_rix_fim0_sum_wfintegrate','fim0_sum'),
                    (int_detector_key ,f'{prefix}det_crix_w8_sum_wfintegrate','apd_sum'),
                    (int_detector_key ,f'{prefix}mono_encoder_sum_interpolated_value','mono_encoder'),
                    (int_detector_key ,f'{prefix}mono_encoder_sum_raw_value','mono_encoder_lowrate'),
                    (int_detector_key ,f'{prefix}mono_hrencoder_sum_value','mono_hrencoder'),
                    (int_detector_key ,f'{prefix}c_piranha_sum_full_area','pir'),
                    (int_detector_key ,f'{prefix}timing_sum_eventcodes','evc'),
                    (int_detector_key ,f'{prefix}timing_sum_destination','dest')
                       ]
        if 'scan' in fh.keys():
            ### position 0 is now "step_value" for the latest smd iteration
            scan_var_name = list(fh['scan'].keys())[idx_scan_var]
            keys_int.append((int_detector_key ,f'{prefix}scan_sum_%s'%scan_var_name,'scan_var'))
            keys_int.append((int_detector_key ,f'{prefix}scan_sum_step_value','step'))
        
        # These should not be normalized to count
        keys_ts = [(int_detector_key ,f'{prefix}timestamp_min','timestamp_min'),
                (int_detector_key ,f'{prefix}timestamp_max','timestamp_max'),
                (int_detector_key ,f'{prefix}timing_sum_timestamp','timestamp_norm')
                   ]
        if load_ttfex:
            keys_int = keys_int + [(int_detector_key ,f'{prefix}tt_sum_fltpos','pos'),
                (int_detector_key ,f'{prefix}tt_sum_fltposfwhm','fwhm'),
                (int_detector_key ,f'{prefix}tt_sum_ampl','amp')
               ]
    else:
        if int_detector_key is None:
            int_detector_key = 'andor_vls'
        keys_andor = [('andor_dir',f'{prefix}grp_intg_full_area','dir'),
                ('andor_vls',f'{prefix}grp_intg_full_area','vls'),
                ('andor_vls',f'{prefix}hitfinder','vls_hitfound'),
                ('andor_norm',f'{prefix}grp_intg_full_area','norm'),
               ]
    
        keys_int = [(int_detector_key ,f'{prefix}grp_intg_norm_det_rix_fim1_sum_full_area','fim1_wf'),
                (int_detector_key ,f'{prefix}grp_intg_norm_det_rix_fim0_sum_full_area','fim0_wf'),
                (int_detector_key ,f'{prefix}grp_intg_norm_det_crix_w8_sum_full_area','apd_wf'),
                (int_detector_key ,f'{prefix}grp_intg_norm_det_rix_fim1_sum_wfintegrate','fim1_sum'),
                (int_detector_key ,f'{prefix}grp_intg_norm_det_rix_fim0_sum_wfintegrate','fim0_sum'),
                (int_detector_key ,f'{prefix}grp_intg_norm_det_crix_w8_sum_wfintegrate','apd_sum'),
                (int_detector_key ,f'{prefix}grp_intg_norm_mono_hrencoder_sum_value','mono_hrencoder'),
                (int_detector_key ,f'{prefix}grp_intg_norm_c_piranha_sum_full_area','pir'),
                (int_detector_key ,f'{prefix}grp_intg_norm_timing_sum_eventcodes','evc'),
                (int_detector_key ,f'{prefix}grp_intg_norm_timing_sum_destination','dest')
                   ]
        
        if 'scan' in fh.keys():
            scan_var_name = list(fh['scan'].keys())[idx_scan_var]
            keys_int.append((int_detector_key ,f'{prefix}grp_intg_norm_scan_sum_%s'%scan_var_name,'scan_var'))
            
        # These should not be normalized to count
        keys_ts = [(int_detector_key ,f'{prefix}grp_intg_norm_timestamp_min','timestamp_min'),
                (int_detector_key ,f'{prefix}grp_intg_norm_timestamp_max','timestamp_max'),
                (int_detector_key ,f'{prefix}grp_intg_norm_timing_sum_timestamp','timestamp_norm')
                   ]

        if load_ttfex:
            keys_int = keys_int + [(int_detector_key ,f'{prefix}tt_sum_fltpos','pos'),
                (int_detector_key ,f'{prefix}tt_sum_fltposfwhm','fwhm'),
                (int_detector_key ,f'{prefix}tt_sum_ampl','amp')
               ]

    data = {}
    # Load timestamps 
    if 'intg' in fh.keys():
        data['timestamp'] = np.array(fh['intg/timestamp'])
        data['count'] = np.array(fh[int_detector_key][f'{prefix}count'])

    else:
        data['timestamp'] = np.array(fh[int_detector_key+'/grp_intg_norm_timing_sum_timestamp'])
        data['count'] = np.array(fh[int_detector_key][f'{prefix}grp_intg_norm_count'])

    # summed timestamps
    for key in keys_ts:
        #data[key[2]] = np.array(fh[key[0]][key[1]])
        try:
            data[key[2]] = np.array(fh[key[0]][key[1]]) 
        except:
            print('missing key {0}'.format(key))
    
    # Load andor images
    for key in keys_andor:
        try:
            data[key[2]] = np.array(fh[key[0]][key[1]]) 
        except:
                print('missing key {0}'.format(key))

    # Normalize these parameters to the number of single shots per image
    for key in keys_int:
        #data[key[2]] = np.array(fh[key[0]][key[1]], chunks=chunks) 
        try:
            data[key[2]] = np.array(fh[key[0]][key[1]])

            if len(data[key[2]].shape)==1:
                data[key[2]] = data[key[2]]/data['count']
            elif len(data[key[2]].shape)==2:
                data[key[2]] = data[key[2]]/data['count'][:,np.newaxis]
            elif len(data[key[2]].shape)==3:
                data[key[2]] = data[key[2]]/data['count'][:,np.newaxis,np.newaxis]

        except:
            print('missing key {0}'.format(key))
        
    # Generate a xray on and laser on 
    data['laser_on'] =  data['evc'][:,evc_laser_on]>0.5
    data['laser_off'] = data['evc'][:,evc_laser_off]>0.5
    data['laser_any'] = data['evc'][:,evc_laser_any]>0.5
    data['xray_on'] = data['dest']==4
    data['dest'] = data['dest']

    idx = np.argsort(data['timestamp'])
    # Sort data by timestamp
    for k in data.keys():
        data[k] = data[k][idx]
    # Roll the andor images to account for andor trigger delay
    if roll:
        for key in keys_andor:
            try:
                data[key[2]] = np.roll(data[key[2]],1,axis = 0)
            except:
                print('missing key {0}'.format(key))
        # cropp all data 
        for key, value in data.items():
            #print(value.shape)
            data[key] = value[1:]
            #print(data[key].shape)
            

    # Load epics_archiver variables
    epics_data = load_epics(fh)
    data['epics'] = epics_data
    if 'scan' in fh.keys():
        data['scan_var_name']=np.array([scan_var_name])
        if np.logical_or(scan_var_name =='lxt',scan_var_name == 'lxt_ttc'):
            data['scan_var'] = np.squeeze(data['scan_var']*1e12)
    data['run'] = np.array([int(fh.filename[-7:-3])])
    return data
# From BIP
def load_raw_data(experiment,run,smd_path,load_tt,reload_raw):


    preproc_folder = smd_path
    preproc_prefix = '{:}_Run'.format(experiment)
    preproc_suffix = '.h5'
    
    preproc_sp = os.path.join(preproc_folder,'{:}{:}{:}'.format(preproc_prefix,str(run).zfill(4),preproc_suffix))

    output_path = 'proc' 
    output_name = '{}_Run_{:04d}_raw.pkl'.format(experiment,run) 
    output_fname = output_path+'/'+output_name

    h5_file = h5py.File(preproc_sp,'r')
    data = load_int_data(h5_file,load_ttfex = load_tt)

    return data
    
def load_ss_data(fh,prefix = '', load_ttfex = True, \
                 load_SVD = True, evc_laser = 272,load_fim_wfs = False,load_apd_wfs = False,smx = 10000,\
                idx_apd = np.arange(8), idx_fim = np.arange(8)):

    keys = [('timing','eventcodes','evc_ss'),
            ('timing','destination','dest_ss'),
            ('det_rix_fim1','wfintegrate','fim1_sum_ss'),
            ('det_rix_fim0','wfintegrate','fim0_sum_ss'),
            ('det_crix_w8','wfintegrate','apd_sum_ss'),
            ('mono_encoder','raw_value','mono_encoder_lowrate_ss'),
            ('mono_encoder','interpolated_value','mono_encoder_ss'),
            ('mono_hrencoder','value','mono_hrencoder_ss')
           ]
    if load_ttfex:
        keys = keys + [('tt','ampl','amp_ss'),
            ('tt','fltpos','pos_ss'),
            ('tt','fltposfwhm','fwhm_ss'),
            ('c_piranha','full_area','pir_ss')]
    if load_fim_wfs:
        keys = keys + [('det_rix_fim1','full_area','fim1_wf_ss'),
            ('det_rix_fim0','full_area','fim0_wf_ss')]
    if load_apd_wfs:
        keys = keys + [('det_crix_w8','full_area','apd_wf_ss')]
        
    if smx is None:
        smx = fh['timestamp'].shape[0]
    data = {}
    print('lodading timestamps')
    data['timestamp'] = fh['timestamp'][:smx][...]
    # Load andor images
    for key in keys:
        print(f'loading {key}...')
        try:
            if key[0] == 'det_crix_w8':
                data[key[2]] = fh[key[0]][key[1]][:smx,idx_apd]
            elif (key[0] == 'det_rix_fim1')|(key[0] == 'det_rix_fim0'):
                data[key[2]] = fh[key[0]][key[1]][:smx,idx_fim]
            else:
                data[key[2]] = fh[key[0]][key[1]][:smx][...]
        except:
            print('missing key {0}'.format(key))
    if load_SVD:
        keys_SVD = [('det_rix_fim0', 'fim0_svd'),
                    ('det_rix_fim1', 'fim1_svd'),
                    ('det_crix_w8', 'apd_svd')]
        print('loading SVD')
        for key in keys_SVD:
            try:
                if key[0] == 'det_crix_w8':
                    data[key[1]] = load_w8_SVD(fh, k =key[0], smx = smx, ich = 1,channels=idx_apd)
                else:
                    data[key[1]] = load_w8_SVD(fh, k =key[0], smx = smx, ich = 1,channels=idx_fim)
            except:
                print('No SVD for key {:}'.format(key))
    
    # Load scan variables  
    try:
        scan_key = list(fh['scan'].keys())[0]
        data['step_ss'] = fh['scan']['step_value'][:smx][...]
        data['x_ss'] = fh['scan'][scan_key][:smx][...]
        data['scan_variable'] = scan_key
    except:
        print('This run is not a step scan.')

    idx = np.argsort(data['timestamp'])
    #Sort data by timestamp
    for k in data.keys():
        # Check if string
        if (isinstance(data[k], str)==False):
            data[k] = data[k][idx]
    return data

def load_epics(fh):
    '''Loads the epics archiver variables from h5 file.
    Note the shape varies
    '''
    epics_keys = [('epics_archiver', 'CRIX_VLS_CAM_MMS_PITCH.RBV', 'VLS_camera_pitch'),
                  ('epics_archiver', 'CRIX_VLS_MMS_GP.RBV', 'VLS_grating_pitch_mm'),
                  ('epics_archiver', 'CRIX_VLS_MMS_MP.RBV', 'VLS_mirror_pitch_mm'),
                  ('epics_archiver', 'LM2K2_COM_MP2_DLY1.RBV', 'ATM_stage_mm'),
                  ('epics_archiver', 'SP1K1_MONO_MMS_G_PI.RBV', 'MONO_grating_pitch'),
                  ('epics_archiver', 'SP1K1_MONO_MMS_M_PI.RBV', 'MONO_premirror_pitch'),
                  ('epics_archiver','SP1K1_MONO_CALC_ENERGY','MONO_Calc_energy')
           ]
    dat = {}
    for i, k in enumerate(epics_keys):
        try:
            dat[k[2]] = fh[k[0]][k[1]][...][:,1]
        except: print(f'Missing epics key {k[1]}')
    return dat

def load_smd_ROIS(fh):
    roi_dict = {}
    keys = [
        ('det_crix_w8','wfintegrate__wfintegrate_bkg_roi','apd_bg'),
        ('det_crix_w8','wfintegrate__wfintegrate_sig_roi','apd_sig'),
        ('det_rix_fim0','wfintegrate__wfintegrate_bkg_roi','fim0_bg'),
        ('det_rix_fim0','wfintegrate__wfintegrate_sig_roi','fim0_sig'),
        ('det_rix_fim1','wfintegrate__wfintegrate_bkg_roi','fim1_bg'),
        ('det_rix_fim1','wfintegrate__wfintegrate_sig_roi','fim1_sig')
    ]
    for k in keys:
        try:
            roi_dict[k[2]] = fh['UserDataCfg'][k[0]][k[1]][...]
        except:
            print(f'Missing key {k}')
    return roi_dict

def load_binned(runs, keys = None, sf = None):
    '''Loads all keys in binned data as numpy arrays'''
    if isinstance(runs,list)==False:
        runs = [runs]
    run = runs[0]
    sp = f'{sf}/Run{run:04d}.hdf5'
    raw = h5py.File(sp,'r')
    data = {}
    if keys is None:
        keys = list(raw.keys())
    for k in keys:
        data[k] = raw[k][...]

    for run in runs[1:]:
        sp = f'{sf}/Run{run:04d}.hdf5'
        raw = h5py.File(sp,'r')
        
        # Check that the keys are the same
        if keys is None:
            keys_tmp = list(raw.keys())
        else:
            keys_tmp = keys
        
        tst = set(keys)^set(keys_tmp)
        if len(tst)>0:
            print(f'Missing {tst} from {run}') 
        
        for k in keys_tmp:
            #data[k] = np.concatenate((data[k],raw[k][...]))
            data[k] = np.nanmean(np.stack((data[k],raw[k][...])),axis = 0)
    return data
def load_w8_SVD(fh,k ='det_rix_fim0',channels = np.arange(8,dtype = int),  smx = None, ich = 1):
    '''load svd intensity from h5 file
    k is the name of the wave 8 detector key
    channels is the w8 channels which will be loaded
    smx is the number of shots to load (default all)
    ich = 0 - norm of projected SVD coefficients
    ich = 1 - max of reconstruction'''
    if smx is None:
        smx = fh['timestamp'].shape[0]
    intensities = np.zeros((smx,len(channels)))
    for i, ch in enumerate(channels):
        ktmp = f'svdFit_ch{ch}_intensities'
        intensities[:,i] = fh[k][ktmp][:smx,ich]
    return intensities 

# FIM preprocessing for regression analysis
def preproc_fims(fim0_raw, fim1_raw=None, bg_roi = [0,50], px_roi = [50,150],subtract_bg = True):
    if fim1_raw is not None:
        fim_all_raw = np.concatenate((fim0_raw[:,:,:],fim1_raw[:,:,:]),axis = 1)
    else:
        fim_all_raw = fim0_raw[:,:,:]
    if subtract_bg:
        fim_bg_all = np.nanmean(fim_all_raw[:,:,bg_roi[0]:bg_roi[1]],axis = 2)
        fim_all_trim = -(fim_all_raw - fim_bg_all[:,:,np.newaxis])[:,:,px_roi[0]:px_roi[1]]
        fim_flat = fim_all_trim.reshape((fim_all_trim.shape[0],fim_all_trim.shape[1]*fim_all_trim.shape[2]))
    else:
        fim_flat = fim_all_raw.reshape((fim_all_raw.shape[0],fim_all_raw.shape[1]*fim_all_raw.shape[2]))
    return fim_flat

# Set FIM roi's here or when you call the function in the jupyter notebook
def sum_fims(fim_wfs,fim_roi,fim_bg_roi):
    '''Subtract background and integrate an ROI on the fims
    fim_roi [] === integration ROI
    '''    
    fim_proc =subtract_bg(fim_wfs,fim_bg_roi,invert = True)
    fim_wf_avs = np.nanmean(fim_proc,axis = 0)
    # fim = np.sum(np.abs(fim_proc[:,:,fim_roi[0]:fim_roi[1]]),axis = (1,2))

    fim = np.nansum(fim_proc[:,:,fim_roi[0]:fim_roi[1]],axis = (1,2))

    fim_sum_all = np.nansum(np.abs(fim_proc[:,:,fim_roi[0]:fim_roi[1]]),axis = 2)
    return fim, fim_wf_avs, fim_sum_all


def sum_crixs(apd_wfs,apd_roi_dict,channels):
    '''Subtract background and integrate an ROI on the apds
    '''
    apd_proc = subtract_bg(apd_wfs,apd_roi_dict['crix_w8_bg_roi'],invert = True)
    apd_wf_avs = np.nanmean(apd_proc,axis = 0)

    apd_sum_all = np.zeros((apd_wfs.shape[0], apd_wfs.shape[1]))
    for i in range(apd_wfs.shape[1]):
        roi = apd_roi_dict[f'crix_w8_roi_{i}']
        if roi is None: continue
        apd_sum_all[:,i] = np.nansum(apd_proc[:,i,roi[0]:roi[1]],axis = 1)

    apd_sum = np.nansum(np.abs(apd_sum_all[:,channels]),axis = 1)
    
    return apd_sum, apd_wf_avs, apd_sum_all
    
def curve_correction(image, fit = [ 1.29626379e-06, -1.33220754e-02,  4.70900708e+01]):
    shift = np.polyval(fit,np.arange(0,image.shape[1],1))-np.min(np.polyval(fit,np.arange(0,image.shape[1],1)))
    shift = np.int64(shift)
    image_shifted = np.zeros(image.shape)
    #print(shift)
    for i in range(0,image.shape[1]):
        image_shifted[:,i] = np.roll(image[:,i],-shift[i])
    #print(image_shifted.shape)
    return image_shifted

def process_ANDOR_Basic(andor, bg_roi_x = [0,100],bg_roi_y=[0,100],\
                        absolute_threshold = False,threshold = False,photon_count = False,\
                        threshold_min=4, threshold_max=4000,subtract_dark = False,\
                        dark_path = None,bgstr = 'bg',rotate_im = False):

    '''
    A function for processing ANDOR cameras. The detector can be 1d FVB line or 2D image
    '''
    
    if subtract_dark:
        if dark_path is None:
            dark_folder = '/sdf/home/d/dgarratt/chemRIXS/ANDOR_Backgrounds/VLS'
            #bgstr = 'bg'
            for s in andor.shape[1:]:
                bgstr = bgstr+'_'+str(s)
            dark_path = os.path.join(dark_folder,bgstr+'.npz')
        if os.path.exists(dark_path):    
            bg_dark = np.load(dark_path)['bg']
            andor = andor-bg_dark[np.newaxis,:]
        else:
            print(f'No dark at {dark_path}')
    # 1D processing
    if len(andor.shape) ==2:
        andor_nbg = subtract_bg(andor,bg_roi_x)
        andor_proc = andor_nbg.copy()
        if threshold:
            astd,amean = andor_nbg[:,bg_roi_x[0]:bg_roi_x[1]].std(),andor_nbg[:,bg_roi_x[0]:bg_roi_x[1]].mean()
            andor_proc[andor_proc>threshold_max] = 0
            if absolute_threshold:
                andor_proc[andor_proc<(threshold_min)] = 0
            else:
                andor_proc[andor_proc<(threshold_min*astd)] = 0
            if photon_count:
                andor_proc[andor_proc>threshold_min] = 1
    elif len(andor.shape)==3:
        # Shape of full image is (2048 x 512)
        #bgs = andor[:,bg_roi_y[0]:bg_roi_y[1],bg_roi_x[0]:bg_roi_x[1]].mean(axis = (1,2))
        bgs = np.nanmean(andor[:,bg_roi_y[0]:bg_roi_y[1],:],axis = 1)
        #print(andor.shape)
        andor_nbg = andor - bgs[:,np.newaxis,:]
        #bgs = np.nanmean(andor[:,bg_roi_y[0]:bg_roi_y[1],bg_roi_x[0]:bg_roi_x[1]],axis = (1,2))
        #andor_nbg = andor - bgs[:,np.newaxis,np.newaxis]
        ll = np.nanmean(andor_nbg,axis = (0,2))
        #plt.plot(ll)
        px = np.arange(512)
        fit_msk = ((px>320)*(px<512))
        ft,_ = curve_fit(poly1d,px[fit_msk],ll[fit_msk])
        slope = poly1d(np.arange(512),*ft)
        #plt.plot(slope)
        andor_nbg_nsl = andor_nbg-slope[np.newaxis,:,np.newaxis]
        #plt.plot(np.nanmean(andor_nbg_nsl,axis = (0,2)))
        andor_proc = andor_nbg_nsl.copy()
        if threshold:
            astd = andor_nbg[:,bg_roi_y[0]:bg_roi_y[1],bg_roi_x[0]:bg_roi_x[1]].std()
            amean = andor_nbg[:,bg_roi_y[0]:bg_roi_y[1],bg_roi_x[0]:bg_roi_x[1]].mean()
            andor_proc[andor_proc>threshold_max] = 0
            plt.figure()   
            plt.plot(np.nanmean(andor_proc,axis = (0,1)))
            plt.axvline(5)
            
            #plt.plot(np.nanmean(andor_proc,axis = (0,2)))
            if absolute_threshold:
                andor_proc[andor_proc<(threshold_min)] = 0
            else:
                andor_proc[andor_proc<(threshold_min*astd)] = 0
            if photon_count:
                andor_proc[andor_proc>threshold_min] = 1
        plt.figure()   
        plt.plot(np.nanmean(andor_proc,axis = (0,2)))

        if rotate_im:
            andor_proc = rotate(andor_proc[:,:,:],4.5,order=3,axes = (2,1),cval=0)
            #im_proc = im_proc[:,12:127,:]
            andor_proc = andor_proc[:,11:510,:]
    return andor_proc

def sum_ANDOR(andor_ims):
    if len(andor_ims.shape) ==2:
        return np.sum(andor_ims,axis = 1)
    elif len(andor_ims.shape) ==3:
        return np.sum(andor_ims,axis = (1,2))

def elastic_calibrate(mono,rixs_map_full,axis_limits_elastic,plot_on):
    axis_limits_elastic = axis_limits_elastic.copy()

    x_min = find_nearest(mono,axis_limits_elastic[0])
    x_max = find_nearest(mono,axis_limits_elastic[1])
    y_min = axis_limits_elastic[2]
    y_max = axis_limits_elastic[3]
    y = np.arange(0,len(rixs_map_full[0,:]))
    
    elastic_line = rixs_map_full[x_min:x_max,y_min:y_max]
    max_vals = [np.amax(elastic_line[i,:]) for i in range(0,len(elastic_line[:,0]))]
    max_vals = np.asarray(max_vals)
    max_idx = np.asarray(np.where(elastic_line==max_vals[:,None]))
    
    
    fit = np.polyfit(y[y_min:y_max][max_idx[1,:]],mono[x_min:x_max][max_idx[0,:]],1)
    calibrated_axis = np.polyval(fit,y)
    print(fit)
    if plot_on is True:
        plt.figure()
        plt.scatter(y[y_min:y_max][max_idx[1,:]],mono[x_min:x_max][max_idx[0,:]])
        plt.plot(y[y_min:y_max],calibrated_axis[y_min:y_max])
        plt.xlabel('Pixel')
        plt.ylabel('Energy')
        plt.title('Elastic Line Calibration')
        plt.show()
    return calibrated_axis,fit

def emiss2ET(rixsmap, emission, mono):
    '''
    Convert mono vs emiss RIXS map into mono vs Energy Transfer RIXS map
    '''
    
    if len(np.unique(np.round(mono,2))) == 1:
        if rixsmap.ndim == 2:
            
            CIE = np.mean(mono)
            ET_axis = np.flip(CIE-emission)
            rixsmap_ET = np.asarray([np.flip(rixsmap[i,:]) for i in range(0,len(rixsmap[:,0]))])
        if rixsmap.ndim == 1:
            CIE = np.mean(mono)
            ET_axis = np.flip(CIE-emission)
            rixsmap_ET = np.asarray(np.flip(rixsmap))
    else:
    
        ET_step = np.round((np.amax(emission) - np.amin(emission)) / len(emission), 3)
        ET_min = np.round(np.amin(mono) - np.amax(emission), 1)
        ET_max = np.round(np.amax(mono) - np.amin(emission), 1)
        
        ET_axis = np.arange(ET_min, ET_max, ET_step)
        rixsmap_ET = np.zeros((len(mono), len(ET_axis)))
        for i in np.arange(len(mono)):
            ET0 = mono[i]- emission 
            rixs0 = rixsmap[i, :]
            rixsmap_ET[i, :] = np.interp(-ET_axis, -ET0, rixs0, left=0, right=0)

    return rixsmap_ET, ET_axis
    
def calculate_transmission_error(I0,It, return_standard_deviation = False):
    '''Calculate the standard error in transmission
    Transmission calculated 'at the end'. Ie sum of It divided by sum of I0
    '''
    T = np.nansum(It,axis = 0)/np.sum(I0,axis = 0)
    bc = len(It)
    V1 = np.nansum(I0,axis = 0)
    V2 = np.nansum(np.power(I0,2),axis = 0)
    if len(It.shape)>1:
        T_ss = It/I0[:,np.newaxis]
        sigma_T = np.sqrt(np.nansum(I0[:,np.newaxis]*np.power(T_ss-T[np.newaxis,:],2),axis =0)/(V1-(V2/V1)))
        err_T = sigma_T/np.sqrt(bc)
    else:
        T_ss = It/I0
        sigma_T = np.sqrt(np.nansum(I0*np.power(T_ss-T,2))/(V1-(V2/V1)))
        err_T = sigma_T/np.sqrt(bc)
    if return_standard_deviation:
        return std_T
    else: 
        return err_T

def calculate_transmission_error_ss(It, I0, return_standard_deviation = False):
    '''Calculate the error in transmission
    Transmission calculated on a single shot basis and then averaged
    '''
    bc = len(I0)
    r = st.pearsonr(I0,It)[0]
    if return_standard_deviation:
        I0_std = np.nanstd(I0)
        It_std = np.nanstd(It)
    else:
        # Standard error in I0 and It
        I0_std = np.nanstd(I0)/np.sqrt(bc)
        It_std = np.nanstd(It)/np.sqrt(bc)
    I0_mean = np.nanmean(I0)
    It_mean = np.nanmean(It)
    T = np.nanmean(It/I0)
    cov_correction = (I0_std)*It_std*r/(I0_mean*It_mean)
    err = np.abs(T) * np.sqrt((I0_std/I0_mean)**2 + (It_std/It_mean)**2 - 2*cov_correction)
    
    return err

def error_propogation(data_array,error_array,num_runs_to_check,run_numbers,random_scans):
    if random_scans == True:
        idx_runs_to_check = random.sample(range(0,error_array.shape[0]), num_runs_to_check)
    else:
        idx_runs_to_check = range(0,num_runs_to_check)

    # print(idx_runs_to_check)
    runs_to_check = error_array[idx_runs_to_check]
    std_squared = np.power(runs_to_check,2)
    std_sum_squared = np.nansum(std_squared,0)
    std_propogated = np.sqrt(std_sum_squared)
    
    std_err_propogated = std_propogated/np.sqrt(num_runs_to_check)
    avg = np.nanmean(data_array[idx_runs_to_check],0)
    runs_used = run_numbers[idx_runs_to_check]
    return avg, std_err_propogated, runs_used

def bin_data_1d(data, x_1, edges_1,  ts=None,normalise=None,hits=False):
    centers_1 = centers(edges_1)
    if ts is None:
        dim_3 = 1
    else:
        if hits:
            dim_3 = len(ts)-1
        else:
            dim_3 = len(ts)
    binned_data = np.zeros((len(centers_1),dim_3))
    bin_counts =np.zeros(len(centers_1))
    for i1,b1 in enumerate(edges_1[:-1]):
        
        msk = (x_1>edges_1[i1])&(x_1<=edges_1[i1+1])
        if hits:
            try:
                if normalise is not None:
                    binned_data[i1,:] += np.histogram(np.concatenate((data[msk])),bins = ts,\
                                           weights = np.divide(1,np.repeat(normalise[msk],data[msk].shape[1])))[0]
                else:
                    binned_data[i1,:] += np.histogram(np.concatenate((data[msk])),bins = ts)[0]
            except:
                binned_data[i1,:] += np.zeros(len(ts)-1)
        else:
            if normalise is not None:
                binned_data[i1,:] += np.sum(data[msk]/normalise[msk,None], axis = 0)
            else:
                binned_data[i1,:] += np.sum(data[msk], axis = 0) 
        bin_counts[i1]+= data[msk].shape[0]  
    return binned_data.squeeze(), bin_counts.squeeze()