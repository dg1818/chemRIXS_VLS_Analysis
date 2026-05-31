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

def decomp_reconstruction(waves,vecs,neigs):
    """
    Return the SVD amplitudes
    """
    mags = []
    chisq = []
    my_patterns = []
    weights = []
    recs = []
    for i in range(waves.shape[0]):
        wave = waves[i]
        pseudo_inv = np.linalg.inv(np.dot(vecs[:neigs,:],vecs[:neigs,:].transpose()))
        my_weight = np.real(np.dot(wave,vecs[:neigs,:].transpose()))
        weight = np.dot(pseudo_inv,my_weight.transpose()).transpose()
        weights.append(weight)
        mag = np.array(np.sum(weight[j]**2 for j in range(neigs)))**0.5
        reconstructed = np.sum(weight[j]*np.array(vecs)[j] for j in range(neigs))
        recs.append(reconstructed)
        mags.append(mag)
        my_patterns.append(reconstructed)
    return np.array(mags),my_patterns

def process_FIM_SVD(fims, neig,nevents = 2000,test_decomp = False):
    if len(fims.shape)>2:
        # fims is multiple channels
        mags = np.zeros((fims.shape[0],fims.shape[1]))
        for i in range(fims.shape[1]):
            vv,ss = decomp_(fims[:,i,:],nevents)  
            if test_decomp:
                decomp_test(vv,ss,10)
            mm_tmp,patterns = decomp_reconstruction(fims[:,i,:],vv,neig)
            mags[:,i]=mm_tmp          
    else:
        # This is for a multiple single FIM waveform 
        vv,ss = decomp_(fims[:,i,:],nevents) 
        mags,patterns = decomp_reconstruction(fims[:,i,:],vv,neig)
    return mags

def fim_recon(wfs, vecs,neig,return_recon = False):
    '''Reconstruct single set of FIM traces'''
    ms = np.zeros(wfs.shape[0])
    if return_recon:
        rs =  np.zeros(wfs.shape) 
    for iii, wf in enumerate(wfs):
        m,r = SVD_recon(wf,vecs[iii],neig)
        ms[iii] = m
        if return_recon:
            rs[iii]=r
    if return_recon:
        return np.nanmean(ms), rs
    else:
        return np.nanmean(ms)

def SVD_recon(wave, vecs,neigs):
    '''Reconstruct single waveform'''
    pseudo_inv = np.linalg.inv(np.dot(vecs[:neigs,:],vecs[:neigs,:].transpose()))
    my_weight = np.real(np.dot(wave,vecs[:neigs,:].transpose()))
    weight = np.dot(pseudo_inv,my_weight.transpose()).transpose()
    mag = np.array(np.sum(weight[j]**2 for j in range(neigs)))**0.5
#         print(mag)
    reconstructed = np.sum(weight[j]*np.array(vecs)[j] for j in range(neigs))
    return mag, reconstructed

# LS Waveform SVD functions 
def decomp_(waves,nevts):    
    # randomly pick up nevts events
    if nevts<waves.shape[0]:
        idx = np.array(random.sample(range(0,waves.shape[0]),nevts))
        # print(idx)
    else:
        idx = np.arange(waves.shape[0])
    start,end = (0,waves.shape[1])  #which section of waveform to use for svd.  use to select out saturation region

    #instead manually calculate svd by using the smaller lh sv.
    s,u = np.linalg.eigh(np.dot(waves[idx,start:end],waves[idx,start:end].transpose()))
    v = np.dot(np.linalg.pinv(u),waves[idx,start:end])

 # get the real component of the eigenvector
    temp = np.array([i/np.dot(i,i)**0.5 for i in v[:]])#normalizing
    v = np.real(temp)
    #print(s.shape,v.shape, np.flipud(s).shape, np.flipud(v).shape)
    return np.flipud(v)[:1000],np.flipud(s)[:1000]

def decomp_1d(vec_dark,val_dark,wfs,ROI_svd,neigs = 2):  # this function does pixel-resolved singular value decomposition
    # ROI SVD 
    #print(val_dark[:neigs].sum()/val_dark.sum())
    target_1d = wfs
    bg_mask = (wfs[0]*0+1).astype(bool)
    bg_mask[ROI_svd[0]:ROI_svd[1]]=False 
    signal_1d = target_1d/np.dot(np.dot(target_1d[:,bg_mask],np.linalg.pinv(vec_dark[:neigs][:,bg_mask])),vec_dark[:neigs])

    return signal_1d[:,ROI_svd[0]:ROI_svd[1]]

def decomp_0d(vec_dark,val_dark,wf,ROI_svd,neigs = 2):  # this function does pixel-resolved singular value decomposition
    # ROI SVD for a single trace 
    target_1d = wf
    bg_mask = (wf*0+1).astype(bool)
    bg_mask[ROI_svd[0]:ROI_svd[1]]=False 
    bg = np.dot(np.dot(target_1d[bg_mask],np.linalg.pinv(vec_dark[:neigs][:,bg_mask])),vec_dark[:neigs])
    signal_1d = target_1d/bg
    return signal_1d[ROI_svd[0]:ROI_svd[1]], bg

def decomp_test(vecs,vals,nplots):
    print('Orthogonality test')
    print('Self:',np.dot(vecs[0,:],vecs[0,:]),np.dot(vecs[1,:],vecs[1,:]),np.dot(vecs[2,:],vecs[2,:]))
    print('Cross:',np.dot(vecs[0,:],vecs[1,:]),np.dot(vecs[1,:],vecs[2,:]),np.dot(vecs[2,:],vecs[10,:]))
    print('Visualizing the eigenvectors...')
    for i in range(nplots):
        f,(ax1,ax2)=plt.subplots(1,2,figsize=(10,3))
        plt.subplot(121)
        plt.minorticks_on()
#         grid(which = 'major', color = 'k',ls = '-')
#         grid(which = 'minor', color = 'grey', ls = '-')
        plt.title('The {:2d}th mode'.format(i),fontsize=16)
        plt.tick_params(axis='both', which='major', labelsize=16)
        plt.plot(vecs[i])
        plt.xlabel('Time',fontsize=16)
        plt.ylabel('Intensity',fontsize=16)
    
        plt.subplot(122)
        plt.subplots_adjust(wspace=0.2)
        my_edf = np.cumsum(np.argsort(vecs[i]*1.0))
        my_edf=my_edf*1.0/np.max(my_edf)
        plt.plot(np.sort(vecs[i]),my_edf)
        plt.ylim(-0.1,1.1)
        my_mean = vecs[i].mean()
        my_std = vecs[i].std()
        x = np.arange(np.min(vecs[i]),np.max(vecs[i]),(np.max(vecs[i])-np.min(vecs[i]))/len(vecs[i]))
        y = np.cumsum(np.exp(-(((x-my_mean)/(2**0.5*my_std))**2)))
        y = y / np.max(y)
        plt.plot(x,y)
        plt.minorticks_on()
#         grid(which = 'major', color = 'k',ls = '-')
#         grid(which = 'minor', color = 'grey', ls = '-')
        plt.title('Kolmogorov Smirnov test',fontsize=16)
        plt.tick_params(axis='both', which='major', labelsize=16)    
        plt.xlabel('Time',fontsize=16)
        plt.ylabel('Intensity',fontsize=16)   
        plt.show()
    val_ratio = []
    for i in range(vals.shape[0]):
        val_ratio.append(np.sum(vals[:i+1])*1.0/np.sum(vals))
    plt.plot(val_ratio,'o-')
    plt.minorticks_on()
#     grid(which = 'major', color = 'k',ls = '-')
#     grid(which = 'minor', color = 'grey', ls = '-')
    plt.title('Eigen values',fontsize=16)
    plt.tick_params(axis='both', which='major', labelsize=16)    
    plt.xlabel('PC index',fontsize=16)
    plt.ylabel('Weight',fontsize=16) 
    plt.xlim([0,nplots+1])
    plt.show()