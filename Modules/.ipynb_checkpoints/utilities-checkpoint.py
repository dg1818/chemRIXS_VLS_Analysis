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
# Non specific utilities functions

# Calibration at O K edge 
def eV2nm(eV):
    return 1239.84/eV
def nm2eV(nm):
    return 1239.84/nm
    
def gauss(x, *p):
    '''A, mu, sigma, offset = p'''
    A, mu, sigma, offset = p
    return offset + (A*np.exp(-(((x-mu)**2)/(2*(sigma**2)))))
def subtract_bg_2D(ims, bg_roi):
    bg = ims[:,bg_roi[0][0]:bg_roi[0][1],bg_roi[1][0]:bg_roi[1][1]].mean(axis = (-2,-1))
    ims_nbg = ims - bg[...,np.newaxis,np.newaxis]
    return ims_nbg


def subtract_bg(wf,bg_roi=[0,50],invert = False):
    bg = np.mean(wf[...,bg_roi[0]:bg_roi[1]],axis= -1)
    shape = wf.shape
    if invert:
        wf_nbg = -(wf - bg[...,np.newaxis])
    else:
        wf_nbg = wf - bg[...,np.newaxis]
    return wf_nbg

def match_timestamps_nosort(ts,ts_target):
    """Returns new indexes for ts which match them to the target timestamps
    To match arrays use ts[idx], ts_target[idx_target]
    """
    tmp, idx, idx_target = np.intersect1d(ts,ts_target,return_indices=True)
    
    return idx, idx_target

def match_timestamps(ts1,ts2):
    """returns indicies for arrays ts1 and ts2 which will match postitions of the values"""
    idx_1 = np.argsort(ts1,None)
    idx_2 = np.argsort(ts2,None)

    if len(ts1)>len(ts2):
        idx = np.searchsorted(ts1[idx_1],ts2[idx_2])
        idx_1 = idx_1[idx]
    elif len(ts1)<len(ts2):
        idx = np.searchsorted(ts2[idx_2],ts1[idx_1])
        idx_2 = idx_2[idx]
    return idx_1, idx_2

# Helper functions
def correlation_plot(x,y,bins = (100,100),labels = ('x','y'),lims = None,fit = True,return_figure = False,new_figure = True,title = ''):
    '''Function to plot a 2d histogram of x and y and display correlation coefficeint or a linear fit to the data'''
    if return_figure:
        fig = plt.figure()
        plt.hist2d(x,y,bins = bins,cmap = cmap)
        rho = st.pearsonr(x,y)[0]
        if fit:
            coeff, var = curve_fit(poly1d,x,y,[0,1])
            x_plot = np.linspace(np.min(x),np.max(x),101)
            ft_plot = poly1d(x_plot, *coeff)
            ft = poly1d(x, *coeff)
            residuals = y - ft
            sigma = np.nanstd(residuals)
            sigma_norm = sigma/np.nanmean(y)
            plt.plot(x_plot,ft_plot,color = 'k',label = ' {:.2f} x + {:.2f} \n r = {:.4f}, std = {:.4f} %'.format(coeff[0],coeff[1],rho,sigma_norm*100))
            plt.legend()
            plt.title(title)
        else:
            plt.title('r = {:.4f}'.format(rho))
        
        if lims is not None:
            plt.xlim(lims[0][0],lims[0][1])
            plt.ylim(lims[1][0],lims[1][1])
        plt.xlabel(labels[0])
        plt.ylabel(labels[1])
        plt.colorbar()
        return fig
    else:
        if new_figure:
            plt.figure()
        plt.hist2d(x,y,bins = bins,cmap = cmap)
        rho = st.pearsonr(x,y)[0]
        if fit:
            coeff, var = curve_fit(poly1d,x,y,[0,1])
            x_plot = np.linspace(np.min(x),np.max(x),101)
            ft_plot = poly1d(x_plot, *coeff)
            ft = poly1d(x, *coeff)
            residuals = y - ft
            sigma = np.nanstd(residuals)
            sigma_norm = sigma/np.nanmean(y)
            plt.plot(x_plot,ft_plot,color = 'k',label = ' {:.2f} x + {:.2f} \n r = {:.4f}, std = {:.4f} %'.format(coeff[0],coeff[1],rho,sigma_norm*100))
            plt.legend()
            plt.title(title)
        else:
            plt.title('r = {:.4f}'.format(rho))
        
        if lims is not None:
            plt.xlim(lims[0][0],lims[0][1])
            plt.ylim(lims[1][0],lims[1][1])
        plt.xlabel(labels[0])
        plt.ylabel(labels[1])
        plt.colorbar()
        
def plot_tt(edges, amps, fwhms, b = 50, title = ''):
    fig = plt.figure(figsize = (10,10))
    fig.suptitle(title)
    plt.subplot(221)
    plt.hist2d(edges,amps,bins = b,cmap = cmap)
    plt.xlabel('Edge position (px)')
    plt.ylabel('Edge Amplitude')
    plt.subplot(222)
    plt.hist2d(edges,fwhms,bins = b,cmap = cmap)
    plt.xlabel('Edge position (px)')
    plt.ylabel('Edge Width')
    plt.subplot(223)
    plt.plot(edges,'.',lw = 0,ms =1)
    plt.xlabel('Shot')
    plt.ylabel('Edge position (px)')
    plt.subplot(224)
    plt.hist2d(amps,fwhms,bins = b,cmap = cmap)
    plt.xlabel('Edge Amplitude')
    plt.ylabel('Edge Width')
    plt.tight_layout()
    plt.show()
    
def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx

def make_msk(x,roi):
    '''return a msk on x, x>roi[0]&x<roi[1]''' 
    return (x>roi[0])&(x<roi[1])

def integer_msk(array): 
    '''Returns boolean array which is try where integer'''
    return ((np.floor_divide(array,1)-array))==0

def poly1d_zero(x, a):
    return a*x

def poly1d(x, a, b):
    return a*x + b

def scan_bins(x,nearest = 0.1, plot = False):
    # doesn't work with dask
    x_unique = np.unique(myround(x,nearest))
    x_unique = x_unique[np.isfinite(x_unique)]
    
    dx = x_unique[1]-x_unique[0]
    x_bins = np.arange((x_unique[0]-(dx/2)),(x_unique[-1]+(1*dx/2)),dx)
    if plot:
        plt.hist(x, bins = 100)
        for b in x_bins:
            plt.axvline(b,color = 'r')
    return x_bins

def myround(x, base=5):
    return base * np.round(x/base)

def centers(x): return (x[:-1]+x[1:])/2

def calculate_transmission_error(It, I0, return_standard_deviation = False):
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
        err_T = sigma_T/np.sqrt(bc[:,np.newaxis])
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

def erfun(x, mFL, a, b,c):
    return mFL*erf((x-a)/(b/np.sqrt(2)))+c