'''Author: dgarratt'''
import numpy as np
import scipy.stats as st
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
cmap = plt.cm.get_cmap('terrain').reversed()

def centers(x): return (x[:-1]+x[1:])/2

def correlate_waveform(waveforms, I):
    '''Pixel by pixel correlation of waveforms with I
    waveforms has shape [nshots, pixels]
    I has shape [nshots]
    '''
    return np.apply_along_axis(st.pearsonr,0,waveforms,I)[0]


def autocorrelate(x):
    '''' Calculate the autocorrelation of x. autocorrelation will be the same length as x'''
    result = np.correlate(x, x, mode='full')
    return result[result.size // 2:]

def autocorrelate_full(x):
    ''' Calculate the autocorrelation of x. autocorrelation will be twice the length as x'''
    result = np.correlate(x, x, mode='full')
    return result

def autocorrelate_norm(x):
    '''' Calculate the autocorrelation of x. autocorrelation will be the same length as x'''
    result = np.correlate(x, x, mode='full')/np.nansum(np.power(x,2))
    return result[result.size // 2:]

def autocorrelate_full_norm(x):
    ''' Calculate the autocorrelation of x. autocorrelation will be twice the length as x'''
    result = np.correlate(x, x, mode='full')/np.nansum(np.power(x,2))
    return result

def cov_to_corrcoeff(cov):
    # goes from covariance matrix to correleation coefficient matrix
    corr = np.zeros(cov.shape)
    for i, row in enumerate(cov):
        for j, col in enumerate(row):
            corr[i,j] = cov[i,j]/np.sqrt(cov[i,i]*cov[j,j])
    return corr

def covariance(x,y):
    '''Compute the covariance of x and y
    x and y must have the same length of axis 0, corresponding to number of samples
    '''
    if x.shape[0]!= y.shape[0]:
        raise('x and y must have the same number of data points')
    N = x.shape[0]
    #print(N)
    X_sum = np.zeros((1,x.shape[1]))
    Y_sum = np.zeros((1,y.shape[1]))
    YX_sum = np.zeros((y.shape[1],x.shape[1]))
    for ii in range(N):
        X = np.array([x[ii,:]])
        Y = np.array([y[ii,:]])
        YT = np.transpose(Y)
        YX = np.matmul(YT,X)
        #print(YX.shape)
        X_sum = X_sum + X
        Y_sum = Y_sum + Y
        YX_sum = YX_sum + YX
    #print(Y_sum.shape,X_sum.shape)
    Y_sum_X_sum = np.matmul(np.transpose(Y_sum),X_sum)
    #print(N, YX_sum/N, Y_sum_X_sum/(N**2))
    cov = (YX_sum/N) - (Y_sum_X_sum/(np.power(N,2)))
    return cov

def partial_covariance(x,y, II):
    '''Compute the partial covariance of x and y with respect to II
    x and y (and II) must have the same length of axis 0, corresponding to number of samples
    '''
    if x.shape[0]!= y.shape[0]:
        raise('x and y must have the same number of data points')
    N = x.shape[0]
    X_sum = np.zeros((1,x.shape[1]))
    Y_sum = np.zeros((1,y.shape[1]))
    YX_sum = np.zeros((y.shape[1],x.shape[1]))
    
    IX_sum = np.zeros((1,x.shape[1]))
    IY_sum = np.zeros((1,y.shape[1]))
    I_sum = 0
    Isq_sum = 0

    for i in np.arange(N):
        X = np.array([x[i,:]])
        Y = np.array([y[i,:]])
        YT = np.transpose(Y)
        YX = np.matmul(YT,X)
        IX = np.array([II[i]*x[i,:]])
        IY = np.array([II[i]*y[i,:]])
    
        X_sum += X
        Y_sum += Y
        YX_sum += YX
        IX_sum+=IX
        IY_sum+=IY
        I_sum+=II[i]
        Isq_sum+=II[i]**2

    Y_sum_X_sum = np.matmul(np.transpose(Y_sum),X_sum)
    covariance = (YX_sum/N) - (Y_sum_X_sum/(N**2))
    
    I_sum_X_sum = np.array(I_sum*X_sum)
    Y_sum_I_sum = np.array(np.transpose(Y_sum)*I_sum)
    YI_cov = (np.transpose(IY_sum)/N) - (Y_sum_I_sum/(N**2))
    IX_cov = (IX_sum/N) - (I_sum_X_sum/(N**2))
    varII = (Isq_sum/N) - ((I_sum**2)/(N**2))
    pcov_correction = (YI_cov*IX_cov)/varII
    pcov = covariance - pcov_correction
    return pcov


def bin_pcov(x,y,norm,x_bin,x_bins):
    '''
    Bin partial covariance on x_bin with bins x_bins
    '''
    x_bin_centers = centers(x_bins)
    pcov_binned = np.zeros((len(x_bin_centers),y.shape[1],x.shape[1]))
    bin_count = np.zeros(len(x_bin_centers))
    for i, b in enumerate(x_bins[0:-1]):
        m_tmp = (x_bin>x_bins[i])*(x_bin<x_bins[i+1])
        bin_count[i] = len(m_tmp[m_tmp==True])
        if bin_count[i]>1:
            pcov_binned[i,:,:] = partial_covariance(x[m_tmp,:],y[m_tmp,:],norm[m_tmp])
        else:
            pcov_binned[i,:,:] = np.empty((y.shape[1],x.shape[1])).fill(np.nan)
    return pcov_binned, bin_count

def bin_pcov_2d(x,y,norm,x_bin,x_bins,y_bin,y_bins):
    x_bin_centers = centers(x_bins)
    y_bin_centers = centers(y_bins)
    
    pcov_binned = np.zeros((len(x_bin_centers),len(y_bin_centers),y.shape[1],x.shape[1]))
    bin_count = np.zeros((len(x_bin_centers),len(y_bin_centers)))
    
    for ix, b in enumerate(x_bins[0:-1]):
        m_x = (x_bin>x_bins[ix])*(x_bin<x_bins[ix+1])
        for iy, by in enumerate(y_bins[0:-1]):
            m_y = (y_bin>y_bins[iy])*(y_bin<y_bins[iy+1])
            m_tmp = m_x&m_y
            bin_count[ix,iy] = len(m_tmp[m_tmp==True])
            if bin_count[ix,iy]>1:
                pcov_binned[ix,iy,:,:] = partial_covariance(x[m_tmp,:],y[m_tmp,:],norm[m_tmp])
            else:
                pcov_binned[ix,iy,:,:] = np.empty((y.shape[1],x.shape[1])).fill(np.nan)
    return pcov_binned, bin_count

def bin_cov(x,y,x_bin,x_bins):
    '''
    Bin covariance on x_bin with bins x_bins
    '''
    x_bin_centers = centers(x_bins)
    cov_binned = np.zeros((len(x_bin_centers),y.shape[1],x.shape[1]))
    bin_count = np.zeros(len(x_bin_centers))
    for i, b in enumerate(x_bins[0:-1]):
        m_tmp = (x_bin>x_bins[i])*(x_bin<x_bins[i+1])
        bin_count[i] = len(m_tmp[m_tmp==True])
        if bin_count[i]>1:
            cov_binned[i,:,:] = covariance(x[m_tmp,:],y[m_tmp,:])
        else:
            cov_binned[i,:,:] = np.empty((y.shape[1],x.shape[1])).fill(np.nan)
        
    return cov_binned, bin_count

def bin_cov_2d(x,y,x_bin,x_bins,y_bin,y_bins):
    x_bin_centers = centers(x_bins)
    y_bin_centers = centers(y_bins)
    
    cov_binned = np.zeros((len(x_bin_centers),len(y_bin_centers),y.shape[1],x.shape[1]))
    bin_count = np.zeros((len(x_bin_centers),len(y_bin_centers)))
    
    for ix, b in enumerate(x_bins[0:-1]):
        m_x = (x_bin>x_bins[ix])*(x_bin<x_bins[ix+1])
        for iy, by in enumerate(y_bins[0:-1]):
            m_y = (y_bin>y_bins[iy])*(y_bin<y_bins[iy+1])
            m_tmp = m_x&m_y
            bin_count[ix,iy] = len(m_tmp[m_tmp==True])
            if bin_count[ix,iy]>1:
                cov_binned[ix,iy,:,:] = covariance(x[m_tmp,:],y[m_tmp,:])
            else:
                bin_count[ix,iy] = np.empty((y.shape[1],x.shape[1])).fill(np.nan)
    return cov_binned, bin_count

'''
def covariance(data):
    #### data[i,:] == spectrum i 
    N = data.shape[0]
    print(N)
    X_sum = np.zeros((1,data.shape[1]))
    YX_sum = np.zeros((data.shape[1],data.shape[1]))
    for ii in range(N):
        X = np.array([data[ii,:]])
        Y = np.transpose(X)
        YX = np.matmul(Y,X)
        X_sum = X_sum + X
        YX_sum = YX_sum + YX
        
    Y_sum = np.transpose(X_sum)
    Y_sum_X_sum = np.matmul(Y_sum,X_sum)
    #print(N, YX_sum/N, Y_sum_X_sum/(N**2))
    cov = (YX_sum/N) - (Y_sum_X_sum/(np.power(N,2)))
    return cov

def partial_covariance(data, II):
    N = data.shape[0]
    X_sum = np.zeros((1,data.shape[1]))
    YX_sum = np.zeros((data.shape[1],data.shape[1]))
    IX_sum = np.zeros((1,data.shape[1]))
    I_sum = 0
    Isq_sum = 0

    for i in np.arange(N):
        X = np.array([data[i,:]])
        Y = np.transpose(X)
        YX = np.matmul(Y,X)
        IX = np.array([II[i]*data[i,:]])
    
        X_sum += X
        YX_sum += YX
        IX_sum+=IX
        I_sum+=II[i]
        Isq_sum+=II[i]**2

    Y_sum = np.transpose(X_sum)
    Y_sum_X_sum = np.matmul(Y_sum,X_sum)
    covariance = (YX_sum/N) - (Y_sum_X_sum/(N**2))

    YI_sum = np.transpose(IX_sum)
    I_sum_X_sum = np.array(I_sum*X_sum)
    Y_sum_I_sum = np.array(Y_sum*I_sum)
    YI_cov = (YI_sum/N) - (Y_sum_I_sum/(N**2))
    IX_cov = (IX_sum/N) - (I_sum_X_sum/(N**2))
    varII = (Isq_sum/N) - ((I_sum**2)/(N**2))
    pcov_correction = (YI_cov*IX_cov)/varII
    pcov = covariance - pcov_correction
    return pcov
'''