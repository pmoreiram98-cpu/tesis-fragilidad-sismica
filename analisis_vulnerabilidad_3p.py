import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import pathlib
import statsmodels.api as sm
from scipy.stats import norm
from decimal import Decimal
import seaborn as sns
from scipy import stats
from scipy.optimize import curve_fit
import math

def dfsplit(df, excval=0.05):
    '''
    df      : dataframe    -> dataframe donde se encuentran almacenadas las derivas y medidas de intensidad
    excval  : float        -> valor de excedencia que se considera colapso (se adopta por default 0.04) -> se cambia a 0.05
    '''
    ## noncollapse data
    indexnoc = df[(df['edp'] > excval)].index.tolist()
    dummydf = df.copy()
    dfnoncol = dummydf.drop(index=indexnoc)
    
    ## collapse data
    indexcol = df[(df['edp'] < excval)].index.tolist()
    dummydf = df.copy()
    dfcolls = dummydf.drop(index=indexcol)        
    return dfnoncol, dfcolls
    
def peakdrifts(file):
    try:
        global df
        df = pd.read_csv(file, engine="pyarrow", header=None, dtype=float)
        df = df.drop(df.columns[0], axis=1)
        colnames = df.columns.to_list()
        values = [max(max(df[j].to_numpy()), abs(min(df[j].to_numpy()))) for j in colnames]  
    except:
        values = [0]
    
    return max(values)

def exctractingdrifts_stko(excel_path, sheet_derivas='Derivas', sheet_ims='Intensidades', 
                          col_deriva_x='X', col_deriva_y='Y', col_im='SaT1'):
    '''
    Versión modificada para trabajar directamente con el archivo Excel
    
    excel_path: Ruta de tu archivo Excel
    sheet_derivas: Nombre de la hoja con derivas
    sheet_ims: Nombre de la hoja con intensidades
    col_deriva_x: Nombre columna deriva X
    col_deriva_y: Nombre columna deriva Y
    col_im: Nombre columna intensidad sísmica
    '''
    # Leer derivas
    df_derivas = pd.read_excel(excel_path, sheet_name=sheet_derivas)
    drift_x = df_derivas[col_deriva_x].values
    drift_y = df_derivas[col_deriva_y].values
    
    # Calcular derivas máximas (valor absoluto máximo entre X e Y para cada registro)
    drifts = [max(abs(x), abs(y)) for x, y in zip(drift_x, drift_y)]
    
    # Leer intensidades
    df_im = pd.read_excel(excel_path, sheet_name=sheet_ims)
    df_im['edp'] = drifts  # Agregar derivas como nueva columna
    
    return df_im

def linearregression(path, sa, peakdrifts, impred, flag=1):
    values = {
        'coeffa': 0.0,
        'coeffb': 0.0,
        'beta': 0.0,
        'p50': 0.0,
        'p14': 0.0,
        'p86': 0.0,
    }
    
    mydata = pd.DataFrame({'im': sa, 'dsr': peakdrifts})
    
    # Cálculos intermedios para claridad
    log_im = np.log(mydata['im'])
    log_dsr = np.log(mydata['dsr'])
    
    # Pendiente (coeffb)
    numerator = np.sum((log_im - np.mean(log_im)) * (log_dsr - np.mean(log_dsr)))
    denominator = np.sum((log_im - np.mean(log_im))**2)
    coeffb = numerator / denominator
    
    # Intercepto (coeffa)
    coeffa = np.exp(np.mean(log_dsr) - coeffb * np.mean(log_im))
    
    # Residuales y desviación
    residuals = log_dsr - np.log(coeffa * (mydata['im']**coeffb))
    betaim = np.sqrt(np.sum(residuals**2) / (len(residuals) - 2))
    
    # Valores de predicción
    values.update({
        'coeffa': coeffa,
        'coeffb': coeffb,
        'beta': betaim,
        'p50': coeffa * (impred**coeffb),
        'p14': coeffa * (impred**coeffb) * np.exp(-betaim),
        'p86': coeffa * (impred**coeffb) * np.exp(betaim)
    })

    if flag == 1:
        plt.figure(1)
        plt.style.use('seaborn-v0_8-whitegrid')
        
        # Histograma corregido:
        num_bins = int(np.ceil(1 + 3.222 * np.log10(len(residuals))))
        sns.histplot(
            residuals,
            bins=num_bins,
            kde=True,
            color='darkcyan',
            alpha=0.5,
            line_kws={'lw': 2}
        )
        
        plt.xlabel('Residuals', fontsize=13, fontweight='bold')
        plt.ylabel('Probability', fontsize=13, fontweight='bold')
        plt.savefig(path, format='eps', dpi=1200)
        plt.close()
    
    return tuple(values.values())

def logisticregression(sacloud, p50cloud, betacloud, sacollapse, vector):
    predictopm = lambda ims, coefs: 1 / (1 + np.exp(-np.dot(ims, coefs)))

    var = {'ims_collapse': 0.0,
           'im_predic': 0.0
          }

    var['ims_collapse'] = sacollapse
    var['im_predic'] = vector

    values = {'edp_log': np.array([]),
              'ims_log': np.array([]),
              'model': 0.0,
              'result': 0.0,
              'alfa01': 0.0,
              'alfa02': 0.0,
              'GRMcoef': 0.0,
              'dummyim': 0.0,
              'prob_logit': 0.0,
              'mca_50': 0.0,
              'mca_16': 0.0,
              'mca_84': 0.0,
            }

    values['edp_log'] = np.append(values['edp_log'], np.zeros(len(sacloud)))
    values['edp_log'] = np.append(values['edp_log'], np.ones(len(var['ims_collapse'])))

    values['ims_log'] = np.append(values['ims_log'], sacloud)
    values['ims_log'] = np.append(values['ims_log'], var['ims_collapse'])

    values['model'] = sm.GLM(values['edp_log'], sm.add_constant(np.log(values['ims_log'])),
                             family=sm.families.Binomial(sm.families.links.logit()))
       
    values['result'] = values['model'].fit() 
    values['alfa01'] = values['result'].params[0]
    values['alfa02'] = values['result'].params[1]

    #### predicción
    values['GRMcoef'] = np.array([values['alfa01'], values['alfa02']]) 
    values['dummyim'] = sm.add_constant(np.log(var['im_predic']))
    values['prob_logit'] = predictopm(values['dummyim'], values['GRMcoef'])
    values['mca_50'] = p50cloud * np.exp(betacloud * (norm.ppf(0.50 / (1 - values['prob_logit']))))
    values['mca_16'] = p50cloud * np.exp(betacloud * (norm.ppf(0.86 / (1 - values['prob_logit']))))
    values['mca_84'] = p50cloud * np.exp(betacloud * (norm.ppf(0.14 / (1 - values['prob_logit']))))

    return values['alfa01'], values['alfa02'], values['prob_logit'], values['mca_50'], values['mca_16'], values['mca_84']

def plotmca(ims_cloud, edp_cloud, ims_collapse, impredict, mca50, mca14, mca86, beta_, a_, b_, alfa01_, alfa02_, dummycol, path,
            xmin_=0.1, xmax_=100, ymin_=1e-3, ymax_=0.1, xlabel='AvgSa[g]', ylabel='MID'):
    # Crear nuevo rango extendido manteniendo la pendiente original
    extended_range = np.logspace(np.log10(min(impredict)), np.log10(xmax_), 200)
    
    # Calcular los nuevos valores usando los parámetros originales del modelo
    mca50_ext = a_ * (extended_range**b_)
    mca14_ext = mca50_ext * np.exp(-beta_)
    mca86_ext = mca50_ext * np.exp(beta_)
    
    dum_collapse = np.ones(len(ims_collapse)) * dummycol
    plt.figure(1)
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42
    ax = plt.axes()
    ax.minorticks_on()
    ax.set_ylim(ymin=ymin_, ymax=ymax_)
    ax.set_xlim(xmin=xmin_, xmax=xmax_)
    ax.tick_params(which='both', top='off', left='on', right='off', bottom='on')
    ax.tick_params(which='major', axis="x", direction="in", length=6, width=1, color="black")
    ax.tick_params(which='major', axis="y", direction="in", length=6, width=1, color="black")

    plt.scatter(ims_cloud, edp_cloud, c='darkcyan', alpha=0.8, s=140, label='Non-collapse data', zorder=2)
    plt.scatter(ims_collapse, dum_collapse, c='purple', alpha=0.6, s=140, label='Collapse data', zorder=2)
    plt.loglog(extended_range, mca50_ext, c="black", zorder=1, label='MCA regression')
    plt.loglog(extended_range, mca14_ext, c="black", zorder=1, linewidth=1, linestyle=(0, (1, 3)))
    plt.loglog(extended_range, mca86_ext, c="black", zorder=1, linewidth=1, linestyle=(0, (1, 3)))
    plt.grid(False)
    plt.yticks(fontname="Times New Roman", fontsize=11)
    plt.xticks(fontname="Times New Roman", fontsize=11)
    plt.text(0.12, 0.08, "".join((r'$\beta_{AvgSa|IM}$= ', f"{Decimal(str(np.round(beta_, 2))):.2E}")), fontsize=11)   
    plt.text(0.12, 0.062, "".join((r'$a$= ', f"{Decimal(str(np.round(a_, 2))):.2E}")), fontsize=11)
    plt.text(0.12, 0.05, "".join((r'$b$= ', f"{Decimal(str(np.round(b_, 2))):.2E}")), fontsize=11)
    plt.text(0.12, 0.04, "".join((r'$\alpha_1$= ', f"{Decimal(str(np.round(alfa01_, 2))):.2E}")), fontsize=11)
    plt.text(0.12, 0.03, "".join((r'$\alpha_2$= ', f"{Decimal(str(np.round(alfa02_, 2))):.2E}")), fontsize=11)
    plt.yticks(fontname="Times New Roman", fontsize=11)
    plt.xticks(fontname="Times New Roman", fontsize=11)
    plt.xlabel(xlabel, fontsize=13, fontname='Times New Roman', fontweight='bold')
    plt.ylabel(ylabel, fontsize=13, fontname='Times New Roman', fontweight='bold')
    plt.savefig(path, format='eps', dpi=1200)
    plt.show()

def fragilityfit(im, prob):
    def lognormal_fun(x, sigma, miu):
        yval = stats.norm.cdf(np.log(x), loc=np.log(miu), scale=sigma)
        return yval
    params, covs = curve_fit(lognormal_fun, im, prob, bounds=((0.25, 0), (0.5, np.inf)), method='trf')
    return params[1], params[0]

def fragilitycurves(edp, _p50, _beta, _prob, impredic):
    _betatot = np.sqrt((_beta**2) + (0.30**2))
    _zscore = (np.log(edp) - np.log(_p50)) / _betatot
    fragility = 1 - (stats.norm.cdf(_zscore))

    fragilidad_mca = (fragility * (1 - _prob)) + _prob

    funique = np.unique(fragilidad_mca, return_index=True)
    msa_dum = fragilidad_mca[funique[1]]
    im_pred = impredic[funique[1]]

    median = np.round(np.interp(0.5, msa_dum, im_pred), 3)
    disp16 = np.round(np.interp(0.16, msa_dum, im_pred), 3)
    disp84 = np.round(np.interp(0.84, msa_dum, im_pred), 3)
    betaval = np.round((np.log(disp84) - np.log(disp16)) / 2, 3)

    return median, _betatot

def fragility_comparison(edp, _p50, _beta, _prob, gamma01, gamma02, impredic, pathname, xlabel='AvSa[g]'):
    predictopm = lambda ims, gamma1, gamma2: np.exp(-gamma1 + gamma2 * np.log(ims)) / (1 + np.exp(-gamma1 + gamma2 * np.log(ims)))

    _betatot = np.sqrt((_beta**2) + (0.30**2))
    _zscore = (np.log(edp) - np.log(_p50)) / _betatot
    fragility = 1 - (stats.norm.cdf(_zscore))
    fragilidad_mca = (fragility * (1 - _prob)) + _prob
    densityfunction = (stats.norm.cdf(_zscore)) * predictopm(impredic, gamma01, gamma02)
    
    plt.figure(5)
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42
    ax = plt.axes()
    ax.set_ylim(ymin=0, ymax=1)
    ax.set_xlim(xmin=0, xmax=5)
    plt.xticks(np.arange(0, 5.5, step=0.5)) 
    ax.minorticks_on()
    ax.tick_params(which='both', top='off', left='on', right='off', bottom='on')
    ax.tick_params(which='major', axis="x", direction="in", length=6, width=1, color="black")
    ax.tick_params(which='major', axis="y", direction="in", length=6, width=1, color="black")
    plt.grid(False)
    plt.yticks(fontname="Times New Roman", fontsize=11)
    plt.xticks(fontname="Times New Roman", fontsize=11)

    plt.plot(impredic, fragility, label='Cloud data')
    plt.plot(impredic, _prob, label='Collapse data')
    plt.plot(impredic, fragilidad_mca, label='MCA')
    plt.plot(impredic, densityfunction, label='Density')
    
    plt.xlabel(xlabel, fontsize=13, fontname='Times New Roman', fontweight='bold')
    plt.ylabel('Probability of exceedance', fontsize=13, fontname='Times New Roman', fontweight='bold')
    ax.legend(loc='upper left')
    plt.savefig(pathname, format='eps', dpi=1200) 
    plt.show()

def plottingfragility(impredic, median, dispersion, path, xlabel='AvSa[g]'):
    plt.figure(2)
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42
    ax = plt.axes()
    ax.set_ylim(ymin=0, ymax=1)
    ax.set_xlim(xmin=0, xmax=5)
    plt.xticks(np.arange(0, 6, step=1)) 
    ax.minorticks_on()
    ax.tick_params(which='both', top='off', left='on', right='off', bottom='on')
    ax.tick_params(which='major', axis="x", direction="in", length=6, width=1, color="black")
    ax.tick_params(which='major', axis="y", direction="in", length=6, width=1, color="black")
    plt.grid(False)
    plt.yticks(fontname="Times New Roman", fontsize=11)
    plt.xticks(fontname="Times New Roman", fontsize=11)
    cont = 0
    nameds = 0
    for i, j in zip(median, dispersion):
        if cont == 0:
            nameds = "DS01"
        elif cont == 1:
            nameds = "DS02"
        elif cont == 2:
            nameds = "DS03"
        elif cont == 3:
            nameds = "DS04"
            
        vals = stats.norm.cdf(np.log(impredic), loc=np.log(i), scale=j)
        plt.plot(impredic, vals, linewidth=2.0, label=nameds)
        cont += 1

    plt.xlabel(xlabel, fontsize=13, fontname='Times New Roman', fontweight='bold')
    plt.ylabel('Probability of exceedance', fontsize=13, fontname='Times New Roman', fontweight='bold')
    ax.legend(loc='upper left')
    plt.savefig(path, format='eps', dpi=1200) 
    plt.show()

def vulfunction(impredic, median, dispersion, lr, path):
    def lognormal_fun(x, sigma, miu):
        yval = stats.norm.cdf(np.log(x), loc=np.log(miu), scale=sigma)
        return yval
        
    meanratio = lambda dsi1, dsi2, Lr: (dsi1 - dsi2) * Lr
    meanlist = []

    for i in range(0, len(median)):
        if i < len(median) - 1:
            dummy_mean = meanratio(stats.norm.cdf(np.log(impredic), loc=np.log(median[i]), scale=dispersion[i]),
                                  stats.norm.cdf(np.log(impredic), loc=np.log(median[i + 1]), scale=dispersion[i + 1]),
                                  lr[i])
            meanlist.append(dummy_mean)
            
        elif i == len(median) - 1:
            dummy_mean = stats.norm.cdf(np.log(impredic), loc=np.log(median[i]), scale=dispersion[i]) * lr[i]
            meanlist.append(dummy_mean)
        
    
    mean_np = np.asanyarray(meanlist)
    
    meanratio = mean_np[0] + mean_np[1] + mean_np[2] + mean_np[3]
    desvratio = np.sqrt(meanratio * (-0.7 - (2 * meanratio) + np.sqrt(6.8 * meanratio + 0.5)))
       
    params, covs = curve_fit(lognormal_fun, impredic, meanratio, bounds=((0.28, 0), (0.5, np.inf)))
    fitted = stats.norm.cdf(np.log(impredic), loc=np.log(params[1]), scale=params[0])

    plt.figure(4)
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams["font.family"] = "Times New Roman"
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42
    ax = plt.axes()
    ax.set_ylim(ymin=0, ymax=1)
    ax.set_xlim(xmin=0, xmax=5)
    plt.xticks(np.arange(0, 5.5, step=0.5)) 
    ax.minorticks_on()
    ax.tick_params(which='both', top='off', left='on', right='off', bottom='on')
    ax.tick_params(which='major', axis="x", direction="in", length=6, width=1, color="black")
    ax.tick_params(which='major', axis="y", direction="in", length=6, width=1, color="black")
    plt.grid(False)
    plt.yticks(fontname="Times New Roman", fontsize=11)
    plt.xticks(fontname="Times New Roman", fontsize=11)
    plt.xlabel('AvSa [g]', fontsize=13, fontname='Times New Roman', fontweight='bold')
    plt.ylabel('Loss ratio', fontsize=13, fontname='Times New Roman', fontweight='bold')
    plt.plot(impredic, desvratio, linewidth=2.0, color='darkcyan', label='$\sigma[LR|IM]$')
    plt.plot(impredic, fitted, linewidth=2.0, color='blueviolet', label='$E[LR|IM]$')
    plt.plot(impredic, meanratio, linewidth=2.0, color='silver')
    ax.legend(loc='upper left')
    plt.savefig(path, format='eps', dpi=1200) 
    plt.show()
    meanfv = params[1]
    dispfv = params[0]
    return meanfv, dispfv

def computemca(cloud_col, mca_col, impredic, edps, excel_path, head_tail, col_dia):
    if cloud_col == 'avsa':
        newpath = os.path.join(head_tail[0], 'vul_avgsa')
        name_x = 'AvgSa[g]'
        ff_xlabel = 'AvgSa[g]'
    else:
        newpath = os.path.join(head_tail[0], 'vul_saT1(Y)')
        name_x = 'Sa(T1)'
        ff_xlabel = 'Sa(T1)'

    if not os.path.exists(newpath):
        os.mkdir(newpath)

    ## nombres
    namemca = os.path.join(newpath, '1._mca_' + head_tail[1] + '.eps')
    nameff = os.path.join(newpath, '2._fragfun_' + head_tail[1] + '.eps')
    namefvs = os.path.join(newpath, '3._fvs_' + head_tail[1] + '.eps')
    namedb = os.path.join(newpath, '4._dbdataff_' + head_tail[1] + '.xlsx')
    nameca = os.path.join(newpath, '5._dbnoncoll_' + head_tail[1] + '.xlsx')
    namemcacoll = os.path.join(newpath, '6._dbcollcloud_' + head_tail[1] + '.xlsx')
    namebeta = os.path.join(newpath, '7._betavalues_' + head_tail[1] + '.xlsx')
    namehisto = os.path.join(newpath, '8._histo_res_' + head_tail[1] + '.eps')
    namecompare = os.path.join(newpath, '9._edp_col_' + head_tail[1] + '.eps')

    if os.path.exists(nameca) == False:
        df_full = exctractingdrifts_stko(excel_path)
        df_cloud, df_collapse = dfsplit(df_full, 0.05)
        df_cloud.to_excel(nameca, index=False)
        df_collapse.to_excel(namemcacoll, index=False)
    else:
        df_cloud = pd.read_excel(nameca)
        df_collapse = pd.read_excel(namemcacoll)

    dflist = []
    dflist.append(df_cloud)
    dflist.append(df_collapse)
    df_ful = pd.concat(dflist, axis=0)
    
    ### Nombres de salida
    
    #### Cloud analysis
    ims_cloud = df_cloud[cloud_col].to_numpy()
    edp_cloud = df_cloud['edp'].to_numpy()

    _a, _b, _beta, _p50, _p14, _p86 = linearregression(namehisto, ims_cloud, edp_cloud, impredic)

    #### Modified Cloud Analysis
    ims_collapse = df_collapse[mca_col].to_numpy()
    edp_collapse = df_collapse['edp'].to_numpy()
    _a1, _a2, _prob, _mca50, _mca14, _mca84 = logisticregression(ims_cloud, _p50, _beta, ims_collapse, impredic)

    fragility_comparison(edps[3], _p50, _beta, _prob, _a1, _a2, impredic, namecompare, name_x)

    #### Plot MCA
    plotmca(ims_cloud, edp_cloud, ims_collapse, impredic, _mca50, _mca14, _mca84, _beta, _a, _b, _a1, _a2, 0.05, namemca, xlabel=name_x)

    #### fragility analysis
    medianfc = []
    betafc = []

    mediacoll, betacoll = fragilityfit(impredic, _prob)

    for jrow in edps:
        medianf, betf = fragilitycurves(jrow, _p50, _beta, _prob, impredic)
        medianfc.append(np.round(medianf, 2))
        betafc.append(np.round(betf, 2))

    #### Plot fragility
    plottingfragility(impredic, medianfc, betafc, nameff, xlabel=ff_xlabel)

    # ### Vulnerability analysis
    lr = np.array([0.05, 0.25, 0.6, 1])
    meanfv, dispfv = vulfunction(impredic, medianfc, betafc, lr, namefvs)

    #### Adding collapse
    medianfc.append(np.round(mediacoll, 2))
    betafc.append(np.round(betacoll, 2))

    ### database fragility and vulnerability
    medianfc.append(np.round(meanfv, 2))
    betafc.append(np.round(dispfv, 2))
    namesdf = ['ds01', 'ds02', 'ds03', 'ds04', 'collapse', 'Lr']
    df = pd.DataFrame({'description': namesdf, 'theta': medianfc, 'beta': betafc})
    df.to_excel(namedb, index=False)

    #### Correlacion
    df_beta = df_cloud.iloc[:, col_dia]
    rows, columns = np.shape(df_beta)
    namebeta_dum = list(df_beta.columns)
    namebeta_ = namebeta_dum[0:-1]

    betavalues = []
    del _a, _b, _beta, _p50, _p14, _p86

    ##### vector de pseudoaceleración
    for j in namebeta_:
        ims_dummy = df_beta[j].to_numpy()
        edp_dummy = df_beta['edp'].to_numpy()
        _a, _b, _beta, _p50, _p14, _p86 = linearregression('', ims_dummy, edp_dummy, impredic, flag=2)
        betavalues.append(np.round(_beta, 2))

    tnames = ['0.10[s]', '0.20[s]', '0.30[s]', '0.45[s]', '2.00[s]', '3.00[s]', '4.00[s]', 'AvgSa']    
    betaout = pd.DataFrame({'names': tnames, 'betavalues': np.round(betavalues, 2)})
    betaout.to_excel(namebeta, index=False)

# Configuración principal
excel_path = r"C:\Users\Admin.PAÚLSEBASTIÁNMO\Desktop\PAUL\Universidad\Posgrado\TESIS DE POSGRADO\Tarea 10_Curvas de fragilidad\CON MUROS\edificio3pisos\Derivas entrepiso 3p.xlsx"
drift_collapse = 0.05  # Tu valor límite de deriva para colapso
edps = np.array([0.0022, 0.0031, 0.0069, 0.0181])  # Umbrales de daño (ajusta según necesites)
impredic = np.linspace(0.001, 5, num=3000)  # Rango de intensidades para análisis

# Columnas en tu Excel (ajusta los nombres según tus hojas)
col_deriva_x = 'X'  # Nombre columna deriva X
col_deriva_y = 'Y'  # Nombre columna deriva Y
col_im = 'SaT1'     # Nombre columna intensidad sísmica

# Ejecutar análisis
df_full = exctractingdrifts_stko(excel_path, col_deriva_x=col_deriva_x, 
                                col_deriva_y=col_deriva_y, col_im=col_im)
df_cloud, df_collapse = dfsplit(df_full, excval=drift_collapse)

# Configuración para computemca (ajusta según necesites)
cloud_col = 'SaT1'  # Columna con intensidades para análisis cloud
mca_col = 'SaT1'    # Columna con intensidades para análisis MCA
head_tail = os.path.split(excel_path)
col_dia = [0, 1, 2]  # Índices de columnas para análisis de correlación (ajusta)

# Ejecutar análisis completo
computemca(cloud_col, mca_col, impredic, edps, excel_path, head_tail, col_dia)

print("Análisis completado exitosamente!")