import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution
from scipy.interpolate import PchipInterpolator
from scipy.linalg import cholesky, solve_triangular
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_percentage_error
import warnings
import os
import pandas as pd
warnings.filterwarnings('ignore')

raw_data = {
    "0%":   {"Al": 0, "Cr": 18.16, "Fe": 65.27, "Ni": 11.35, "Mn": 1.45, "Mo": 2.02, "Si": 1.48,
             "Yield": [379, 326, 356], "Tensile": [660, 659, 658], "Elongation": [45.5, 52, 50.9]},
    "10%":  {"Al": 1.7825, "Cr": 18.044, "Fe": 62.00, "Ni": 13.47, "Mn": 1.305, "Mo": 1.818, "Si": 1.332,
             "Yield": [310, 312, 349], "Tensile": [596, 605, 603], "Elongation": [34.5, 37.3, 45.5]},
    "20%":  {"Al": 3.565, "Cr": 17.928, "Fe": 58.73, "Ni": 15.60, "Mn": 1.16, "Mo": 1.616, "Si": 1.184,
             "Yield": [255, 290, 279], "Tensile": [555, 543, 535], "Elongation": [37, 34.5, 35]},
    "30%":  {"Al": 5.3475, "Cr": 17.812, "Fe": 55.47, "Ni": 17.72, "Mn": 1.015, "Mo": 1.414, "Si": 1.036,
             "Yield": [319, 277, 279], "Tensile": [600, 594, 614], "Elongation": [45.9, 51.3, 48.5]},
    "40%":  {"Al": 7.13, "Cr": 17.696, "Fe": 52.20, "Ni": 19.85, "Mn": 0.87, "Mo": 1.212, "Si": 0.888,
             "Yield": [325, 346, 341], "Tensile": [697, 699, 702], "Elongation": [55.5, 53.5, 53]},
    "50%":  {"Al": 8.9125, "Cr": 17.58, "Fe": 48.93, "Ni": 21.97, "Mn": 0.725, "Mo": 1.01, "Si": 0.74,
             "Yield": [408, 392, 369], "Tensile": [769, 769, 734], "Elongation": [34, 37.5, 40]},
    "60%":  {"Al": 10.695, "Cr": 17.464, "Fe": 45.66, "Ni": 24.09, "Mn": 0.58, "Mo": 0.808, "Si": 0.592,
             "Yield": [511, 459, 447], "Tensile": [892, 889, 875], "Elongation": [35, 32.5, 31]},
    "65%":  {"Al": 11.586, "Cr": 17.406, "Fe": 44.03, "Ni": 25.15, "Mn": 0.5075, "Mo": 0.707, "Si": 0.518,
             "Yield": [585, 593, 604], "Tensile": [955, 901, 977], "Elongation": [24.5, 23.5, 19]},
    "68%":  {"Al": 12.121, "Cr": 17.371, "Fe": 43.05, "Ni": 25.79, "Mn": 0.464, "Mo": 0.646, "Si": 0.474,
             "Yield": [724, 753, 774], "Tensile": [1065, 1016, 1082], "Elongation": [22, 12.5, 14]},
    "70%":  {"Al": 12.4775, "Cr": 17.348, "Fe": 42.39, "Ni": 26.22, "Mn": 0.435, "Mo": 0.606, "Si": 0.444,
             "Yield": [881, 799, 801], "Tensile": [1117, 1151, 1138], "Elongation": [6.5, 12, 11.5]},
    "80%":  {"Al": 14.26, "Cr": 17.232, "Fe": 39.12, "Ni": 28.34, "Mn": 0.29, "Mo": 0.404, "Si": 0.296,
             "Yield": [967, 796, 785], "Tensile": [1219, 1182, 1154], "Elongation": [8, 6.6, 6.5]},
    "90%":  {"Al": 16.0425, "Cr": 17.116, "Fe": 35.86, "Ni": 30.46, "Mn": 0.145, "Mo": 0.202, "Si": 0.148,
             "Yield": [753, 813.7, 698], "Tensile": [1035, 976, 1055], "Elongation": [6, 3.6, 6]},
    "100%": {"Al": 17.825, "Cr": 17, "Fe": 32.59, "Ni": 32.59, "Mn": 0, "Mo": 0, "Si": 0,
             "Yield": [744, 703, 689], "Tensile": [973, 847, 957], "Elongation": [2.4, 1.6, 2.7]},
}

B2_r_exp = {0: 0, 40: 21.3, 80: 47.32, 100: 51.71}
grain_size_exp = {0: 23.46, 20: 20.10, 40: 42.41, 60: 10.57, 80: 33.80, 100: 84.40}
f_B2_in_BCC_exp = {0: 0, 40: 0.185, 80: 0.50, 100: 0.593}
sigma_ss_exp = {0: 0, 10: 1.45, 20: 2.25, 30: 8.30, 40: 2.42, 50: 6.98, 
                60: 2.32, 70: 8.68, 80: 13.26, 90: 12.26, 100: 8.19}

VEC_dict = {"Al": 3, "Cr": 6, "Fe": 8, "Ni": 10, "Mn": 7, "Mo": 6, "Si": 4}
elements = ["Al", "Cr", "Fe", "Ni", "Mn", "Mo", "Si"]

percents, compositions, Y_mean, Y_std = [], [], [], []
for name, d in raw_data.items():
    p = int(name.replace("%", ""))
    percents.append(p)
    compositions.append([d[el] for el in elements])
    Y_mean.append([np.mean(d["Yield"]), np.mean(d["Tensile"]), np.mean(d["Elongation"])])
    Y_std.append([np.std(d["Yield"], ddof=1), np.std(d["Tensile"], ddof=1), np.std(d["Elongation"], ddof=1)])

sort_idx = np.argsort(percents)
percents = np.array(percents)[sort_idx]
compositions = np.array(compositions)[sort_idx]
Y_mean = np.array(Y_mean)[sort_idx]
Y_std = np.array(Y_std)[sort_idx]

train_mask = np.isin(percents, [0, 20, 40, 50, 60, 70, 80, 100])
test_mask = np.isin(percents, [10, 30, 65, 68, 90])


class SolidSolutionModel:
    def __init__(self):
        x_data = np.array(sorted(sigma_ss_exp.keys())) / 100.0
        y_data = np.array([sigma_ss_exp[k] for k in sorted(sigma_ss_exp.keys())])
        self.interpolator = PchipInterpolator(x_data, y_data)
    
    def get_sigma_SS(self, percent):
        x = np.clip(percent / 100.0, 0, 1)
        return max(float(self.interpolator(x)), 0.0)


class B2Model:
    def __init__(self):
        self.r_max, self.b_r, self.c_r = 40.83, 7.506, 6.2
        self.r_offset = self.r_max * np.exp(-self.b_r)
        self.f_max_f, self.b_f, self.c_f = 0.5631, 30.0, 7.5909
        self.f_offset = self.f_max_f * np.exp(-self.b_f)
        self.r_inflection = np.log(self.b_r) / self.c_r
        self.f_inflection = np.log(self.b_f) / self.c_f
    
    def get_r_bar(self, x):
        if x < 0.001:
            return 0.0
        return max(self.r_max * np.exp(-self.b_r * np.exp(-self.c_r * x)) - self.r_offset, 0.0)
    
    def get_r(self, x):
        r_bar = self.get_r_bar(x)
        return r_bar / np.sqrt(2/3) if r_bar > 0 else 0
    
    def get_f_B2(self, x):
        if x < 0.001:
            return 0.0
        return max(self.f_max_f * np.exp(-self.b_f * np.exp(-self.c_f * x)) - self.f_offset, 0.0)


class MicrostructureModel:
    def __init__(self):
        self.VEC_crit = 7.515
        self.k = 21.1        
        gs_pcts = np.array(sorted(grain_size_exp.keys()))
        gs_vals = np.array([grain_size_exp[p] for p in gs_pcts])
        self.grain_pchip = PchipInterpolator(gs_pcts / 100.0, gs_vals)
        self.d_316L = grain_size_exp[0]
        
        self.B2 = B2Model()
        self.SS = SolidSolutionModel()
    
    def compute_VEC(self, comp):
        total = np.sum(comp)
        if total <= 0:
            return 8.0
        return sum(comp[i]/total * VEC_dict[elements[i]] for i in range(len(elements)))
    
    def compute_f_BCC_B2(self, VEC):
        return 1 / (1 + np.exp(self.k * (VEC - self.VEC_crit)))
    
    def compute_grain_size(self, percent):
        x = percent / 100.0
        if x <= 0.20:
            d = np.interp(x, [0, 0.20], [grain_size_exp[0], grain_size_exp[20]])
        else:
            d = float(self.grain_pchip(x))
        return max(d, 5.0)
    
    def compute_all(self, comp, percent):
        x = percent / 100.0
        VEC = self.compute_VEC(comp)
        f_BCC_B2 = self.compute_f_BCC_B2(VEC)
        d_x = self.compute_grain_size(percent)
        r_bar = self.B2.get_r_bar(x)
        r = self.B2.get_r(x)
        f_B2 = self.B2.get_f_B2(x)
        f_B2_total = f_B2 * f_BCC_B2
        sigma_SS = self.SS.get_sigma_SS(percent)
        
        return {
            'percent': percent,
            'x': x,
            'VEC': VEC,
            'f_BCC_B2': f_BCC_B2,
            'd_x': d_x,
            'd_316L': self.d_316L,
            'r': r,
            'r_bar': r_bar,
            'f_B2': f_B2,
            'f_B2_total': f_B2_total,
            'sigma_SS': sigma_SS
        }


class PhysicsMeanFunction:
    def __init__(self):
        self.sigma_FCC = 354.0
        self.k_HP = 253.66
        self.M_B = 2.73
        self.G_B = 78e3
        self.b = 0.2494
        self.nu = 0.3
        self.gamma_APB = 0.32
        self.alpha_eps = 2.6
        self.eps_c = 0.00138
        self.delta_G = 3e3
        self.m = 0.85
        self.R_FCC = 659/354
        self.EL_FCC = 49.5
        self.EL_min = 2.2
        self.params = None
    
    def compute_sigma_GB(self, d_x, d_316L):
        return self.k_HP * (1.0/np.sqrt(d_x) - 1.0/np.sqrt(d_316L))
    
    def compute_sigma_cs(self, r, f_B2_total):
        if r < 0.1 or f_B2_total < 1e-6:
            return 0
        return self.M_B * self.alpha_eps * (self.G_B * self.eps_c)**1.5 * \
               np.sqrt(r * f_B2_total / (0.5 * self.G_B * self.b))
    
    def compute_sigma_ms(self, r, f_B2_total):
        if r < 0.1 or f_B2_total < 1e-6:
            return 0
        return self.M_B * 0.0055 * self.delta_G**1.5 * \
               np.sqrt(2*f_B2_total/self.G_B) * (r/self.b)**(3*self.m/2-1)
    
    def compute_sigma_os(self, f_B2_total):
        if f_B2_total < 1e-6:
            return 0
        term2 = np.sqrt(3*np.pi*f_B2_total/8) - f_B2_total
        if term2 < 0:
            return 0
        return self.M_B * 0.81 * (self.gamma_APB / (2*self.b*1e-9)) * term2 / 1e6
    
    def compute_sigma_Orowan(self, r_bar, f_B2_total):
        if r_bar < 0.1 or f_B2_total < 1e-6:
            return 0
        lambda_p = 2 * r_bar * (np.sqrt(np.pi / (4*f_B2_total)) - 1)
        if lambda_p < 0.1:
            return 0
        return (self.M_B * 0.4 * self.G_B * self.b) / (np.pi * np.sqrt(1-self.nu)) * \
               np.log(max(2*r_bar/self.b, 1.1)) / lambda_p
    
    def compute_lambda_p(self, r_bar, f_B2_total):
        if r_bar < 0.1 or f_B2_total < 1e-6:
            return np.inf
        lp = 2 * r_bar * (np.sqrt(np.pi / (4*f_B2_total)) - 1)
        return lp if lp > 0 else np.inf
    
    def compute_sigma_PRE(self, r_bar, r, f_B2_total):
        sigma_cs = self.compute_sigma_cs(r, f_B2_total)
        sigma_ms = self.compute_sigma_ms(r, f_B2_total)
        sigma_os = self.compute_sigma_os(f_B2_total)
        sigma_Orowan = self.compute_sigma_Orowan(r_bar, f_B2_total)
        
        sigma_cs_ms = sigma_cs + sigma_ms
        sigma_Shearing = max(sigma_cs_ms, sigma_os)
        shearing_mech = 'Coherency+Modulus' if sigma_cs_ms >= sigma_os else 'Order'
        
        if sigma_Orowan < 1e-6 and sigma_Shearing < 1e-6:
            return 0, 0, 0, 0, 0, 0, 'None'
        if sigma_Orowan < 1e-6:
            return sigma_Shearing, sigma_cs, sigma_ms, sigma_os, sigma_Orowan, sigma_Shearing, shearing_mech
        if sigma_Shearing < 1e-6:
            return sigma_Orowan, sigma_cs, sigma_ms, sigma_os, sigma_Orowan, sigma_Shearing, 'Orowan'
        if sigma_Shearing <= sigma_Orowan:
            return sigma_Shearing, sigma_cs, sigma_ms, sigma_os, sigma_Orowan, sigma_Shearing, shearing_mech
        return sigma_Orowan, sigma_cs, sigma_ms, sigma_os, sigma_Orowan, sigma_Shearing, 'Orowan'
    
    def predict(self, Phi_list, params=None):
        if params is None:
            params = self.params
        sigma_BCC_B2, B_DP, f_opt, w_DP, R_BCC_B2, F, n_EL = params
        
        Y_pred = np.zeros((len(Phi_list), 3))
        for i, Phi in enumerate(Phi_list):
            f_BCC_B2 = Phi['f_BCC_B2']
            
            sigma_ROM = (1-f_BCC_B2)*self.sigma_FCC + f_BCC_B2*sigma_BCC_B2
            sigma_GB = self.compute_sigma_GB(Phi['d_x'], Phi['d_316L'])
            sigma_PRE, *_ = self.compute_sigma_PRE(Phi['r_bar'], Phi['r'], Phi['f_B2_total'])
            sigma_DP = B_DP * np.exp(-((f_BCC_B2-f_opt)**2)/(2*w_DP**2))
            
            sigma_YS = sigma_ROM + sigma_GB + Phi['sigma_SS'] + sigma_PRE + sigma_DP
            
            R_f = self.R_FCC*(1-f_BCC_B2) + R_BCC_B2*f_BCC_B2
            sigma_UTS = sigma_YS * R_f
            
            EL = max(self.EL_FCC * np.exp(-F * f_BCC_B2**n_EL), self.EL_min)
            
            Y_pred[i] = [sigma_YS, sigma_UTS, EL]
        
        return Y_pred
    
    def fit(self, Phi_list, Y_true):
        def loss(params):
            Y_pred = self.predict(Phi_list, params)
            loss_ys = np.mean(((Y_pred[:,0]-Y_true[:,0])/100)**2)
            loss_uts = np.mean(((Y_pred[:,1]-Y_true[:,1])/100)**2)
            loss_el = 0.5*np.mean(((Y_pred[:,2]-Y_true[:,2])/10)**2)
            return loss_ys + loss_uts + loss_el
        
        bounds = [
            (300, 1200),
            (0, 145),
            (0.40, 0.55),
            (0.07, 0.9),
            (1.0, 1.5),
            (2, 20),
            (0.5, 4)
        ]
        
        result = differential_evolution(loss, bounds, seed=42, maxiter=2000, 
                                        tol=1e-8, polish=True)
        self.params = result.x
        
        print("\n" + "="*70)
        print("Fitted Parameters (7 total)")
        print("="*70)
        param_names = ['sigma_BCC_B2', 'B_DP', 'f_opt', 'w_DP', 'R_BCC_B2', 'F', 'n_EL']
        param_units = ['MPa', 'MPa', '-', '-', '-', '-', '-']
        for n, v, u in zip(param_names, self.params, param_units):
            print(f"  {n:12s} = {v:8.4f} {u}")
        
        print(f"\nFixed Parameters:")
        print(f"  sigma_FCC = {self.sigma_FCC:.2f} MPa")
        print(f"  k_HP = {self.k_HP:.2f} MPa*um^0.5")
        print(f"  d_316L = {Phi_list[0]['d_316L']:.2f} um")
        
        return self
    
    def get_breakdown(self, Phi):
        sigma_BCC_B2, B_DP, f_opt, w_DP, *_ = self.params
        f_BCC_B2 = Phi['f_BCC_B2']
        
        sigma_PRE, sigma_cs, sigma_ms, sigma_os, sigma_Orowan, sigma_Shearing, mech = \
            self.compute_sigma_PRE(Phi['r_bar'], Phi['r'], Phi['f_B2_total'])
        
        return {
            'FCC': (1-f_BCC_B2)*self.sigma_FCC,
            'BCC': f_BCC_B2*sigma_BCC_B2,
            'Hall-Petch': self.compute_sigma_GB(Phi['d_x'], Phi['d_316L']),
            'Solid Solution': Phi['sigma_SS'],
            'Precipitation': sigma_PRE,
            'Coherency': sigma_cs,
            'Modulus': sigma_ms,
            'CS_MS': sigma_cs + sigma_ms,
            'Order': sigma_os,
            'Orowan': sigma_Orowan,
            'Shearing': sigma_Shearing,
            'Mechanism': mech,
            'Dual-Phase': B_DP*np.exp(-((f_BCC_B2-f_opt)**2)/(2*w_DP**2)),
            'lambda_p': self.compute_lambda_p(Phi['r_bar'], Phi['f_B2_total']),
            'Total': (1-f_BCC_B2)*self.sigma_FCC + f_BCC_B2*sigma_BCC_B2 + 
                     self.compute_sigma_GB(Phi['d_x'], Phi['d_316L']) + Phi['sigma_SS'] + 
                     sigma_PRE + B_DP*np.exp(-((f_BCC_B2-f_opt)**2)/(2*w_DP**2))
        }


class ResidualGP:
    
    def __init__(self, ls=0.9, noise=0.15, optimize_corr=True, max_iter=100):
        self.ls = ls
        self.noise = noise
        self.n_outputs = 3
        self.optimize_corr = optimize_corr
        self.max_iter = max_iter
        self.L_corr = np.eye(3)
    
    def kernel(self, X1, X2):
        X1, X2 = np.atleast_2d(X1), np.atleast_2d(X2)
        d = np.sqrt(np.sum((X1[:,None,:] - X2[None,:,:])**2, axis=-1) + 1e-10)
        r = d / self.ls
        return (1 + np.sqrt(5)*r + 5*r**2/3) * np.exp(-np.sqrt(5)*r)
    
    def _params_to_L_corr(self, params):
        L = np.zeros((3, 3))
        L[0, 0] = np.exp(params[0])
        L[1, 0] = params[3]
        L[1, 1] = np.exp(params[1])
        L[2, 0] = params[4]
        L[2, 1] = params[5]
        L[2, 2] = np.exp(params[2])
        return L
    
    def _L_corr_to_params(self, L):
        params = np.zeros(6)
        params[0] = np.log(L[0, 0])
        params[1] = np.log(L[1, 1])
        params[2] = np.log(L[2, 2])
        params[3] = L[1, 0]
        params[4] = L[2, 0]
        params[5] = L[2, 1]
        return params
    
    def _compute_log_likelihood(self, params, K_input, res):
        n = len(res)
        L_corr = self._params_to_L_corr(params)
        output_cov = L_corr @ L_corr.T
        D_inv = np.diag(1.0 / np.sqrt(np.diag(output_cov)))
        output_corr = D_inv @ output_cov @ D_inv
        
        K_multi = np.kron(output_corr, K_input)
        K_multi += (self.noise**2 + 1e-6) * np.eye(n * self.n_outputs)
        res_flat = res.T.flatten()
        
        try:
            L = cholesky(K_multi, lower=True)
            log_det = 2 * np.sum(np.log(np.diag(L)))
            alpha = solve_triangular(L.T, solve_triangular(L, res_flat, lower=True))
            quad_form = res_flat @ alpha
            nll = 0.5 * quad_form + 0.5 * log_det + 0.5 * n * self.n_outputs * np.log(2 * np.pi)
            return nll
        except np.linalg.LinAlgError:
            return 1e10
    
    def _optimize_output_correlation(self, K_input, res):
        from scipy.optimize import minimize
        
        corr_init = np.corrcoef(res.T)
        corr_init = self._nearest_pd(corr_init)
        
        try:
            L_init = cholesky(corr_init, lower=True)
        except:
            L_init = np.eye(3)
        
        params_init = self._L_corr_to_params(L_init)
        
        result = minimize(
            fun=lambda p: self._compute_log_likelihood(p, K_input, res),
            x0=params_init,
            method='L-BFGS-B',
            options={'maxiter': self.max_iter, 'disp': False}
        )
        
        L_opt = self._params_to_L_corr(result.x)
        output_cov_opt = L_opt @ L_opt.T
        D_inv = np.diag(1.0 / np.sqrt(np.diag(output_cov_opt)))
        output_corr_opt = D_inv @ output_cov_opt @ D_inv
        
        return output_corr_opt, result
    
    def _nearest_pd(self, A):
        B = (A + A.T) / 2
        _, s, V = np.linalg.svd(B)
        H = V.T @ np.diag(s) @ V
        A2 = (B + H) / 2
        A3 = (A2 + A2.T) / 2
        
        if self._is_pd(A3):
            return A3
        
        spacing = np.spacing(np.linalg.norm(A))
        I = np.eye(A.shape[0])
        k = 1
        while not self._is_pd(A3):
            mineig = np.min(np.real(np.linalg.eigvals(A3)))
            A3 += I * (-mineig * k**2 + spacing)
            k += 1
        return A3
    
    def _is_pd(self, B):
        try:
            _ = cholesky(B, lower=True)
            return True
        except np.linalg.LinAlgError:
            return False
    
    def fit(self, X, res):
        self.X_train = X
        n = len(X)
        K_input = self.kernel(X, X)
        
        if self.optimize_corr and n >= 3:
            self.output_corr, opt_result = self._optimize_output_correlation(K_input, res)
            if hasattr(opt_result, 'fun'):
                print(f"  Output correlation optimization: NLL={opt_result.fun:.4f}, "
                      f"Success={opt_result.success}")
            print("  Learned output correlation matrix:")
            print(f"    {self.output_corr}")
        else:
            self.output_corr = np.corrcoef(res.T)
            self.output_corr = self._nearest_pd(self.output_corr)
            print("  Using sample correlation (no optimization)")
        
        K_multi = np.kron(self.output_corr, K_input)
        K_multi += (self.noise**2 + 1e-6) * np.eye(n * self.n_outputs)
        
        self.L = cholesky(K_multi, lower=True)
        res_flat = res.T.flatten()
        self.alpha = solve_triangular(
            self.L.T, 
            solve_triangular(self.L, res_flat, lower=True)
        )
        return self
    
    def predict(self, X, return_std=False):
        n_test = len(X)
        K_test_train = self.kernel(X, self.X_train)
        K_multi_test = np.kron(self.output_corr, K_test_train)
        
        y_pred_flat = K_multi_test @ self.alpha
        y_pred = y_pred_flat.reshape(self.n_outputs, n_test).T
        
        if not return_std:
            return y_pred
        
        K_test = self.kernel(X, X)
        K_multi_test_test = np.kron(self.output_corr, K_test)
        v = solve_triangular(self.L, K_multi_test.T, lower=True)
        y_var_flat = np.diag(K_multi_test_test) - np.sum(v**2, axis=0)
        y_var_flat = np.maximum(y_var_flat, 1e-10)
        y_std = np.sqrt(y_var_flat).reshape(self.n_outputs, n_test).T
        
        return y_pred, y_std


class PhysicsInformedModel:
    def __init__(self):
        self.micro = MicrostructureModel()
        self.physics = PhysicsMeanFunction()
        self.gp = ResidualGP(ls=1, noise=0.2)
        self.scaler = StandardScaler()
    
    def fit(self, comps, Y, pcts):
        Phi = [self.micro.compute_all(c, p) for c, p in zip(comps, pcts)]
        self.physics.fit(Phi, Y)
        Y_phys = self.physics.predict(Phi)
        X_gp = np.array([[p/100, P['f_BCC_B2']] for p, P in zip(pcts, Phi)])
        self.gp.fit(self.scaler.fit_transform(X_gp), Y - Y_phys)
        return self
    
    def predict(self, comps, pcts, details=True):
        Phi = [self.micro.compute_all(c, p) for c, p in zip(comps, pcts)]
        Y_phys = self.physics.predict(Phi)
        X_gp = np.array([[p/100, P['f_BCC_B2']] for p, P in zip(pcts, Phi)])
        Y = Y_phys + self.gp.predict(self.scaler.transform(X_gp))
        
        Y[:,0] = np.maximum(Y[:,0], 100)
        Y[:,1] = np.maximum(Y[:,1], Y[:,0]*1.05)
        Y[:,2] = np.clip(Y[:,2], 1, 60)
        
        return (Y, Y_phys, Phi) if details else Y

def main():
    print("Initializing model...")
    model = PhysicsInformedModel()
    
    print("Training model...")
    model.fit(compositions[train_mask], Y_mean[train_mask], percents[train_mask])
    
    print("Generating predictions...")
    Y_tr, Y_tr_ph, Phi_tr = model.predict(compositions[train_mask], percents[train_mask])
    Y_te, Y_te_ph, Phi_te = model.predict(compositions[test_mask], percents[test_mask])
    all_Y, all_Y_ph, all_Phi = model.predict(compositions, percents)
    
    p_dense = np.linspace(0, 100, 200)
    c_dense = np.array([np.interp(p_dense, percents, compositions[:,j]) 
                        for j in range(len(elements))]).T
    Y_dense, Y_dense_ph, Phi_dense = model.predict(c_dense, p_dense)
    
    for dataset_name, mask, Y_pred in [('Training', train_mask, Y_tr), 
                                        ('Test', test_mask, Y_te),
                                        ('All', np.ones(len(percents), dtype=bool), all_Y)]:
        print(f"\n[{dataset_name} Set]")
        print("-"*50)
        for i, prop in enumerate(['YS', 'UTS', 'EL']):
            y_true = Y_mean[mask, i]
            y_pred = Y_pred[:, i] if dataset_name != 'All' else all_Y[mask, i]
            
            r2 = r2_score(y_true, y_pred)
            mape = mean_absolute_percentage_error(y_true, y_pred) * 100
            mae = np.mean(np.abs(y_true - y_pred))
            rmse = np.sqrt(np.mean((y_true - y_pred)**2))
            
            print(f"  {prop}: R2={r2:.4f}, MAPE={mape:.2f}%, MAE={mae:.2f}, RMSE={rmse:.2f}")


if __name__ == "__main__":
    main()