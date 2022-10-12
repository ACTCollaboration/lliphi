import astropy.units as u
import copy
import numpy as np
import glob
import scipy.interpolate
import pandas as pd
from astropy.coordinates import SkyCoord
from numpy.polynomial.polynomial import Polynomial
from scipy.linalg import lstsq
from scipy.special import erfinv
from scipy.stats import chi2

path_in = "/media/ahincks/canvio_ext4/data/act/sources/ma_light-curves_apr-2022/"
season_def = {"s13" : np.array([1362096000, 1393632000]) / 86400.0,
              "s14" : np.array([1393632000, 1422748800]) / 86400.0,
              "s15" : np.array([1422748800, 1456790400]) / 86400.0,
              "s16" : np.array([1456790400, 1488326400]) / 86400.0,
              "s17" : np.array([1488326400, 1519862400]) / 86400.0,
              "s18" : np.array([1519862400, 1548979200]) / 86400.0,
              "s19" : np.array([1548979200, 1580515200]) / 86400.0,
              "s20" : np.array([1580515200, 1611446400]) / 86400.0,
              "s21" : np.array([1611446400, 1646092800]) / 86400.0}

blacklist = {"J0457.0-2324_f090_ar5" : [18363],
             "J0425.0-2324_f090_ar5" : [18363],
             "J0725.8-0054_f150_ar5" : [17658],
             "J0739.3+0137_f150_ar5" : [17658],
             "J1751.5+0939_f150_ar5" : [17676],
             "J1751.5+0939_f150_ar4" : [17797],
             "J1239.4+0730_f150_ar5" : [18082],
             "J1118.9+1234_f090_ar6" : [17481, 17482],
            }
_default_knot_space = 30

class LightCurve(object):
    def __init__(self, t, f, df, name="", freq="", ar="",
                 t_convert=1.0, knot_space=_default_knot_space, splined=False,
                 t_resolution=1, do_blacklist=True, t_full=None):
        self.t = copy.deepcopy(t)
        self.f = copy.deepcopy(f)
        self.df = copy.deepcopy(df)
        self.name = name
        self.freq = freq
        self.ar = ar
        self.knot_space = knot_space
        self.splined = splined

        # Convert time (e.g., from seconds to days).
        self.t *= t_convert

        # Parse coordinates.
        ra = 15 * (float(name[1:3]) + float(name[3:7]) / 60.0)
        dec = float(name[8:10]) + float(name[10:12]) / 60.0
        self.coord = SkyCoord(ra=ra*u.degree, dec=dec*u.degree)

        if not isinstance(self.t, np.ndarray):
            # Annoying case where file has only one entry …
            self.t = np.array([self.t])
            self.f = np.array([self.f])
            self.df = np.array([self.df])

        # For now, just round to the nearest day (but put it back into seconds).
        # Problem is, some of the light curves have more than one per day. So
        # just eliminate duplicates. Masking method for doing this was found
        # here: https://stackoverflow.com/questions/11528078/determining-\
        #    duplicate-values-in-an-array
        if t_full is not None:
            self.t_full = copy.deepcopy(t_full)
        else:
            self.t_full = copy.deepcopy(self.t)
        self.t = np.round(self.t / t_resolution) * t_resolution
        m = np.zeros_like(self.t, dtype=bool)
        m[np.unique(self.t, return_index=True)[1]] = True
        self.t = self.t[m]
        self.t_full = self.t_full[m]
        self.f = self.f[m]
        self.df = self.df[m]

        # Remove blacklisted points.
        if do_blacklist:
            try:
                bt = blacklist["%s_%s_%s" % (self.name, self.freq, self.ar)]
                rem = []
                for t in bt:
                    try:
                        i = np.where(self.t == t)[0][0]
                        if i >= 0:
                            rem.append(i)
                    except IndexError:
                        pass
                self.t = np.delete(self.t, rem)
                self.t_full = np.delete(self.t_full, rem)
                self.f = np.delete(self.f, rem)
                self.df = np.delete(self.df, rem)
                if len(rem):
                    print("Removed %d blacklisted point%s from %s." %\
                          (len(rem), "" if len(rem) == 1 else "s", self.name))
            except KeyError:
                pass

        # Weights.
        self.w = np.divide(1.0, self.df**2, out=np.zeros_like(self.df),
                           where=self.df != 0)
        self.idf = np.divide(1.0, self.df, out=np.zeros_like(self.df),
                             where=self.df != 0)
        self._bspline = None

    @classmethod
    def from_path(cls, path, knot_space=30):
        # Get name and read in data.
        fname = path.split("/")[-1]
        name = fname.split("_")[-3]
        freq = fname.split("_")[-2]
        ar = fname.split("_")[-1][:-4]
        t, f, df = np.loadtxt(path, unpack=True)
        return cls(t, f, df, name=name, freq=freq, ar=ar,
                   t_convert=1.0/86400.0, knot_space=knot_space)

    def set_knot_space(self, knot_space):
        self.knot_space = knot_space
        self._bspline = None

    def pad_times(self, t_all):
        # There may be a more efficient way to do this …
        # First add in times from master list that this AGN does not have,
        # assigning zero weight.
        for t in t_all:
            if t not in self.t:
                self.t = np.append(self.t, t)
                self.t_full = np.append(self.t_full, np.nan)
                self.f = np.append(self.f, 0)
                self.df = np.append(self.df, 0)
                self.w = np.append(self.w, 0)
                self.idf = np.append(self.idf, 0)
            i = self.t.argsort()
            self.t = self.t[i]
            self.t_full = self.t_full[i]
            self.f = self.f[i]
            self.df = self.df[i]
            self.w = self.w[i]
            self.idf = self.idf[i]
        # Then remove times that are not in master list.
        rem = []
        for i, t in enumerate(self.t):
            if t not in t_all:
                rem.append(i)
        self.t = np.delete(self.t, rem)
        self.t_full = np.delete(self.t_full, rem)
        self.f = np.delete(self.f, rem)
        self.df = np.delete(self.df, rem)
        self.w = np.delete(self.w, rem)
        self.idf = np.delete(self.idf, rem)

    def cut_times(self, t_min, t_max):
        i = np.all([self.t > t_min, self.t < t_max], axis=0)
        self.t = self.t[i]
        self.t_full = self.t_full[i]
        self.f = self.f[i]
        self.df = self.df[i]
        self.w = self.w[i]
        self.idf = self.idf[i]

    def write(self, dest, colhead=True, namehead=False, nameindex=None,
              bspline=False):
        fp = open(dest, "w") if isinstance(dest, str) else dest
        if namehead:
            fp.write("# %s%s\n" %\
                     ("%d " % nameindex if isinstance(nameindex, int) else "",
                      self.name))
        if colhead:
            fp.write("# time flux d_flux weight\n")
        if bspline:
            nz = np.nonzero(self.f)
            ttt = self.t[nz]
            t = np.arange(ttt[0], ttt[-1] + 1, 1)
            b = self.bspline(t)
            for tt, bb in zip(t, b):
                fp.write("%g %g\n" % (tt, bb))
        else:
            if not self.splined:
                b = self.bspline(self.t)
                for i in range(self.t.shape[0]):
                    if self.w[i]:
                        fp.write("%g %g %g %g %g\n" % (self.t[i], self.f[i],
                                                       self.df[i], self.w[i],
                                                       b[i]))
            else:
                for i in range(self.t.shape[0]):
                    if self.w[i]:
                        fp.write("%g %g %g %g\n" % (self.t[i], self.f[i],
                                                    self.df[i], self.w[i]))
        if isinstance(dest, str):
            fp.close()

    def bspline(self, t):
        if not self._bspline:
            knot = np.arange(self.t[0] + self.knot_space, self.t[-1], 
                             self.knot_space)
            nz = np.nonzero(self.f)
            nzt = self.t[nz]
            nzf = self.f[nz]
            nzw = self.w[nz]
            rem = []
            for i in range(knot.shape[0] - 1):
                n_point = np.where(np.logical_and(nzt >= knot[i],
                                                  nzt <= knot[i+1]))[0].shape[0]
                if n_point < 2:
                    rem.append(i+1)
            knot = np.delete(knot, rem)
            if len(knot):
                if knot[0] < nzt[0] + self.knot_space:
                    knot = knot[1:]
            if len(knot):
                if knot[-1] > nzt[-1] - self.knot_space:
                    knot = knot[0:-1]
            
            try:
                tt, c, k = scipy.interpolate.splrep(nzt, nzf, nzw, t=knot)
            except:
                print(self.name)
                print(knot)
                print(nzt)
                print(self.t)
                print(nzf)
                print(self.f)
                print(nzw)
                print(self.w)
                exit()
            self._spline_knot = tt[3:-3]
            self._bspline = scipy.interpolate.BSpline(tt, c, k)
        return self._bspline(t)

    def bspline_knot(self):
        if not self._bspline:
            # The knots only get set the first time you call bspline().
            _dummy = self.bspline(self.t)
        return self._spline_knot

    def f_nonzero(self):
        i = np.nonzero(self.f)
        return self.f[i]

    def simulate(self, timescale=10, timescale_w=0.5, f_idx=-1.0,
                 min_n_t=5):
        if self.t.shape[0] < min_n_t:
            return None

        n_day = int(self.t[-1] - self.t[0]) + 2
        f_cut = 1.0 / timescale
        f_w = f_cut * timescale_w

        # Create the frequency vector and a vector of random phases.
        psd_f = np.fft.rfftfreq(n_day)
        psd_phi = np.exp(1j * np.random.uniform(0, 2 * np.pi, size=psd_f.shape))

        # Figure out the indices for the lowpass filter (timescale cutoff).
        i = np.where((psd_f >= f_cut - f_w) & (psd_f < f_cut + f_w))[0]
        if len(i) < 2:
            i = [1, 2]
            print("Timescale of %d too big for %s. Adjusting." %\
                  (timescale, self.name))
        i_w = np.max(i) - np.min(i)
        i_0 = np.min(i)
        i_m = np.median(i)

        # Create the PSD: using 1/f noise as specified by f_idx, and with a
        # cosine-squared low-pass filter, with random phases.
        psd = np.zeros(psd_f.shape, dtype=complex)
        psd[1:] = psd_f[1:]**f_idx
        psd[psd_f >= f_cut + f_w] = 0.0
        psd[i] *= (np.cos(0.5 * np.pi * (i - i_0) / i_w)**2)[0]
        psd *= psd_phi

        # FFT to get the synthetic light curve. Normalise it so that it has the
        # same average and variance as the original.
        syn_raw = np.fft.irfft(psd)
        if syn_raw.std() == 0:
            print("Note: %s has flat light curve." % self.name)
        else:
            syn_raw *= self.f.std() / syn_raw.std()
        syn_raw += self.f.mean()

        # Create a simulated replacement by drawing around the synthetic light
        # curve with the original light curves uncertainties.
        i = (self.t - self.t[0]).astype(int)
        syn = syn_raw[i] + np.random.normal(0, self.df)
        return self.__class__(self.t, syn, self.df, name=self.name, 
                              freq=self.freq, ar=self.ar,
                              knot_space=self.knot_space, splined=self.splined,
                              do_blacklist=False)
        
#    def __init__(self, t, f, df, name="", freq="", ar="",
#                 t_convert=1.0, knot_space=_default_knot_space, splined=False,
#                 t_resolution=1, do_blacklist=True, t_full=None):
        # 


class LightCurveEnsemble(object):
    def __init__(self, light_curve, cut_var=0, min_t=None, verbose=False):
        self.light_curve = [copy.deepcopy(lc) for lc in light_curve]
        
        rem = []
        if cut_var:
            for lc in self.light_curve:
                if lc is None:
                    continue
                f = lc.f[np.nonzero(lc.f)]
                v = np.std(f) / np.mean(f)
                if v > cut_var:
                    rem.append(lc)
                    if verbose:
                        print("Var -- Removing %s." % lc.name)

        if min_t:
            for lc in self.light_curve:
                if lc is None or lc in rem:
                    continue
                if lc.t.shape[0] < min_t:
                    rem.append(lc)
                    if verbose:
                        print("T_min -- Removing %s." % lc.name)
        for r in rem:
            self.light_curve.remove(r)
        self.n_lc = sum(lc is not None for lc in self.light_curve)
        self._name = None

    def trim_times(self, time_range):
        for lc in self.light_curve:
            rem = np.nonzero((lc.t < time_range[0]) | (lc.t > time_range[1]))
            lc.t = np.delete(lc.t, rem)
            lc.t_full = np.delete(lc.t_full, rem)
            lc.f = np.delete(lc.f, rem)
            lc.df = np.delete(lc.df, rem)
            lc.w = np.delete(lc.w, rem)
            lc.idf = np.delete(lc.idf, rem)

    def align_times(self, min_n_per_time, min_length, time_range):
        # Find all possible times. Our algorithm is probably not as efficient 
        # as it could be, but oh well …
        self.t = []
        self.n_t_each = []
        for lc in self.light_curve:
            if lc is None:
                continue
            for t in lc.t:
                if t < time_range[0] or t > time_range[1]:
                    continue
                try:
                    i = self.t.index(t)
                    self.n_t_each[i] += 1
                except ValueError:
                    self.t.append(t)
                    self.n_t_each.append(1)

        # Sort, and then only keep times with at least N entries.
        i = np.array(self.t).argsort()
        self.t = np.array(self.t)[i]
        self.n_t_each = np.array(self.n_t_each)[i]
        i = self.n_t_each >= min_n_per_time
        self.t = self.t[i]
        self.n_t = self.t.shape[0]
        self.n_t_each = self.n_t_each[i]

        # Add missing times to all light curves with zero weight, but remove
        # light curves with too few measurements.
        rem = []
        rem_name = []
        for i, lc in enumerate(self.light_curve):
            if lc is None:
                continue
            lc.pad_times(self.t)
            if not lc.splined and \
               self.n_t - np.count_nonzero(lc.f == 0) < min_length:
                rem.append(i)
                rem_name.append(lc.name)
        for r in rem:
            self.light_curve[r] = None
        self.n_lc = sum(lc is not None for lc in self.light_curve)
        self._name = None
        return rem_name

    @classmethod
    def random_draw(cls, orig):
        n = len(orig.light_curve)
        sel = np.random.randint(0, n, n).tolist()
        self = cls([orig.light_curve[i] for i in sel])
        self.n_t = orig.n_t
        self.t = copy.deepcopy(orig.t)
        self.n_t_each = copy.deepcopy(orig.n_t_each)
        return self

    def write(self, prefix, individual=True, bspline=False):
        fp = open("%sall.dat" % prefix, "w")
        fp.write("# time flux d_flux weight\n")
        for i, lc in enumerate(self.light_curve):
            if lc is not None:
                lc.write(fp, colhead=False, namehead=True, nameindex=i,
                         bspline=bspline)
            else:
                fp.write("# %d : not available\n0 0 0 0 0\n" % i)
            fp.write("\n\n")
            if individual and lc is not None:
                lc.write("%s%s.dat" % (prefix, lc.name), bspline=bspline)
        fp.close()

    def write_var_histogram(self, path, bins="auto"):
        v = []
        for lc in self.light_curve:
            if lc is None:
                continue
            f = lc.f[np.nonzero(lc.f)]
            v.append(np.std(f) / np.mean(f))
        h, v = np.histogram(v, bins=bins)
        dv2 = 0.5 * (v[1] - v[0])
        fp = open(path, "w")
        for hh, vv in zip(h, v):
            fp.write("%g %g\n" % (vv + dv2, hh))
        fp.close()

    def multiply(self, factor):
        for lc in self.light_curve:
            if lc is None:
                 continue
            lc.f *= common_mode
            lc.df *= common_mode
            lc._bspline = None  # Reset!

    def solve_common_mode(self, fit_order=1):
        d = np.array([lc.f for lc in self.light_curve if lc is not None])
        w = np.array([lc.w for lc in self.light_curve if lc is not None])
        g = np.ones(self.n_t)
        for i in range(n_iter):
            g_tile = np.tile(g, (self.n_lc, 1))
            avg = np.sum(w * d * g_tile, axis=1) /\
                  np.sum(w * g_tile * g_tile, axis=1)
            avg_tile = np.transpose(np.tile(avg, (self.n_t, 1)))
            g = np.sum(w * d * avg_tile, axis=0) /\
                np.sum(w * avg_tile * avg_tile, axis=0)

        # Do a fit. See https://docs.scipy.org/doc/scipy/reference/reference/\
        #               generated/scipy.linalg.lstsq.html#scipy.linalg.lstsq
        try:
            mm = self.t[:, np.newaxis]**np.arange(fit_order + 1)
            p, res, rnk, s = lstsq(mm, g)
        except ValueError:
            p = np.zeros(fit_order + 1)
    
        return g, avg, p

    def find_name(self, name):
        if not self._name:
            self._name = [lc.name for lc in self.light_curve if lc is not None]
        return self.light_curve[self._name.index(name)]

    def correlation(self, fill_none=False, min_periods=1):
        if fill_none:
            n = None
            for l in self.light_curve:
                if l is not None:
                    n = l.f.shape
                    break
            a = np.stack([l.f * l.idf if l is not None else np.zeros(n) \
                          for l in self.light_curve])
        else:
            a = np.stack([l.f * l.idf for l in self.light_curve \
                          if l is not None])
        if False:
            print([l.name for l in self.light_curve if l is not None])
            print(a)
        ma = np.ma.masked_where(a == 0, a)
        return pd.DataFrame(ma).T.corr(min_periods=min_periods).values

    def t_min(self):
        m = np.array([l.t.min() for l in self.light_curve])
        return m.min()

    def t_max(self):
        m = np.array([l.t.max() for l in self.light_curve])
        return m.max()

def make_deriv(l, max_dt=1e9):
    i = np.nonzero(l.f)
    t = (0.5 * (l.t[i] + np.roll(l.t[i], 1)))[1:]
    dt = np.diff(l.t[i])
    f = np.diff(l.f[i])
    df = np.sqrt(0.5 * (l.df[i]**2 + l.df[i]))[1:]
    j = np.where(dt < max_dt)
    return LightCurve(t[j], f[j], df[j], name=l.name, freq=l.freq, ar=l.ar,
                      do_blacklist=False, splined=l.splined)

def read_all_raw(freq, array, knot_space=_default_knot_space, omit=[]):
    ret = []
    for p in glob.glob("%s/Light_curve*%s_%s.txt" % (path_in, freq, array)):
        l = LightCurve.from_path(p, knot_space=knot_space)
        if l.name not in omit:
            ret.append(l)
    return ret

def season_subdef(sname):
    ret = {}
    for s in sname:
        ret[s] = season_def[s]
    return ret
