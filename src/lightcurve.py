import astropy.units as u
import astropy.units.cds as cds
import astropy.time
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
from scipy import signal
from scipy.signal import lombscargle

import concurrent.futures 
from functools import partial
from itertools import repeat
import warnings

season_def_unix = {"s13" : np.array([1362096000, 1393632000]),
                   "s14" : np.array([1393632000, 1422748800]),
                   "s15" : np.array([1422748800, 1456790400]),
                   "s16" : np.array([1456790400, 1488326400]),
                   "s17" : np.array([1488326400, 1519862400]),
                   "s18" : np.array([1519862400, 1548979200]),
                   "s19" : np.array([1548979200, 1580515200]),
                   "s20" : np.array([1580515200, 1656720000])}
#                   "s21" : np.array([1611446400, 1646092800])}
# The following is in MJD, derived from the C-times above.
season_def = {"s13" : np.array([56352, 56717]),
              "s14" : np.array([56717, 57054]),
              "s15" : np.array([57054, 57448]),
              "s16" : np.array([57448, 57813]),
              "s17" : np.array([57813, 58178]),
              "s18" : np.array([58178, 58515]),
              "s19" : np.array([58515, 58880]),
              "s20" : np.array([58880, 59762])}

#              "s21" : np.array([59238, 59639])}

freq_arr_all = [("f150", "ar1"),
                ("f150", "ar2"),
                ("f090", "ar3"),
                ("f150", "ar3"),
                ("f150", "ar4"),
                ("f220", "ar4"),
                ("f090", "ar5"),
                ("f150", "ar5"),
                ("f090", "ar6"),
                ("f150", "ar6")]

# The following are the effective frequencies for synchrotron point sources for
# each array. From the May 2022 draft of the passbands paper (Hasselfield et
# al).
eff_synch_freq = {
    "f090": {"ar3":  93.2,
             "ar5":  96.5,
             "ar6":  95.3},
    "f150": {"ar1": 145.3,
             "ar2": 145.7,
             "ar3": 144.7,
             "ar4": 148.3,
             "ar5": 149.2,
             "ar6": 147.8},
    "f220": {"ar4": 225.0},
}

class LightCurveID(object):
    """
    A simple container for assigning a unique ID to a light curve.

    Parameters
    ----------
    name : str
        The name of the object (e.g., ACT-S_J1234.5+0123). If the ra/dec are to
        be automatically parsed, the end of the string must be of the format
        RRRR.R±DDDD.
    ar : str
        The detector array.
    freq : str
        The frequency.
    ra : float, optional
        The right ascension of the object. If not supplied, it is parsed from
        `name`.
    dec : float, optional
        The declination of the object. If not supplied, it is parsed from
        `name`.
    eff_freq : float
        The effective frequency, in GHz, of the flux.

    Attributes
    ----------
    coord : astropy.coord
        The coordinates of the object, derived from `ra` and `dec` used to
        initialise.
    """
    def __init__(self, name, ar, freq, ra=None, dec=None, eff_freq=None):
        self.name = name
        self.ar = ar
        self.freq = freq
        self.eff_freq = eff_freq

        # Parse coordinates.
        if ra is None:
            try:
                ra = 15 * (float(name[-11:-9]) + float(name[-9:-5]) / 60.0)
            except ValueError:
                pass
        if dec is None:
            try:
                dec = float(name[-4:-2]) + float(name[-2:]) / 60.0
                if name[-5:-4] == "-":
                    dec *= -1
            except ValueError:
                pass
        if ra and dec:
            self.coord = SkyCoord(ra=ra*u.degree, dec=dec*u.degree)
        else:
            self.coord = None

    def __str__(self):
        return "%s:%s-%s" % (self.name, self.freq, self.ar)


class LightCurve(object):
    """
    Stores a single light curve.

    Parameters
    ----------
    t : np.array
        A list of timestamps.
    f : np.array
        A list of fluxes, one for each timestamp.
    df : np.array
        A list of flux uncertatinties, one for each timestamp.
    id : object
        A label for identifying this lightcurve; a LightCurveID instance is
        appropriate in most cases.
    t_unit : astropy.units, default=astropy.units.cds.MJD
        The units of the timestamps.
    f_unit : astropy.units, default=astrophy.units.mJy
        The units of the fluxes.
    duplicate_t : str or None, default="mean"
        What to do if there are duplicate timestamps. To eliminate duplicates,
        select "mean" to take the mean of the two or more values, "first" to
        only use the first, "last" to use the last; to leave duplicates,
        set to `None`.
    time_range : (float, float)
        The minimum and maximum times (inclusive) to keep in the light curves;
        points outside this bound will be removed.

    Attributes
    ----------
    w : np.array
        The inverse square of df; zero if df == 0.
    idf : np.array
        The inverse of df; zero if df == 0.
    """
    def __init__(self, t, f, df, id=None, t_unit=cds.MJD, f_unit=u.mJy,
                 duplicate_t="mean", time_range=(0, np.inf)):
        i = (t >= time_range[0]) & (t <= time_range[1])
        self.t = t[i]
        self.f = f[i]
        self.df = df[i]
        self.id = id
        self.t_unit=t_unit
        self.f_unit=f_unit

        if duplicate_t is not None:
            idx = [np.where(self.t == tt)[0] for tt in self.t]
            idx_n = np.where(np.array([i.shape[0] for i in idx]) > 1)[0]
            rem = []
            for i in idx_n:
                idx = list(np.where(self.t == self.t[i])[0])
                if i == idx[0]:
                    if duplicate_t == "mean":
                        self.f[idx[0]] = np.mean(self.f[idx])
                        self.df[idx[0]] = np.mean(self.df[idx])
                    elif duplicate_t == "last":
                        self.f[idx[0]] = self.f[idx[-1]]
                        self.df[idx[0]] = self.df[idx[-1]]
                    elif duplicate_t == "first":
                        pass
                    else:
                        raise ValueError("Parameter duplicate_t must be None, "\
                                         "\"mean\", \"first\" or \"last\".")
                    rem = rem + idx[1:]
            self.t = np.delete(self.t, rem)
            self.f = np.delete(self.f, rem)
            self.df = np.delete(self.df, rem)
            

        # Weights.
        self.w = np.divide(1.0, self.df**2, out=np.zeros_like(self.df),
                           where=self.df != 0)
        self.idf = np.divide(1.0, self.df, out=np.zeros_like(self.df),
                             where=self.df != 0)
    

    @classmethod
    def from_file(cls, path, mask=True, name=None, freq=None, ar=None,
                  parse_name=True, to_mjd=True, time_range=(0, np.inf)):
        """ Load a light curve from a file.

        Parameters
        ----------
        path : str
            The filename of the light curve. If `path` is of the format
            [directory/]<name>_<freq>_<array>.<ext>, then `name`, `freq` and
            `ar` will be automatically parsed if `None` is passed to those
            parameters.
        mask : bool or list
            If True, then reject all points in a light curve in which any of the
            flags are set to zero. If false, then accept all points. To reject
            only a selection, pass a list with the column numbers of the flags
            to consider, where 0 is the first flag column.
        name : str, optional
            If not supplied, will be parsed from `path` if `parse_name` is True.
        freq : str, optional
            If not supplied, will be parsed from `path` if `parse_name` is True.
        ar : str, optional
            If not supplied, will be parsed from `path` if `parse_name` is True.
        time_range : (float, float)
            The minimum and maximum times (inclusive) to keep in the light
            curves; points outside this bound will be removed.

        Returns
        -------
        LightCurve instance
        """
        # Parse file name.
        if parse_name:
            fname = path.split("/")[-1]
            i = fname.rfind(".")
            ffname = fname[:i]
            if name is None:
                name = ffname.split("_")[-3]
            if freq is None:
                freq = ffname.split("_")[-2]
            if ar is None:
                ar = ffname.split("_")[-1]

        # Read in data.
        r = np.loadtxt(path, unpack=True)
        if len(r.shape) == 1:
            # Case where there is only one row in the file …
            if to_mjd:
                t = np.array([astropy.time.Time(r[0], format="unix").mjd])
            else:
                t = np.array([r[0]])
            f = np.array([r[1]])
            df = np.array([r[2]])
        else:
            if to_mjd:
                t = astropy.time.Time(r[0], format="unix").mjd
            else:
                t = r[0]
            f = r[1]
            df = r[2]

        if mask is not False:
            if mask == True:
                mask = [3, 4]
            else:
                raise RuntimeError("Custom mask not yet implemented.")
            flag = (r[mask] != 0).all(axis=0)
            t = t[flag]
            f = f[flag]
            df = df[flag]

        if name and freq and ar:
            id = LightCurveID(name, ar, freq, eff_freq=eff_synch_freq[freq][ar])
        else:
            id = None
    
        return cls(t, f, df, id=id)

    def restrict_time(self, time_range, duplicate_t="mean", in_place=False):
        if in_place:
            i = (self.t >= time_range[0]) & (self.t <= time_range[1])
            self.t = self.t[i]
            self.f = self.f[i]
            self.df = self.df[i]
            self.w = self.w[i]
            self.idf = self.idf[i]
        else:
            return self.__class__(self.t, self.f, self.df, id=self.id,
                                  t_unit=self.t_unit, f_unit=self.f_unit,
                                  duplicate_t=duplicate_t,
                                  time_range=time_range)
         
    def force_times(self, t_force):
        """Force the light curve to have the specified set of timestamps.

        Parameters
        ----------
        t_force : np.array
            If the light curve has timestamps not in `t_force`, they will be
            removed; if there are timestamps in `t_force` that are not in the
            lightcurve, they will be added, with flux, flux uncertainty and
            weights set to zero.
        """
        # There must be a more efficient way to do this …
        # First add in times from master list that this AGN does not have,
        # assigning zero weight.
        for t in t_force:
            if t not in self.t:
                self.t = np.append(self.t, t)
                self.f = np.append(self.f, 0)
                self.df = np.append(self.df, 0)
                self.w = np.append(self.w, 0)
                self.idf = np.append(self.idf, 0)
        i = self.t.argsort()
        self.t = self.t[i]
        self.f = self.f[i]
        self.df = self.df[i]
        self.w = self.w[i]
        self.idf = self.idf[i]
        # Then remove times that are not in master list.
        rem = []
        for i, t in enumerate(self.t):
            if t not in t_force:
                rem.append(i)
        self.t = np.delete(self.t, rem)
        self.f = np.delete(self.f, rem)
        self.df = np.delete(self.df, rem)
        self.w = np.delete(self.w, rem)
        self.idf = np.delete(self.idf, rem)

    def bin(self, bin_width, in_place=False, err_method="quadrature",
            t0=-1, std_err=False):
        """Bin data points together.
        If there is a gap in the data larger than the bin width, then the next
        bin width will start where the data restart. Consequently, the bins are
        not necessarily evenly spaced.

        Parameters
        ----------
        bin_width : float
            The width of bins.
        in_place : boolean
            If True, then replace the data in this light curve with the binned
            version; otherwise, return a new light curve.
        err_method : str
            One of: "std" to use the standard deviation of all the points in the
            bin as the new error, "mean" to use the mean value of the errorbars
            in a bin divided by the square root of their number as the
            error, "quadrature" to add "std" and "mean" in
            quadrature and use that.
        std_err : boolean
            If True, divide the error by the number of points in each bin.
        """
        if t0 < 0:
            t0 = self.t[0]
        t = t0 - t0 % bin_width
        bin_t = []
        bin_f = []
        bin_df = []
        nz = np.nonzero(self.f)
        while t < self.t[-1]:
            i = np.where((self.t >= t) & (self.t < t + bin_width))
            n = len(i[0])
            if n == 0:
                t = self.t[(self.t > t).argmax()]
                t -= t % bin_width
            else:
                i_nz = [k for k in i[0] if k in nz[0]]
                bin_t.append(t + bin_width / 2)
                if len(i_nz) > 0:
                    bin_f.append(np.mean(self.f[i_nz]))
                    if err_method == "quadrature":
                        nn = self.f[i_nz].shape[0]
                        e_std = np.std(self.f[i_nz])
                        e_mean = np.mean(self.df[i_nz]) / np.sqrt(nn)
                        e_tot = np.sqrt(e_std**2 + e_mean**2 / nn)
                    elif err_method == "std":
                        e_tot = np.std(self.f[i_nz])
                    elif err_method == "mean":
                        e_tot = np.mean(self.df[i_nz])
                    else:
                        raise RuntimeError("The err_method parameter must be "
                                           "one of quadrature, std or mean")
                    if std_err:
                        e_tot /= np.sqrt(self.f[i_nz].shape[0])
                    bin_df.append(e_tot)
                else:
                    bin_f.append(0)
                    bin_df.append(0)
                t += bin_width
        bin_t = np.array(bin_t)
        bin_f = np.array(bin_f)
        bin_df = np.array(bin_df)
        if in_place:
            self.t = bin_t
            self.f = bin_f
            self.df = bin_df
            self.w = np.divide(1.0, self.df**2, out=np.zeros_like(self.df),
                               where=self.df != 0)
            self.idf = np.divide(1.0, self.df, out=np.zeros_like(self.df),
                                 where=self.df != 0)
            return self
        else:
            return self.__class__(bin_t, bin_f, bin_df, id=self.id,
                                  t_unit=self.t_unit, f_unit=self.f_unit)

    def write(self, dest, colhead=True, namehead=False, namehead_prefix=None,
              bspline=None, zero_weight=False, open_mode="w", header="",
              footer=""):
        """Write the lightcurve to a file.

        Parameters
        ----------
        dest : file-like object or `str`
            If a string is passed, then a new file is created and the lightcurve
            is written to it; if a file-like object is called, then the
            lightcurve is written to that object.
        colhead : bool, default=True
            If True, then print column-headers preceded by a hash (#),
        namehead : bool, default=False
            If True, then print the lightcurve id at the beginning, preceded by
            a hash (#).
        namehead_prefix : str, default=""
            Printed right before `namehead`, if `namehead` is True; useful for
            indexing sections if printing multiple lightcurves in sequence.
        bspline : int or bool, default=False
            If not `None`, then instead of writing the lightcurve, write the
            spline fit with knot spacing set by `bspline`; in this case, one
            value will be printed for every integer increment between the
            smallest and largest timestamp, inclusive.
        zero_weight : bool, default=False
            If True, then write even points with zero weight (`w` == 0).
        open_mode : str
            One of "a" or "w", to determine whether the `prefix`+`all.dat` is
            overwritten or appended to.
        header : str
            A string to write at the beginning.
        footer : str
            A string to write at the end.
        """
        fp = open(dest, open_mode) if isinstance(dest, str) else dest
        fp.write(header)
        if namehead:
            fp.write("# %s%s\n" % (namehead_prefix, self.id))
        if colhead:
            fp.write("# time flux d_flux weight\n")
        if bspline:
            s = self.bspline(bspline)
            if s is not None:
                nz = np.nonzero(self.f)
                nzt = self.t[nz]
                t = np.arange(nzt[0], nzt[-1] + 1, 1)
                b = s(t)
                for tt, bb in zip(t, b):
                    fp.write("%g %g\n" % (tt, bb))
            else:
                fp.write("# B-spline failed. Dummy data:")
                fp.write("0 0\n")
        else:
            for i in range(self.t.shape[0]):
                if self.w[i] or zero_weight:
                    fp.write("%g %g %g %g\n" % (self.t[i], self.f[i],
                                                self.df[i], self.w[i]))
        fp.write(footer)
        if isinstance(dest, str):
            fp.close()

    def bspline(self, knot_space, silent_fail=True):
        """Get a b-spline fit to the light curve.

        Parameters
        ----------
        knot_space : float
            The knot spacing for the b-spline.
        silent_fail : bool
            Sometimes the b-spline fails and a TypeError is thrown. If this is
            variable is True, then catch the error and just return `None`.

        Returns
        -------
        `scipy.interpolate.BSpline`, or `None` if the b-spline fails and
        `silent_fail` is True.
        """
        # We start with knots running the whole span even in the case where
        # there might be zero entries, because if we're doing this for an
        # ensemble, we'd like the knots to be all lined up.
        try:
            knot = np.arange(self.t[0] + knot_space, self.t[-1], knot_space)
        except IndexError:
            if silent_fail:
                return None
            else:
                raise

        # Only consider non-zero entries.
        nz = np.nonzero(self.f)
        nzt = self.t[nz]
        nzf = self.f[nz]
        nzw = self.w[nz]

        # Now remove knots if there are intervals with no data.
        rem = []
        for i in range(knot.shape[0] - 1):
            n_point = np.where(np.logical_and(nzt >= knot[i],
                                              nzt <= knot[i+1]))[0].shape[0]
            if n_point < 2:
                rem.append(i+1)
        knot = np.delete(knot, rem)
        if len(knot):
            if knot[0] < nzt[0] + knot_space:
                knot = knot[1:]
        if len(knot):
            if knot[-1] > nzt[-1] - knot_space:
                knot = knot[0:-1]
            
        try:
            tt, c, k = scipy.interpolate.splrep(nzt, nzf, nzw, t=knot)
        except (TypeError, ValueError):
            if silent_fail:
                return None
            else:
                raise
        return scipy.interpolate.BSpline(tt, c, k)

    def spline_filter(self, knot_space, in_place=False):
        """High pass filter the light curve by subtracting a best-fit spline.

        Parameters
        ----------
        knot_space : float
            The knot spacing for the b-spline.
        in_place : bool, default=True
            If True, then the light curve will be replaced with the filtered
            version. If False, a new class instance will be created with the
            filtered version and returned by this method.

        Returns
        -------
        If `in_place`=`False`, a `LightCurve` instance; otherwise `None`. If the
        bspline fails, return None.
        """
        s = self.bspline(knot_space)
        if s == None:
            if in_place:
                self.t = np.array([])
                self.f = np.array([])
                self.df = np.array([])
                self.w = np.array([])
                self.idf = np.array([])
            else:
                return None
        else:
            f = self.f - s(self.t)
            if in_place:
                self.f = f
                return self
            else:
                return self.__class__(self.t, f, self.df, id=self.id, 
                                      t_unit=self.t_unit, f_unit=self.f_unit)

    def f_nonzero(self):
        i = np.nonzero(self.f)
        return self.f[i]

    def df_nonzero(self):
        i = np.nonzero(self.df)
        return self.df[i]

    def lombscargle(self, remove_mean=True):
        nz = np.nonzero(self.f)
        nzt = self.t[nz]
        freq = np.linspace(1.0, (nzt[-1] - nzt[0]) / np.pi, nzt.shape[0] * 5)
        nzf = self.f[nz]
        if remove_mean:
            nzf -= nzf.mean()
        nzdf = self.df[nz]
        return lombscargle(nzt, nzf, freq, normalize=True) # weights=1/nzdf**2)


    def interpolate(self, in_place=False, interp_space=0.5, ret_mask=False):
        """Interpolate the light curve to a minimum spacing equal to 
        interp_space. 

        Parameters
        ----------
        in_place : bool
            If True, replace the current light curve with the interpolated light 
            curve. 
        interp_space: float
            The spacing of the regular grid of timestamps for interpolation. 
            Only used if `interpolate` is True. If the spacing between two 
            consecutive timestamps in the original light curve is larger than 
            `interp_space`, then the interpolation is performed.
        ret_mask: bool
            Return a mask for the original points of the light curve in the new
            interpolated curve. 

        Returns
        -------
        A LightCurve instance or `self` if `in_place` is True. If ret_mask is 
        True, return a tuple containing the LightCurve as well as a list 
        containing a mask for the original time stamps. 
        ret_org_time.     
        """
        if in_place:
            src_crv = self
        else:
            src_crv = copy.deepcopy(self)
        
        i = 0
        while i < len(src_crv.t) - 1:
            if src_crv.t[i+1] - src_crv.t[i] > interp_space:
                interp_t = np.arange(src_crv.t[i] + interp_space, 
                                     src_crv.t[i+1], step=interp_space)
                src_crv.t = np.insert(src_crv.t, i+1, interp_t)
                src_crv.f = np.insert(src_crv.f, i+1, 
                                      np.interp(interp_t, self.t, self.f))
                src_crv.df = np.insert(src_crv.df, i+1, 
                                       np.interp(interp_t, self.t, self.df))
                i += len(interp_t)
            i += 1

        if ret_mask:
            inter_mask = np.isin(src_crv.t, self.t)
            return src_crv, inter_mask

        return src_crv

        
    def simulate(self, timescale=10, cutoff_width=6, f_idx=-1.0,
                 min_n_t=5, n_realisation=1, in_place=False, return_fft=False,
                 return_raw=False, rseed_hash=None, t_range=None,
                 std=None, mean=None):
        """Create a synthetic light curve based on this light curve.

        The synthetic light curve is created from a power spectrum specified in
        the method parameters. It is given the same variance and mean as the
        input light curve and is sampled at the same timestamps and the points
        have a scatter consistent with the original uncertainties.

        Parameters
        ----------
        timescale : float
            The minimum timescale for the light curve. It defines a cutoff in
            frequency space, above which the power is zero (with a smooth
            transition to zero defined by `cutoff_width`.
        cutoff_width : float
            The frequency cutoff goes to zero as a cosine, with a width
            specified by this parameter, in units of the minimum Fourier
            frequency.
        f_idx : float
            Below the frequency cutoff, the power spectrum has a powerlaw shape,
            f**f_idx
        min_n_t : int
            If the number of timestamps for this lightcurve is less than
            `min_n_t`, returns None.
        n_realisation : int
            If > 1, then return a list of lightcurves that have the same
            shape but different random errors.
        in_place : bool
            If True, replace the current light curve with the simulation. This
            cannot be True if `n_realisation` > 1.
        return_fft : bool
            If True, then return the light curve in Fourier space that was used
            to generate it.
        return_raw : bool
            If True, then return the full light curve with no gaps or errobars.
        rseed_hash : int or None
            If not None, then set the random seed to the hash of the object name
            plus rseed_hash: this is done for generating the lightcurve, but the
            seed is reset randomly for drawing the scattered points around the
            lightcurve. This allows multiple realisations of the same underlying
            light curve.
        t_range : [float, float] or None
            If not None, the generate the light curve on t_range rather than the
            earliest and latest times in the actual light curve.
        std : float or None
            If not None, then set the variance of the curve to this value rather
            than using the variance of the original light curve.
        mean : float or None
            If not None, then set the mean of the curve to this value rather
            than using the mean of the original light curve. Note: you may get
            negative values in the light curve.

        Returns
        -------
        A LightCurve instance, or a list of LightCurve instances if
        `n_realization` > 1, or `self` if `in_place` is True, or an empty 
        LightCurve instance if `min_n_t` is not satisfied. If `return_fft` 
        is True, then return a tuple with the Fourier transform as the second 
        element and its frequencies as the third; if `return_raw` is True, then 
        return a tuple of timestamps and full, synthetic lightcurve.
        """

        if self.t.shape[0] < min_n_t:
            empty = LightCurve(np.array([]), np.array([]), np.array([]), 
                               id=self.id, t_unit=self.t_unit, 
                               f_unit=self.f_unit)
            if in_place:
                self = empty
                return self
            if n_realisation > 1:
                return [copy.deepcopy(empty) for _ in range(n_realisation)]
            return empty
        if timescale < 0:
            raise ValueError("The timescale cannot be negative.")

        if t_range:
            if t_range[0] > self.t[0] or t_range[1] < self.t[-1]:
                raise ValueError("The t_range must be equal to or larger "\
                                 "than the light curve's range.")
            n_day = int(t_range[1] - t_range[0]) + 2
        else:
            n_day = int(self.t[-1] - self.t[0]) + 2
        if timescale > 2:
            f_cut = 1.0 / timescale
        else:
            f_cut = 0
        if cutoff_width % 2 == 0:
            cutoff_width += 1

        if rseed_hash:
            np.random.seed((hash(self.id.name) + rseed_hash) % (2**32 - 1))

        # Create the frequency vector and a vector of random phases.
        fft_f = np.fft.rfftfreq(n_day)
        fft_phi = np.exp(1j * np.random.uniform(0, 2 * np.pi, size=fft_f.shape))

        # Figure out the indices for the lowpass filter (timescale cutoff).
        if timescale > 2:
            i_c = int(np.abs(fft_f - f_cut).argmin())
        else:
            i_c = fft_f.shape[0]
        i_0 = i_c - int(cutoff_width / 2)
        i = [j for j in range(max(i_0, 0), 
                              min(i_0 + cutoff_width, fft_f.shape[0]))]
        if len(i) > 0:
            i_m = np.max(i)
        else:
            i_m = fft_f.shape[0]
        i_w = cutoff_width - 1
        if i_w < 1:
            i_w = 1

        # Create the PSD: using 1/f noise as specified by f_idx, and with a
        # cosine-squared low-pass filter, with random phases.
        fft = np.zeros(fft_f.shape, dtype=complex)
        fft[1:] = fft_f[1:]**f_idx
        fft[i_m:] = 0.0
        fft[i] *= (np.cos(0.5 * np.pi * (i - np.float64(i_0)) / i_w)**2)
        fft *= fft_phi

        # FFT to get the synthetic light curve. Normalise it so that it has the
        # same average and variance as the original.
        syn_raw = np.fft.irfft(fft)
        if syn_raw.std() == 0:
            print("Note: %s has flat light curve." % self.id)
        elif std:
            syn_raw *= std / syn_raw.std()
        else:
            syn_raw *= self.f_nonzero().std() / syn_raw.std()

        if mean:
            syn_raw += mean
        else:
            syn_raw += self.f_nonzero().mean()

            # Make sure it is positive!
            syn_raw -= min(0, np.min(syn_raw))
        
        if t_range:
            t = np.arange(t_range[0], t_range[1] + 1.0, 1.0)
        else:
            t = np.arange(self.t[0], self.t[-1] + 1.0, 1.0)

        ret = self.simulate_with_input(t, syn_raw, n_realisation, in_place,
                                       return_raw)
        if return_fft and return_raw:
            raise RuntimeError("You cannot return both FFT and raw.")
        if return_fft:
            return ret, fft, fft_f
        else:
            return ret

    def simulate_with_input(self, t_input, lightcurve_input, n_realisation=1,
                            in_place=False, return_raw=False, rseed_hash=None):
        """Given an input light curve, create a version with the same noise
        properties and gaps as the real light curve.

        Parameters
        ----------
        t : np.array
            The input timestamps.
        input_lightcurve : np.array
            The input light curves.
        n_realisation : int
            If > 1, then return a list of lightcurves that have the same
            shape but different random errors.
        in_place : bool
            If True, replace the current light curve with the simulation. This
            cannot be True if `n_realisation` > 1.
        return_raw : bool
            If True, then return the input.
        rseed_hash : int or None
            If not None, then set the random seed to the hash of the object name
            plus rseed_hash: this is done for generating the lightcurve, but the
            seed is reset randomly for drawing the scattered points around the
            lightcurve. This allows multiple realisations of the same underlying
            light curve.    

        Returns
        -------
        A LightCurve instance, or a list of LightCurve instances if
        `n_realization` > 1, or `self` if `in_place` is True, or None if
        `min_n_t` is not satisfied. Ff `return_raw` is True, then return a tuple
        of timestamps and full, synthetic lightcurve.
        """
        # Create a simulated replacement by drawing around the synthetic light
        # curve with the original light curves uncertainties.
        if rseed_hash:
            np.random.seed((hash(self.id.name) + rseed_hash) % (2**32 - 1))
        else:
            np.random.seed()
        assert(n_realisation > 0)

        if (
            self.t.shape[0] == 0 
            or t_input.size == 0 
            or lightcurve_input.size == 0
        ):
            empty = self.__class__(np.array([]), np.array([]), np.array([]),
                                   id=self.id, t_unit=self.t_unit,
                                   f_unit=self.f_unit)
            if in_place:
                self.t = empty.t
                self.f = empty.f
                self.df = empty.df
                self.w = empty.w
                self.idf = empty.idf
                return self
            if n_realisation > 1:
                return [copy.deepcopy(empty) for _ in range(n_realisation)]
            return empty

        i = (self.t - t_input[0]).astype(int)
        if in_place == False:
            if n_realisation > 1:
                ret = []
                for r in range(n_realisation):
                    syn = lightcurve_input[i] + np.random.normal(0, self.df)
                    ret.append(self.__class__(self.t, syn, self.df, self.id,
                                              self.t_unit, self.f_unit))
            else:
                syn = lightcurve_input[i] + np.random.normal(0, self.df)
                ret = self.__class__(self.t, syn, self.df, self.id,
                                     self.t_unit, self.f_unit)
        else:
            assert(n_realisation == 1)
            self.f = lightcurve_input[i] + np.random.normal(0, self.df)

            # When the timestamps have been forced/aligned in an ensemble,
            # there will be points with no data; make sure these still have no
            # data.
            j = np.nonzero(self.df == 0)
            self.f[j] = 0
            ret = self
        if return_raw:
            return ret, t_input, lightcurve_input
        else:
            return ret

    def sim_tk(self, timescale=10, cutoff_width=6, f_idx=-1.0, min_n_t=5, 
               n_realisation=1, in_place=False, return_fft=False,
               return_raw=False, rseed_hash=None, t_range=None, std=None, 
               mean=None, interpolate=True, interp_space=0.5, rescale=True):
        """Create a synthetic light curve based on this light curve using the 
        Timmer and König (1995) algorithm [TJ95]

        Parameters
        ----------
        timescale : float
            The minimum timescale for the light curve. It defines a cutoff in
            frequency space, above which the power is zero (with a smooth
            transition to zero defined by `cutoff_width`.
        cutoff_width : float
            The frequency cutoff goes to zero as a cosine, with a width
            specified by this parameter, in units of the minimum Fourier
            frequency.
        f_idx : float
            Below the frequency cutoff, the power spectrum has a powerlaw shape,
            f**f_idx
        min_n_t : int
            If the number of timestamps for this lightcurve is less than
            `min_n_t`, returns None.
        n_realisation : int
            If > 1, then return a list of lightcurves that have the same
            shape but different random errors.
        in_place : bool
            If True, replace the current light curve with the simulation. This
            cannot be True if `n_realisation` > 1.
        return_fft : bool
            If True, then return the light curve in Fourier space that was used
            to generate it.
        return_raw : bool
            If True, then return the full light curve with no gaps or errobars.
        rseed_hash : int or None
            If not None, then set the random seed to the hash of the object name
            plus rseed_hash: this is done for generating the lightcurve, but the
            seed is reset randomly for drawing the scattered points around the
            lightcurve. This allows multiple realisations of the same underlying
            light curve.
        t_range : [float, float] or None
            If not None, the generate the light curve on t_range rather than the
            earliest and latest times in the actual light curve.
        std : float or None
            If not None, then set the variance of the curve to this value rather
            than using the variance of the original light curve.
        mean : float or None
            If not None, then set the mean of the curve to this value rather
            than using the mean of the original light curve. Note: you may get
            negative values in the light curve.
        interpolate : bool
            If True, then the input light curve is linearly interpolated to a
            regular grid of timestamps before applying the EMP13 algorithm, and 
            the output light curve is sampled at the same regular timestamps. If
            False, then the EMP13 algorithm is applied to the original light 
            curve, and the output light curve is sampled at the same timestamps
            as the original light curve.
        interp_space : float
            The spacing of the regular grid of timestamps for interpolation. 
            Only used if `interpolate` is True. If the spacing between two 
            consecutive timestamps in the original light curve is larger than 
            `interp_space`, then the interpolation is performed.
        rescale : bool
            If True, rescale the outputted time-series to match the mean and std
            of the source light curve, or user defined mean and / or std

        Returns
        -------
        A LightCurve instance, or a list of LightCurve instances if
        `n_realization` > 1, or `self` if `in_place` is True, or an empty 
        LightCurve instance if `min_n_t` is not satisfied. If `return_fft` 
        is True, then return a tuple with the Fourier transform as the second 
        element and its frequencies as the third; if `return_raw` is True, then 
        return a tuple of timestamps and full, synthetic lightcurve.
        """
        if self.t.shape[0] < min_n_t:
            empty = LightCurve(np.array([]), np.array([]), np.array([]), 
                               id=self.id, t_unit=self.t_unit, 
                               f_unit=self.f_unit)
            if in_place:
                self = empty
            return empty
        if timescale < 0:
            raise ValueError("The timescale cannot be negative.")
        
        if t_range:
            if t_range[0] > self.t[0] or t_range[1] < self.t[-1]:
                raise ValueError("The t_range must be equal to or larger "\
                                 "than the light curve's range.")
            n_day = int(t_range[1] - t_range[0]) + 2
        else:
            n_day = int(self.t[-1] - self.t[0]) + 2
        if timescale > 2:
            f_cut = 1.0 / timescale
        else:
            f_cut = 0
        if cutoff_width % 2 == 0:
            cutoff_width += 1

        if rseed_hash:
            np.random.seed((hash(self.id.name) + rseed_hash) % (2**32 - 1))

        if n_realisation > 1:
            assert(in_place == False)
            sim_list = []
            for r in range(n_realisation):
                args = [timescale, cutoff_width, f_idx, min_n_t, 1, False,
                        return_fft, return_raw, rseed_hash, t_range, std, mean,
                        interpolate, interp_space]
                sim_list.append(self.sim_tk(*args))
            return sim_list

        if interpolate:
            sim_source = self.interpolate()
        else:
            sim_source = copy.deepcopy(self)

        # Periodogram is used here but perhaps signal.welch is better?
        src_PSD = signal.periodogram(sim_source.f, fs=0.5)
        sim_freq = src_PSD[1]

        sim_reals = np.random.normal(0, 1, size=sim_freq.shape) * np.sqrt(sim_freq / 2)
        sim_imags = np.random.normal(0, 1, size=sim_freq.shape) * np.sqrt(sim_freq / 2) 
        sim_freq = sim_reals + 1j * sim_imags

        if len(sim_source.t)%2 == 0:
            sim_freq[-1] = np.real(sim_freq[-1])  # Nyquist frequency must be real
            sim_freq = np.concatenate([sim_freq, np.conj(sim_freq[-2:0:-1])])
        else:
            sim_freq = np.concatenate([sim_freq, np.conj(sim_freq[-1:0:-1])])

        art_crv_f = np.fft.ifft(sim_freq).real
        
        if interpolate:
            inter_mask = np.isin(sim_source.t, self.t)
            sim_source.t = sim_source.t[inter_mask]
            sim_source.f = art_crv_f[inter_mask]
            sim_source.df = sim_source.df[inter_mask]
        else:
            sim_source.f = art_crv_f

        if rescale:
            # Rescale the light curve to match with the source
            if mean:
                scale_mean = mean
            else:
                scale_mean = np.mean(self.f)

            if std:
                scale_std = std
            else:
                scale_std = np.std(self.f)

            scale_factor = scale_std / np.std(sim_source.f)
            sim_source.f = sim_source.f * scale_factor + scale_mean
        return sim_source
    
    def sim_emp(self, timescale=10, cutoff_width=6, f_idx=-1.0, min_n_t=5, 
                n_realisation=1, in_place=False, return_fft=False,
                return_raw=False, rseed_hash=None, t_range=None, std=None, 
                mean=None, max_iter=1000, epsilon=1e-5, interpolate=True,
                interp_space=0.5):
        """Create a synthetic light curve based on this light curve using the 
        Emmanoulopoulos et al. (2013) algorithm [EMP13].

        Parameters
        ----------
        timescale : float
            The minimum timescale for the light curve. It defines a cutoff in
            frequency space, above which the power is zero (with a smooth
            transition to zero defined by `cutoff_width`.
        cutoff_width : float
            The frequency cutoff goes to zero as a cosine, with a width
            specified by this parameter, in units of the minimum Fourier
            frequency.
        f_idx : float
            Below the frequency cutoff, the power spectrum has a powerlaw shape,
            f**f_idx
        min_n_t : int
            If the number of timestamps for this lightcurve is less than
            `min_n_t`, returns None.
        n_realisation : int
            If > 1, then return a list of lightcurves that have the same
            shape but different random errors.
        in_place : bool
            If True, replace the current light curve with the simulation. This
            cannot be True if `n_realisation` > 1.
        return_fft : bool
            If True, then return the light curve in Fourier space that was used
            to generate it.
        return_raw : bool
            If True, then return the full light curve with no gaps or errobars.
        rseed_hash : int or None
            If not None, then set the random seed to the hash of the object name
            plus rseed_hash: this is done for generating the lightcurve, but the
            seed is reset randomly for drawing the scattered points around the
            lightcurve. This allows multiple realisations of the same underlying
            light curve.
        t_range: [float, float] or None
            If not None, the generate the light curve on t_range rather than the
            earliest and latest times in the actual light curve.
        std : float or None
            If not None, then set the variance of the curve to this value rather
            than using the variance of the original light curve.
        mean : float or None
            If not None, then set the mean of the curve to this value rather
            than using the mean of the original light curve. Note: you may get
            negative values in the light curve.
        max_iter : int
            The maximum number of iterations to perform in the EMP13 algorithm. 
            If the algorithm has not converged after this many iterations, then 
            the current version of the light curve is returned, with a warning.
        epsilon : float
            The EMP13 algorithm is considered to have converged when the maximum
            difference between the light curve in successive iterations is less
            than `epsilon` times the standard deviation of the light curve.
        interpolate : bool
            If True, then the input light curve is linearly interpolated to a
            regular grid of timestamps before applying the EMP13 algorithm, and 
            the output light curve is sampled at the same regular timestamps. If
            False, then the EMP13 algorithm is applied to the original light 
            curve, and the output light curve is sampled at the same timestamps
            as the original light curve.
        interp_space : float
            The spacing of the regular grid of timestamps for interpolation. 
            Only used if `interpolate` is True. If the spacing between two 
            consecutive timestamps in the original light curve is larger than 
            `interp_space`, then the interpolation is performed.

        Returns
        -------
        A LightCurve instance, or a list of LightCurve instances if
        `n_realization` > 1, or `self` if `in_place` is True, or an empty 
        LightCurve instance if `min_n_t` is not satisfied. If `return_fft` 
        is True, then return a tuple with the Fourier transform as the second 
        element and its frequencies as the third; if `return_raw` is True, then 
        return a tuple of timestamps and full, synthetic lightcurve.
        """
        if self.t.shape[0] < min_n_t:
            empty = LightCurve(np.array([]), np.array([]), np.array([]), 
                               id=self.id, t_unit=self.t_unit, 
                               f_unit=self.f_unit)
            if in_place:
                self = empty
            return empty
        if timescale < 0:
            raise ValueError("The timescale cannot be negative.")
        
        if t_range:
            if t_range[0] > self.t[0] or t_range[1] < self.t[-1]:
                raise ValueError("The t_range must be equal to or larger "\
                                 "than the light curve's range.")
            n_day = int(t_range[1] - t_range[0]) + 2
        else:
            n_day = int(self.t[-1] - self.t[0]) + 2
        if timescale > 2:
            f_cut = 1.0 / timescale
        else:
            f_cut = 0
        if cutoff_width % 2 == 0:
            cutoff_width += 1

        if rseed_hash:
            np.random.seed((hash(self.id.name) + rseed_hash) % (2**32 - 1))

        if n_realisation > 1:
            assert(in_place == False)
            sim_list = []
            for r in range(n_realisation):
                args = [timescale, cutoff_width, f_idx, min_n_t, 1, False,
                        return_fft, return_raw, rseed_hash, t_range, std, mean,
                        max_iter, epsilon, interpolate, interp_space]
                sim_list.append(self.sim_emp(*args))
            return sim_list
        
        if interpolate:
            sim_source = self.interpolate()
        else:
            sim_source = copy.deepcopy(self)
        
        tk_95 = sim_source.simulate(timescale=timescale, 
                                    cutoff_width=cutoff_width, f_idx=f_idx, 
                                    min_n_t=min_n_t, n_realisation=1, 
                                    in_place=False, return_fft=False, 
                                    return_raw=False, rseed_hash=None, 
                                    t_range=t_range, std=std, mean=mean)
        x_norm = tk_95.f
        Amp_norm = np.abs(np.fft.fft(x_norm))
        # Generate N psedo-random numbers from the PDF of the source curve 
        # to form a white noise data set
        x_sim_k = np.random.choice(sim_source.f, size=len(sim_source.f))
        # Currently the PDF of the interpolated source is use, but would it 
        # potentially be better to use the PDF of the original uninterpolated 
        # data?

        converged = False
        iteration = 0

        while not converged and iteration < max_iter:
            iteration += 1

            #if lomb_scargle:
            #    Amp_norm = np.abs(x_norm.lombscargle())
            #    phi_sim_k = np.angle(np.fft.fft(x_sim_k))
            #else:
            phi_sim_k = np.angle(np.fft.fft(x_sim_k))

            freq_adj = (Amp_norm * np.cos(phi_sim_k) + 
                        1j * Amp_norm * np.sin(phi_sim_k))
            x_sim_adj = np.fft.ifft(freq_adj).real
            #if lomb_scargle:
            #    x_sim_adj = np.interp(sim_source.t, np.arange(n_day), x_sim_adj)

            adj_ind = np.argsort(x_sim_adj)
            sim_ind = np.argsort(x_sim_k)
            x_sim_k_new = copy.deepcopy(x_sim_adj)
            x_sim_k_new[adj_ind] = x_sim_k[sim_ind]

            if np.max(x_sim_k_new - x_sim_k) < epsilon * np.std(x_sim_k):
                converged = True
            x_sim_k = x_sim_k_new
        
        if converged == False:
            warnings.warn("EMP13 algorithm did not converge after %d iterations." % max_iter)
            return self
        
        if interpolate:
            inter_mask = np.isin(sim_source.t, self.t)
            sim_source.t = sim_source.t[inter_mask]
            sim_source.f = x_sim_k[inter_mask]
            sim_source.df = sim_source.df[inter_mask]
        else:
            sim_source.f = x_sim_k

        if in_place:
            self = sim_source

        ret = sim_source if not in_place else self

        if return_raw:
            return sim_source.t, sim_source.f
        elif return_fft:
            return ret, np.fft.fft(sim_source.f), np.fft.fftfreq(len(sim_source.f))
        else:
            return ret


class LightCurveEnsemble(object):
    """Stores and analyses groups of light curves.

    Parameters
    ----------
    lightcurve : list[LightCurve]
        The list of light curves. Deep copies will be made.
    align : bool
        If True, then all the light curves will be altered to have the same
        length that includes all the timestamps from the ensemble. If a
        lightcurve does not have a flux measurement at a given timestamp, its
        flux, flux uncertainty and weight are set to zero.
    min_t_n : int
        If `align` is True, then if the number of light curves with a flux
        measurement at a given time is smaller than `min_t_n`, that
        timestamp will be cut from all lightcurves.
    min_length : int
        Any light curve with fewer than `min_length` measurements will be
        removed.
    time_range : (float, float)
        The minimum and maximum times (inclusive) to keep in the light curves;
        points outside this bound will be removed.
    remove_mode : "delete" or "None"
        If "delete", then any light curves that are rejected from the ensemble
        are deleted. If "None", then a rejected light curve results in the
        resulting entry in the `lightcurve` attribute being set to `None`.
    executor : concurrent.futures.Executor or None
        If not None, then use this executor to parallelise the simulations. 

    Attributes
    ----------
    lightcurve : list[LightCurve]
        The light curves in the ensemble.
    t : np.array
        If the object was initialised with `align`=`True`, then this is the
        common list of timestamps; otherwise `None`.
    t_n : np.array
        If the object was initialised with `align`=`True`, the number of light
        curves with a measurement at a given timestamp `t`; otherwise `None`.
    rem_id : list[str]
        If light curves were removed from the ensemble, their IDs are listed
        here.
    """
    def __init__(self, lightcurve, align=True, min_t_n=1,
                 min_length=1, time_range=(0,np.inf), remove_mode="delete",
                 mean_range=(-np.inf, np.inf), executor=None):
        self.lightcurve = [copy.deepcopy(lc) for lc in lightcurve]
        self.t = None
        self.t_n = None
        self.rem_id = []
        self._name = None
        self.executor = executor
        self.remove_mode = remove_mode
        self.aligned = align
        
        if align:
            # Find all possible times. Our algorithm is probably not as 
            # efficient as it could be, but oh well …
            self.t = []
            self.t_n = []
            for i, lc in enumerate(self.lightcurve):
                if lc is None:
                    self.lightcurve[i] = LightCurve(np.array([]), np.array([]), 
                                                    np.array([]))
                    continue
                for t in lc.t:
                    if t < time_range[0] or t > time_range[1]:
                        continue
                    try:
                        i = self.t.index(t)
                        self.t_n[i] += 1
                    except ValueError:
                        self.t.append(t)
                        self.t_n.append(1)

            # Sort, and then only keep times with at least N entries.
            i = np.array(self.t).argsort()
            self.t = np.array(self.t)[i]
            self.t_n = np.array(self.t_n)[i]
            i = self.t_n >= min_t_n
            self.t = self.t[i]
            self.t_n = self.t_n[i]

        # Add missing times to all light curves with zero weight (if times are
        # being aligned, but remove light curves with too few measurements.
        rem = []
        for i, lc in enumerate(self.lightcurve):
            if lc is None:
                self.lightcurve[i] = LightCurve(np.array([]), np.array([]), 
                                                np.array([]))
                continue
            if align:
                lc.force_times(self.t)
                if self.t.shape[0] - np.count_nonzero(lc.f == 0) < min_length:
                    rem.append(i)
                    self.rem_id.append(lc.id)
            else:
                if lc.t.shape[0] < min_length:
                    rem.append(i)
                    self.rem_id.append(lc.id)
        if remove_mode == "delete":
            for r in sorted(rem, reverse=True):
                del self.lightcurve[r]
        else:
            for r in rem:
                self.lightcurve[r] = LightCurve(np.array([]), np.array([]), 
                                                np.array([]), 
                                                id=self.lightcurve[r].id)

        # Remove light curves if the mean is out of range.
        rem = []
        for i, lc in enumerate(self.lightcurve):
            if lc is None:
                continue
            if len(lc.f) == 0:
                continue
            m = lc.f_nonzero().mean()
            if m < mean_range[0] or m > mean_range[1]:
                rem.append(i)
                self.rem_id.append(lc.id)
        if remove_mode == "delete":
            for r in sorted(rem, reverse=True):
                del self.lightcurve[r]
        else:
            for r in rem:
                self.lightcurve[r] = LightCurve(np.array([]), np.array([]), 
                                                np.array([]), 
                                                id=self.lightcurve[r].id)

    @classmethod
    def from_path(cls, path, align=True, min_t_n=1, min_length=1,
                  time_range=(0,np.inf), freq=None, ar=None,
                  pattern="*_{freq}_{ar}.dat", omit=[], mask=True,
                  parse_name=True, executor=None):
        """Create a light curve ensemble from a directory.
        The parameters are the same as for the regular class initaliser and the
        `read_all()` method.
        """
        lc = read_all(path, freq, ar, pattern, omit, mask, parse_name, 
                      time_range=time_range, executor=executor)
        return cls(lc, align, min_t_n, min_length, time_range, 
                   executor=executor)

    def simulate(self, timescale=10, cutoff_width=6, f_idx=-1.0,
                 min_n_t=5, n_realisation=1, in_place=False, rseed_hash=None,
                 t_range=None, std=None, mean=None):
        """Create an ensemple synthetic light curve based on this ensemble.

        The synthetic light curves are constructed as described in the
        `LightCurve.simulate` docstring.

        Parameters
        ----------
        timescale : float or array of floats
            The minimum timescale for the light curve. It defines a cutoff in
            frequency space, above which the power is zero (with a smooth
            transition to zero defined by `cutoff_width`. If an array, one
            timescale per light curve is expected.
        cutoff_width : float
            The frequency cutoff goes to zero as a cosine, with a width
            specified by this parameter, in units of the minimum Fourier
            frequency.
        f_idx : float or array of floats
            Below the frequency cutoff, the power spectrum has a powerlaw shape,
            f**f_idx. If an array, one value per light curve is expected.
        min_n_t : int
            If the number of timestamps for a lightcurve is less than
            `min_n_t`, it is listed as `None`.
        n_realisation : int
            If > 1, then return a list of ensembles, where the underlying
            light curves do not vary from ensemble to ensemble but have
            different, random errors.
        in_place : bool
            If True, replace the current light curve with the simulation. This
            cannot be True if `n_realisation` > 1.
        rseed_hash : int or None
            If not None, then set the random seed to the hash of the object name
            plus rseed_hash: this is done for generating the lightcurve, but the
            seed is reset randomly for drawing the scattered points around the
            lightcurve. This allows multiple realisations of the same underlying
            light curve.
        std: float or [float] or None
            If not None, then set the variance of the curve to this value rather
            than using the variance of the original light curve. If an array,
            there should be one per light curve in the ensemble.
        mean: float or [float] or None
            If not None, then set the mean of the curve to this value rather
            than using the mean of the original light curve. Note: you may get
            negative values in the light curves. If an array, there should be
            one per light curve in the ensemble.

        Returns
        -------
        A LightCurveEnsemble instance, or a list of LightCurveEnsemble 
        instances if `n_realization` > 1, or `self` if `in_place` is True.
        """
        # Errors
        if isinstance(std, list):
            if len(std) != len(self.lightcurve):
                raise ValueError("The number of std's must equal the "
                                 "number of light curves.")
        if isinstance(mean, list):
            if len(mean) != len(self.lightcurve):
                raise ValueError("The number of means must equal the "
                                 "number of light curves.")
        if isinstance(timescale, list):
            if len(timescale) != len(self.lightcurve):
                raise ValueError("The number of timescales must equal the "
                                 "number of light curves.")
        if isinstance(f_idx, list):
            if len(f_idx) != len(self.lightcurve):
                raise ValueError("The number of f_idx's must equal the "
                                 "number of light curves.")
        
        if not isinstance(timescale, list):
            timescale = [timescale] * len(self.lightcurve)
        if not isinstance(f_idx, list):
            f_idx = [f_idx] * len(self.lightcurve)
        if not isinstance(mean, list):
            mean = [mean] * len(self.lightcurve)
        if not isinstance(std, list):
            std = [std] * len(self.lightcurve)
            
        if in_place == False:
            sim_l = []
            # A collection of simulated lightcurves, one for each light curve in
            # the ensemble

            if self.executor is not None:
                executor = self.executor
                args = [self.lightcurve, timescale, repeat(cutoff_width), f_idx, 
                        repeat(min_n_t), repeat(n_realisation), 
                        repeat(in_place), repeat(False), repeat(False), 
                        repeat(rseed_hash), repeat(t_range), std, mean]
                chunk_s = max(1, int(len(self.lightcurve) / 
                                     (2 * executor._max_workers)))
                sim_l = np.array(list(executor.map(LightCurve.simulate, *args,
                                              chunksize=chunk_s)))
                # Using chunksize = N / (K * C) to optimize run time
                # N total iterations, K cores available, C constant factor 
                # (here set to 2)
            else:
                for l, ts, ff, sstd, mmean in \
                    zip(self.lightcurve, timescale, f_idx, std, mean):
                    sim_l.append(l.simulate(ts, cutoff_width, ff, min_n_t,
                                            n_realisation, 
                                            rseed_hash=rseed_hash,
                                            t_range=t_range, std=sstd, 
                                            mean=mmean))
                sim_l = np.array(sim_l)
                    
            if n_realisation == 1:
                ret = self.__class__(sim_l, align=False, min_length=0,
                                     remove_mode="None", executor=self.executor)
                ret.aligned = self.aligned
                return ret

            ensembles = []
            
            if self.executor is not None:
                executor = self.executor
                chunk_s = max(1, int(len(sim_l) / (2 * executor._max_workers * 
                                                   n_realisation)))
                ensemble_reals = np.transpose(sim_l) 
                # sim_l is a list of the same underlying light curve with 
                # different random errors, so we can just transpose it to get
                # the r-th realisation of each light curve
                ensembles = list(executor.map(_make_ensemble, ensemble_reals, 
                                              repeat(self.aligned), 
                                              chunksize=chunk_s))
            else:    
                for r in range(n_realisation):
                    # Get the r-th realisation of each light curve
                    ensemble_reals = sim_l[:,r] 
                    ret = self.__class__(ensemble_reals, align=False,
                                         min_length=0, remove_mode="None",
                                         executor=self.executor)
                    ret.aligned = self.aligned
                    ensembles.append(ret)
                    
            return ensembles
        else:
            if self.executor is not None:
                executor = self.executor
                args = [self.lightcurve, timescale, repeat(cutoff_width), f_idx, 
                        repeat(min_n_t), repeat(n_realisation), 
                        repeat(in_place), repeat(False), repeat(False), 
                        repeat(rseed_hash), repeat(t_range), std, mean]
                chunk_s = max(1, int(len(self.lightcurve) / 
                                        (2 * executor._max_workers)))
                executor.map(LightCurve.simulate, *args,
                             chunksize=chunk_s)
            else:
                for l, ts, ff, sstd, mmean in \
                    zip(self.lightcurve, timescale, f_idx, std, mean):
                    l.simulate(ts, cutoff_width, ff, min_n_t, 1, True,
                                rseed_hash=rseed_hash, t_range=t_range,
                                std=sstd, mean=mmean)
            return self

    def sim_emp(self, timescale=10, cutoff_width=6, f_idx=-1.0, min_n_t=5, 
                n_realisation=1, in_place=False, rseed_hash=None, t_range=None, 
                std=None, mean=None, max_iter=1000, epsilon=1e-5, 
                interpolate=True, interp_space=0.5):
        """Create an ensemble synthetic light curve based on this ensemble, 
        using the Emmanoulopoulos et al. (2013) algorithm [EMP13].

        The synthetic light curves are constructed as described in the
        `LightCurve.simulate` docstring.

        Parameters
        ----------
        timescale : float or array of floats
            The minimum timescale for the light curve. It defines a cutoff in
            frequency space, above which the power is zero (with a smooth
            transition to zero defined by `cutoff_width`. If an array, one
            timescale per light curve is expected.
        cutoff_width : float
            The frequency cutoff goes to zero as a cosine, with a width
            specified by this parameter, in units of the minimum Fourier
            frequency.
        f_idx : float or array of floats
            Below the frequency cutoff, the power spectrum has a powerlaw shape,
            f**f_idx. If an array, one value per light curve is expected.
        min_n_t : int
            If the number of timestamps for a lightcurve is less than
            `min_n_t`, it is listed as `None`.
        n_realisation : int
            If > 1, then return a list of ensembles, where the underlying
            light curves do not vary from ensemble to ensemble but have
            different, random errors.
        in_place : bool
            If True, replace the current light curve with the simulation. This
            cannot be True if `n_realisation` > 1.
        rseed_hash : int or None
            If not None, then set the random seed to the hash of the object name
            plus rseed_hash: this is done for generating the lightcurve, but the
            seed is reset randomly for drawing the scattered points around the
            lightcurve. This allows multiple realisations of the same underlying
            light curve.
        std: float or [float] or None
            If not None, then set the variance of the curve to this value rather
            than using the variance of the original light curve. If an array,
            there should be one per light curve in the ensemble.
        mean: float or [float] or None
            If not None, then set the mean of the curve to this value rather
            than using the mean of the original light curve. Note: you may get
            negative values in the light curves. If an array, there should be
            one per light curve in the ensemble.
        max_iter: int
            The maximum number of iterations to perform in the EMP13 algorithm. 
            If the algorithm has not converged after this many iterations, then 
            the current version of the light curve is returned, with a warning.
        epsilon: float
            The EMP13 algorithm is considered to have converged when the maximum
            difference between the light curve in successive iterations is less
            than `epsilon` times the standard deviation of the light curve.
        interpolate: bool
            If True, then the input light curve is linearly interpolated to a
            regular grid of timestamps before applying the EMP13 algorithm, and 
            the output light curve is sampled at the same regular timestamps. If
            False, then the EMP13 algorithm is applied to the original light 
            curve, and the output light curve is sampled at the same timestamps
            as the original light curve.
        interp_space: float
            The spacing of the regular grid of timestamps for interpolation. 
            Only used if `interpolate` is True. If the spacing between two 
            consecutive timestamps in the original light curve is larger than 
            `interp_space`, then the interpolation is performed.

        Returns
        -------
        A LightCurveEnsemble instance, or a list of LightCurveEnsemble 
        instances if `n_realization` > 1, or `self` if `in_place` is True.
        """
        # Errors
        if isinstance(std, list):
            if len(std) != len(self.lightcurve):
                raise ValueError("The number of std's must equal the "
                                 "number of light curves.")
        if isinstance(mean, list):
            if len(mean) != len(self.lightcurve):
                raise ValueError("The number of means must equal the "
                                 "number of light curves.")
        if isinstance(timescale, list):
            if len(timescale) != len(self.lightcurve):
                raise ValueError("The number of timescales must equal the "
                                 "number of light curves.")
        if isinstance(f_idx, list):
            if len(f_idx) != len(self.lightcurve):
                raise ValueError("The number of f_idx's must equal the "
                                 "number of light curves.")
        
        if not isinstance(timescale, list):
            timescale = [timescale] * len(self.lightcurve)
        if not isinstance(f_idx, list):
            f_idx = [f_idx] * len(self.lightcurve)
        if not isinstance(mean, list):
            mean = [mean] * len(self.lightcurve)
        if not isinstance(std, list):
            std = [std] * len(self.lightcurve)
            
        if in_place == False:
            sim_l = []
            # A collection of simulated lightcurves, one for each light curve in
            # the ensemble

            if self.executor is not None:
                executor = self.executor
                args = [self.lightcurve, timescale, repeat(cutoff_width), f_idx, 
                        repeat(min_n_t), repeat(n_realisation), 
                        repeat(in_place), repeat(False), repeat(False), 
                        repeat(rseed_hash), repeat(t_range), std, mean, 
                        repeat(max_iter), repeat(epsilon), repeat(interpolate), 
                        repeat(interp_space)]
                chunk_s = max(1, int(len(self.lightcurve) / 
                                     (2 * executor._max_workers)))
                sim_l = np.array(list(executor.map(LightCurve.sim_emp, *args,
                                                   chunksize=chunk_s)))
                # Using chunksize = N / (K * C) to optimize run time
                # N total iterations, K cores available, C constant factor 
                # (here set to 2)
            else:
                for l, ts, ff, sstd, mmean in \
                    zip(self.lightcurve, timescale, f_idx, std, mean):
                    args = [ts, cutoff_width, ff, min_n_t, n_realisation,
                            rseed_hash, t_range, sstd, mmean, max_iter, 
                            epsilon, interpolate, interp_space]
                    sim_l.append(l.sim_emp(*args))

                sim_l = np.array(sim_l)
                    
            if n_realisation == 1:
                ret = self.__class__(sim_l, align=False, min_length=0,
                                     remove_mode="None", executor=self.executor)
                ret.aligned = self.aligned
                return ret

            ensembles = []
            
            if self.executor is not None:
                executor = self.executor
                chunk_s = max(1, int(len(sim_l) / (2 * executor._max_workers * 
                                                   n_realisation)))
                ensemble_reals = np.transpose(sim_l) 
                # sim_l is a list of the same underlying light curve with 
                # different random errors, so we can just transpose it to get
                # the r-th realisation of each light curve
                ensembles = list(executor.map(_make_ensemble, ensemble_reals, 
                                              repeat(self.aligned), 
                                              chunksize=chunk_s))
            else:    
                for r in range(n_realisation):
                    # Get the r-th realisation of each light curve
                    ensemble_reals = sim_l[:,r] 
                    ret = self.__class__(ensemble_reals, align=False,
                                         min_length=0, remove_mode="None",
                                         executor=self.executor)
                    ret.aligned = self.aligned
                    ensembles.append(ret)
                    
            return ensembles
        else:
            if self.executor is not None:
                executor = self.executor
                args = [self.lightcurve, timescale, repeat(cutoff_width), f_idx, 
                        repeat(min_n_t), repeat(n_realisation), 
                        repeat(in_place), repeat(False), repeat(False), 
                        repeat(rseed_hash), repeat(t_range), std, mean, 
                        repeat(max_iter), repeat(epsilon), repeat(interpolate), 
                        repeat(interp_space)]
                chunk_s = max(1, int(len(self.lightcurve) / 
                                        (2 * executor._max_workers)))
                executor.map(LightCurve.sim_emp, *args,
                             chunksize=chunk_s)
            else:
                for l, ts, ff, sstd, mmean in \
                    zip(self.lightcurve, timescale, f_idx, std, mean):
                    l.sim_emp(ts, cutoff_width, ff, min_n_t, 1, True,
                              rseed_hash=rseed_hash, t_range=t_range, std=sstd, 
                              mean=mmean, max_iter=max_iter, epsilon=epsilon,
                              interpolate=interpolate, 
                              interp_space=interp_space)
            return self

    def collapse(self, id=None, t_unit=None, f_unit=None, duplicate_t=None):
        """Collapse all the lightcurves into a single lightcurve.

        id: LightCurveID, default=`None`
            See the docstring for the LightCurve constructor. If set to `None`,
            use the value from the first light curve in the ensemble.
        t_unit : astropy.units, default=`None
            See the docstring for the LightCurve constructor. If set to `None`,
            use the value from the first light curve in the ensemble.
        f_unit : astropy.units, default=`None
            See the docstring for the LightCurve constructor. If set to `None`,
            use the value from the first light curve in the ensemble.
        duplicate_t: str, default=`None`
            See the docstring for the LightCurve constructor.

        Returns
        -------
        A LightCurve instance.
        """
        t = np.concatenate([l.t for l in self.lightcurve])
        f = np.concatenate([l.f for l in self.lightcurve])
        df = np.concatenate([l.df for l in self.lightcurve])
        i = t.argsort()
        t = t[i]
        f = f[i]
        df = df[i]
        if id == None:
            id = copy.deepcopy(self.lightcurve[0].id)
        if t_unit == None:
            t_unit = self.lightcurve[0].t_unit
        if f_unit == None:
            f_unit = self.lightcurve[0].f_unit
        return LightCurve(t, f, df, id=id, t_unit=t_unit, f_unit=f_unit,
                          duplicate_t=duplicate_t)
    
    def consolidate(self, id_attr=["name", "freq"], in_place=False, 
                    duplicate_t=None):
        """Consolidate groups of lightcurves into single light curves.
        By default this consolidates light curves with the same `id.name` and
        `id.freq`.

        id_attr : list of str
            Attributes of the light curve `id` on which to consolidate.
        duplicate_t: str, default=`None`
            See the docstring for the LightCurve constructor.
        in_place : boolean
            If True, then replace the data in the ensemble's light curves with 
            the binned version; otherwise, return a new ensemble.
        """
        # Start by building lists of light curves to be consolidated.
        idx = []
        consol = []
    
        for lc in self.lightcurve:
            curr = [getattr(lc.id, a) for a in id_attr]
            try:
                i = idx.index(curr)
                consol[i].append(lc)
            except ValueError:
                idx.append(curr)
                consol.append([lc])

        lc = []
        for c in consol:
            e = LightCurveEnsemble(c, align=False)
            lc.append(e.collapse())
            lc[-1].id.ar = "all"
        if in_place:
            self.lightcurve = lc
            return self
        else:
            return self.__class__(lc, align=False)

    def bin(self, bin_width, in_place=False, err_method="quadrature",
            std_err=False):
        """Bin data points together.
        If there is a gap in the data larger than the bin width, then the next
        bin width will start where the data restart. Consequently, the bins are
        not necessarily evenly spaced.

        Parameters
        ----------
        bin_width : float
            The width of bins.
        in_place : boolean
            If True, then replace the data in the ensemble's light curves with 
            the binned version; otherwise, return a new ensemble.
        err_method : str
            One of: "std" to use the standard deviation of all the points in the
            bin as the new error, "mean" to use the mean value of the errorbars
            in a bin divided by the square root of their number as the
            error, "quadrature" to add "std" and "mean" in
            quadrature and use that.
        std_err : boolean
            If True, divide the error by the number of points in each bin.
        """
        if self.executor is not None:
            executor = self.executor
            chunk_s = max(1, int(len(self.lightcurve) / 
                                 (2 * executor._max_workers)))
            new_l = executor.map(
                LightCurve.bin,
                self.lightcurve,
                repeat(bin_width),
                repeat(in_place),
                repeat(err_method),
                repeat(std_err),
                chunksize=chunk_s,
            )
        else:
            new_l = []
            for l in self.lightcurve:
                new_l.append(LightCurve.bin(l, bin_width, in_place, err_method, 
                                            std_err))

        if in_place:
            ret = self
        else:
            ret = self.__class__(new_l, align=False)
            
        if self.t is not None:
            # It should be the case that they all have the same timestamps,
            # because they will have previously been aligned.
            ret.t = copy.deepcopy(self.lightcurve[0].t)
            ret.t_n = np.array([np.sum(np.array([1 if f else 0 for f in l.f])) \
                               for l in ret.lightcurve])
        return ret


    @classmethod
    def random_draw(cls, orig):
        n = len(orig.lightcurve)
        sel = np.random.randint(0, n, n).tolist()
        self = cls([orig.lightcurve[i] for i in sel])
        self.n_t = orig.n_t
        self.t = copy.deepcopy(orig.t)
        self.n_t_each = copy.deepcopy(orig.n_t_each)
        return self

    def spline_filter(self, knot_space, in_place=False, remove_mode=None):
        """High pass filter the light curves by subtracting a best-fit spline.

        Parameters
        ----------
        knot_space : float
            The knot spacing for the b-spline.
        in_place : bool, default=False
            If True, then the ensemble will be replaced with the filtered
            version. If False, a new class instance will be created with the
            filtered versions and returned by this method.
        remove_mode : "delete" or "None"
            If "delete", then any light curves that are rejected from the
            ensemble are deleted. If "None", then a rejected light curve results
            in the resulting entry in the `lightcurve` attribute being set to
            `None`.

        Returns
        -------
        If `in_place`=`False`, a `LightCurve` instance; otherwise `None`.
        """
        if self.executor is not None:
            executor = self.executor
            chunk_s = max(1, int(len(self.lightcurve) / 
                                 (2 * executor._max_workers)))
            lc = list(executor.map(LightCurve.spline_filter, self.lightcurve, 
                                   repeat(knot_space), repeat(in_place), 
                                   chunksize=chunk_s))
        else:
            lc = [l.spline_filter(knot_space, in_place) if l is not None else \
                  None for l in self.lightcurve]
        
        rem = []
        for i, l in enumerate(lc):
            if l is None:
                rem.append(i)
            elif l.f.shape[0] == 0:
                rem.append(i)

        if remove_mode == "delete":
            for r in sorted(rem, reverse=True):
                if in_place:
                    del(self.lightcurve[r])
                else:
                    del lc[r]
        else:
            for r in rem:
                if in_place:
                    self.lightcurve[r] = LightCurve(np.array([]), np.array([]), 
                                                    np.array([]), 
                                                    id=self.lightcurve[r].id)
                else:
                    lc[r] = LightCurve(np.array([]), np.array([]), 
                                       np.array([]), 
                                       id=self.lightcurve[r].id)
        
        if not in_place:
            return self.__class__(lc, align=False)
        else:
            # In this case, lc will be a list of `None` because the individual
            # filters return `None` if `in_place` is True.
            return None

    def write(self, prefix, individual=False, bspline=False, zero_weight=False,
              open_mode="w", header="", footer=""):
        """Write the ensemble of lightcurves to (a) file(s).
        All light curves are written to a single file, separated by two newlines
        and a comment line with the `id` of the next light curve. Optionally,
        all light curves can also be written to individual files.

        Parameters
        ----------
        prefix : str
            The lightcurves will be written to `prefix`+`all.dat`. If
            `individual` is True, the individual files will be
            `prefix`+`id.dat`, where ID is the string representation of the
            light curve's `id`.
        individual : bool, default=False
            If true, then a single file will be written for each light curgve
        bspline : int or bool, default=False
            If not `None`, then instead of writing the lightcurve, write the
            spline fit with knot spacing set by `bspline`; in this case, one
            value will be printed for every integer increment between the
            smallest and largest timestamp, inclusive.
        zero_weight : bool, default=False
            If True, then write even points with zero weight (`w` == 0).
        open_mode : str
            One of "a" or "w", to determine whether the `prefix`+`all.dat` is
            overwritten or appended to.
        header : str
            A string to write at the beginning.
        footer : str
            A string to write at the end.
        """
        fp = open("%sall.dat" % prefix, open_mode)
        fp.write(header)
        fp.write("# time flux d_flux weight\n")
        for i, lc in enumerate(self.lightcurve):
            if lc is not None:
                lc.write(fp, colhead=False, namehead=True,
                         namehead_prefix="%d " % i, bspline=bspline,
                         zero_weight=zero_weight)
            else:
                fp.write("# %d : not available\n0 0 0 0 0\n" % i)
            fp.write("\n\n")
            if individual and lc is not None:
                lc.write("%s%s.dat" % (prefix, lc.id), bspline=bspline,
                         zero_weight=zero_weight, open_mode=open_mode,
                         header=header, footer=footer)
        fp.write(footer)
        fp.close()

    def write_var_histogram(self, path, bins="auto"):
        v = []
        for lc in self.lightcurve:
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

    def solve_common_mode(self, n_bootstrap=17, percentile=[68.0, 95.0],
                          n_iter=3):
        """Solve for the common mode of this ensemble.

        Parameters
        ----------
        n_boostrap : int
            The number of boostrap iterations used to estimate the uncertainty.
            To make the median straightforward, this is always rounded up to an
            odd number.
        percentile : list of floats
            Which percentiles to return uncertainties for.
        n_iter : int
            Number times to iterate to get the solution; even one iteration
            seems to work, but three is probably a safe bet pending further
            investigation.
        
        Returns
        -------
        A tuple of: the gain (i.e., common mode), the average (not physically
        meaningful but can be a good diagnostic), the median value from the
        bootstrap, and a list of the upper and lower uncertainties of the gains
        for each requested percentile.
        """
        # Force boostraps to be odd, and calculate indices for median and
        # percentiles.
        if n_bootstrap % 2 == 0:
            n_bootstrap += 1
        i_m = int(np.floor(n_bootstrap * 0.5))
        i_p = [[int(np.ceil(n_bootstrap * (0.5 - 0.5 * x / 100.0))), 
                int(np.floor(n_bootstrap * (0.5 + 0.5 * x / 100.0)))] \
               for x in percentile]

        # Prepare and run the fit.
        n = len(self.lightcurve)
        d = np.array([l.f for l in self.lightcurve if l is not None])
        w = np.array([l.w for l in self.lightcurve if l is not None])
        g = np.ones((n_bootstrap + 1, self.t.shape[0]))
        avg = np.zeros((n_bootstrap + 1, n))
        for i in range(n_bootstrap + 1):
            if i == 0:
                # First time in loop is the fit to the actual ensemble.
                j = [jj for jj in range(n)]
            else:
                # Subsequent loops we resample with replacement for the
                # bootstrap.
                for i_check in range(100):
                    j = np.random.randint(0, n, n).tolist()
                    # Sometimes you happen to get a row with all zero weights,
                    # which causes the fit to fail. If this happens, resample
                    # the boostrap.
                    if not np.any(np.all(w[j,:] == 0, axis=0)):
                        break
                if i_check == 99:
                    raise RuntimeError("Cannot get common mode to work!")
            for k in range(n_iter):
                g_tile = np.tile(g[i,:], (n, 1))
                avg[i,:] = np.sum(w[j,:] * d[j,:] * g_tile, axis=1) /\
                           np.sum(w[j,:] * g_tile * g_tile, axis=1)
                avg_tile = np.transpose(np.tile(avg[i,:], (self.t.shape[0], 1)))
                g[i,:] = np.sum(w[j,:] * d[j,:] * avg_tile, axis=0) /\
                         np.sum(w[j,:] * avg_tile * avg_tile, axis=0)

        cov = np.cov(np.transpose(g[1:,:]))
        g[1:].sort(axis=0)
        return g[0,:], avg[0,:], g[i_m,:], cov, \
               [[g[p[0],:], g[p[1],:]] for p in i_p]

    def find_name(self, name):
        if not self._name:
            self._name = [str(lc.id) for lc in self.lightcurve \
                          if lc is not None]
        return self.lightcurve[self._name.index(name)]

    def correlation(self, use_snr=False, fill_none=False, min_periods=1,
                    random_test=False):
        """Calculate the Pearson correlation between all pairs of light curves.
        If the light curves are not all the same length, you will get a
        `ValueError`.

        Parameters
        ----------
        use_snr : bool, default=False
            If True, then compute the correlation between the signal-to-noise
            (SNR) of the light curves, defined as `f`/`df`. Otherwise, compute
            the correlation of just `f`.
        fill_none : bool, default=False
            By default, if one of the lightcurves is `None`, it is not included
            in the correlation matrix that is returned. However, if
            `fill_none`=True, then return a correlation matrix that has an entry
            even for `None` lightcurves with a value of 0. (Doing so ensures
            that the size of the matrix corresponds to the number of lightcurves
            which is useful in some applications.
        min_periods : int, default=1
            This parameter is passed to the `pandas.DataFrame.corr()` method.
            From the docstring of that method: "Minimum number of observations
            required per pair of columns to have a valid result."
        random_test : bool, default=False
            If true, then replace real data with random numbers. Can be used to
            test the distribution of uncorrelated data.

        Returns
        -------
        A matrix of Pearson correlation coefficients. Entries can be zero when
        `fill_none` is True or if `min_periods` > 1.
        """
        if fill_none:
            n = None
            for l in self.lightcurve:
                if l is not None:
                    n = l.f.shape
                    break
            if random_test:
                a = np.stack([np.random.rand(l.f.shape[0]) if l is not None \
                              else np.zeros(n) \
                              for l in self.lightcurve])
            elif use_snr:
                a = np.stack([l.f * l.idf if l is not None else np.zeros(n) \
                              for l in self.lightcurve])
            else:
                a = np.stack([l.f if l is not None else np.zeros(n) \
                              for l in self.lightcurve])
            ai = np.stack([l.idf if l is not None else np.zeros(n) \
                           for l in self.lightcurve])
        else:
            if random_test:
                a = np.stack([np.random.rand(l.f.shape[0]) \
                              for l in self.lightcurve \
                              if l is not None])
            elif use_snr:
                a = np.stack([l.f * l.idf for l in self.lightcurve \
                              if l is not None])
            else:
                a = np.stack([l.f for l in self.lightcurve \
                              if l is not None])
            ai = np.stack([l.idf for l in self.lightcurve \
                           if l is not None])

        if False:
            print([l.name for l in self.lightcurve if l is not None])
            print(a)
        a[np.where(ai == 0)] = np.nan
        return pd.DataFrame(a).T.corr(min_periods=min_periods).values

    def t_min(self):
        m = np.array([l.t.min() for l in self.lightcurve])
        return m.min()

    def t_max(self):
        m = np.array([l.t.max() for l in self.lightcurve])
        return m.max()

    def f_stat(self, *funcs):
        """Apply a statistic, time-wise, to the flux and dflux.
        This requires that the Ensemble have been created with `align`=`True`.
        For instance, to calculate the mean light curve of all the light curves
        in the ensemble, call `f_stat(self, np.mean)`.

        Parameters
        ----------
        funcs : A variable number of functions to run on self.f and self.df.

        Returns
        -------
        For each function passed, returns a tuple of
        (func(self.f), func(self.df)).
        """
        a = np.ma.masked_equal(np.vstack([l.f for l in self.lightcurve]), 0)
        da = np.ma.masked_equal(np.vstack([l.df for l in self.lightcurve]), 0)
        ret = ()
        for f in funcs:
            ret += (f(a, axis=0), f(da, axis=0))
        return ret

def make_deriv(l, max_dt=1e9):
    if l is None:
        return None
    i = np.nonzero(l.f)
    t = (0.5 * (l.t[i] + np.roll(l.t[i], 1)))[1:]
    dt = np.diff(l.t[i])
    f = np.diff(l.f[i])
    df = np.sqrt(0.5 * (l.df[i]**2 + l.df[i]))[1:]
    j = np.where(dt < max_dt)
    return LightCurve(t[j], f[j], df[j], id=l.id, t_unit=l.t_unit, 
                      f_unit=l.f_unit)

def read_all(path, freq=None, ar=None, pattern="*_{freq}_{ar}.dat", omit=[],
             mask=True, parse_name=True, time_range=(0, np.inf), executor=None):
    """Read all light curves in a directory.

    Parameters
    ----------
    path : str
        The directory to read from.
    freq : str, optional
        Set this if you only want to get light curves of a given frequency.
    ar : str, optional
        Set this if you only want to get light curves from a given array.
    pattern : str, default="*_{freq}_{ar}.dat"
        The filename pattern, for parsing out frequencies and arrays. The
        default is the standard file naming scheme.
    omit : list[str], optional
        The names of any sources to be omitted.
    mask : bool or list
        The same as the argument for `LightCurve.from_file()`.
    parse_name : bool, default=True
        The same as the argument for `LightCurve.from_file()`.
    time_range : (float, float)
        The minimum and maximum times (inclusive) to keep in the light curves;
        points outside this bound will be removed.

    Returns
    -------
    A list of LightCurve instances.
    """
    ret = []
    pattern = pattern.replace("{freq}", freq if freq is not None else "*")
    pattern = pattern.replace("{ar}", ar if ar is not None else "*")
    
    if executor is not None:
        files = sorted(glob.glob("%s/%s" % (path, pattern)))
        chunk_s = max(1, int(len(files) / (2 * executor._max_workers)))
        ret = list(executor.map(LightCurve.from_file, files, repeat(mask), 
                                repeat(None), repeat(freq), repeat(ar), 
                                repeat(parse_name), repeat(True), 
                                repeat(time_range), 
                                chunksize=chunk_s))
        ret = [l for l in ret if l.id.name not in omit]
            
    else:
        for p in sorted(glob.glob("%s/%s" % (path, pattern))):
            l = LightCurve.from_file(p, mask=mask, parse_name=parse_name,
                                    time_range=time_range)
            if l.id.name not in omit:
                ret.append(l)
    
    return ret

def season_subdef(sname):
    ret = {}
    for s in sname:
        ret[s] = season_def[s]
    return ret

def parse_freq_arr(string, sort_index=-1, sort_reverse=False):
    """Parse a string like "f090-ar6,f150-ar6" into a list of tuples.

    Parameters
    ----------
    string : str
        A string of the form "fNNN-arN,…,fMMM-arM", or, "all" for all possible
        combos.
    sort_index : int
        If 0 or 1, sort by increasing frequency (`sort_index=0`) or by
        increasing array number (`sort_index=1).

    Returns
    -------
        A list of the form [("fNNN", "arN"), …, ("fMMM", "arM")]
    """
    if string == "all":
        ret = freq_arr_all
    else:
        ret = []
        for fa in string.split(","):
            ret.append((fa.split("-")[0], fa.split("-")[1]))
    if sort_index == 0 or sort_index == 1:
        ret = sorted(ret, key=lambda x: x[sort_index], reverse=sort_reverse)
    return ret

def histogram_helper(arr, bin_size, path, header=""):
    b0 = np.floor(np.min(arr) / bin_size) * bin_size
    hist_bin = np.arange(b0, np.max(arr) + bin_size, bin_size)
    hist, _ = np.histogram(arr, bins=hist_bin)
    np.savetxt(path, np.transpose([(hist_bin + 0.5 * bin_size)[:-1], hist]),
               fmt="%g %d", header=header)

def _make_ensemble(ensembles, aligned, executor=None):
    # Module-level helper so it is picklable by ProcessPoolExecutor.
    ret = LightCurveEnsemble(ensembles, align=False, min_length=0,
                             remove_mode="None", executor=executor)
    ret.aligned = aligned
    return ret

'''
def graveyard():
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

#   THe following used to be in LightCurve.
#     def multiply(self, factor):
        for lc in self.lightcurve:
            if lc is None:
                 continue
            lc.f *= common_mode
            lc.df *= common_mode
            lc._bspline = None  # Reset!

'''