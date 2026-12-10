#!/usr/bin/env python

from wirecell import units

import numpy
import matplotlib.pyplot as plt
import matplotlib.lines as lines


def time_linspace(fr, planeid):
    '''
    Return LOW-SIDE bin edges of time samples in system of units [time]
    '''
    pr = fr.planes[planeid]
    period = round(fr.period)
    ntbins = pr.paths[0].current.size
    tmin = fr.tstart
    tmax = tmin + ntbins*period
    tdelta = (tmax-tmin)/ntbins
    #print ('TBINS:', ntbins, tmin, tmax, tdelta, period)
    return numpy.linspace(tmin, tmax, ntbins, endpoint=False)

def hz_linspace(fr, planeid):
    '''
    Return LOW-SIDE bin edges of frequency samples in units Hz.
    '''

    pr = fr.planes[planeid]
    period_s = round(fr.period)/units.s
    nfbins = pr.paths[0].current.size
    hzmin = 0
    hzmax = 1.0/period_s
    hzdelta = hzmax/nfbins
    #print (f'FBINS: {nfbins} {hzmin}Hz {hzmax/1e6}MHz {hzdelta/1000.0}kHz {period_s*1e6:f}us')
    return numpy.linspace(hzmin, hzmax, nfbins, endpoint=False)


def impact_linspace(fr, planeid):
    '''Return LOW-SIDE bin edges of impact locations assuming 20 bins
    covering a wire region.  This means an impact on a wire region
    edge and an impact on the wire fill 1 bin each.  The remaining 4
    impacts fill 2 bins.  This returns a final HIGH-SIDE bin edge.

    '''
    pr = fr.planes[planeid]
    impacts = [path.pitchpos for path in pr.paths]
    impacts.sort()
    idelta = 0.5*(impacts[1] - impacts[0])
    imax = max(map(abs, impacts))
    nibins_f = 2*imax/idelta
    nibins = int(round(nibins_f))
    assert abs(nibins-nibins_f) < 1e-6;
    #print (f'IBINS: {nibins} +/-{imax:f} {idelta:f} {nibins_f:f}')
    return numpy.linspace(-imax, imax, nibins+1)

def impact_linspace_index(ls, pitchpos):
    '''Return the absolute indices holding the pitchpos and the reflected.'''
    nbins = len(ls)-1           # includes final HIGH-SIDE bin edge.
    d = ls[1]-ls[0]
    ind = int(round((pitchpos - ls[0])/d))
    if ind <0 or ind >= nbins:
        raise IndexError(f'out of range, ind:{ind} ls[0]:{ls[0]} d:{d} pp:{pitchpos} nbins:{nbins}')

    assert ind%2 == 0           # bad linspace
    if ind%10 == 0:             # wire or half way line
        if ind%20 == 10:        # wire
            ind -= 1            # directly populate just below wire
        return ((ind,), (nbins-1-ind,))
    return ((ind-1, ind), (nbins-1-(ind-1), nbins-1-ind))
    

def time_impact_meshgrid(fr, planeid):
    '''
    Return a meshgrid of (time,impact) corresponding to the plane's response
    '''
    tlin = time_linspace(fr, planeid)
    plin = impact_linspace(fr, planeid)
    return numpy.meshgrid(tlin, plin)

def hz_impact_meshgrid(fr, planeid):
    '''
    Return a meshgrid of (frequency in hz, impact) corresponding to the plane's response
    '''
    flin = hz_linspace(fr, planeid)
    plin = impact_linspace(fr, planeid)
    return numpy.meshgrid(flin, plin)


def check_plane(fr, planeid):
    pr = fr.planes[planeid]    

    period = round(fr.period)
    period_prec = abs((fr.period  - period)/period)
    if period_prec > 1e-4:
        print(f'large error from period: {period_prec}: {fr.period} for plane {planeid}')
        raise ValueError('bad response period for plane %d'% planeid)

    tlin = time_linspace(fr, planeid)
    plin = impact_linspace(fr, planeid)

    pdelta = plin[1] - plin[0]
    tdelta = tlin[1] - tlin[0]

    for path in pr.paths:
        pitchpos = path.pitchpos # impact position

        imps,ref_imps = impact_linspace_index(tlin, pitchpos)

        assert len(imps) and len(ref_imps)

        if path.current.size != tlin.size:
            raise ValueError("wrong size response")

        for tind, cur in enumerate(path.current):
            time = tlin[0] + tind*tdelta
            terr = time - tlin[tind]
            if abs(terr) >= 0.001*tdelta:
                print ('time error big:', tind, time, times[pind, tind], terr, tdelta)
                raise ValueError('time error big')

def get_plane(fr, planeid, reflect):
    times, impacts = time_impact_meshgrid(fr, planeid)
    cur = get_current(fr, planeid, reflect);
    return (times, impacts, cur)

def get_current(fr, planeid, reflect):
    pr = fr.planes[planeid]
    times, impacts = time_impact_meshgrid(fr, planeid)
    ilin = impact_linspace(fr, planeid)

    nimps, ntbins = times.shape

    currents = numpy.zeros_like(times)

    imp_uniq = numpy.unique(numpy.sort(impacts.reshape(impacts.size)))
    imp_delta = imp_uniq[1]-imp_uniq[0]
    imp_min = numpy.min(imp_uniq)

    for path in pr.paths:
        assert path.current.size == ntbins
        pitchpos = path.pitchpos
        #print (f'plane:{planeid} pp:{pitchpos} nimps:{nimps} id:{imp_delta} im:{imp_min}')
        imps,ref_imps = impact_linspace_index(ilin, pitchpos)
        
        inds = list(imps)
        if reflect:
            inds += list(ref_imps)
        for tind, cur in enumerate(path.current):
            for ind in inds:
                assert ind >= 0
                assert ind < len(ilin)
                currents[ind, tind] = cur

    return currents

def lg10_slow(current):
    # "log-10" style for response, see SP1 paper: https://arxiv.org/pdf/1802.08709.pdf
    (tdim, pdim) = current.shape
    c = numpy.zeros([tdim, pdim])
    for tind in range(tdim):
        for pind in range(pdim):
            curr = -1.0*current[tind, pind]
            if curr>1e-5: c[tind, pind] = numpy.log10(curr*1e5)
            elif curr<-1e-5: c[tind, pind] = -numpy.log10(-curr*1e5)
            else: c[tind, pind] = 0
    return c

def lg10(arr, eps = 1e-5, scale=None):
    '''
    Apply the "signed log" transform to an array.

    Result is +/-log10(|arr|*scale) with the sign of arr preserved in
    the result and any values that are in eps of zero set to zero.

    If scale is not given then 1/eps is used.
    '''
    if not scale:
        scale = 1/eps

    shape = arr.shape
    arr = numpy.array(arr).reshape(-1)
    arr[numpy.logical_and(arr < eps, arr > -eps)] = 0.0
    pos = arr>eps
    neg = arr<-eps
    arr[pos] = numpy.log10(arr[pos]*scale)
    arr[neg] = -numpy.log10(-arr[neg]*scale)
    return arr.reshape(shape)


def plot_conductors(fr, filename=None, trange=(0,100),
                    title="Response:", uselog10=False,
                    show_regions = None):
    '''
    Plot per-wire/strip responses
    '''

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8.0, 10.5))
    for planeid in range(3):
        pr = fr.planes[planeid]

        # average over all current/paths in each wire/strip 
        byregion = dict()
        for path in pr.paths:
            region = int(round(path.pitchpos/pr.pitch))
            if region not in byregion:
                #print (f'region:{region}, pitchpos:{path.pitchpos}, pitch:{pr.pitch}')
                byregion[region] = dict(count=0, array=numpy.zeros_like(path.current))
            byregion[region]['count'] += 1
            byregion[region]['array'] += path.current
        regions = list(byregion.keys())
        regions.sort()

        ax = axes[planeid]
        ax.set_xlim(*trange)
        ax.set_title(f'{title} %s-plane' % 'UVW'[planeid])
        if uselog10:
            ax.set_ylabel('current [log10(10*fA/e)]')
        else:
            ax.set_ylabel('current [fA/e]')

        ax.set_xlabel('Time [us]')
        if show_regions:
            regions = show_regions
        for reg in regions:
            if reg < 0:
                continue
            resp = byregion[reg]['array']
            count = byregion[reg]['count']
            #print(f'{planeid} {reg} {count}')
            resp /= count

            resp_fa = resp/units.femtoampere
            if uselog10:
                resp_fa = lg10(resp_fa, 0.1)

            ticks_us = numpy.linspace(fr.tstart, 
                                      fr.tstart+fr.period*resp.size,
                                      resp.size, endpoint=False)/units.microsecond
            ax.plot(ticks_us, resp_fa, label=f'{reg}')
        ax.legend(title="Regions", loc='lower left')
    plt.tight_layout()
    if filename:
        print ("Saving to %s" % filename)
        fig.savefig(filename)
    

def plot_planes(fr, filename=None, trange=(0,70), region=None, reflect=True, pretitle=""):
    '''
    Plot field response as time vs impact positions.

    >>> import wirecell.sigproc.response.persist as per
    >>> fr = per.load("garfield-1d-3planes-21wires-6impacts.json.bz2")
    >>> plot_planes(fr)

    '''

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8.0, 10.5))

    fig.subplots_adjust(left=0.1, right=1.0, top=0.95, bottom=0.05)

    # vlims = [0.1, 0.1, 0.1] # linear style
    vlims = [3, 3, 3] # "log10" style

    for planeid in range(3):
        vlim = vlims[planeid]
        t, p, c = get_plane(fr, planeid, reflect=reflect)
        ax = axes[planeid]
        # ax.axis([65, 90, -20, 20])

        imps = numpy.unique(numpy.sort(p.reshape(p.size)))
        
        # pr = fr.planes[planeid]
        # pitches = [path.pitchpos for path in pr.paths]
        # pitches.sort()
        # dpitch = pitches[1]-pitches[0]
        # pmax = max(map(abs, pitches))
        ax.set_xlim(*trange)
        ax.set_title(f'{pretitle} Induced Current ["signed log"] %s-plane' % 'UVW'[planeid])
        ax.set_ylabel('Pitch [mm]')
        ax.set_xlabel('Time [us]')
        im = ax.pcolormesh(t/units.us, p/units.mm, lg10(c/units.picoampere),
                           vmin=-vlim, vmax=vlim,
                           cmap='jet') # also try seismic
        fig.colorbar(im, ax=[ax], shrink=0.9, pad=0.05)
        if region is not None:
            if region == 0:
                region = imps[10]-imps[0]
            #                          start, stop, step
            ax.set_yticks(imps[::20])
            ax.grid(color='black', which='major', linestyle='-', linewidth=.05)
            ax.plot((trange[0],trange[1]), ( region,  region), color='white', linewidth=0.05)
            ax.plot((trange[0],trange[1]), (      0,       0), color='white', linewidth=0.05, linestyle='--')
            ax.plot((trange[0],trange[1]), (-region, -region), color='white', linewidth=0.05)

        # for iwire in range(10):
        #     ax.axhline(-iwire*3*units.mm, linewidth=1, color='black')
        #     ax.axhline(+iwire*3*units.mm, linewidth=1, color='black')
        #     ax.axhline(-(iwire+0.5)*3*units.mm, linewidth=1, color='gray',
        #                linestyle='dashed')
        #     ax.axhline(+(iwire+0.5)*3*units.mm, linewidth=1, color='gray',
        #                linestyle='dashed')

    if filename:
        print ("Saving to %s" % filename)
        if filename.endswith(".pdf"):
            print ("warning: saving to PDF takes an awfully long time.  Try PNG.")

        fig.savefig(filename,dpi=300) # 

def plot_specs(fr, filename=None):
    '''
    Plot field response spectrum amplitude as frequency vs impact positions.
    '''

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8.0, 10.5))

    fig.subplots_adjust(left=0.1, right=1.0, top=0.95, bottom=0.05)

    # vlims = [0.1, 0.1, 0.1] # linear style
    vlims = [4, 4, 4] # "log10" style

    for planeid in range(3):
        vlim = vlims[planeid]

        flin = hz_linspace(fr, planeid)
        plin = impact_linspace(fr, planeid)
        f,p = numpy.meshgrid(flin, plin)

        c = get_current(fr, planeid, reflect=True)
        s = numpy.fft.fft(c, axis=1)
        a = numpy.absolute(s)
        ax = axes[planeid]
        ax.set_title('Response spectrum amplitude %s-plane' % 'UVW'[planeid])
        ax.set_ylabel('Pitch [mm]')
        ax.set_xlabel('Frequency [MHz]')
        #im = ax.imshow(a, aspect='auto')
        
        half = len(flin)//10
        pmid = len(plin)//2
        pa = pmid-50
        pb = pmid+50
        #val = numpy.log10(a)
        val = a
        im = ax.pcolormesh(f[pa:pb,:half]/1e6,
                           p[pa:pb,:half]/units.mm,
                           val[pa:pb,:half],
#                           vmin=-vlim, vmax=-1,
                           cmap='jet') # also try seismic
        fig.colorbar(im, ax=[ax], shrink=0.9, pad=0.05)

    if filename:
        print ("Saving to %s" % filename)
        if filename.endswith(".pdf"):
            print ("warning: saving to PDF takes an awfully long time.  Try PNG.")

        fig.savefig(filename)


def find_plane(fr, planeid):
    '''
    Return the PlaneResponse in fr with the given planeid.
    '''
    for pr in fr.planes:
        if pr.planeid == planeid:
            return pr
    have = [pr.planeid for pr in fr.planes]
    raise KeyError(f'no plane with planeid {planeid}, have {have}')


def plane_map(fr, planeid, reflect=True):
    '''
    Return (pitches, currents) for one plane as a dense 2D map.

    - pitches :: 1D array of sorted pitch positions [length], one per row.
    - currents :: 2D array of shape (npitches, ntimes) [current].

    Field response files typically hold paths on only one side of
    each wire.  With reflect=True, each path at pitch position p is
    also placed at -p unless a path already exists there.  Paths in
    the file always take precedence over reflected ones.

    Unlike get_plane(), this makes no assumption about the number or
    spacing of impact positions.
    '''
    pr = find_plane(fr, planeid)

    def key(pp):
        return round(pp, 6)

    rows = {key(path.pitchpos): numpy.asarray(path.current, dtype=float)
            for path in pr.paths}
    if reflect:
        for path in pr.paths:
            k = key(-path.pitchpos)
            if k not in rows:
                rows[k] = numpy.asarray(path.current, dtype=float)

    pitches = numpy.array(sorted(rows))
    currents = numpy.vstack([rows[p] for p in pitches])
    return pitches, currents


def electronics_kernel(period, gain=14*units.mV/units.fC,
                       shaping=2.0*units.us, elec_type="cold"):
    '''
    Return the electronics response sampled at the given period
    [voltage/charge], covering its full (10 us) support.
    '''
    from wirecell.sigproc.response import electronics
    nsamp = int(numpy.ceil(10*units.us / period)) + 1
    times = numpy.arange(nsamp) * period
    return electronics(times, gain, shaping, elec_type)


def convolve_electronics(currents, period, gain=14*units.mV/units.fC,
                         shaping=2.0*units.us, elec_type="cold"):
    '''
    Convolve each row of the 2D currents array [current] with the
    electronics response and return the result in [voltage].

    The output is linear (not circular) convolution and so has
    ntimes + nkernel - 1 columns, sampled at the same period.
    '''
    kern = electronics_kernel(period, gain, shaping, elec_type)
    nt = currents.shape[-1]
    n = nt + kern.size - 1
    spec = numpy.fft.rfft(currents, n, axis=-1) * numpy.fft.rfft(kern, n)
    return numpy.fft.irfft(spec, n, axis=-1) * period


def bin_edges(centers):
    '''
    Return bin edges for (possibly non-uniform) sorted bin centers.
    '''
    centers = numpy.asarray(centers, dtype=float)
    if centers.size == 1:
        return numpy.array([centers[0]-0.5, centers[0]+0.5])
    mids = 0.5*(centers[1:] + centers[:-1])
    first = centers[0] - (mids[0] - centers[0])
    last = centers[-1] + (centers[-1] - mids[-1])
    return numpy.concatenate([[first], mids, [last]])


def signed_log(arr, eps):
    '''
    Return sign(arr)*log10(|arr|/eps) where |arr| > eps, else 0.

    This is the "modified, sign-dependent log10" scale of the WCT
    signal processing paper (arXiv:1802.08709).
    '''
    arr = numpy.asarray(arr, dtype=float)
    out = numpy.zeros_like(arr)
    big = numpy.abs(arr) > eps
    out[big] = numpy.sign(arr[big]) * numpy.log10(numpy.abs(arr[big])/eps)
    return out


def plot_planes_2d(fr, planeids=(0, 1, 2), plane_names="UVW",
                   elec=True, gain=14*units.mV/units.fC,
                   shaping=2.0*units.us, elec_type="cold",
                   reflect=True, negate=False, scale="signedlog", decades=4.0,
                   vmax=None, cmap="RdBu", zunit=None, zunit_name=None,
                   trange=None, prange=None, pitch_unit="mm",
                   title=None, suptitle=None, zlabel=None, figsize=None):
    '''
    Plot one 2D (time vs pitch position) response map per plane.

    - fr :: a FieldResponse (from wirecell.sigproc.response.persist.load).
    - planeids :: sequence of planeid values to plot, one panel each.
    - plane_names :: letters for each planeid (indexed by planeid).
    - elec :: if true, convolve with electronics response of given
      gain [voltage/charge], shaping [time] and elec_type.
    - negate :: if true, flip the sign of the plotted values.  Field
      response files give the current from a single electron (negative
      charge), so a collection plane is negative.  Negate to show it
      positive as in the WCT SP paper figures.
    - scale :: "signedlog", "symlog" or "linear".
    - decades :: for log scales, the number of decades shown below vmax.
    - vmax :: max abs value in zunit, default is max over all panels.
    - zunit :: unit to express values in, default mV (elec) or pA.
    - trange :: (tmin, tmax) in [time], default full range.
    - prange :: (pmin, pmax) in pitch_unit, default full range.
    - pitch_unit :: "mm" or "pitch" (fraction of wire pitch).
    - title :: per-panel title, may use {plane}, {planeid}, {gain}
      (mV/fC) and {shaping} (us).
    - zlabel :: colorbar label, default depends on scale.  May use
      {eps}, {vmax} (both in zunit), {decades} and {zunit}.

    Returns the matplotlib figure.
    '''
    import matplotlib.colors as mcolors

    if scale not in ("signedlog", "symlog", "linear"):
        raise ValueError(f'unknown scale "{scale}"')
    if pitch_unit not in ("mm", "pitch"):
        raise ValueError(f'unknown pitch unit "{pitch_unit}"')

    if zunit is None:
        zunit, zunit_name = (units.mV, "mV") if elec else (units.picoampere, "pA")
    zunit_name = zunit_name or ""

    if title is None:
        title = "{plane} plane field response"
        if elec:
            title += " * electronics"

    period = fr.period
    maps = list()
    for planeid in planeids:
        pitches, values = plane_map(fr, planeid, reflect)
        if elec:
            values = convolve_electronics(values, period, gain,
                                          shaping, elec_type)
        if negate:
            values = -values
        times = fr.tstart + numpy.arange(values.shape[1]) * period
        if pitch_unit == "pitch":
            pitches = pitches / find_plane(fr, planeid).pitch
        else:
            pitches = pitches / units.mm
        maps.append((planeid, times, pitches, values / zunit))

    if vmax is None:
        vmax = max(numpy.max(numpy.abs(m[3])) for m in maps)
    eps = vmax * 10**(-decades)

    if scale == "signedlog":
        norm = mcolors.Normalize(vmin=-decades, vmax=decades)
        cblabel = 'sign(x) log10(|x|/{eps:.3g} {zunit})'
    elif scale == "symlog":
        norm = mcolors.SymLogNorm(linthresh=eps, vmin=-vmax, vmax=vmax, base=10)
        cblabel = '{zunit}'
    else:
        norm = mcolors.Normalize(vmin=-vmax, vmax=vmax)
        cblabel = '{zunit}'
    if zlabel is not None:
        cblabel = zlabel
    cblabel = cblabel.format(eps=eps, vmax=vmax, decades=decades,
                             zunit=zunit_name)

    nplanes = len(maps)
    if figsize is None:
        figsize = (8.0, 3.2*nplanes)
    fig, axes = plt.subplots(nplanes, 1, sharex=True, squeeze=False,
                             figsize=figsize, layout="constrained")
    axes = axes[:, 0]

    fmt = dict(gain=gain/(units.mV/units.fC), shaping=shaping/units.us)

    for ax, (planeid, times, pitches, values) in zip(axes, maps):
        z = signed_log(values, eps) if scale == "signedlog" else values
        im = ax.pcolormesh(bin_edges(times/units.us), bin_edges(pitches), z,
                           norm=norm, cmap=cmap, shading="flat",
                           rasterized=True)
        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.set_label(cblabel)
        if scale == "symlog":
            # Default symlog ticks crowd around zero; use whole decades
            # above eps, symmetric about 0.
            exps = numpy.arange(numpy.floor(numpy.log10(eps)) + 1,
                                numpy.floor(numpy.log10(vmax)) + 1)
            pos = 10.0**exps
            cb.set_ticks(numpy.concatenate([-pos[::-1], [0.0], pos]))
            cb.minorticks_off()

        name = plane_names[planeid] if planeid < len(plane_names) else str(planeid)
        ax.set_title(title.format(plane=name, planeid=planeid, **fmt))
        if pitch_unit == "pitch":
            ax.set_ylabel('Transverse position [wire pitch]')
        else:
            ax.set_ylabel('Transverse position [mm]')
        if trange is not None:
            ax.set_xlim(trange[0]/units.us, trange[1]/units.us)
        if prange is not None:
            ax.set_ylim(*prange)
    axes[-1].set_xlabel('Time [us]')

    if suptitle:
        fig.suptitle(suptitle.format(**fmt))
    return fig


