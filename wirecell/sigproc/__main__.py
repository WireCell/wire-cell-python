#!/usr/bin/env python
'''
Export wirecell.sigproc functionality to a main Click program.
'''
import re
import sys
import click
from collections import defaultdict

from wirecell import units

from wirecell.util.cli import context, log
from wirecell.util.functions import unitify


@context("sigproc")
def cli(ctx):
    '''
    Wire Cell Signal Processing
    '''
    pass


@cli.command("fr2npz")
@click.option("-g", "--gain", default=None, type=str,
              help="Set electronics gain, eg '14*mV/fC'.")
@click.option("-s", "--shaping", default=None, type=str,
              help="Set electronics shaping time, eg '2*us'.")
@click.argument("json-file")
@click.argument("npz-file")
def fr2npz(gain, shaping, json_file, npz_file):
    '''
    Convert field response file to numpy (.json or .json.bz2 to .npz)

    If gain and shaping are given then both must be given and convolve each
    path response with the corresponding electronics response.

    Result holds various arrays and scalar values.

    Arrays:

        - resp[012] :: one 2D array for each plane.  A wire region is
          10 pixels wide.  Each row of pixels represents the average
          field response between the two original drift paths bounding
          the row.  The 2D array also makes explicit the
          flipped-symmetry that the original field response file
          leaves implicit.  The columns mark time.  Note, to make a
          per-wire sub-array of all impact rows #3 (counting from 0)
          you can use Numpy indexing like: dat['resp2'][3::10,:]

        - bincenters[012] :: the pitch location in mm of the row
          centers

        - pitches :: the nominal wire pitch for each plane as used in
          the Garfield simulation.

        - locations :: the locations along the drift direction of each
          of the planes.

        - eresp :: electronics response function, if gain/shaping given

        - espec :: the FFT of this, if gain/shaping given

    Scalar values:

        - origin :: in mm of where the drifts start in the same axis
          as the locations

        - tstart :: time when drift starts

        - period :: the sampling period in ns of the field response
          (ie, width of resp columns)

        - speed :: in mm/ns of the nominal electron drift speed used
          in the Garfield calculation.

        - gain : the gain in WCT system of units, if given

        - shaping :: the shaping in WCT system of units, if given
    '''
    import wirecell.sigproc.response.persist as per
    import wirecell.sigproc.response.arrays as arrs
    import numpy

    fr = per.load(json_file)
    print(type(fr))
    # when json_file really names a detector, that detector may have more than
    # one field response file - as in uboone.  Here, we only support the first.
    if isinstance(fr, list):
        fr = fr[0]
    if gain is None or shaping is None:
        dat = arrs.fr2arrays(fr)
    else:
        dat = arrs.fr2arrays(fr, unitify(gain), unitify(shaping))

    numpy.savez_compressed(npz_file, **dat)


@cli.command("frzero")
@click.option("-n", "--number", default=0,
              help="Number of strip to keep, default the zero strip")
@click.option("--index", default=0,
              help="The FR to use in case a detector has multiple (default=0)")
@click.option("--uniform", default=None, type=int,
              help="Set to a number to set all imps that imp (default=None)")
@click.option("-o", "--output",
              default="/dev/stdout",
              help="Output WCT file (.json or .json.bz2, def: stdout)")
@click.argument("fields")
@click.pass_context
def frzero(ctx, number, index, uniform, output, fields):
    '''
    Emit FR with wire regions zeroed.

    Remaining non-zero may optionally be made uniform.

    Note, the number for --uniform=N is order dependent and usually 0 at the
    wire region boundary and 5 at the center of the region.

    The "fields" is a canonical detector name or a FR file.
    '''
    import wirecell.sigproc.response.persist as per
    import numpy

    fr = per.load(fields)
    if isinstance(fr, list):
        fr = fr[index]

    for pr in fr.planes:

        # lookup from wire number to its imps
        w2i = defaultdict(list)
        if uniform is not None:
            for path in pr.paths:
                wire = int(path.pitchpos / pr.pitch)
                w2i[wire].append(path)

        for path in pr.paths:
            assert isinstance(path.current, numpy.ndarray)

            wire = int(path.pitchpos / pr.pitch)

            if abs(wire) <= number:
                if uniform is  None:
                    log.debug(f'keep plane {pr.planeid} wire: {wire}, '
                              f'pitch = {path.pitchpos} / {pr.pitch}')
                    continue

                pu = w2i[wire][uniform]
                path.current = pu.current
                log.debug(f'keep plane {pr.planeid} wire: {wire}, '
                          f'pitch = {path.pitchpos} / {pr.pitch} '
                          f'with path at {pu.pitchpos}')
                continue

            path.current = numpy.zeros_like(path.current)

    per.dump(output, fr)


@cli.command("response-info")
@click.argument("json-file")
@click.pass_context
def response_info(ctx, json_file):
    '''
    Show some info about a field response file (.json or .json.bz2).
    '''
    import wirecell.sigproc.response.persist as per
    frs = per.load(json_file)
    if not isinstance(frs, list):
        frs = [frs]
    for fr in frs:
        log.info ("origin:%.2f cm, period:%.2f us, tstart:%.2f us, speed:%.2f mm/us, axis:(%.2f,%.2f,%.2f)" % \
               (fr.origin/units.cm, fr.period/units.us, fr.tstart/units.us, fr.speed/(units.mm/units.us), fr.axis[0],fr.axis[1],fr.axis[2]))
        for pr in fr.planes:
            log.info ("\tplane:%d, location:%.4fmm, pitch:%.4fmm" % \
                   (pr.planeid, pr.location/units.mm, pr.pitch/units.mm))

@cli.command("convert-garfield")
@click.option("-o", "--origin", default="10.0*cm",
              help="Set drift origin (give units, eg '10*cm').")
@click.option("-s", "--speed", default="1.114*mm/us",
              help="Set nominal drift speed (give untis, eg '1.114*mm/us').")
@click.option("-n", "--normalization", default=0.0,
              help="Set normalization: 0:none, <0:electrons, >0:multiplicative scale.  def=0")
@click.option("-z", "--zero-wire-locs", default=[0.0,0.0,0.0], nargs=3, type=float,
              help="Set location of zero wires.  def: 0 0 0")
@click.option("-d", "--delay", default=0, type=int,
              help="Set additional delay of bins in the output field response.  def=0")
@click.argument("garfield-fileset")
@click.argument("wirecell-field-response-file")
@click.pass_context
def convert_garfield(ctx, origin, speed, normalization, zero_wire_locs,
                    delay, garfield_fileset, wirecell_field_response_file):
    '''
    Convert an archive of a Garfield fileset (zip, tar, tgz) into a
    Wire Cell field response file (.json with optional .gz or .bz2
    compression).
    '''
    import wirecell.sigproc.garfield as gar
    from wirecell.sigproc.response import rf1dtoschema
    import wirecell.sigproc.response.persist as per

    origin = eval(origin, units.__dict__)
    speed = eval(speed, units.__dict__)
    rflist = gar.load(garfield_fileset, normalization, zero_wire_locs, delay)
    fr = rf1dtoschema(rflist, origin, speed)
    per.dump(wirecell_field_response_file, fr)




@cli.command("plot-garfield-exhaustive")
@click.option("-n", "--normalization", default=0.0,
              help="Set normalization: 0:none, <0:electrons, >0:multiplicative scale.  def=0")
@click.option("-z", "--zero-wire-locs", default=[0.0,0.0,0.0], nargs=3, type=float,
              help="Set location of zero wires.  def: 0 0 0")
@click.argument("garfield-fileset")
@click.argument("pdffile")
@click.pass_context
def plot_garfield_exhaustive(ctx, normalization, zero_wire_locs,
                                 garfield_fileset, pdffile):
    '''
    Plot all the Garfield current responses.
    '''
    import wirecell.sigproc.garfield as gar
    dat = gar.load(garfield_fileset, normalization, zero_wire_locs)
    import wirecell.sigproc.plots as plots
    plots.garfield_exhaustive(dat, pdffile)

@cli.command("plot-garfield-track-response")
@click.option("-g", "--gain", default=-14.0,
                  help="Set gain in mV/fC.")
@click.option("-s", "--shaping", default=2.0,
                  help="Set shaping time in us.")
@click.option("-t", "--tick", default=0.5,
                  help="Set tick time in us (0.1 is good for no shaping).")
@click.option("-p", "--tick-padding", default=0,
                  help="Number of ticks of zero ADC to pre-pad the plots.")
@click.option("-e", "--electrons", default=13300,
                help="Set normalization in units of electron charge.")
@click.option("--elec-type", default="cold", type=str,
                  help="Set electronics type [cold | warm] (def: cold).")
@click.option("-a", "--adc-gain", default=1.2,
                  help="Set ADC gain (unitless).")
@click.option("--adc-voltage", default=2.0,
                  help="Set ADC voltage range in Volt.")
@click.option("--adc-resolution", default=12,
                  help="Set ADC resolution in bits.")
@click.option("-n", "--normalization", default=-1,
                  help="Set normalization: 0:none, <0:electrons, >0:multiplicative scale.  def=-1")
@click.option("-z", "--zero-wire-locs", default=[0.0, 0.0, 0.0], nargs=3, type=float,
              help="Set location of zero wires.  def: 0 0 0")
@click.option("--ymin", default=-40.0,
                  help="Set Y min")
@click.option("--ymax", default=60.0,
                  help="Set Y max")
@click.option("--regions", default=0, type=int,
                  help="Set how many wire regions to use, default to all")
@click.option("--dump-data", default="", type=str,
                  help="Dump the plotted data in format given by extension (.json, .txt or .npz/.npy)")
@click.argument("garfield-fileset")
@click.argument("pdffile")
@click.pass_context
def plot_garfield_track_response(ctx, gain, shaping, tick, tick_padding, electrons,
                                     elec_type, adc_gain, adc_voltage, adc_resolution,
                                     normalization, zero_wire_locs,
                                     ymin, ymax, regions,
                                     dump_data,
                                     garfield_fileset, pdffile):
    '''
    Plot Garfield response assuming a perpendicular track.

    Note, defaults are chosen to reproduce the "ADC Waveform with 2D
    MicroBooNE Wire Plane Model" plot for the MicroBooNE noise paper.
    '''
    import numpy
    import wirecell.sigproc.garfield as gar
    import wirecell.sigproc.response as res
    import wirecell.sigproc.plots as plots

    gain *= units.mV/units.fC
    shaping *= units.us
    tick *= units.us
    electrons *= units.eplus

    adc_gain *= 1.0                       # unitless
    adc_voltage *= units.volt
    adc_resolution = 1<<adc_resolution
    adc_per_voltage = adc_gain*adc_resolution/adc_voltage

    dat = gar.load(garfield_fileset, normalization, zero_wire_locs)

    if regions:
        log.debug ("Limiting to %d regions" % regions)
        dat = [r for r in dat if abs(r.region) in range(regions)]

    uvw = res.line(dat, electrons)

    detector = ""
    if "ub_" in garfield_fileset:
        detector = "MicroBooNE"
    if "dune_" in garfield_fileset:
        detector = "DUNE"
    log.debug ('Using detector hints: "%s"' % detector)

    nwires = len(set([abs(r.region) for r in dat])) - 1
    #msg = "%d electrons, +/- %d wires" % (electrons, nwires)
    msg=""

    fig,data = plots.plot_digitized_line(uvw, gain, shaping,
                                         tick = tick,
                                         elec_type = elec_type,
                                         adc_per_voltage = adc_per_voltage,
                                         detector = detector,
                                         ymin=ymin, ymax=ymax, msg=msg,
                                         tick_padding=tick_padding)
    log.debug ("plotting to %s" % pdffile)
    fig.savefig(pdffile)

    if dump_data:
        log.debug ("dumping data to %s" % dump_data)

        if dump_data.endswith(".npz"):
            numpy.savez(dump_data, data);
        if dump_data.endswith(".npy"):
            numpy.save(dump_data, data);
        if dump_data.endswith(".txt"):
            with open(dump_data,"wt") as fp:
                for line in data:
                    line = '\t'.join(map(str, line))
                    fp.write(line+'\n')
        if dump_data.endswith(".json"):
            import json
            open(dump_data,"wt").write(json.dumps(data.tolist(), indent=4))


@cli.command("plot-response-compare-waveforms")
@click.option("-p", "--plane", default=0,
              help="Plane")
@click.option("--irange", default='0',
              help="Impact range as comma separated integers")
@click.option("--trange", default='0,70',
              help="Set time range in us as comma pair. def: 0,70")
@click.argument("responsefile1")
@click.argument("responsefile2")
@click.argument("outfile")
@click.pass_context
def plot_response_compare_waveforms(ctx, plane, irange, trange,
                                    responsefile1, responsefile2, outfile):
    '''
    Plot common response waveforms from two sets.
    '''
    import wirecell.sigproc.response.persist as per
    import wirecell.sigproc.response.plots as plots
    import numpy

    irange = list(map(int, irange.split(',')))
    trange = list(map(int, trange.split(',')))

    colors = ["red","blue"]
    styles = ["solid","solid"]

    import matplotlib.pyplot as plt

    def plot_paths(rfile, n):
        fr = per.load(rfile)
        pr = fr.planes[plane]
        log.debug(f'{colors[n]} {rfile}: plane={plane} {len(pr.paths)} paths:')
        for ind in irange:
            path = pr.paths[ind]
            tot_q = numpy.sum(path.current)*fr.period
            dt_us = fr.period/units.us
            tot_es = tot_q / units.eplus
            log.debug (f'\t{ind}: {path.pitchpos:f}: {len(path.current)} samples, dt={dt_us:.3f} us, tot={tot_es:.3f} electrons')
            plt.gca().set_xlim(*trange)

            times = plots.time_linspace(fr, plane)

            plt.plot(times/units.us, path.current, color=colors[n], linestyle=styles[n])
        
    plot_paths(responsefile1,0)
    plot_paths(responsefile2,1)
    plt.savefig(outfile)



@cli.command("plot-response")
@click.option("--region", default=None, type=float,
              help="Set a region to demark as 'electrode 0'. def: none")
@click.option("--trange", default='0,70',
              help="Set time range in us as comma pair. def: 0,70")
@click.option("--title", default='Response:',
              help="An initial distinguishing title")
@click.option("--reflect/--no-reflect", default=True,
              help="Apply symmetry reflection")
@click.argument("responsefile")
@click.argument("outfile")
@click.pass_context
def plot_response(ctx, responsefile, outfile, region, trange, title, reflect):
    '''
    Plot per plane responses.
    '''
    import wirecell.sigproc.response.persist as per
    import wirecell.sigproc.response.plots as plots

    trange = list(map(int, trange.split(',')))
    fr = per.load(responsefile)
    plots.plot_planes(fr, outfile, trange, region, reflect, title)


@cli.command("plot-response-conductors")
@click.option("--trange", default='0,70',
              help="Set time range in us as comma pair. def: 0,70")
@click.option("--title", default='Response:',
              help="An initial distinguishing title")
@click.option("--log10/--no-log10", default=False,
              help="Use 'signed log10' else linear scale")
@click.option("--regions", default=None,
              help="Comma separated list of regions, default is all")
@click.argument("responsefile")
@click.argument("outfile")
@click.pass_context
def plot_response(ctx, trange, title, log10, regions, responsefile, outfile):
    '''
    Plot per-conductor (wire/strip) respnonses.
    '''
    import wirecell.sigproc.response.persist as per
    import wirecell.sigproc.response.plots as plots

    trange = list(map(int, trange.split(',')))
    if regions:
        regions = list(map(int, regions.split(',')))
    fr = per.load(responsefile)
    plots.plot_conductors(fr, outfile, trange, title, log10, regions)


@cli.command("plot-response-2d")
@click.option("-t", "--title", default=None, type=str,
              help="Per-plane title. May use {plane}, {planeid}, {gain} (mV/fC) "
              "and {shaping} (us). def: '{plane} plane field response [* electronics]'")
@click.option("--suptitle", default=None, type=str,
              help="Overall figure title. May use {gain} and {shaping}.")
@click.option("-z", "--zlabel", default=None, type=str,
              help="Colorbar label. May use {eps} and {vmax} (in --zunit), {decades} "
              "and {zunit}, e.g. 'log10(ADC) / {eps:.2g} {zunit}'. def: depends on --scale.")
@click.option("-p", "--planes", default="0,1,2", show_default=True,
              help="Comma-separated planeids to plot, one panel each.")
@click.option("--plane-names", default="UVW", show_default=True,
              help="One letter per planeid used for {plane} in titles, e.g. UVX.")
@click.option("--elec/--no-elec", default=True, show_default=True,
              help="Convolve the field response with the electronics response.")
@click.option("-g", "--gain", default="14*mV/fC", show_default=True,
              help="Electronics peak gain, with units.")
@click.option("-s", "--shaping", default="2*us", show_default=True,
              help="Electronics shaping time, with units.")
@click.option("--elec-type", default="cold", show_default=True,
              type=click.Choice(["cold", "warm"]),
              help="Electronics response model.")
@click.option("--scale", default="signedlog", show_default=True,
              type=click.Choice(["signedlog", "symlog", "linear"]),
              help="Color scale. signedlog: sign(x)*log10(|x|/eps), as in the WCT SP paper; "
              "symlog: matplotlib SymLogNorm with values on the colorbar; linear.")
@click.option("--decades", default=4.0, show_default=True, type=float,
              help="For log scales, decades shown below vmax (eps = vmax*10^-decades).")
@click.option("--vmax", default=None, type=float,
              help="Max |value| in --zunit. def: max over all plotted planes.")
@click.option("--zunit", default=None, type=str,
              help="Unit for plotted values as a wirecell.units expression, "
              "e.g. 'mV', 'volt', '1e-3*mV', 'picoampere'. "
              "def: mV with electronics, picoampere without.")
@click.option("-c", "--cmap", default="RdBu", show_default=True,
              help="Matplotlib colormap name, e.g. RdBu, seismic, bwr_r, jet.")
@click.option("--trange", default=None, type=str,
              help="Time range as comma pair with units, e.g. '40*us,70*us'. def: full.")
@click.option("--prange", default=None, type=str,
              help="Pitch range as comma pair of numbers in --pitch-unit. def: full.")
@click.option("--pitch-unit", default="mm", show_default=True,
              type=click.Choice(["mm", "pitch"]),
              help="Express transverse position in mm or in units of wire pitch.")
@click.option("--reflect/--no-reflect", default=True, show_default=True,
              help="Fill in the other side of each wire by symmetry.")
@click.option("--negate/--no-negate", default=False, show_default=True,
              help="Flip sign. FR files give the current from one electron, so "
              "collection is negative; --negate shows it positive as in the WCT SP paper.")
@click.option("--figsize", default=None, type=str,
              help="Figure size in inches as 'width,height'.")
@click.option("--dpi", default=150, show_default=True, type=int,
              help="Output resolution for raster formats.")
@click.argument("responsefile")
@click.argument("outfile")
def plot_response_2d(title, suptitle, zlabel, planes, plane_names, elec, gain, shaping,
                     elec_type, scale, decades, vmax, zunit, cmap, trange, prange,
                     pitch_unit, reflect, negate, figsize, dpi, responsefile, outfile):
    '''
    Plot per-plane 2D maps of response vs time and transverse position.

    By default the field response is convolved with the electronics
    response and drawn on a signed log10 color scale, like Fig. 22 of
    the WCT signal processing paper (arXiv:1802.08709).

    Example:

        wcpy sigproc plot-response-2d -g '7.8*mV/fC' --trange '40*us,70*us'
        --title '{plane} plane, {gain:.1f} mV/fC' fr.json.bz2 out.png
    '''
    import wirecell.sigproc.response.persist as per
    import wirecell.sigproc.response.plots as plots

    def pair(text, conv):
        vals = [conv(v) for v in text.split(",")]
        if len(vals) != 2:
            raise click.BadParameter(f'expected a comma pair, got "{text}"')
        return vals

    sup_fmt = dict(gain=1.0, shaping=1.0)
    title_fmt = dict(plane="U", planeid=0, **sup_fmt)
    z_fmt = dict(eps=1.0, vmax=1.0, decades=4.0, zunit="mV")
    for opt, text, fmt in (("--title", title, title_fmt),
                           ("--suptitle", suptitle, sup_fmt),
                           ("--zlabel", zlabel, z_fmt)):
        if not text:
            continue
        try:
            text.format(**fmt)
        except (KeyError, IndexError, ValueError) as err:
            raise click.BadParameter(
                f'bad format "{text}": {err!r}. Allowed fields: {list(fmt)}',
                param_hint=opt)

    planeids = [int(p) for p in planes.split(",")]
    zunit_val = unitify(zunit) if zunit else None

    fr = per.load(responsefile)
    fig = plots.plot_planes_2d(
        fr, planeids=planeids, plane_names=plane_names,
        elec=elec, gain=unitify(gain), shaping=unitify(shaping),
        elec_type=elec_type, reflect=reflect, negate=negate,
        scale=scale, decades=decades,
        vmax=vmax, cmap=cmap, zunit=zunit_val, zunit_name=zunit,
        trange=pair(trange, unitify) if trange else None,
        prange=pair(prange, float) if prange else None,
        pitch_unit=pitch_unit, title=title, suptitle=suptitle, zlabel=zlabel,
        figsize=pair(figsize, float) if figsize else None)
    fig.savefig(outfile, dpi=dpi)
    log.info(f'saved {outfile}')



@cli.command("plot-spectra")
@click.argument("responsefile")
@click.argument("outfile")
@click.pass_context
def plot_spectra(ctx, responsefile, outfile):
    '''
    Plot per plane response spectra.
    '''
    import wirecell.sigproc.response.persist as per
    import wirecell.sigproc.response.plots as plots

    fr = per.load(responsefile)
    plots.plot_specs(fr, outfile)


@cli.command("plot-electronics-response")
@click.option("-g", "--gain", default=14.0,
              help="Set gain in mV/fC.")
@click.option("-s", "--shaping", default=2.0,
              help="Set shaping time in us.")
@click.option("-t", "--tick", default=0.5,
              help="Set tick time in us (0.1 is good for no shaping).")
@click.option("-e", "--electype", default="cold",
              help="Set electronics type [cold | warm] (def: cold).")
@click.argument("plotfile")
@click.pass_context
def plot_electronics_response(ctx, gain, shaping, tick, electype, plotfile):
    '''
    Plot the electronics response function.
    '''
    gain *= units.mV/units.fC
    shaping *= units.us
    tick *= units.us
    import wirecell.sigproc.plots as plots
    fig = plots.one_electronics(gain, shaping, tick, electype)
    fig.savefig(plotfile)


@cli.command("convert-noise-spectra")
@click.option("-f","--format", default="microboonev1",
                  help="Format of input file")
@click.argument("inputfile")
@click.argument("outputfile")
@click.pass_context
def convert_noise_spectra(ctx, format, inputfile, outputfile):
    '''
    Convert an file of noise spectra in some external format into WCT format.
    '''
    loader = None
    if format == "microboonev1":
        from wirecell.sigproc.noise.microboone import load_noise_spectra_v1
        loader = load_noise_spectra_v1
    elif format == "icarusv1-incoherent":
        from wirecell.sigproc.noise.icarus import load_noise_spectra
        loader = load_noise_spectra
    elif format == "icarusv1-coherent":
        from wirecell.sigproc.noise.icarus import load_coherent_noise_spectra
        loader = load_coherent_noise_spectra

    if not loader:
        click.echo('Unknown format: "%s"' % format)
        sys.exit(1)

    spectra = loader(inputfile)

    from wirecell.sigproc.noise import persist
    persist.dump(outputfile, spectra)

@cli.command("convert-electronics-response")
@click.argument("inputfile")
@click.argument("outputfile")
@click.pass_context
def convert_noise_spectra(ctx, inputfile, outputfile):
    '''
    Convert a table of electronics response function in some external format into WCT format.
    '''
    from wirecell.sigproc.response import load_text_electronics_response
    loader = load_text_electronics_response
    if not loader:
        click.echo('Unknown format: "%s"' % format)
        sys.exit(1)

    elecresp = loader(inputfile)

    from wirecell.sigproc.response import persist
    persist.dump(outputfile, elecresp)

from wirecell.util.cli import jsonnet_loader
from wirecell.util import jsio
@cli.command("plot-noise-spectra")
@click.option("-z", "--zero-suppress", is_flag=True, default=False, help="Set zero frequency bin to zero")
@jsonnet_loader("spectra")
@click.argument("plotfile")
@click.pass_context
def plot_noise_spectra(ctx, zero_suppress, spectra, plotfile, **kwds):
    '''
    Plot contents of a WCT noise spectra file such as produced by
    the convert-noise-spectra subcommand or a NoiseModeler.
    '''
    from wirecell.sigproc.noise import plots
    plots.plot_many(spectra, plotfile, zero_suppress)



@cli.command("channel-responses")
@click.option("-t","--tscale", default="0.5*us", type=str,
                  help="Scale of time axis in the histogram.")
@click.option("-s","--scale", default="1e-9*0.5/1.13312", type=str,
                  help="Scale applied to the samples.")
@click.option("-n","--name", default="pResponseVsCh",
                  help="Data name (eg, the TH2D name if using 'hist' schema")
@click.argument("infile")
@click.argument("outfile")
@click.pass_context
def channel_responses(ctx, tscale, scale, name, infile, outfile):
    '''Produce the per-channel calibrated response JSON file from a TH2D
    of the given name in the input ROOT file provided by the analysis.

    - tscale :: a number to multiply to the time axis of the histogram
      in order to bring the result into the WCT system of units.  It
      may be expressed as a string of an algebraic expression which
      includes symbols, eg "0.5*us".

    - scale :: a number multiplied to all samples in the histogram in
      order to make the sample value a unitless relative measure.  It
      may be expressed as a string of an algebraic expression which
      includes symbols, eg "0.5*us". For uBoone's initial
      20171006_responseWaveforms.root the appropriate scale is
      1e-9*0.5/1.13312 = 4.41267e-10
    '''
    import json
    import ROOT
    from root_numpy import hist2array

    tscale = eval(tscale, units.__dict__)
    scale = eval(scale, units.__dict__)

    tf = ROOT.TFile.Open(str(infile))
    assert(tf)
    h = tf.Get(str(name))
    if not h:
        click.echo('Failed to get histogram "%s" from %s' % (name, infile))
        sys.exit(1)

    arr,edges = hist2array(h, return_edges=True)

    arr *= scale
    tedges = edges[1]
    t0,t1 = tscale*(tedges[0:2])
    tick = t1-t0

    nchans, nticks = arr.shape
    channels = list()
    for ch in range(nchans):
        # reduce down to ~32 bit float precision to save file space
        res = [float("%.6g"%x) for x in arr[ch,:].tolist()]
        one = [ch, res]
        channels.append(one)

    dat = dict(tick=tick, t0=t0, channels=channels)

    jtext = json.dumps(dat, indent=4)
    if outfile.endswith(".json.bz2"):
        import bz2
        bz2.BZ2File(outfile, 'w').write(jtext)
        return
    if outfile.endswith(".json.gz"):
        import gzip
        gzip.open(outfile, 'wb').write(jtext) # wb?
        return

    open(outfile, 'w').write(jtext)
    return


@cli.command("plot-configured-spectra")
@click.option("-t","--type", default="GroupNoiseModel", help="component type name")
@click.option("-n","--name", default="inco", help="component instance name")
@click.option("-d","--data", default="spectra", help="the key in .data holding configured spectra")
@click.option("-c", "--coupling", type=click.Choice(["ac","dc"]), default="dc",
              help="To suppress zero-frequency bin ('ac') or not ('dc'), def=dc")
@click.option("-o","--output", default="/dev/stdout", help="output for plots")
@click.argument("cfgfile")
@click.argument("output")
def configured_spectra(type, name, data, coupling, output, cfgfile):
    '''
    Plot configured spectra
    '''
    from wirecell.util import jsio
    from wirecell.sigproc.noise.plots import plot_many

    got = None
    for one in jsio.load(cfgfile):
        if one['type'] == type and one['name'] == name:
            got=one['data'][data]
            break
    if got is None:
        raise click.BadParameter(f'failed to find node {type}:{name}')

    zero_suppress = coupling == "ac"
    plot_many(got, output, zero_suppress)


@cli.command("track-response")
@click.option("-d", "--detector",
              type=click.Choice(["uboone", "sbnd", "pdhd", "pdvd-top", "pdvd-bottom"]),
              required=True,
              help="Detector name; selects defaults from track_response_defaults.jsonnet.")
@click.option("--fr",         default=None, type=str,   help="Override FR json.bz2 file.")
@click.option("--er",         default=None, type=str,   help="Override JsonElecResponse file (er_kind=json).")
@click.option("--gain",       default=None, type=str,   help="Override FE gain, e.g. '14.0*mV/fC'.")
@click.option("--shaping",    default=None, type=str,   help="Override shaping time, e.g. '2.2*us'.")
@click.option("--postgain",   default=None, type=float, help="Override post-shaping gain factor.")
@click.option("--adc-per-mv", default=None, type=float, help="Override ADC counts per mV.")
@click.option("--adc-tick",   default=None, type=str,   help="Override DAQ tick, e.g. '500*ns'.")
@click.option("--chndb-resp", default=None, type=str,   help="Path to chndb-resp.jsonnet for overlay.")
@click.option("--output-window", default=None, type=str,
              help="Working time window for FR⊗ER convolution, e.g. '160*us'. "
                   "Pads FR/ER to avoid circular-convolution wraparound.")
@click.option("--export-jsonnet", default=None, type=str,
              help="Write chndb-resp-style jsonnet (u_resp/v_resp) to this path.")
@click.option("-o", "--output-dir", default=".", show_default=True,
              help="Directory for output PNG files.")
@click.pass_context
def track_response(ctx, detector, fr, er, gain, shaping, postgain, adc_per_mv,
                   adc_tick, chndb_resp, output_window, export_jsonnet, output_dir):
    """Compute and plot the FR⊗ER perpendicular-line track response per plane (U, V).

    Loads per-detector defaults from track_response_defaults.jsonnet; individual
    options override the defaults. Writes track_response_{detector}_{plane}.png
    files to --output-dir.
    """
    import os
    import numpy as np
    from wirecell.sigproc.track_response import (
        load_detector_config, make_track_response, make_plot, parse_chndb_resp,
        export_chndb_resp, CHNDB_KEYS,
    )
    from wirecell.sigproc.response import persist
    from wirecell.util.fileio import wirecell_path

    cfg = load_detector_config(
        detector,
        fr=fr, er_file=er, gain=gain, shaping=shaping,
        postgain=postgain, adc_per_mv=adc_per_mv, adc_tick=adc_tick,
        chndb_resp=chndb_resp, output_window=output_window,
    )

    log.debug(f"Loading FR: {cfg['fr']}")
    frd = persist.load(cfg['fr'], paths=wirecell_path())

    chndb = None
    if cfg.get('chndb_resp'):
        chndb = parse_chndb_resp(cfg['chndb_resp'])

    waves, tick = make_track_response(frd, cfg)

    er_kind = cfg.get('er_kind', 'cold')
    if er_kind == 'cold':
        params_str = (
            f"gain={cfg['gain'] / (units.mV / units.fC):.1f} mV/fC  "
            f"shaping={cfg['shaping'] / units.us:.1f} µs  "
            f"postgain={cfg['postgain']}  "
            f"ADC/mV={cfg['adc_per_mv']}  "
            f"tick={tick / units.ns:.0f} ns"
        )
    else:
        params_str = (
            f"ER={cfg.get('er_file','?')}  "
            f"postgain={cfg['postgain']}  "
            f"ADC/mV={cfg['adc_per_mv']}  "
            f"tick={tick / units.ns:.0f} ns"
        )

    det_label = {
        "uboone": "MicroBooNE",
        "sbnd":   "SBND",
        "pdhd":   "ProtoDUNE-HD",
        "pdvd-bottom": "ProtoDUNE-VD bottom CRP",
        "pdvd-top":    "ProtoDUNE-VD top CRP",
    }.get(detector, detector)

    if export_jsonnet:
        export_chndb_resp(waves, cfg, export_jsonnet, detector=detector)
        click.echo(f"  wrote {export_jsonnet}")

    os.makedirs(output_dir, exist_ok=True)
    for plane_label, wave_adc in sorted(waves.items()):
        chndb_ref = chndb[CHNDB_KEYS[plane_label]] if chndb else None
        pk_pos = wave_adc[np.argmax(wave_adc)]
        pk_neg = wave_adc[np.argmin(wave_adc)]
        log.info(f"  plane {plane_label}: peak={pk_pos:+.2f} ADC  trough={pk_neg:+.2f} ADC")
        outpath = os.path.join(output_dir, f"track_response_{detector}_{plane_label}.png")
        make_plot(wave_adc, chndb_ref,
                  tick=tick, plane_label=plane_label,
                  det_label=det_label, params_str=params_str,
                  outpath=outpath)
        click.echo(f"  wrote {outpath}")


@cli.command("fwd")
@click.option("--plots", type=str, default=None,
              help="comma-separated list regex to match on plot categories")
@click.option("-o","--output", default="/dev/stdout", help="output for plots")
@click.argument("detector")
def fwd(plots, output, detector):
    '''
    Simple exercise of ForWaRD
    '''
    import numpy

    if plots:
        plots = [re.compile(p) for p in plots.split(",")]
    def will_plot(key):
        if not plots:
            return True         # all
        for p in plots:
            if p.match(key):
                return True
        return False

    from . import fwd
    from wirecell.util.plottools import pages
    import matplotlib.pyplot as plt

    # ADC sample time basis
    T=0.5*units.us
    N=1024
    Fmax = 1.0/T
    times = fwd.make_times(N, T)

    # FR and thus DR time basis is 5x more fine than ADC
    dr_fine = fwd.DetectorResponse("det fine", detector)
    print(dr_fine)
    nrebin = int(T/dr_fine.T)

    # A rebinned dr but that does not convolve in the slower sampling.
    dr = fwd.rebin(dr_fine, nrebin, "det tick")
    dr.er = fwd.rebin(dr_fine.er, nrebin, "elec tick")
    dr.fr = fwd.rebin(dr_fine.fr, nrebin, "field tick")
    print (dr)

    # The noise "signal"
    noi = fwd.Noise("noise", times, detector)

    # Display units
    dunits = fwd.unit_info()

    # Simple diffusion model
    smears = list()
    sigmas = numpy.array([1,2,4,8])*units.us
    for sigma in sigmas:
        # smear = fwd.gauss_wave(times, sigma*units.us);
        smear = fwd.gauss_wave(times, sigma, times[N//2]);
        smears.append(fwd.Signal(f'{sigma/units.us} us smear', times, smear))

    # Simple track signal model: MIP tracks of different sample time duration
    speed = 1.6 * units.mm / units.us
    mip_ione = 55000/units.cm * speed
    qstep = mip_ione * T
    track_widths = numpy.array([2, 10, 100, 400])*units.us
    squares = [fwd.square(times, w, name=f'{w/units.us} us track') * qstep for w in track_widths]

    # Simple multi-Gaussian "blips" signal model
    blips = list()
    blip_counts = (2, 10, 100)
    for n in blip_counts:
        wave = fwd.randgauss_wave(times, n=n,
                                  amprange=(0.5*qstep, 2*qstep),
                                  sigrange=(0.1*units.us, 0.5*units.us),
                                  timerange=(200*units.us, 300*units.us))
        sig = fwd.Signal(f'{n} blips', times, numpy.sum(wave, axis=0))
        blips.append(sig)

    # Note, order here matches forward.org presentation.
    # Changing it will break rebuilding that file.
    with pages(output) as out:

        # Responses
        if will_plot("responses"):
            for one in [dr_fine, dr]:
                fwd.plot_convo(one.fr, one.er, one,
                               dunits['field'], dunits['elec'], dunits['det'],
                               flimiter = fwd.range_limiter(0, Fmax / 2))
                out.savefig()
                plt.clf()

        # Noise
        if will_plot("noise"):
            fwd.plot_noise(noi, dunits['noise'])
            out.savefig()
            plt.clf()

        # Several pages of diffusion of tracks 
        square_sigs = list()    # collect
        for square in squares:
            sigs = [fwd.Convolution(square.name, square, r, "same") for r in smears]
            square_sigs.append(sigs)

            if will_plot("square_sigs"):
                fwd.plot_convo(square, smears, sigs,
                               dunits['ionized'], dunits['diffusion'], dunits['drifted'],
                               flimiter = fwd.range_limiter(0, Fmax / 2))
                out.savefig()
                plt.clf()

        # Track (x) response
        square_meas_quiet = list() # collect
        for sigs, tw in zip(square_sigs, track_widths):
            meas = [fwd.Convolution(f'{tw/units.us} us track', sig, dr) for sig in sigs]
            square_meas_quiet.append(meas)
            if will_plot("square_measures_quiet"):
                fwd.plot_convo(sigs, dr, meas,
                               dunits['drifted'], dunits['det'], dunits['quiet'],
                               flimiter = fwd.range_limiter(0, Fmax / 2))
                out.savefig()
                plt.clf()

        for sigs in square_meas_quiet:
            if will_plot("square_measures_noise"):
                sig = sigs[1]
                tot = sig + noi
                tot.name = sig.name + " + noise"
                fwd.plot_signal_noise(sig, noi, tot,
                                      dunits['noise'],
                                      flimiter = fwd.range_limiter(0, Fmax / 2))
                out.savefig()
                plt.clf()


        # Several pages of diffusion of different number of Gaussian "blips"
        blips_sigs = list()
        for sig in blips:
            sigs = [fwd.Convolution(sig.name, sig, r, "same") for r in smears]        
            blips_sigs.append(sigs)
            if will_plot("blips_sigs"):
                fwd.plot_convo(sig, smears, sigs,
                               dunits['ionized'], dunits['diffusion'], dunits['drifted'],
                               flimiter = fwd.range_limiter(0, Fmax / 2))
                out.savefig()
                plt.clf()

        blips_meas_quiet = list() # collect
        for sigs, nblips in zip(blips_sigs, blip_counts):
            meas = [fwd.Convolution(f'{nblips} blips', sig, dr) for sig in sigs]
            blips_meas_quiet.append(meas)
            if will_plot("blips_measures_quiet"):
                fwd.plot_convo(sigs, dr, meas,
                               dunits['drifted'], dunits['det'], dunits['quiet'],
                               flimiter = fwd.range_limiter(0, Fmax / 2))
                out.savefig()
                plt.clf()
                

        for sigs in blips_meas_quiet:
            if will_plot("blips_measures_noise"):
                sig = sigs[-1]
                tot = sig + noi
                tot.name = sig.name + " + noise"
                fwd.plot_signal_noise(sig, noi, tot,
                                      dunits['noise'],
                                      flimiter = fwd.range_limiter(0, Fmax / 2))
                out.savefig()
                plt.clf()
                
        
# next
# - [x] factor gauss smear to function and out of plot_signal_demo
# - [x] factor out demo and plotting from plot_signal_demo
# - [x] convolve signal with response and plot wave/spec
# - [x] understand noise mode/mean/energy
# - [x] understand noise normalization
# - [x] implement noise sim
# - [x] add simple signal sim (track and blip)
# - [x] plot signal spectrum as function of track length 
# - [ ] understand signal normalization
# - [ ] signal spec + noise spec + FoRD
# - [ ] plot (normalized) signal/noise spectra with shrinkage coefficients overlayed
                

@cli.command("gen-l1sp-kernels")
@click.option("-d", "--detector", default=None, type=str,
              help="Detector preset name in track_response_defaults.jsonnet "
                   "(e.g. pdhd, pdvd-bottom, pdvd-top). Populates fr/er/gain/"
                   "shaping/postgain/adc_per_mv/output_window from the shared "
                   "defaults. Individual flags override the preset.")
@click.option("-g", "--gain", default=None, type=str,
              help="FE peak gain, e.g. '14*mV/fC'.")
@click.option("-s", "--shaping", default=None, type=str,
              help="FE shaping time, e.g. '2.2*us'.")
@click.option("--postgain", default=None, type=float,
              help="Post-FE gain factor.")
@click.option("--adc-per-mv", default=None, type=float,
              help="ADC counts per mV at the input of the digitizer.")
@click.option("--coarse-time-offset", default=None, type=str,
              help="L1SPFilterPD m_coarse_time_offset (default -8 µs).")
@click.option("--fine-time-offset", default=None, type=str,
              help="L1SPFilterPD m_fine_time_offset (default 0 µs).")
@click.option("--induction-planes", default=None, type=str,
              help="Comma-separated induction plane indices (default '0,1').")
@click.option("--collection-plane", default=None, type=int,
              help="Collection plane index used as positive-case unipolar "
                   "basis (default 2 = W).")
@click.option("--elec-type", default=None, type=str,
              help="Analytical electronics model: cold or warm (default cold). "
                   "Only consulted when er_kind=cold.")
@click.option("--er-kind", default=None, type=click.Choice(["cold", "json"]),
              help="Electronics-response source: 'cold' (analytical) or "
                   "'json' (JsonElecResponse JSON.bz2 via --er-file).")
@click.option("--er-file", "--er", "er_file", default=None, type=str,
              help="JsonElecResponse JSON.bz2, used when --er-kind=json.")
@click.option("--output-window", default=None, type=str,
              help="Convolution time window, e.g. '160*us'. Pads FR + ER when "
                   "longer than the FR file's native length so the bipolar "
                   "induction tail does not wrap (PDVD: 160 µs).")
@click.option("--fr", "fr_file", default=None, type=str,
              help="Field-response tarball; required unless -d/--detector is "
                   "given (in which case the preset's `fr` field is used).")
@click.argument("output")
def gen_l1sp_kernels(detector, gain, shaping, postgain, adc_per_mv,
                     coarse_time_offset, fine_time_offset,
                     induction_planes, collection_plane, elec_type,
                     er_kind, er_file, output_window,
                     fr_file, output):
    '''
    Generate the L1SPFilterPD response-kernel JSON+bz2 file.

    Two invocation styles:

    With -d/--detector (recommended for new builds; reads
    wirecell/sigproc/track_response_defaults.jsonnet)::

        wirecell-sigproc gen-l1sp-kernels -d pdvd-bottom  pdvd_bottom_l1sp_kernels.json.bz2
        wirecell-sigproc gen-l1sp-kernels -d pdvd-top     pdvd_top_l1sp_kernels.json.bz2

    Flat-flag form (legacy)::

        wirecell-sigproc gen-l1sp-kernels \\
            --fr dune-garfield-1d565.json.bz2 \\
            --gain '14*mV/fC' --shaping '2.2*us' \\
            --postgain 1.0 --adc-per-mv 11.703 \\
            --coarse-time-offset '-8*us' \\
            pdhd_l1sp_kernels.json.bz2

    OUTPUT   : output path, must end in .json or .json.bz2.
    '''
    from wirecell.sigproc.l1sp import build_l1sp_kernels, save_l1sp_kernels

    # Step 1: load detector preset (if any) and let CLI flags override.
    if detector:
        from wirecell.sigproc.track_response import load_detector_config
        # load_detector_config converts 'gain', 'shaping', 'output_window'
        # to WC internal units (numbers), and leaves the rest untouched.
        cfg = load_detector_config(detector)
    else:
        cfg = {}

    def _pick_str(cli_val, key, fallback):
        '''CLI flag (str) wins; else preset (raw string or already-converted
        scalar — both ok for unitify()); else fallback (str).'''
        if cli_val is not None:
            return cli_val
        v = cfg.get(key)
        return v if v is not None else fallback

    def _pick_num(cli_val, key, fallback):
        if cli_val is not None:
            return cli_val
        v = cfg.get(key)
        return v if v is not None else fallback

    # Resolve every parameter.  Fallbacks reproduce the legacy CLI defaults.
    fr_file_resolved = fr_file or cfg.get('fr')
    if not fr_file_resolved:
        raise click.UsageError("FR file is required (positional argument or "
                               "via -d/--detector preset)")

    er_kind_resolved = er_kind if er_kind is not None else cfg.get('er_kind', 'cold')
    er_file_resolved = er_file if er_file is not None else cfg.get('er_file')

    def _resolve_unit(cli_val, cfg_key, fallback_str):
        '''Return a WC-internal-units number.  CLI is a unit string;
        cfg value is already-unitified by load_detector_config.'''
        if cli_val is not None:
            return unitify(cli_val)
        if cfg.get(cfg_key) is not None:
            return cfg[cfg_key]
        return unitify(fallback_str)

    # gain/shaping ignored when er_kind='json'; pass dummies on that path.
    if er_kind_resolved == 'cold':
        gain_v    = _resolve_unit(gain,    'gain',    '14.0*mV/fC')
        shaping_v = _resolve_unit(shaping, 'shaping', '2.2*us')
    else:
        gain_v = 0.0
        shaping_v = 0.0

    postgain_v         = _pick_num(postgain,         'postgain',         1.2)
    adc_per_mv_v       = _pick_num(adc_per_mv,       'adc_per_mv',       4096.0 / 2000.0)
    coarse_v           = _resolve_unit(coarse_time_offset, 'coarse_time_offset', '-8.0*us') / units.us
    fine_v             = _resolve_unit(fine_time_offset,   'fine_time_offset',   '0.0*us')  / units.us
    elec_type_v        = _pick_str(elec_type,        'elec_type',        'cold')
    induction_planes_v = _pick_str(induction_planes, 'induction_planes', '0,1')
    collection_plane_v = _pick_num(collection_plane, 'collection_plane', 2)

    # output_window: CLI string → unitify → µs.  Preset value (already in WC
    # units via load_detector_config) → divide by units.us.
    if output_window is not None:
        output_window_us = unitify(output_window) / units.us
    elif cfg.get('output_window') is not None:
        output_window_us = float(cfg['output_window']) / units.us
    else:
        output_window_us = None

    induction_idx = tuple(int(x) for x in induction_planes_v.split(",") if x.strip())

    data = build_l1sp_kernels(
        fr_file=fr_file_resolved,
        gain=gain_v,
        shaping=shaping_v,
        postgain=postgain_v,
        adc_per_mv=adc_per_mv_v,
        coarse_time_offset_us=coarse_v,
        fine_time_offset_us=fine_v,
        elec_type=elec_type_v,
        er_kind=er_kind_resolved,
        er_file=er_file_resolved,
        output_window_us=output_window_us,
        induction_plane_indices=induction_idx,
        collection_plane_index=collection_plane_v,
    )
    save_l1sp_kernels(data, output)
    log.info(f"wrote {output}: {len(data['planes'])} induction plane(s), "
             f"n_samples={data['meta']['n_samples']}, "
             f"period={data['meta']['period_ns']} ns, "
             f"er_kind={er_kind_resolved}")


def main():
    cli(obj=dict())

if '__main__' == __name__:
    main()
