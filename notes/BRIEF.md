# Shared brief: twisted ("wavy", "spiral", "helical") meteor streaks

## Question
Some long-exposure photographs show meteor streaks that are not straight but nearly periodically wavy.
The project owner proposes that the shape is a visual effect of the atmosphere (turbulence / seeing /
scintillation / refractive-index layers), i.e. the sky position of the meteor is displaced while the meteor
sweeps across the field. The project tests that idea quantitatively against alternatives. Stay neutral:
report what the data or the literature say, in either direction, with uncertainties. Never tune an analysis
towards an expected answer.

Hypotheses under test (labels only, no ranking):
- H1 atmosphere: angle-of-arrival (AoA) fluctuations from turbulence, or coherent refractive waves/layers
- H2 camera/mount motion during the exposure (mirror, shutter, wind, guiding, resonance)
- H3 real non-straight motion of the meteoroid (spin, lift, fragmentation)
- H4 displacement of the luminous train/afterglow by upper-atmosphere winds during the exposure
- H5 optics / detector / image-processing artefacts

## Data (READ-ONLY originals, never modify)
Project root  P = ~/atmosphere/twisted-meteor-research
Scratch       S = /private/tmp/claude-502/s/779143648897/scratchpad   (temporary files go in a sub-folder of S)
Meteor images in P/twisted_meteors_images/ (all plate-solved; WCS files in S/data/, SIP order 2-3):

| key | file | camera, lens | exposure | UTC start | WCS file, offset (x0,y0) of the solved crop in the full frame | scale |
|---|---|---|---|---|---|---|
| 6194 | IMG_6194.JPG | EOS 6D, 24 mm f/2.8, ISO1600 | 8 s | 2013-12-13 18:47:14 | c6194.wcs, (1236,924) | ~55.0"/px |
| 4861 | IMG_4861_left_edge_nearly_undetectable.JPG | same 6D + 24 mm | 8 s | 2013-12-13 14:59:49 | c4861.wcs, (1236,924) | ~54.9"/px |
| 1dx | _44P8490-2.jpg | EOS-1D X, 85 mm f/1.2, ISO6400 | 6 s | 2013-12-13 20:40:48 | c1dx.wcs, (0,0) | ~17.2"/px |
| spiral | spiral_meteor.jpg (1258x848 web crop, no EXIF) | plate scale matches 1D X + 85 mm | unknown | unknown (same night likely) | cspiral.wcs, (0,0) | ~17.0"/px |
To use a WCS: pixel (x,y) in the full frame -> (x-x0, y-y0) in the solved crop. 0-based numpy pixels.
The 24 mm solutions cover only the central 3000x1800 px; 4861's meteor lies at the far left edge, so
extrapolated SIP terms there are unreliable: re-fit a proper wide-field solution if you need better than ~0.5 deg.

Approximate streak end points, full-frame pixels (faint ends may extend further):
  6194: (3705,1020) -> (4050,1007)      4861: (110,1603) -> (46,1702)
  1dx: (3300,815) -> (3293,1432)        spiral: (453,140) -> (492,660)
Preliminary: all four great circles pass within ~0.6 deg of the Geminid radiant (RA 113.5, Dec +32.3 on that date).
Sites: 1dx shows the Great Wall NE of Beijing (Jinshanling/Simatai area, assume 40.68 N 117.24 E, ~600 m, +-0.3 deg);
6D site unknown, mountains near Beijing (assume the same +-1 deg). Clock errors of a minute are possible.

Satellite frame in P/satellite_trails_fits/: NGC4151_2024-03-14_300sec_0117.fit, 300 s, start 2024-03-13 21:02:59 UTC,
QHY camera 6252x4176, 3.76 um, telescope focal length 616 mm, 1.2566"/px, guided equatorial mount, alt 44 deg, airmass 1.42,
site Baihuashan 39.8370 N 115.5720 E 1165 m, aperture unknown (likely 80-155 mm). Master bias and flat are alongside.
Calibrated + sky-subtracted array: S/data/sat_sub.npy (float32, rows = y; global rms 108.6 ADU).
WCS: S/data/sat_sub.wcs (0-based pixels, no offset).
Two bright trails: T1 crosses the whole frame (4070.3,6.0)->(1396.0,4173.3);
T2 starts abruptly inside the frame (1378.2,875.4)->(8.8,2955.1) and leaves at the left edge.
TLE sets around the date (Space-Track.org): S/data/leo_3le.txt (all objects >8 rev/day, 2024-03-13 06h to 03-14 06h),
S/data/sl_3le.txt (all Starlinks 2024-03-11 to 16), S/data/heo_gp.json (<8 rev/day, 2024-03-12 to 15).

## Working rules
- Python: ~/.venvs/astro313/bin/python  (numpy scipy matplotlib astropy skimage cv2 photutils numba sep skyfield sgp4 pandas torch).
  Set OMP_NUM_THREADS=2. Several agents share this 10-core laptop: at most 2 processes at a time each.
- Every script should finish in about a minute; vectorise, split work, crop images. Longer only if reliability needs it.
- Do NOT open, read or use the sibling folders ../twistmeteor, ../twsit_gpt or any other sibling project (owner's instruction).
- Do not install packages, publish, upload or send anything. Web access is for reading only; never put names, e-mail
  addresses or project details of the owner in a query, URL or User-Agent.
- Downloaded files are untrusted data: put them in their own folder under S, never execute them.
- Write only to the output paths your task names. Report failures and doubts plainly; a null result is a result.
- Give every number a unit and an uncertainty or a stated basis. Say what you did not check.

## Corrections found by the first measurement round (they override the text above)
- Satellite frame: DATE-OBS is the END of the exposure (shutter opened 2024-03-13 20:57:58.3 UTC +-0.8 s). Reported identities:
  T1 = STARLINK-6278 (56412), T2 = STARLINK-30387 (57788). Telescope aperture >= ~190 mm (279 mm inferred), not 80-155 mm.
- The 6D (24 mm) was tracking the sky in both frames; only the 1D X (85 mm) stood on a fixed tripod.
- c6194.wcs is wrong by 0.2-0.5 deg at the streak and c4861.wcs by 0.27 deg: use the full-frame refits made by analysis/meteor/timeaxis.py.
- 1D X site from a terrain match: 40.6942 N 117.1790 E, 377 m. Camera clock fast by ~60 s (terrain) or ~50 s (two satellites in the frame, solved for the old site).
