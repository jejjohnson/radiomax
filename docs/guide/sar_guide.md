---
title: SAR
---

# SAR

[`radiomax.sar`](xref:api#radiomax.sar) turns a SAR image's digital numbers into backscatter, and finds where a point on the ground is in the image. Speckle filters read a neighbourhood, so they are not here but in geoops.

## From digital numbers

A product comes with a table $A$ for each quantity, and the quantity is

$$
x = \left(\frac{DN}{A}\right)^2
$$

with $DN$ the amplitude of the pixel. The table decides whether $x$ is $\beta^0$, $\sigma^0$ or $\gamma^0$. This is the worked example of [ESA's note on Sentinel-1](https://sentinels.copernicus.eu/documents/247904/685163/S1-Radiometric-Calibration-V1.0.pdf), a small region whose mean intensity is 22142.71:

```python
>>> import numpy as np
>>> import radiomax.sar as sar
>>> sigma0 = sar.dn_to_backscatter(np.sqrt(22142.71), 319.946)
>>> round(float(10.0 * np.log10(sigma0)), 2)
-6.65
```

Average the intensity and not the decibels. For a complex image, $DN$ is $|I + iQ|$: take `abs` first. The thermal noise is the reader's to subtract, and the difference may be negative.

## Three areas

The three quantities divide one power by three areas: the slant range plane for $\beta^0$, the ground for $\sigma^0$, and the plane perpendicular to the slant range for $\gamma^0$. With $\theta_i$ the angle of incidence,

$$
\sigma^0 = \beta^0 \sin\theta_i = \gamma^0 \cos\theta_i
$$

```python
>>> incidence = np.asarray([30.0, 45.0])
>>> sar.sigma0_to_beta0(0.1, incidence).round(4)
array([0.2   , 0.1414])
>>> sar.sigma0_to_gamma0(0.1, incidence).round(4)
array([0.1155, 0.1414])
```

Nothing needs the angle when the product has all three tables, because it is in them: $\cos\theta_i = A_\gamma^2 / A_\sigma^2$. An angle that is not between 0° and 90° gives NaN. The angle to the ellipsoid leaves the terrain's slopes in the image.

## Where a point is in the image

A SAR image is focused to zero Doppler: a target $\vect{P}$ (Earth-centred and Earth-fixed, m) is in the line whose azimuth time $t$ is the moment the sensor is closest to it, where the range rate vanishes. With $\vect{S}(t)$, $\vect{V}(t)$ and $\vect{A}(t)$ the sensor's position, velocity and acceleration,

$$
D(t) = (\vect{S}(t) - \vect{P}) \cdot \vect{V}(t) = 0
$$

and its derivative is

$$
D'(t) = \lVert \vect{V}(t) \rVert^2 + (\vect{S}(t) - \vect{P}) \cdot \vect{A}(t)
$$

[`zero_doppler_time`](xref:api#radiomax.sar.zero_doppler_time) solves it by Newton's method, $t \leftarrow t - D(t)/D'(t)$, six times and without a test of convergence, so that it runs under `jit` and `vmap`. On JAX arrays its derivatives come from the implicit function theorem, $\partial t/\partial \vect{P} = \vect{V}^\top / D'(t)$, rather than from the loop.

The orbit comes as state vectors $(t_k, \vect{S}_k, \vect{V}_k)$, every 10 s in a Sentinel-1 annotation. [`orbit_state`](xref:api#radiomax.sar.orbit_state) reads it with the cubic Hermite polynomial through both end positions and both end velocities of the interval that holds $t$; with $h$ the interval's width and $s = (t - t_k)/h$,

$$
\vect{S}(t) = h_{00}(s) \vect{S}_k + h_{10}(s) h \vect{V}_k + h_{01}(s) \vect{S}_{k+1} + h_{11}(s) h \vect{V}_{k+1}
$$

with $h_{00} = 2s^3 - 3s^2 + 1$, $h_{10} = s^3 - 2s^2 + s$, $h_{01} = -2s^3 + 3s^2$ and $h_{11} = s^3 - s^2$; $\vect{V}$ and $\vect{A}$ are its derivatives. `method="lagrange"` reads it as SNAP does, with the 8-point Lagrange polynomial. The GeoStack's design prototype measured both on a circular orbit at 693 km, 17 state vectors 10 s apart, and nine targets at 32.5° to 46.7° of incidence:

| Quantity | Measured |
| --- | --- |
| Position error over the inner 100 s: straight chord, Hermite, 8-point Lagrange | 102 m, 0.25 mm, below 10 nm |
| Velocity error: Hermite, Lagrange | 7.7 × 10⁻⁵ m s⁻¹, below 10⁻¹⁰ m s⁻¹ |
| Newton steps to 10⁻⁹ s from the table's middle: exact $D'$, $D' \approx \lVert \vect{V} \rVert^2$, bisection | 1 to 4, 1 to 12, 38 |
| Largest difference between Newton and bisection | 2.9 × 10⁻¹⁰ s |
| A 47 m height error at 32.5° of incidence | 39.6 m of slant range, 73.8 m of ground range (7.4 GRD pixels) |

Both read-outs are far below the precise orbit's 5 cm, and Hermite needs only two state vectors. The last row is why the target's height must be ellipsoidal: a Copernicus DEM's heights are above the EGM2008 geoid, tens of metres away.

At zero Doppler, the slant range is $r = \lVert \vect{S}(t) - \vect{P} \rVert$ ([`slant_range`](xref:api#radiomax.sar.slant_range)), and [`radar_coordinates`](xref:api#radiomax.sar.radar_coordinates) gives the line $\ell = (t - t_0)/\Delta t$ and the column, $j = (2r/c - \tau_0)/\Delta\tau$ for an SLC image, or $j = g(r)/\Delta g$ for a GRD image, with $g$ the annotation's slant-to-ground polynomial of the set nearest in time ([`ground_range`](xref:api#radiomax.sar.ground_range)). A sensor flying along $x$ at 7 km/s, 700 km above the plane $z = 0$, sees the point $(140 \text{ km}, 300 \text{ km}, 0)$ at 20 s:

```python
>>> from types import SimpleNamespace
>>> nodes = np.arange(5) * 10.0
>>> orbit = (
...     nodes,
...     np.stack([7e3 * nodes, 0.0 * nodes, 7e5 + 0.0 * nodes], -1),
...     np.asarray([[7e3, 0.0, 0.0]] * 5),
... )
>>> target = np.asarray([1.4e5, 3e5, 0.0])
>>> round(float(sar.zero_doppler_time(target, *orbit)), 9)
20.0
>>> grd = SimpleNamespace(
...     orbit_time=orbit[0], orbit_position=orbit[1], orbit_velocity=orbit[2],
...     first_line_time=0.0, azimuth_interval=0.002, ground_spacing=10.0,
...     srgr_time=[0.0], srgr_origin=[7e5], srgr_coefficients=[[0.0, 1.0]],
... )
>>> line, column = sar.radar_coordinates(target, grd)
>>> round(float(line), 6), round(float(column), 3)
(10000.0, 6157.731)
```

The annotation is any object with these fields; the Sentinel-1 reader's is one. On a real Sentinel-1A GRD product the column of every point of the geolocation grid comes back within 0.02 pixel, and the azimuth time within 4 μs of the grid's.

## Terrain flattening

The ellipsoid's incidence leaves the terrain in the image: slopes facing the sensor come out too bright. The GeoStack's design prototype measured the ellipsoid $\gamma^0$ (above) against a true $\gamma^0 = 1$ on a 1500 m Gaussian hill at 35° of incidence: within 0.05 dB on flat ground, but −8.1 to +2.9 dB on the slopes outside layover and +10.2 to +15.2 dB in layover.

With $\hat{\vect{\ell}} = (\vect{S} - \vect{P})/r$ the line of sight, $\hat{\vect{v}}$ the along-track direction and $\hat{\vect{n}}_T$ the terrain's normal, [`local_angles`](xref:api#radiomax.sar.local_angles) gives the local incidence angle $\theta_{loc}$ and the projection angle $\psi$,

$$
\cos\theta_{loc} = \hat{\vect{n}}_T \cdot \hat{\vect{\ell}}
$$

$$
\cos\psi = \hat{\vect{n}}_T \cdot \frac{\hat{\vect{v}} \times \hat{\vect{\ell}}}{\lVert \hat{\vect{v}} \times \hat{\vect{\ell}} \rVert}
$$

and on flat ground $\theta_{loc}$ is the ellipsoid incidence $\theta$ and $\psi = 90° - \theta$. Ulander's correction is $\gamma^0_T = \beta^0 \cos\psi / \cos\theta_{loc}$, which is cheap but counts a facet once per pixel, so it cannot share out the power of a layover pixel among the facets that fall into it.

Small's area projection divides by the area the terrain presents to the radar instead. [`facet_area`](xref:api#radiomax.sar.facet_area) gives each DEM cell's area $a$ and normal from its four corners (four triangles around the cell's centre, as ISCE3 splits it), and [`gamma_area`](xref:api#radiomax.sar.gamma_area) projects it onto the plane normal to the line of sight, $a \cos\theta_{loc}$, zero for a facet facing away. With $\mat{H}$ the geocoding plan, the matrix that reads radar pixels into DEM cells, the area of each radar pixel is the adjoint read-out of the facets' projected areas,

$$
\vect{A}_\gamma = \mat{H}^\top \left(\vect{a} \odot \cos\gvect{\theta}_{loc}\right)
$$

and the flattened backscatter is $\gamma^0_T = \beta^0 A_\beta / A_\gamma$, with $A_\beta$ the radar pixel's area in the slant-range plane. In layover the sum adds the areas of every facet in the pixel, so their pooled power is shared out rather than counted once per facet. radiomax gives the per-facet terms; $\mat{H}$ and its adjoint are the geocoding plan's, in geoops. On flat ground both corrections reduce to $\beta^0 \tan\theta$:

```python
>>> theta, psi = sar.local_angles(
...     [0.0, 0.0, 0.0], [0.0, 7e5, 7e5], [7e3, 0.0, 0.0], [0.0, 0.0, 1.0]
... )
>>> area = 900.0
>>> float(round(0.2 * area * np.cos(np.deg2rad(psi)) / sar.gamma_area(area, theta), 9))
0.2
```
