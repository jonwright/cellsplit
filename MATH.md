# cellsplit: the math

One small piece of geometry, called from tomographic projectors (forward and
back) and from powder rebinning (1D and 2D), in different orders and with
different optimisations. This file fixes the math before any code. Each claim
is marked **checked** (exact test in `checks/`), **measured** (with conditions)
or **not yet checked**.

## 1. Objects

- **Source cell**: a convex polygon (2D) or polyhedron (3D) with uniform
  density. A detector pixel, or a sample voxel. Non-uniform sensitivity inside
  a cell is treated as a kernel (section 7), not here.
- **Corner map**: takes cell corners to destination coordinates.
  - Tomography: affine (rotation + translation dty). Exact, section 5.
  - Powder: per corner (2theta, eta from calibration), computed outside
    cellsplit. Edges are assumed straight in the destination space.
- **Destination**: 1D or 2D. Either bins (edges, possibly a circular axis) or
  points with a kernel.
- **Weight** `w(cell, dest)`: the measure of the cell that lands in the
  destination, as a fraction of the cell.

**No grid is assumed on either side.** Tomography frames are a list of
(omega, dty) points on an arbitrary trajectory: interlaced, zig-zag, multi-turn,
never a grid. Powder pixels after distortion correction are arbitrary quads.
Bin edges may be irregular (log q). The math takes arbitrary corners, angles
and edges. A regular grid (the voxel grid; evenly spaced bins) is a
**fast path** in the library, and a large one:

- bin index from `floor` instead of a search;
- one footprint shape for all voxels of a frame (translates of each other);
- incremental positions along a row.

Irregular sources and destinations are a separate optimisation problem.

**Three layers of code in `checks/`**:

1. **Exact reference.** Python Fractions; no rounding anywhere. Each formula
   here is one such function.
2. **Integer model of the library.** u64 arithmetic with floor divisions,
   section 8. Measured against layer 1.
3. **Float comparisons.** The exact value is rounded once (0.5 ulp) to
   compare with ASTRA and pyFAI. Their errors are theirs.

Every cell is split into simplices (triangles, tetrahedra), since a simplex
maps to the destination with the simplest formulas:

| cell | simplices |
|---|---|
| quad pixel or voxel | 2 triangles (a parallelogram gives 2 of equal area) |
| hexahedral voxel | 6 tetrahedra; for a parallelepiped all 6 have volume 1/6 (Kuhn/Freudenthal) **not yet checked** |
| triangular prism (voxel x omega range, 5.2) | 3 tetrahedra |

## 2. One function for every case

For a cell C define the cumulative measure

    V_C(a)    = measure of { points of C with image u < a }           (1D destination)
    V_C(a, b) = measure of { points of C with image u < a and v < b } (2D destination)

and a bin weight is the difference over the bin corners:

    w[a0, a1)          = V(a1) - V(a0)
    w[a0, a1) x [b0, b1) = V(a1, b1) - V(a0, b1) - V(a1, b0) + V(a0, b0)

The point value (line projector) is the derivative: the chord length of the
line `u = a` through C.

The mixed difference is **checked** equal to direct clipping for 2D -> 2D. In
floating point the difference form loses digits by cancellation; in integers
it is exact. Section 6 uses it only where the rounding is shared.

The underlying result is Curry and Schoenberg (1966): the projection of a
uniform simplex is a B-spline whose knots are the projected vertices. 2D -> 1D
gives linear pieces (a tent); 3D -> 2D gives a linear pyramid.

## 3. 2D -> 1D (tomography slice, powder 2theta)

A triangle with area A has projected vertices sorted as `x0 <= x1 <= x2`.

**Footprint** (chord length). It is 0 at x0 and x2, `H = 2A / (x2 - x0)` at x1,
and linear in between. This is height interpolation between 4 positions for
a quad (2 triangles). `x2 - x0` is the projected width of a cell with nonzero
area, so it is never zero. **Checked**: 23976 cuts, exact.

**Cumulative**:

    V(a)/A = r1 * r2,      r1 = (a - x0)/(x1 - x0),  r2 = (a - x0)/(x2 - x0)   x0 <= a <= x1
    V(a)/A = 1 - q1 * q2,  q1 = (x2 - a)/(x2 - x0),  q2 = (x2 - a)/(x2 - x1)   x1 <= a <= x2

Each ratio is in [0, 1]. A denominator is only formed inside the branch where
it is positive, so a tie (`x0 == x1`, an edge parallel to the cut) is a branch
that is never taken, not a 0/0. **Checked** against Sutherland-Hodgman
clipping with exact rational rotations, including 21 tied cases. **Checked**
independently against O'Rourke's `convconv` (section 4a): 1785 slab pieces.

Note: V/A depends only on the three projected positions, not on the other
coordinate. For a quad, the second coordinate only enters through the area
split between its two triangles (1/2 each for a parallelogram).

**Jumps**: when an edge is parallel to the cut and `a` lies exactly on it, the
chord jumps. Take the mean of the two limits (H/2). Then a ray along an edge
shared by two cells gives each half, and the edge is not counted twice.
**Checked** (42 such cases).

### 3a. Rectangular voxel: the trapezoid

A px x py voxel at omega (C = cos, S = sin) projects to a symmetric trapezoid
about its centre:

    a = px |C|,  b = py |S|,  R = (a + b)/2,  r = |a - b|/2,  h = px py / max(a, b)

The trapezoid is zero outside [-R, R], flat at height h on [-r, r], and linear
in between. Its cumulative T(u) is piecewise quadratic. The form branches on
u before it divides by R - r, so at 0 deg (R = r) there is no 0/0.

**Checked** (`checks/check_kernel.py`): T equals V of section 3 on the two
triangles, exactly. There are 5200 cases: rational rotations, rectangles and
squares, random u and every breakpoint.

T depends only on |C| and |S|. For a square that gives omega -> -omega,
90 - omega and omega + 90, so [0, 45] deg covers everything. A rectangle
needs [0, 90]. **Checked** with the general two-triangle V at all 8 images.

The breakpoints +-R and +-r move continuously with omega. They have kinks only
at multiples of 45 deg (square) or where a = b (rectangle).

## 4. 2D -> 2D (powder cake, tomography with omega range)

Clip the cell against bin rectangles, as in wripaca (Wright 2011) and
Sutherland and Hodgman (1974). An edge is only cut when its two ends are
strictly on opposite sides of the line, so the parameter
`s = (bound - P)/(Q - P)` is in (0, 1) and its denominator is nonzero; the
`exit()` on a zero-length edge in wripaca's `polygon_cut_edge` can then never
happen. Piece area by the shoelace formula on local coordinates.

**Checked**: 300 random convex quads on grids of 50x50 bins. Pieces sum
exactly to the area, none is negative, and each equals the mixed difference
of V(a, b).

**Checked independently** against O'Rourke's `convconv` (section 4a): 12761
quad-bin pairs, 0 mismatches.

**Circular axis** (eta at +-180, omega at 0/360): unwrap the corners about the
first corner (nearest image of each), clip on the extended axis, and take the
bin index modulo the number of bins. **Checked**: 200 quads near +-180; sums
exact, and both bins next to the cut are used when the quad crosses it.

**Beam-centre pixel**: the pixel that contains 2theta = 0 folds in 2theta and
is not convex in (2theta, eta). It needs its own treatment; **not yet
designed**.

### 4a. Ground truth from O'Rourke's code

`checks/check_orourke.py` compares sections 3 and 4 with `convconv`
(O'Rourke 1998, Ch. 7: convex polygon intersection with integer predicates).
`checks/orourke/build.sh` fetches the code from the author's page and builds
it outside the repository. The only change is to the print format, from
`%8.2lf` to `%.17g`.

Two notes on the comparison:

- `convconv` does not implement containment (it prints "boundaries do not
  cross"). There the driver decides containment by testing every vertex.
- `convconv` writes its points in double. A difference counts as a mismatch
  only above that double error bound: 16 eps times the product of the x and
  y extents.

| case | comparisons | by convconv status | mismatches | max diff / bound |
|---|---|---|---|---|
| 2D -> 1D: rotated triangle (1/4 at theta = 0) vs slab, cuts through vertices | 1785 | 1783 cross, 2 contained | 0 | 0.004 |
| 2D -> 2D: convex quad vs bin grid | 12761 | 3533 cross, 9159 contained, 42 disjoint, 27 shared edge | 0 | 0.016 |

3D is not covered: `chull` takes integer points only, and tetrahedron ∩ prism
has rational vertices. Section 6 relies on its exact chord check plus scipy.

### 4b. ASTRA projection matrices

`checks/check_astra.py` compares ASTRA 2.2.0's CPU `strip` and `line`
matrices (`astra.projector.matrix`) entry by entry with ours. Section 3 is
applied to the voxel as two triangles. The setup is 40 random volumes up to
6x6, with random voxel size, strip width and volume offset. At multiples of
90 deg the reference uses the exact cos and sin; elsewhere it uses the exact
values of ASTRA's doubles.

There are two geometries:

- **grid** (`parallel`): 0, 45, 90, 180 and 270 deg plus 5 random angles, each
  times a row of detector cells.
- **trajectory** (`parallel_vec`): one matrix row per frame, 60 frames each
  with its own random (omega, dty). A quarter of the frames are at a multiple
  of 90 deg with dty on a multiple of w/4, so ties occur.

ASTRA's conventions, found by probing:

- t = x cos + y sin, with row 0 of the volume at the top (max y);
- strip weight = area / detector width;
- line weight = the chord at the strip centre.

**Measured**, in float32 eps x voxel size:

| geometry | kernel | max entry diff | max ray-total diff | tie rays (total differs) |
|---|---|---|---|---|
| grid | strip | 31 | 71 | |
| grid | line | 506 | 506 | 124 (61) |
| trajectory | strip | 32 | 48 | |
| trajectory | line | 57 | 24 | 39 (14) |

On the grid, the line error is largest within about 5 deg of 90 and 270 deg
(about 6e-5 voxel). ASTRA's own float32 arithmetic is the probable cause;
that is not checked. The trajectory geometry also has random angles but
shows 57; why the two differ is not investigated.

**Ties**: a ray exactly on a voxel edge parallel to it. We give each side
half. ASTRA gives the whole chord to one side, chosen per voxel and by angle,
so the ray total often differs from ours (table). On the grid, the two
rays along the volume's outer edges (one 5x5 case, voxel size 3) behave
differently by angle:

- 0 deg: one carries the full chord and the other none;
- 90 and 270 deg: both carry the full chord;
- 180 deg: each carries a part.

So at 90 and 270 deg, ASTRA's line projection of a uniform volume integrates
to more than the volume's area. Ours integrates to the area at every angle. The geometry is common: the
detector centres fall on voxel edges whenever the detector count and the
column count differ in parity, at width 1.

### 4c. pyFAI full pixel splitting matrices

`checks/check_pyfai.py` compares pyFAI 2025.3 `FullSplitCSR_1d/_2d` and
`FullSplitCSC_1d/_2d` with ours. Both use the same float32 corners
(Pilatus100k, 0.1 m, beam centre on the detector) and pyFAI's own bin edges.
It runs twice: with the regular detector, and with irregular pixels. For the
irregular case the shared corner grid is displaced by a smooth random field
(3 sine modes, periods 20 to 100 pixels, up to 0.3 pixel) and passed to pyFAI
with `set_pixel_corners`. That moves corners by up to 0.035 deg in 2theta,
median 0.007. Neighbours still share corners bitwise.

The results are three groups of pixels: the beam-centre pixel, pixels that
cross chi = +-pi (unwrapped by us), and 1500 random others.

**Measured**, max coefficient diff in float32 eps:

| detector | group | 1D | 2D | 2D, 2theta marginal | 2D, chi marginal |
|---|---|---|---|---|---|
| regular | others (1498) | 53 | 8.8e5 | 201 | 8.8e5 |
| regular | chi crossing (115) | 84 | 1.3e6 | 364 | 1.3e6 |
| regular | beam centre (2) | 0 | 1.2e6 | 2.6 | 1.2e6 |
| irregular | others (1498) | 67 | 8.9e5 | 163 | 8.9e5 |
| irregular | chi crossing (117) | 56 | 2.2e6 | 1.4e4 | 2.2e6 |
| irregular | beam centre (2) | 0 | 9.5e5 | 1.8 | 9.5e5 |

- 1D: agrees to pyFAI's float32 arithmetic, including the chi-crossing
  pixels.
- 2D: the 2theta split agrees, the chi split does not. Of 118 sampled
  pixels crossing a chi bin edge, 108 differ by more than 1e-4, up to 0.105.
  Pixel 56053 (chi edge 2.44346 rad): ours puts 0.11131 above the edge,
  brute-force grid sampling 4000x4000 (matplotlib Path) 0.11135, pyFAI
  0.0065. On the regular detector pyFAI's 2D CSR and CSC also differ from
  each other by up to 2.4e3 eps (0 on the irregular one). For chi-crossing
  pixels on the irregular detector, the 2theta marginal differs by up to
  1.4e4 eps (1.7e-3). Causes not investigated.
- The beam-centre pixel is not a quadrilateral in 2theta-chi (section 4).
  Its 2D numbers say nothing about either code.

## 5. Exact rotations without sqrt or trig

### 5.1 2D

With `t = tan(theta/2)` rational (fixed point):

    R = [[1 - t^2, -2t], [2t, 1 - t^2]] / (1 + t^2)

R is exactly orthogonal, so areas are preserved exactly and the beam direction
is exactly unit length: chord lengths are rational and no sqrt appears.
Quantising t only perturbs the angle, by about 2^-q rad for q bits. Reduce
first to |theta| <= 90 deg by exact quadrant symmetries (swap and negate
coordinates). This is the rational parametrisation of the circle used in
Wildberger's rational trigonometry (2005). **Checked** (area preserved
exactly).

### 5.2 Omega range in tomography

A frame integrates over omega in [w0 - D/2, w0 + D/2]. Linearised about w0,
a voxel point moves along the projection by `s_v * (omega - w0)`, where s_v is
the voxel's coordinate along the beam. Over the omega range the voxel sweeps a
prism in (x, y, omega). The map (x, y, omega) -> (omega, dty) is then affine
per voxel, so this is a 3D -> 2D case (section 6) with destination (omega,
dty).

Linearisation error, from arithmetic, not measured: at most `r D^2 / 8` for a
point at radius r. That is 0.04 voxel at r = 1000, D = 1 deg; and about 1 voxel
at D = 5 deg, where the frame is split into sub-angles. The omega weight is
the frame window times the rocking curve; when the step is larger than the
rocking width, the rocking curve sets the range. **Not yet checked.**

### 5.3 3D

With an integer quaternion (a, b, c, d) and n = a^2 + b^2 + c^2 + d^2
(Euler-Rodrigues):

    R = [[a2+b2-c2-d2, 2(bc-ad),    2(bd+ac)   ],
         [2(bc+ad),    a2-b2+c2-d2, 2(cd-ab)   ],
         [2(bd-ac),    2(cd+ab),    a2-b2-c2+d2]] / n

**Checked**: exactly orthogonal, and volume preserved, over 150 cases.

## 6. 3D -> 2D (3D tomography; omega-swept 2D tomography)

Project a tetrahedron with volume Vol along the beam onto the detector plane.
The footprint L(x, y) is the chord length of the beam line through the
tetrahedron. It is a **pyramid**:

- The base is the hull of the 4 projected vertices: a triangle (one vertex
  projects inside the other three) or a quad (two opposite edges cross).
- The apex is that inner vertex, or the crossing point of the two edges.
- The apex height is `h = 3 Vol / base_area`, the volume of a cone. The base
  area is nonzero for a tetrahedron of nonzero volume, so there is no 0/0.
- L is linear on the fan of triangles (apex, hull edge) and zero on the hull
  boundary.

This is the 3D -> 2D analogue of `H = 2A / width`.

**Checked**: L from the pyramid equals the exact chord at 1500 rational points.
Its integral over the plane equals Vol exactly. Over random rectangles, it
agrees with an independent float volume of tetrahedron ∩ prism (vertex
enumeration plus scipy ConvexHull) to 5.7e-15 relative. Of 150 random
tetrahedra, 0 were skipped as degenerate.

A detector bin weight is the integral of the pyramid over the bin. Clip each
fan triangle against the rectangle (section 4); the integrand is linear, so
each piece contributes `area * mean(vertex values)`.

## 7. Kernels and the order of stages

The forward model for one source cell v and one frame j:

    w(v, j) = integral domega W_j(omega)  integral dt  p_v(t; omega) B(t + d_j)

- `p_v` is the footprint.
- `B` is the beam profile, measured as intensity against dty with a tiny
  grain; +dty is the +y side of the beam. Unit area.
- `W_j` is the omega weight of frame j.

The stages, applied in order. Each output carries a record of which stages
were applied and with which parameters, so "done" and "not done" are explicit.

| stage | what | exact? | level |
|---|---|---|---|
| G | footprint of the cell (sections 3, 4, 6) | exact | per cell |
| S | omega range: prism, 3D -> 2D (5.2) | linearised, bound `r D^2/8` | per cell |
| Bc | beam core: a measured histogram is a set of destination bins shifted by d_j; `w = sum_m k_m [V(e_m+1 + d) - V(e_m + d)]` | exact | per cell |
| Bt | beam tail: small but long, so it touches every voxel and fills the matrix. Kept out of the sparse matrix and applied as a separate operator inside radon/iradon. Since it is small, it needs little accuracy. | approximate | per frame |
| M | mask: unmeasured frames, detector gaps, sinogram holes | exact | destination |

Where to cut between Bc and Bt is a parameter and is recorded.

**G and Bc together form one kernel per frame.** For a rectangular voxel,
G x Bc is

    K(omega, u) = sum_m b_m [T(u - e_m) - T(u - e_m+1)],   u = d_j - c_v(omega)

T is the trapezoid cumulative of 3a. K is exact and closed-form at any
omega, so an arbitrary trajectory costs one cos and sin per frame.

Alternatively K can be tabulated on a regular (omega, u) grid and
interpolated. That relies on the ranges moving smoothly with omega (3a).
**Measured** (`checks/check_kernel.py`): square voxel, omega folded to
[0, 45] deg, bilinear interpolation, 2e5 random (omega, u), float64.
Errors are max |error| / max K:

| omega step | du (voxel) | box beam, 1 voxel | 9-bin asymmetric histogram beam |
|---|---|---|---|
| 1 deg | 0.09 / 0.13 | 2.1e-2 | 1.5e-2 |
| 0.25 deg | 0.023 / 0.033 | 4.9e-3 | 5.0e-3 |
| 0.0625 deg | 0.006 / 0.008 | 9.6e-4 | 7.0e-4 |
| 0.0156 deg | 0.0015 / 0.002 | 9.1e-5 | 1.2e-4 |

The error is largest within 1 deg of omega = 0 mod 90. There the ramps shrink
to zero width and K approaches a kink. At the finest table it is 1.7e-4
there, against 2.8e-5 for 1 to 44 deg (box beam). Elsewhere it converges
at about h^2. A table needs to be finer near 0 deg, or the closed form used
there.

Charge sharing inside a pixel is a convolution kernel at the Bc/Bt level (the
projected charge cloud). Arbitrary maps of sensitivity within a pixel are
deferred.

### 7b. Weights as a per-angle piecewise polynomial of the in-bin offset

For one angle and regular bins (bin width 1 after scaling), a voxel's
footprint is the trapezoid of 3a (R, r, cumulative fraction Phi). Its first
touched bin and the offset within it are

    k0 = floor(t - R),   f = (t - R) - k0  in [0, 1)

which is what the nearest kernel already computes. The weight to bin k0 + j is

    w_j(f) = Phi(j + 1 - R - f) - Phi(j - R - f),   j = 0 .. nb - 1,  nb <= ceil(2R) + 1

Phi is piecewise quadratic with knots at -R, -r, r, R. As f runs over [0, 1),
the arguments cross a knot only at f in {frac(-2R), frac(-R-r), frac(-R+r)}
(the same set for every j). So per angle there are at most 3 breakpoints in
(0, 1), at most 4 pieces, and on each piece every w_j is an exact quadratic
in f. Writing Phi at the nb + 1 edges in this form (rather than the w_j)
keeps the telescoping, so conservation is exact in fixed point.

Per angle: <= 3 breakpoints and, per piece, (nb + 1) x 3 coefficients
(<= 4 x 5 x 3 = 60 numbers). Per voxel: f (an add along a row), the piece
(3 compares), nb + 1 Horner evaluations (2 multiply-adds each), differences.
That is a texture-style lookup that is exact up to fixed-point rounding; the
table fits in a few vector registers (CPU: permutes by piece index) or
shared memory (GPU). The precision is set by the bits of f and of the
coefficients (int32 lanes: about 2^-12 to 2^-14, the "fast" tier), measured
against the exact oracle.

Same form for bins of another width (w/p != 1: the breakpoints are the
fractional parts of the knots in bin units) and for LINE (Phi' piecewise
linear) and NEAREST (Phi a step: one piece). With a beam profile (stage
Bc) Phi gains a knot per beam sample, so the table is either exact with
more pieces or approximated on uniform cells in f (the interpolated K table
of section 7).

## 8. Number representation

Integers, following O'Rourke (1998): exact predicates (`Area2`, `Left`) make
every decision consistent, so there is no epsilon anywhere.

**Exactness boundary**. Calibration corners and omega are inexact by nature.
They are quantised once:

1. Subtract the cell's first corner, in the input float type.
2. Scale to f fractional bits.

Everything after that is integer.

Step 1 is exact for f32 2theta corners in every pixel but one, by Sterbenz's
lemma. **Measured**: pyFAI 2025.3, Eiger2_CdTe_4M, dist 150 mm, PONI at the
detector centre, 2theta up to 0.65 rad. 1 inexact pixel of 4471016: the
beam-centre pixel (section 4).

**f32 2theta corners are good enough.** **Measured**, same setup: pyFAI's
corner array is float32. One f32 ulp divided by the pixel's 2theta width is
5.4e-5 at the median and 1.5e-4 at most. That is below Poisson noise unless a
bin holds more than about 4e7 counts. Whether the error is systematic around
a ring is **not yet checked**.

**Fixed point 2D -> 1D, measured** (`checks/check_fixed_2d1d.py`). Python ints
stand in for u64. 20000 triangles from float64 positions at |x| <= 3000,
widths 0.2 to 2 bins, ties included.

| f | w | widest intermediate | max error (units 2^-w) | sum == 2^w | negative weights |
|---|---|---|---|---|---|
| 10 | 8 | 19 bits | 6.0 | all | 0 |
| 13 | 8 | 22 bits | 3.2 | all | 0 |
| 24 | 24 | 49 bits | 10.0 | all | 0 |
| 26 | 24 | 51 bits | 3.8 | all | 0 |
| 29 | 24 | 54 bits | 3.0 | all | 0 |

- The error floor of about 3 ulp comes from three truncations in
  `phi_fixed`. Each makes the result up to 1 ulp low: the two ratios
  `r1 = n // (X1 - X0)` and `r2 = n // (X2 - X0)`, and the `>> w` after their
  product (the same three in the `1 - q1 q2` branch). The inputs are exact by
  then. One division of `(A - X0)^2 << w` would truncate once, but needs about
  80 bits at f = 26. Cheaper: carry 2 guard bits and round phi to w at the
  end. **Measured**: f = 31, w = 26, widest 58 bits, max 3.07 ulp of 2^-26,
  that is 0.77 ulp of 2^-24 before the final rounding. Rounding phi rather
  than the weights keeps the telescoping.
- Above the floor the error comes from quantising the inputs. It scales as
  2^-f / (cell width), so f >= w + 5 for cells down to 0.2 bin wide.
- Weights are differences of phi at shared edges, so they telescope: every
  triangle sums to exactly 2^w.
- No negative weights were seen. Positivity is not proven at the switch
  between the two branches at x1.

**Estimates for 2D -> 2D and 3D -> 2D** (arithmetic, **not measured**):

- 2D -> 2D: cut vertices are rounded back to f bits; the shoelace sum over at
  most 8 vertices needs 2(f+2)+3 bits. That is 59 at f = 26.
- 3D -> 2D: piece area rounded to w bits, times the height (f+2) bits; 52 at
  f = 26, w = 24.

So u64/i64 should always do. Targets: nearest bin needs about 1 bit, chord
length about 8, strip areas f32 (24).

**Conservation and positivity** in 2D -> 2D, where V is not shared exactly:
compute the pieces directly (all >= 0), then give the residual against 2^w to
the largest piece. Each source cell then sums exactly to 1.

- data -> model: required (sum(data) == sum(data -> model)).
- model -> data: policy still open. The same matrix serves both directions.
- Masks (stage M) record, for each source cell, the weight that landed on
  measured bins and the weight in gaps. Those two sum to 1 exactly, and the
  model-side sum is the sensitivity image.

## 9. Loop orders

The pairwise weight is the same in both directions. What gets prepared once
differs:

- **Source-major** (radon, powder "goes to", COO): project a cell once, then
  find the destinations it touches.
  - Powder: corners map to (2theta, chi), then a binary search on the edges,
    or `floor` for regular edges.
  - Tomography: frames are a list of (omega, dty) with no structure, so a
    voxel's footprint has to be built at every frame's omega. That makes
    source-major the expensive order. An index of frames by omega, then by
    dty within a narrow omega window, limits the frames tested.
- **Destination-major** (back projection, powder "comes from", CSR rows as in
  pyFAI): prepare the destination once, then find the sources.
  - Tomography: one frame has one (cos, sin) and one dty. Its strip is
    rasterised over the voxel grid, which is the regular side. All voxels
    share one footprint shape, translated, so the cost per voxel is a
    multiply-add for c plus one K evaluation.
  - Powder: a bin collects the pixels whose corner range covers it.

Irregular trajectories on the GPU are deferred until a real case needs them.
Then: pre-sort frames into approximate (omega, dty) bins and traverse the
bins (a voxel tests only the bins its sinusoid crosses). Measured without it:
1e6 random frames, N = 1024, CUDA back 2.2 s, each voxel testing every frame.

Shared corners: neighbouring pixels share corners, including after
distortion. This was **measured** bitwise for pyFAI's corner arrays, on both
the regular and the distorted Pilatus100k. So each corner's coordinates and
bin are found once, not four times.

## 10. Open

- Beam-centre pixel (folded in 2theta).
- Positivity proof (or fix) at the branch switch in section 3.
- Fixed-point measurements for 2D -> 2D and 3D -> 2D.
- Checks for sections 5.2 (omega sweep) and the 6-tetrahedra cube split.
- model -> data rounding policy.
- Bt operator for an arbitrary trajectory: per-frame fine dty grid, or
  shared between frames within an omega tolerance? Needs little accuracy
  (small tail).
- K table spacing for a target accuracy (section 7); or closed form near
  0 deg.
- pyFAI 2D chi split (section 4c): raise with the pyFAI authors once
  confirmed.

## References

- J. O'Rourke, *Computational Geometry in C*, 2nd ed., Cambridge University
  Press, 1998. ISBN 0-521-64976-5. The case for integer coordinates and exact
  predicates (Ch. 1, `Area2`, `Left`); convex polygon intersection (Ch. 7).
  Book: <https://www.science.smith.edu/~jorourke/books/compgeom.html>.
  Code (free, C and Java): <https://www.science.smith.edu/~jorourke/books/ftp.html>;
  "Copyright 1998 by Joseph O'Rourke. It may be freely redistributed in its
  entirety provided that this copyright notice is not removed." Cited here,
  not copied: the notice covers redistribution of the whole, not reuse of parts.
- N. J. Wildberger, *Divine Proportions: Rational Trigonometry to Universal
  Geometry*, Wild Egg Books, Sydney, 2005. Quadrance and spread; the rational
  parametrisation of the circle.
- H. B. Curry and I. J. Schoenberg, On Polya frequency functions IV: the
  fundamental spline functions and their limits, *J. Analyse Math.* 17 (1966)
  71-107. Projected simplices are B-splines.
- I. E. Sutherland and G. W. Hodgman, Reentrant polygon clipping, *Comm. ACM*
  17 (1974) 32-42.
- P. H. Sterbenz, *Floating-Point Computation*, Prentice-Hall, 1974. Exact
  subtraction of nearby floats.
- H. Freudenthal, Simplizialzerlegungen von beschraenkter Flachheit, *Ann.
  Math.* 43 (1942) 580-582. The cube as 6 tetrahedra.
- J. Wright, wripaca, 2011, <https://github.com/jonwright/wripaca>. Polygon
  cutting against bins.
- W. van Aarle et al., Fast and flexible X-ray tomography using the ASTRA
  toolbox, *Opt. Express* 24 (2016) 25129-25147.
- G. Ashiotis et al., The fast azimuthal integration Python library: pyFAI,
  *J. Appl. Cryst.* 48 (2015) 510-519.
