/*
 * Host-side matcher for the ELAN 04f3:0903 80x80 press sensor. See e0903-match.h.
 *
 * Image operations follow the OpenCV semantics used by the Python reference
 * (GaussianBlur/filter2D with BORDER_REFLECT_101, warpAffine with zero border,
 * phaseCorrelate with Hanning window and 5x5 weighted centroid, findTransformECC
 * with MOTION_AFFINE and a 3x3 pre-blur) so scores can be compared one-to-one.
 *
 * Copyright (C) 2026
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 */

#include "e0903-match.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define W E0903_W
#define H E0903_H
#define NPIX E0903_NPIX

#define N_MIN 0.50            /* coarse ridge-correlation gate */
#define MIN_OVERLAP 1500      /* shared finger area in pixels */
#define ANGLE_MIN (-30)
#define ANGLE_MAX 30
#define ANGLE_STEP 3
#define N_ANGLES ((ANGLE_MAX - ANGLE_MIN) / ANGLE_STEP + 1)
#define ECC_ITERS 60
#define ECC_EPS 1e-5
#define MAX_STRETCH 1.12
#define MIN_STRETCH 0.88

#define GABOR_N_ORI 16
#define GABOR_PERIOD 6.5
#define GABOR_K 17

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ------------------------------------------------------------------ basics */

static inline int
reflect101 (int i, int n)
{
  while (i < 0 || i >= n)
    {
      if (i < 0)
        i = -i;
      if (i >= n)
        i = 2 * n - 2 - i;
    }
  return i;
}

#define MAXPAD 32

static void
sep_filter (const float *src, float *dst, const double *kx, int nx, const double *ky, int ny)
{
  float tmp[NPIX], line[W + 2 * MAXPAD];
  int rx = nx / 2, ry = ny / 2;

  for (int y = 0; y < H; y++)
    {
      for (int i = -rx; i < W + rx; i++)
        line[i + rx] = src[y * W + reflect101 (i, W)];
      for (int x = 0; x < W; x++)
        {
          double s = 0;
          const float *l = line + x;
          for (int i = 0; i < nx; i++)
            s += kx[i] * l[i];
          tmp[y * W + x] = (float) s;
        }
    }
  for (int x = 0; x < W; x++)
    {
      for (int j = -ry; j < H + ry; j++)
        line[j + ry] = tmp[reflect101 (j, H) * W + x];
      for (int y = 0; y < H; y++)
        {
          double s = 0;
          const float *l = line + y;
          for (int j = 0; j < ny; j++)
            s += ky[j] * l[j];
          dst[y * W + x] = (float) s;
        }
    }
}

static void
gauss_blur (const float *src, float *dst, double sigma)
{
  double k[64];
  int n = ((int) nearbyint (sigma * 8 + 1)) | 1;   /* OpenCV ksize for float images */
  double sum = 0;

  if (n > 63)
    n = 63;
  for (int i = 0; i < n; i++)
    {
      double x = i - (n - 1) / 2.0;
      k[i] = exp (-x * x / (2 * sigma * sigma));
      sum += k[i];
    }
  for (int i = 0; i < n; i++)
    k[i] /= sum;
  sep_filter (src, dst, k, n, k, n);
}

static void
blur3 (const float *src, float *dst)
{
  static const double k[3] = { 0.25, 0.5, 0.25 };

  sep_filter (src, dst, k, 3, k, 3);
}

static int
cmp_float (const void *a, const void *b)
{
  float fa = *(const float *) a, fb = *(const float *) b;

  return (fa > fb) - (fa < fb);
}

static double
percentile (const float *v, int n, double q)
{
  float *s = malloc (sizeof (float) * n);
  double pos, r;
  int i0;

  memcpy (s, v, sizeof (float) * n);
  qsort (s, n, sizeof (float), cmp_float);
  pos = q * (n - 1);
  i0 = (int) floor (pos);
  if (i0 >= n - 1)
    r = s[n - 1];
  else
    r = s[i0] + (pos - i0) * (s[i0 + 1] - s[i0]);
  free (s);
  return r;
}

/* 2x3 affine helpers: M = {m00, m01, m02, m10, m11, m12} */
static void
affine_invert (const double *M, double *out)
{
  double det = M[0] * M[4] - M[1] * M[3];
  double id = det != 0 ? 1.0 / det : 0;
  double a = M[4] * id, b = -M[1] * id, c = -M[3] * id, d = M[0] * id;

  out[0] = a;
  out[1] = b;
  out[2] = -(a * M[2] + b * M[5]);
  out[3] = c;
  out[4] = d;
  out[5] = -(c * M[2] + d * M[5]);
}

/* dst(x,y) = src(map(x,y)); map is the inverse mapping (dst -> src). Bilinear, zero border. */
static void
warp_linear_inv (const float *src, float *dst, const double *map)
{
  for (int y = 0; y < H; y++)
    {
      double u = map[1] * y + map[2], v = map[4] * y + map[5];
      for (int x = 0; x < W; x++, u += map[0], v += map[3])
        {
          int x0, y0;
          float fx, fy, s = 0;

          if (u < -1.0 || v < -1.0 || u >= W || v >= H)
            {
              dst[y * W + x] = 0;
              continue;
            }
          x0 = (int) (u + 1.0) - 1;     /* floor for u >= -1 */
          y0 = (int) (v + 1.0) - 1;
          fx = (float) (u - x0);
          fy = (float) (v - y0);
          if (y0 >= 0)
            {
              const float *r0 = src + y0 * W;
              if (x0 >= 0)
                s += (1 - fx) * (1 - fy) * r0[x0];
              if (x0 + 1 < W)
                s += fx * (1 - fy) * r0[x0 + 1];
            }
          if (y0 + 1 < H)
            {
              const float *r1 = src + (y0 + 1) * W;
              if (x0 >= 0)
                s += (1 - fx) * fy * r1[x0];
              if (x0 + 1 < W)
                s += fx * fy * r1[x0 + 1];
            }
          dst[y * W + x] = s;
        }
    }
}

static void
warp_nearest_inv_u8 (const unsigned char *src, unsigned char *dst, const double *map)
{
  for (int y = 0; y < H; y++)
    {
      double u = map[1] * y + map[2] + 0.5, v = map[4] * y + map[5] + 0.5;
      for (int x = 0; x < W; x++, u += map[0], v += map[3])
        {
          if (u < 0 || v < 0 || u >= W || v >= H)
            {
              dst[y * W + x] = 0;
              continue;
            }
          dst[y * W + x] = src[(int) v * W + (int) u];
        }
    }
}

/* Forward-map versions (M maps src -> dst), like cv2.warpAffine without WARP_INVERSE_MAP */
static void
warp_linear (const float *src, float *dst, const double *M)
{
  double inv[6];

  affine_invert (M, inv);
  warp_linear_inv (src, dst, inv);
}

static void
warp_nearest_u8 (const unsigned char *src, unsigned char *dst, const double *M)
{
  double inv[6];

  affine_invert (M, inv);
  warp_nearest_inv_u8 (src, dst, inv);
}

/* ------------------------------------------------------------------ FFT (mixed radix, N = 80) */

typedef struct
{
  double re, im;
} cplx;

/* Good-Thomas prime-factor FFT for N = 80 = 5 * 16 (gcd 1: no inter-stage twiddles).
 * input index  n = (16*n1 + 5*n2) mod 80, output index k = (16*k1 + 65*k2) mod 80. */
static int pfa_in[5][16], pfa_out[5][16];
static cplx w5[5];            /* exp(-2 pi i j / 5) */
static cplx w16[8];           /* exp(-2 pi i j / 16) */
static int rev16[16];
static int fft_ready = 0;

static void
fft_init (void)
{
  if (fft_ready)
    return;
  for (int n1 = 0; n1 < 5; n1++)
    for (int n2 = 0; n2 < 16; n2++)
      {
        pfa_in[n1][n2] = (16 * n1 + 5 * n2) % 80;
        pfa_out[n1][n2] = (16 * n1 + 65 * n2) % 80;
      }
  for (int j = 0; j < 5; j++)
    w5[j] = (cplx) { cos (2 * M_PI * j / 5), -sin (2 * M_PI * j / 5) };
  for (int j = 0; j < 8; j++)
    w16[j] = (cplx) { cos (2 * M_PI * j / 16), -sin (2 * M_PI * j / 16) };
  for (int i = 0; i < 16; i++)
    rev16[i] = ((i & 1) << 3) | ((i & 2) << 1) | ((i & 4) >> 1) | ((i & 8) >> 3);
  fft_ready = 1;
}

static inline cplx
cmul (cplx a, cplx b, int conj_b)
{
  double bi = conj_b ? -b.im : b.im;

  return (cplx) { a.re * b.re - a.im * bi, a.re * bi + a.im * b.re };
}

/* in-place 80-point DFT; sign -1 forward, +1 inverse (unscaled) */
static void
fft80 (cplx *x, int sign)
{
  cplx t[5][16];
  int cj = sign > 0;

  for (int n1 = 0; n1 < 5; n1++)
    for (int n2 = 0; n2 < 16; n2++)
      t[n1][n2] = x[pfa_in[n1][n2]];
  /* length-5 DFTs along n1 */
  for (int n2 = 0; n2 < 16; n2++)
    {
      cplx in[5], out[5];
      for (int n1 = 0; n1 < 5; n1++)
        in[n1] = t[n1][n2];
      for (int k1 = 0; k1 < 5; k1++)
        {
          cplx s = in[0];
          for (int n1 = 1; n1 < 5; n1++)
            {
              cplx m = cmul (in[n1], w5[(n1 * k1) % 5], cj);
              s.re += m.re;
              s.im += m.im;
            }
          out[k1] = s;
        }
      for (int k1 = 0; k1 < 5; k1++)
        t[k1][n2] = out[k1];
    }
  /* length-16 radix-2 FFTs along n2 */
  for (int k1 = 0; k1 < 5; k1++)
    {
      cplx a[16];
      for (int i = 0; i < 16; i++)
        a[rev16[i]] = t[k1][i];
      for (int len = 2; len <= 16; len <<= 1)
        {
          int half = len >> 1, step = 16 / len;
          for (int i = 0; i < 16; i += len)
            for (int j = 0; j < half; j++)
              {
                cplx u = a[i + j], v = cmul (a[i + j + half], w16[j * step], cj);
                a[i + j] = (cplx) { u.re + v.re, u.im + v.im };
                a[i + j + half] = (cplx) { u.re - v.re, u.im - v.im };
              }
        }
      for (int k2 = 0; k2 < 16; k2++)
        x[pfa_out[k1][k2]] = a[k2];
    }
}

static void
fft2d (double *re, double *im, int sign)
{
  cplx line[W];

  fft_init ();
  for (int y = 0; y < H; y++)
    {
      for (int x = 0; x < W; x++)
        line[x] = (cplx) { re[y * W + x], im[y * W + x] };
      fft80 (line, sign);
      for (int x = 0; x < W; x++)
        {
          re[y * W + x] = line[x].re;
          im[y * W + x] = line[x].im;
        }
    }
  for (int x = 0; x < W; x++)
    {
      for (int y = 0; y < H; y++)
        line[y] = (cplx) { re[y * W + x], im[y * W + x] };
      fft80 (line, sign);
      for (int y = 0; y < H; y++)
        {
          re[y * W + x] = line[y].re;
          im[y * W + x] = line[y].im;
        }
    }
}

static float hann[NPIX];
static int hann_ready = 0;

static void
hann_init (void)
{
  if (hann_ready)
    return;
  for (int y = 0; y < H; y++)
    {
      double wr = 0.5 * (1.0 - cos (2 * M_PI * y / (H - 1)));
      for (int x = 0; x < W; x++)
        {
          double wc = 0.5 * (1.0 - cos (2 * M_PI * x / (W - 1)));
          hann[y * W + x] = (float) sqrt (wr * wc);
        }
    }
  hann_ready = 1;
}

static void
windowed_spectrum (const float *img, double *re, double *im)
{
  hann_init ();
  for (int i = 0; i < NPIX; i++)
    {
      re[i] = (double) (img[i] * hann[i]);
      im[i] = 0;
    }
  fft2d (re, im, -1);
}

/* cv2.phaseCorrelate(src1, src2, window) given both windowed spectra. Returns shift. */
static void
phase_correlate (const double *re1, const double *im1, const double *re2, const double *im2,
                 double *sx, double *sy)
{
  double cre[NPIX], cim[NPIX];
  double best = -1e300, cx = 0, cy = 0, sum = 0;
  int px = 0, py = 0, minr, maxr, minc, maxc;

  for (int i = 0; i < NPIX; i++)
    {
      /* P = F1 * conj(F2), C = P / |P| */
      double pr = re1[i] * re2[i] + im1[i] * im2[i];
      double pi = im1[i] * re2[i] - re1[i] * im2[i];
      double mag = sqrt (pr * pr + pi * pi);
      cre[i] = pr / (mag + 1e-300);
      cim[i] = pi / (mag + 1e-300);
    }
  fft2d (cre, cim, +1);
  /* fftshift + argmax (first maximum in row-major order of the shifted array) */
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++)
      {
        double v = cre[((y + H / 2) % H) * W + (x + W / 2) % W];
        if (v > best)
          {
            best = v;
            px = x;
            py = y;
          }
      }
  minr = py - 2 < 0 ? 0 : py - 2;
  maxr = py + 2 > H - 1 ? H - 1 : py + 2;
  minc = px - 2 < 0 ? 0 : px - 2;
  maxc = px + 2 > W - 1 ? W - 1 : px + 2;
  for (int y = minr; y <= maxr; y++)
    for (int x = minc; x <= maxc; x++)
      {
        double v = cre[((y + H / 2) % H) * W + (x + W / 2) % W];
        cx += v * x;
        cy += v * y;
        sum += v;
      }
  sum += 2.220446049250313e-16;
  *sx = W / 2.0 - cx / sum;
  *sy = H / 2.0 - cy / sum;
}

/* ------------------------------------------------------------------ features */

static void
foreground (const float *img, unsigned char *mask)
{
  float a[NPIX], b[NPIX];
  unsigned char m[NPIX];
  double hi;

  for (int i = 0; i < NPIX; i++)
    a[i] = fabsf (img[i]);
  gauss_blur (a, b, 3.0);
  hi = percentile (b, NPIX, 0.95);
  for (int i = 0; i < NPIX; i++)
    m[i] = b[i] > 0.45 * hi;
  /* erode 5x5; pixels outside the image count as foreground (OpenCV default border for erode) */
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++)
      {
        unsigned char v = 1;
        for (int dy = -2; dy <= 2 && v; dy++)
          for (int dx = -2; dx <= 2; dx++)
            {
              int yy = y + dy, xx = x + dx;
              if (yy < 0 || xx < 0 || yy >= H || xx >= W)
                continue;
              if (!m[yy * W + xx])
                {
                  v = 0;
                  break;
                }
            }
        mask[y * W + x] = v;
      }
}

static double
sharpness (const float *d)
{
  double sx = 0, sy = 0;

  for (int y = 0; y < H; y++)
    for (int x = 0; x < W - 1; x++)
      {
        double t = d[y * W + x + 1] - d[y * W + x];
        sx += t * t;
      }
  for (int y = 0; y < H - 1; y++)
    for (int x = 0; x < W; x++)
      {
        double t = d[(y + 1) * W + x] - d[y * W + x];
        sy += t * t;
      }
  return sx / (H * (W - 1)) + sy / ((H - 1) * W);
}

void
e0903_quality (const float *img, double *fg_fraction, double *sharp)
{
  unsigned char m[NPIX];
  int c = 0;

  foreground (img, m);
  for (int i = 0; i < NPIX; i++)
    c += m[i];
  if (fg_fraction)
    *fg_fraction = (double) c / NPIX;
  if (sharp)
    *sharp = sharpness (img);
}

int
e0903_quality_ok (const float *img)
{
  double fg, sh;

  e0903_quality (img, &fg, &sh);
  return fg >= E0903_MIN_FG_FRACTION && sh >= E0903_MIN_SHARPNESS;
}

int
e0903_select_frame (const uint16_t *frames, int nframes, const uint16_t *background, float *out_img)
{
  float d[NPIX];
  double best_s = -1;
  int best = -1;

  for (int f = 0; f < nframes; f++)
    {
      double contact = 0, s;
      for (int i = 0; i < NPIX; i++)
        {
          d[i] = (float) frames[f * NPIX + i] - (float) background[i];
          contact += fabsf (d[i]);
        }
      if (contact / NPIX < 200)
        continue;
      s = sharpness (d);
      if (s > best_s)
        {
          best_s = s;
          best = f;
          memcpy (out_img, d, sizeof (d));
        }
    }
  return best;
}

static void
normalize (const float *img, float *n)
{
  float m[NPIX], d2[NPIX], v[NPIX];

  gauss_blur (img, m, 4.0);
  for (int i = 0; i < NPIX; i++)
    d2[i] = (img[i] - m[i]) * (img[i] - m[i]);
  gauss_blur (d2, v, 4.0);
  for (int i = 0; i < NPIX; i++)
    n[i] = (float) ((img[i] - m[i]) / sqrt (v[i] + 1e-3));
}

static float gabor[GABOR_N_ORI][GABOR_K * GABOR_K];
static int gabor_ready = 0;

static void
gabor_init (void)
{
  const int r = GABOR_K / 2;
  const double sigma = 3.5, ex = -0.5 / (sigma * sigma), cscale = 2 * M_PI / GABOR_PERIOD;

  if (gabor_ready)
    return;
  for (int o = 0; o < GABOR_N_ORI; o++)
    {
      /* OpenCV theta is the normal to the stripes: ridge orientation + pi/2 */
      double theta = o * M_PI / GABOR_N_ORI + M_PI / 2, c = cos (theta), s = sin (theta), mean = 0;
      float *k = gabor[o];
      for (int y = -r; y <= r; y++)
        for (int x = -r; x <= r; x++)
          {
            double xr = x * c + y * s, yr = -x * s + y * c;
            double v = exp (ex * xr * xr + ex * yr * yr) * cos (cscale * xr);
            k[(r - y) * GABOR_K + (r - x)] = (float) v;
          }
      for (int i = 0; i < GABOR_K * GABOR_K; i++)
        mean += k[i];
      mean /= GABOR_K * GABOR_K;
      for (int i = 0; i < GABOR_K * GABOR_K; i++)
        k[i] = (float) (k[i] - mean);
    }
  gabor_ready = 1;
}

static void
residual (const float *n, float *res)
{
  float gx[NPIX], gy[NPIX], gxx[NPIX], gyy[NPIX], gxy[NPIX], t[NPIX], e[NPIX];
  static const double d1[3] = { -1, 0, 1 }, s1[3] = { 1, 2, 1 };
  double me = 0, mn = 0, ve = 0, vn = 0, scale;
  const int r = GABOR_K / 2;

  gabor_init ();
  sep_filter (n, gx, d1, 3, s1, 3);
  sep_filter (n, gy, s1, 3, d1, 3);
  for (int i = 0; i < NPIX; i++)
    t[i] = gx[i] * gx[i];
  gauss_blur (t, gxx, 4.0);
  for (int i = 0; i < NPIX; i++)
    t[i] = gy[i] * gy[i];
  gauss_blur (t, gyy, 4.0);
  for (int i = 0; i < NPIX; i++)
    t[i] = gx[i] * gy[i];
  gauss_blur (t, gxy, 4.0);

  static const int PW = W + GABOR_K - 1;
  float pad[(W + GABOR_K - 1) * (H + GABOR_K - 1)];

  for (int y = 0; y < H + 2 * r; y++)
    for (int x = 0; x < W + 2 * r; x++)
      pad[y * PW + x] = n[reflect101 (y - r, H) * W + reflect101 (x - r, W)];
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++)
      {
        int i = y * W + x, o;
        double theta_g = 0.5 * atan2 (2.0 * gxy[i], (double) gxx[i] - gyy[i]);
        double ridge = fmod (theta_g + M_PI / 2, M_PI);
        const float *k;
        double s = 0;

        if (ridge < 0)
          ridge += M_PI;
        o = ((int) nearbyint (ridge / (M_PI / GABOR_N_ORI))) % GABOR_N_ORI;
        k = gabor[o];
        for (int v = 0; v < GABOR_K; v++)
          {
            const float *row = pad + (y + v) * PW + x;
            const float *kr = k + v * GABOR_K;
            for (int u = 0; u < GABOR_K; u++)
              s += kr[u] * row[u];
          }
        e[i] = (float) s;
      }
  for (int i = 0; i < NPIX; i++)
    {
      me += e[i];
      mn += n[i];
    }
  me /= NPIX;
  mn /= NPIX;
  for (int i = 0; i < NPIX; i++)
    {
      ve += (e[i] - me) * (e[i] - me);
      vn += (n[i] - mn) * (n[i] - mn);
    }
  scale = sqrt (vn / NPIX) / (sqrt (ve / NPIX) + 1e-6);
  for (int i = 0; i < NPIX; i++)
    res[i] = (float) (n[i] - e[i] * scale);
}

void
e0903_feat_compute (E0903Feat *f, const float *img)
{
  foreground (img, f->mask);
  normalize (img, f->n);
  residual (f->n, f->res);
  windowed_spectrum (f->n, f->spec_re, f->spec_im);
}

/* ------------------------------------------------------------------ correlation helpers */

/* matcher.overlap_ncc: correlation of warped probe and gallery over the shared finger area */
static double
overlap_ncc (const E0903Feat *p, const E0903Feat *g, const double *M, int min_px, int *npx_out)
{
  float wp[NPIX];
  unsigned char wm[NPIX];
  double ma = 0, mb = 0, sab = 0, saa = 0, sbb = 0;
  int npx = 0;

  warp_linear (p->n, wp, M);
  warp_nearest_u8 (p->mask, wm, M);
  for (int i = 0; i < NPIX; i++)
    if (wm[i] && g->mask[i])
      {
        npx++;
        ma += wp[i];
        mb += g->n[i];
      }
  if (npx_out)
    *npx_out = npx;
  if (npx < min_px)
    return 0.0;
  ma /= npx;
  mb /= npx;
  for (int i = 0; i < NPIX; i++)
    if (wm[i] && g->mask[i])
      {
        double a = wp[i] - ma, b = g->n[i] - mb;
        sab += a * b;
        saa += a * a;
        sbb += b * b;
      }
  return sab / (sqrt (saa * sbb) + 1e-6);
}

/* matcher2._corr */
static double
masked_corr (const float *a, const float *b, const unsigned char *m)
{
  double ma = 0, mb = 0, sab = 0, saa = 0, sbb = 0;
  int n = 0;

  for (int i = 0; i < NPIX; i++)
    if (m[i])
      {
        n++;
        ma += a[i];
        mb += b[i];
      }
  if (!n)
    return 0;
  ma /= n;
  mb /= n;
  for (int i = 0; i < NPIX; i++)
    if (m[i])
      {
        double x = a[i] - ma, y = b[i] - mb;
        sab += x * y;
        saa += x * x;
        sbb += y * y;
      }
  return sab / sqrt (saa * sbb + 1e-9);
}

/* ------------------------------------------------------------------ ECC (OpenCV findTransformECC, MOTION_AFFINE) */

typedef struct
{
  float tmpl[NPIX], img[NPIX], gx[NPIX], gy[NPIX], premaskf[NPIX];
  unsigned char premask[NPIX];
  float iw[NPIX], gxw[NPIX], gyw[NPIX], tzm[NPIX], err[NPIX];
  unsigned char imask[NPIX];
  float jac[6][NPIX];
} EccWork;

static int
solve6 (double A[6][6], const double *b, double *x)
{
  double M[6][7];

  for (int i = 0; i < 6; i++)
    {
      for (int j = 0; j < 6; j++)
        M[i][j] = A[i][j];
      M[i][6] = b[i];
    }
  for (int c = 0; c < 6; c++)
    {
      int piv = c;
      for (int r = c + 1; r < 6; r++)
        if (fabs (M[r][c]) > fabs (M[piv][c]))
          piv = r;
      if (fabs (M[piv][c]) < 1e-12)
        return 0;
      if (piv != c)
        for (int j = 0; j < 7; j++)
          {
            double t = M[c][j];
            M[c][j] = M[piv][j];
            M[piv][j] = t;
          }
      for (int r = 0; r < 6; r++)
        if (r != c)
          {
            double f = M[r][c] / M[c][c];
            for (int j = c; j < 7; j++)
              M[r][j] -= f * M[c][j];
          }
    }
  for (int i = 0; i < 6; i++)
    x[i] = M[i][6] / M[i][i];
  return 1;
}

/* Returns 1 on success (map updated), 0 if the algorithm failed (OpenCV would throw). */
static int
ecc_affine (EccWork *w, const float *templ, const float *input, const unsigned char *input_mask, double *map)
{
  static const double dk[3] = { -0.5, 0, 0.5 }, one[1] = { 1 };
  float t[NPIX];
  double rho = -1, last_rho = -ECC_EPS;

  blur3 (templ, w->tmpl);
  for (int i = 0; i < NPIX; i++)
    t[i] = input_mask[i] ? 1.0f : 0.0f;
  blur3 (t, w->premaskf);
  for (int i = 0; i < NPIX; i++)
    {
      /* *0.5/0.95 then round to uint8 (round-half-even): keep only fully interior pixels */
      w->premask[i] = nearbyint (w->premaskf[i] * (0.5 / 0.95)) >= 1 ? 1 : 0;
      w->premaskf[i] = w->premask[i];
    }
  blur3 (input, w->img);
  sep_filter (w->img, w->gx, dk, 3, one, 1);
  sep_filter (w->img, w->gy, one, 1, dk, 3);
  for (int i = 0; i < NPIX; i++)
    {
      w->gx[i] *= w->premaskf[i];
      w->gy[i] *= w->premaskf[i];
    }

  for (int it = 1; it <= ECC_ITERS && fabs (rho - last_rho) >= ECC_EPS; it++)
    {
      double im = 0, tm = 0, iv = 0, tv = 0, corr = 0, hess[6][6] = { { 0 } }, iproj[6] = { 0 }, tproj[6] = { 0 };
      double eproj[6] = { 0 }, ihp[6], dp[6], lambda_n, lambda_d, lambda, imgNorm, tmpNorm, istd, tstd;
      int cnt = 0;

      warp_linear_inv (w->img, w->iw, map);
      warp_linear_inv (w->gx, w->gxw, map);
      warp_linear_inv (w->gy, w->gyw, map);
      warp_nearest_inv_u8 (w->premask, w->imask, map);

      for (int i = 0; i < NPIX; i++)
        if (w->imask[i])
          {
            cnt++;
            im += w->iw[i];
            tm += w->tmpl[i];
          }
      if (!cnt)
        return 0;
      im /= cnt;
      tm /= cnt;
      for (int i = 0; i < NPIX; i++)
        if (w->imask[i])
          {
            iv += (w->iw[i] - im) * (w->iw[i] - im);
            tv += (w->tmpl[i] - tm) * (w->tmpl[i] - tm);
          }
      istd = sqrt (iv / cnt);
      tstd = sqrt (tv / cnt);
      for (int i = 0; i < NPIX; i++)
        {
          if (w->imask[i])
            {
              w->iw[i] = (float) (w->iw[i] - im);     /* outside the mask the warped values stay (as OpenCV) */
              w->tzm[i] = (float) (w->tmpl[i] - tm);
            }
          else
            {
              w->tzm[i] = 0;
            }
        }
      tmpNorm = sqrt (cnt * tstd * tstd);
      imgNorm = sqrt (cnt * istd * istd);

      for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
          {
            int i = y * W + x;
            float gxv = w->gxw[i], gyv = w->gyw[i];
            w->jac[0][i] = gxv * x;
            w->jac[1][i] = gyv * x;
            w->jac[2][i] = gxv * y;
            w->jac[3][i] = gyv * y;
            w->jac[4][i] = gxv;
            w->jac[5][i] = gyv;
          }
      for (int a = 0; a < 6; a++)
        for (int b = a; b < 6; b++)
          {
            double s = 0;
            for (int i = 0; i < NPIX; i++)
              s += (double) w->jac[a][i] * w->jac[b][i];
            hess[a][b] = hess[b][a] = s;
          }
      for (int i = 0; i < NPIX; i++)
        corr += (double) w->tzm[i] * w->iw[i];
      last_rho = rho;
      rho = corr / (imgNorm * tmpNorm);
      if (isnan (rho))
        return 0;
      for (int a = 0; a < 6; a++)
        {
          double si = 0, st = 0;
          for (int i = 0; i < NPIX; i++)
            {
              si += (double) w->jac[a][i] * w->iw[i];
              st += (double) w->jac[a][i] * w->tzm[i];
            }
          iproj[a] = si;
          tproj[a] = st;
        }
      if (!solve6 (hess, iproj, ihp))
        return 0;
      lambda_n = imgNorm * imgNorm;
      lambda_d = corr;
      for (int a = 0; a < 6; a++)
        {
          lambda_n -= iproj[a] * ihp[a];
          lambda_d -= tproj[a] * ihp[a];
        }
      if (lambda_d <= 0.0)
        return 0;
      lambda = lambda_n / lambda_d;
      for (int i = 0; i < NPIX; i++)
        w->err[i] = (float) (lambda * w->tzm[i] - w->iw[i]);
      for (int a = 0; a < 6; a++)
        {
          double s = 0;
          for (int i = 0; i < NPIX; i++)
            s += (double) w->jac[a][i] * w->err[i];
          eproj[a] = s;
        }
      if (!solve6 (hess, eproj, dp))
        return 0;
      map[0] += dp[0];
      map[3] += dp[1];
      map[1] += dp[2];
      map[4] += dp[3];
      map[2] += dp[4];
      map[5] += dp[5];
    }
  return 1;
}

static void
singular_values_2x2 (const double *M, double *smax, double *smin)
{
  double a = M[0], b = M[1], c = M[3], d = M[4];
  double E = (a + d) / 2, F = (a - d) / 2, G = (c + b) / 2, Hh = (c - b) / 2;
  double Q = sqrt (E * E + Hh * Hh), R = sqrt (F * F + G * G);

  *smax = Q + R;
  *smin = fabs (Q - R);
}

/* matcher2.refine: affine ECC from candidate M (probe -> gallery); returns refined M in place */
static void
refine (EccWork *w, const E0903Feat *p, const E0903Feat *g, double *M)
{
  double map[6], Wm[6], smax, smin;

  affine_invert (M, map);   /* gallery coords -> probe coords */
  if (!ecc_affine (w, g->n, p->n, p->mask, map))
    return;
  affine_invert (map, Wm);
  singular_values_2x2 (Wm, &smax, &smin);
  if (smax > MAX_STRETCH || smin < MIN_STRETCH)
    return;
  memcpy (M, Wm, sizeof (Wm));
}

/* ------------------------------------------------------------------ comparison */

typedef struct
{
  double M[N_ANGLES][6];               /* rotation about the centre */
  double re[N_ANGLES][NPIX], im[N_ANGLES][NPIX];   /* windowed spectra of the rotated probe */
} ProbeRot;

static void
probe_rot_init (ProbeRot *pr, const E0903Feat *p)
{
  float rp[NPIX];

  for (int a = 0; a < N_ANGLES; a++)
    {
      double ang = (ANGLE_MIN + a * ANGLE_STEP) * M_PI / 180.0;
      double al = cos (ang), be = sin (ang), cx = W / 2.0, cy = H / 2.0;
      double *M = pr->M[a];
      M[0] = al;
      M[1] = be;
      M[2] = (1 - al) * cx - be * cy;
      M[3] = -be;
      M[4] = al;
      M[5] = be * cx + (1 - al) * cy;
      warp_linear (p->n, rp, M);
      windowed_spectrum (rp, pr->re[a], pr->im[a]);
    }
}

typedef struct
{
  double n;
  double M[6];
} Cand;

static double
compare_with (EccWork *w, const ProbeRot *pr, const E0903Feat *p, const E0903Feat *g, double *n_out, int *ov_out)
{
  Cand c[2 * N_ANGLES];
  int nc = 0;
  double best_f = 0, best_n = 0;
  int best_ov = 0;

  for (int a = 0; a < N_ANGLES; a++)
    {
      double sx, sy;
      phase_correlate (g->spec_re, g->spec_im, pr->re[a], pr->im[a], &sx, &sy);
      for (int s = 0; s < 2; s++)
        {
          double dx = s ? -sx : sx, dy = s ? -sy : sy;
          memcpy (c[nc].M, pr->M[a], sizeof (double) * 6);
          c[nc].M[2] += dx;
          c[nc].M[5] += dy;
          c[nc].n = overlap_ncc (p, g, c[nc].M, MIN_OVERLAP, NULL);
          nc++;
        }
    }
  /* stable selection of the two best candidates by n (like Python's stable sort) */
  for (int pick = 0; pick < 2; pick++)
    {
      int bi = -1;
      for (int i = 0; i < nc; i++)
        if (c[i].n > -1e30 && (bi < 0 || c[i].n > c[bi].n))
          bi = i;
      if (bi < 0 || c[bi].n <= 0.4)
        break;
      {
        double M[6];
        float wv[NPIX];
        unsigned char wm[NPIX], ov[NPIX];
        int npx = 0;

        memcpy (M, c[bi].M, sizeof (M));
        c[bi].n = -1e31;    /* consumed */
        refine (w, p, g, M);
        warp_nearest_u8 (p->mask, wm, M);
        for (int i = 0; i < NPIX; i++)
          {
            ov[i] = wm[i] && g->mask[i];
            npx += ov[i];
          }
        if (npx < MIN_OVERLAP)
          continue;
        warp_linear (p->n, wv, M);
        {
          double n = masked_corr (wv, g->n, ov), f;
          if (n < N_MIN)
            continue;
          warp_linear (p->res, wv, M);
          f = masked_corr (wv, g->res, ov);
          if (f > best_f)
            {
              best_f = f;
              best_n = n;
              best_ov = npx;
            }
        }
      }
    }
  if (n_out)
    *n_out = best_n;
  if (ov_out)
    *ov_out = best_ov;
  return best_f;
}

double
e0903_compare (const E0903Feat *probe, const E0903Feat *gallery, double *n_out, int *ov_out)
{
  ProbeRot *pr = malloc (sizeof (ProbeRot));
  EccWork *w = malloc (sizeof (EccWork));
  double r;

  probe_rot_init (pr, probe);
  r = compare_with (w, pr, probe, gallery, n_out, ov_out);
  free (w);
  free (pr);
  return r;
}

double
e0903_score (const E0903Feat *probe, const E0903Feat *gallery, int n_gallery)
{
  ProbeRot *pr = malloc (sizeof (ProbeRot));
  EccWork *w = malloc (sizeof (EccWork));
  double best = 0;

  probe_rot_init (pr, probe);
  for (int i = 0; i < n_gallery; i++)
    {
      double s = compare_with (w, pr, probe, &gallery[i], NULL, NULL);
      if (s > best)
        best = s;
    }
  free (w);
  free (pr);
  return best;
}
