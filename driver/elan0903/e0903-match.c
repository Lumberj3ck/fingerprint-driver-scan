/*
 * Host-side matcher for the ELAN 04f3:0903 80x80 press sensor. See e0903-match.h.
 *
 * Port of analysis/matcher2.py (research repo, commit 10eebd9). Image operations follow the
 * OpenCV semantics used there (GaussianBlur/filter2D with BORDER_REFLECT_101, resize INTER_AREA,
 * warpAffine with zero border, findTransformECC MOTION_AFFINE/MOTION_EUCLIDEAN with a 3x3
 * pre-blur) so scores can be compared one-to-one with the Python reference.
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
#define HW E0903_HALF               /* half-resolution side (40) */
#define FN E0903_FFT_N              /* FFT side (64) */
#define FNPIX (FN * FN)

#define N_MIN 0.50            /* coarse ridge-correlation gate */
#define MIN_OVERLAP 1500      /* shared finger area in pixels */
#define ANGLE_MIN (-36)
#define ANGLE_STEP 6
#define N_ANGLES 13           /* -36 .. +36 */
#define TOP_K 2               /* alignment candidates refined per gallery touch */
#define MIN_FFT 0.25          /* minimum coarse masked NCC of a candidate */
#define ECC_ITERS 35
#define ECC_EPS 1e-4
#define MAX_STRETCH 1.08      /* affine ECC result allowed if singular values within [1/1.08, 1.08] */

#define GABOR_N_ORI 16
#define GABOR_KMAX 29
#define P1 6.5                /* period of the global residual r1 */
#define P2 9.5                /* period of the locally projected residual r2 */
#define R2_SIGMA 7.0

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

/* cv2.getRotationMatrix2D (center, angle in degrees, scale 1) */
static void
rotation_matrix (double cx, double cy, double deg, double *M)
{
  double ang = deg * M_PI / 180.0, al = cos (ang), be = sin (ang);

  M[0] = al;
  M[1] = be;
  M[2] = (1 - al) * cx - be * cy;
  M[3] = -be;
  M[4] = al;
  M[5] = be * cx + (1 - al) * cy;
}

/* dst(x,y) = src(map(x,y)); map is the inverse mapping (dst -> src). Bilinear, zero border.
 * Image size w x h. */
static void
warp_linear_inv_sz (const float *src, float *dst, int w, int h, const double *map)
{
  for (int y = 0; y < h; y++)
    {
      double u = map[1] * y + map[2], v = map[4] * y + map[5];
      for (int x = 0; x < w; x++, u += map[0], v += map[3])
        {
          int x0, y0;
          float fx, fy, s = 0;

          if (u < -1.0 || v < -1.0 || u >= w || v >= h)
            {
              dst[y * w + x] = 0;
              continue;
            }
          x0 = (int) (u + 1.0) - 1;     /* floor for u >= -1 */
          y0 = (int) (v + 1.0) - 1;
          fx = (float) (u - x0);
          fy = (float) (v - y0);
          if (y0 >= 0)
            {
              const float *r0 = src + y0 * w;
              if (x0 >= 0)
                s += (1 - fx) * (1 - fy) * r0[x0];
              if (x0 + 1 < w)
                s += fx * (1 - fy) * r0[x0 + 1];
            }
          if (y0 + 1 < h)
            {
              const float *r1 = src + (y0 + 1) * w;
              if (x0 >= 0)
                s += (1 - fx) * fy * r1[x0];
              if (x0 + 1 < w)
                s += fx * fy * r1[x0 + 1];
            }
          dst[y * w + x] = s;
        }
    }
}

static void
warp_nearest_inv_u8_sz (const unsigned char *src, unsigned char *dst, int w, int h, const double *map)
{
  for (int y = 0; y < h; y++)
    {
      double u = map[1] * y + map[2] + 0.5, v = map[4] * y + map[5] + 0.5;
      for (int x = 0; x < w; x++, u += map[0], v += map[3])
        {
          if (u < 0 || v < 0 || u >= w || v >= h)
            {
              dst[y * w + x] = 0;
              continue;
            }
          dst[y * w + x] = src[(int) v * w + (int) u];
        }
    }
}

static void
warp_linear_inv (const float *src, float *dst, const double *map)
{
  warp_linear_inv_sz (src, dst, W, H, map);
}

static void
warp_nearest_inv_u8 (const unsigned char *src, unsigned char *dst, const double *map)
{
  warp_nearest_inv_u8_sz (src, dst, W, H, map);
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

/* ------------------------------------------------------------------ FFT 64x64 (radix 2) */

static double tw_re[FN / 2], tw_im[FN / 2];   /* exp(-2 pi i j / 64) */
static int rev64[FN];
static int fft_ready = 0;

static void
fft_init (void)
{
  if (fft_ready)
    return;
  for (int j = 0; j < FN / 2; j++)
    {
      tw_re[j] = cos (2 * M_PI * j / FN);
      tw_im[j] = -sin (2 * M_PI * j / FN);
    }
  for (int i = 0; i < FN; i++)
    {
      int r = 0;
      for (int b = 0; b < 6; b++)
        if (i & (1 << b))
          r |= 1 << (5 - b);
      rev64[i] = r;
    }
  fft_ready = 1;
}

/* in-place 64-point DFT on strided data; sign -1 forward, +1 inverse (unscaled) */
static void
fft64 (double *re, double *im, int stride, int sign)
{
  double ar[FN], ai[FN];

  for (int i = 0; i < FN; i++)
    {
      ar[rev64[i]] = re[i * stride];
      ai[rev64[i]] = im[i * stride];
    }
  for (int len = 2; len <= FN; len <<= 1)
    {
      int half = len >> 1, step = FN / len;
      for (int i = 0; i < FN; i += len)
        for (int j = 0; j < half; j++)
          {
            double wr = tw_re[j * step], wi = sign > 0 ? -tw_im[j * step] : tw_im[j * step];
            double xr = ar[i + j + half], xi = ai[i + j + half];
            double vr = xr * wr - xi * wi, vi = xr * wi + xi * wr;
            ar[i + j + half] = ar[i + j] - vr;
            ai[i + j + half] = ai[i + j] - vi;
            ar[i + j] += vr;
            ai[i + j] += vi;
          }
    }
  for (int i = 0; i < FN; i++)
    {
      re[i * stride] = ar[i];
      im[i * stride] = ai[i];
    }
}

static void
fft2d64 (double *re, double *im, int sign)
{
  fft_init ();
  for (int y = 0; y < FN; y++)
    fft64 (re + y * FN, im + y * FN, 1, sign);
  for (int x = 0; x < FN; x++)
    fft64 (re + x, im + x, FN, sign);
}

/* Spectra of two real HWxHW images zero-padded to FNxFN (numpy rfft2(x, (64, 64)) layout, full
 * spectrum), computed with one complex FFT: z = a + i b. Optionally conjugated. */
static void
spectra_pair (const float *a, const float *b, float *are, float *aim, float *bre, float *bim, int conj)
{
  double *zr = calloc (FNPIX, sizeof (double)), *zi = calloc (FNPIX, sizeof (double));
  double cs = conj ? -1.0 : 1.0;

  for (int y = 0; y < HW; y++)
    for (int x = 0; x < HW; x++)
      {
        zr[y * FN + x] = a[y * HW + x];
        zi[y * FN + x] = b[y * HW + x];
      }
  fft2d64 (zr, zi, -1);
  for (int ky = 0; ky < FN; ky++)
    for (int kx = 0; kx < FN; kx++)
      {
        int k = ky * FN + kx, nk = ((FN - ky) % FN) * FN + (FN - kx) % FN;
        /* A = (Z[k] + conj Z[-k]) / 2, B = (Z[k] - conj Z[-k]) / 2i */
        double r1 = zr[k], i1 = zi[k], r2 = zr[nk], i2 = -zi[nk];
        are[k] = (float) ((r1 + r2) / 2);
        aim[k] = (float) (cs * (i1 + i2) / 2);
        bre[k] = (float) ((i1 - i2) / 2);
        bim[k] = (float) (cs * -(r1 - r2) / 2);
      }
  free (zr);
  free (zi);
}

/* resize(INTER_AREA) 80x80 -> 40x40 of n, and of the mask (binarised at > 0.5) */
static void
half_res (const float *n, const unsigned char *mask, float *n2, unsigned char *m2)
{
  for (int y = 0; y < HW; y++)
    for (int x = 0; x < HW; x++)
      {
        int i = 2 * y * W + 2 * x;
        n2[y * HW + x] = (n[i] + n[i + 1] + n[i + W] + n[i + W + 1]) * 0.25f;
        m2[y * HW + x] = (mask[i] + mask[i + 1] + mask[i + W] + mask[i + W + 1]) * 0.25f > 0.5f;
      }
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

/* minutiae.orientation: structure tensor (Sobel, sigma 4) -> ridge orientation quantised to the
 * Gabor bank index */
static void
orientation_index (const float *n, unsigned char *oidx)
{
  float gx[NPIX], gy[NPIX], gxx[NPIX], gyy[NPIX], gxy[NPIX], t[NPIX];
  static const double d1[3] = { -1, 0, 1 }, s1[3] = { 1, 2, 1 };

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
  for (int i = 0; i < NPIX; i++)
    {
      double theta_g = 0.5 * atan2 (2.0 * gxy[i], (double) gxx[i] - gyy[i]);
      double ridge = fmod (theta_g + M_PI / 2, M_PI);
      if (ridge < 0)
        ridge += M_PI;
      oidx[i] = (unsigned char) (((int) nearbyint (ridge / (M_PI / GABOR_N_ORI))) % GABOR_N_ORI);
    }
}

typedef struct
{
  double period;
  int    ks;
  float  k[GABOR_N_ORI][GABOR_KMAX * GABOR_KMAX];
} GaborBank;

static GaborBank bank1 = { .period = P1 }, bank2 = { .period = P2 };

/* matcher2._gabor_bank: cv2.getGaborKernel(ks, 0.54 P, theta + pi/2, P, gamma 1, psi 0),
 * mean removed, L2 normalised */
static void
gabor_bank_init (GaborBank *b)
{
  double P = b->period, sigma = 0.54 * P, ex = -0.5 / (sigma * sigma), cscale = 2 * M_PI / P;
  int ks = 2 * (int) nearbyint (1.3 * P) + 1, r;

  if (b->ks)
    return;
  if (ks < 11)
    ks = 11;
  if (ks > GABOR_KMAX)
    ks = GABOR_KMAX;
  r = ks / 2;
  for (int o = 0; o < GABOR_N_ORI; o++)
    {
      double theta = o * M_PI / GABOR_N_ORI + M_PI / 2, c = cos (theta), s = sin (theta);
      double mean = 0, norm = 0;
      float *k = b->k[o];
      for (int y = -r; y <= r; y++)
        for (int x = -r; x <= r; x++)
          {
            double xr = x * c + y * s, yr = -x * s + y * c;
            k[(r - y) * ks + (r - x)] = (float) (exp (ex * xr * xr + ex * yr * yr) * cos (cscale * xr));
          }
      for (int i = 0; i < ks * ks; i++)
        mean += k[i];
      mean /= ks * ks;
      for (int i = 0; i < ks * ks; i++)
        {
          k[i] = (float) (k[i] - mean);
          norm += (double) k[i] * k[i];
        }
      norm = sqrt (norm) + 1e-6;
      for (int i = 0; i < ks * ks; i++)
        k[i] = (float) (k[i] / norm);
    }
  b->ks = ks;
}

/* matcher2._enhance_at: filter2D with the bank kernel selected by the local orientation */
static void
enhance_at (const float *n, const unsigned char *oidx, GaborBank *b, float *e)
{
  float *pad;
  int ks, r, pw;

  gabor_bank_init (b);
  ks = b->ks;
  r = ks / 2;
  pw = W + ks - 1;
  pad = malloc (sizeof (float) * pw * (H + ks - 1));
  for (int y = 0; y < H + 2 * r; y++)
    for (int x = 0; x < W + 2 * r; x++)
      pad[y * pw + x] = n[reflect101 (y - r, H) * W + reflect101 (x - r, W)];
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++)
      {
        const float *k = b->k[oidx[y * W + x]];
        double s = 0;
        for (int v = 0; v < ks; v++)
          {
            const float *row = pad + (y + v) * pw + x;
            const float *kr = k + v * ks;
            for (int u = 0; u < ks; u++)
              s += kr[u] * row[u];
          }
        e[y * W + x] = (float) s;
      }
  free (pad);
}

static double
stddev (const float *a, int n)
{
  double m = 0, v = 0;

  for (int i = 0; i < n; i++)
    m += a[i];
  m /= n;
  for (int i = 0; i < n; i++)
    v += (a[i] - m) * (a[i] - m);
  return sqrt (v / n);
}

void
e0903_feat_compute (E0903Feat *f, const float *img)
{
  unsigned char oidx[NPIX], m2[HW * HW];
  float e[NPIX], t[NPIX], ne[NPIX], ee[NPIX], n2[HW * HW], a[HW * HW], b[HW * HW];
  double scale;

  foreground (img, f->mask);
  normalize (img, f->n);
  orientation_index (f->n, oidx);

  /* r1: global Gabor residual at P = 6.5 */
  enhance_at (f->n, oidx, &bank1, e);
  scale = stddev (f->n, NPIX) / (stddev (e, NPIX) + 1e-6);
  for (int i = 0; i < NPIX; i++)
    f->res[i] = (float) (f->n[i] - e[i] * scale);

  /* r2: n - alpha(x,y) e9, alpha = clip(blur(n e9) / (blur(e9 e9) + 0.05), 0, 3) */
  enhance_at (f->n, oidx, &bank2, e);
  for (int i = 0; i < NPIX; i++)
    t[i] = f->n[i] * e[i];
  gauss_blur (t, ne, R2_SIGMA);
  for (int i = 0; i < NPIX; i++)
    t[i] = e[i] * e[i];
  gauss_blur (t, ee, R2_SIGMA);
  for (int i = 0; i < NPIX; i++)
    {
      double alpha = ne[i] / (ee[i] + 0.05);
      alpha = alpha < 0 ? 0 : alpha > 3 ? 3 : alpha;
      f->r2[i] = (float) (f->n[i] - alpha * e[i]);
    }

  /* half-resolution masked spectra for the alignment search (used when this is a gallery entry) */
  half_res (f->n, f->mask, n2, m2);
  for (int i = 0; i < HW * HW; i++)
    {
      a[i] = n2[i] * m2[i];
      b[i] = m2[i];
    }
  spectra_pair (a, b, f->gn_re, f->gn_im, f->gm_re, f->gm_im, 0);
}

/* ------------------------------------------------------------------ correlation */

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

/* ------------------------------------------------------------------ ECC (OpenCV findTransformECC) */

typedef struct
{
  float tmpl[NPIX], img[NPIX], gx[NPIX], gy[NPIX], premaskf[NPIX];
  unsigned char premask[NPIX];
  float iw[NPIX], gxw[NPIX], gyw[NPIX], tzm[NPIX], err[NPIX];
  unsigned char imask[NPIX];
  float jac[6][NPIX];
} EccWork;

static int
solve_n (int n, double A[6][6], const double *b, double *x)
{
  double M[6][7];

  for (int i = 0; i < n; i++)
    {
      for (int j = 0; j < n; j++)
        M[i][j] = A[i][j];
      M[i][n] = b[i];
    }
  for (int c = 0; c < n; c++)
    {
      int piv = c;
      for (int r = c + 1; r < n; r++)
        if (fabs (M[r][c]) > fabs (M[piv][c]))
          piv = r;
      if (fabs (M[piv][c]) < 1e-12)
        return 0;
      if (piv != c)
        for (int j = 0; j <= n; j++)
          {
            double t = M[c][j];
            M[c][j] = M[piv][j];
            M[piv][j] = t;
          }
      for (int r = 0; r < n; r++)
        if (r != c)
          {
            double f = M[r][c] / M[c][c];
            for (int j = c; j <= n; j++)
              M[r][j] -= f * M[c][j];
          }
    }
  for (int i = 0; i < n; i++)
    x[i] = M[i][n] / M[i][i];
  return 1;
}

/* map: 2x3 warp (gallery/template coords -> probe/input coords), updated in place like the
 * OpenCV binding does with the caller's array. euclid: MOTION_EUCLIDEAN, else MOTION_AFFINE.
 * Returns 1 on success, 0 where OpenCV would throw. */
static int
ecc (EccWork *w, const float *templ, const float *input, const unsigned char *input_mask, double *map,
     int euclid)
{
  static const double dk[3] = { -0.5, 0, 0.5 }, one[1] = { 1 };
  const int np = euclid ? 3 : 6;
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

      if (euclid)
        {
          float h0 = (float) map[0], h1 = (float) map[3];     /* cos, sin */
          for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
              {
                int i = y * W + x;
                float hx = -(x * h1) - (y * h0), hy = (x * h0) - (y * h1);
                w->jac[0][i] = w->gxw[i] * hx + w->gyw[i] * hy;
                w->jac[1][i] = w->gxw[i];
                w->jac[2][i] = w->gyw[i];
              }
        }
      else
        {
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
        }
      for (int a = 0; a < np; a++)
        for (int b = a; b < np; b++)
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
      for (int a = 0; a < np; a++)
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
      if (!solve_n (np, hess, iproj, ihp))
        return 0;
      lambda_n = imgNorm * imgNorm;
      lambda_d = corr;
      for (int a = 0; a < np; a++)
        {
          lambda_n -= iproj[a] * ihp[a];
          lambda_d -= tproj[a] * ihp[a];
        }
      if (lambda_d <= 0.0)
        return 0;
      lambda = lambda_n / lambda_d;
      for (int i = 0; i < NPIX; i++)
        w->err[i] = (float) (lambda * w->tzm[i] - w->iw[i]);
      for (int a = 0; a < np; a++)
        {
          double s = 0;
          for (int i = 0; i < NPIX; i++)
            s += (double) w->jac[a][i] * w->err[i];
          eproj[a] = s;
        }
      if (!solve_n (np, hess, eproj, dp))
        return 0;
      if (euclid)
        {
          double s = map[3] > 1 ? 1 : map[3] < -1 ? -1 : map[3];
          double th = dp[0] + asin (s);
          map[2] += dp[1];
          map[5] += dp[2];
          map[0] = map[4] = (float) cos (th);
          map[3] = (float) sin (th);
          map[1] = -map[3];
        }
      else
        {
          map[0] += dp[0];
          map[3] += dp[1];
          map[1] += dp[2];
          map[4] += dp[3];
          map[2] += dp[4];
          map[5] += dp[5];
        }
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

/* matcher2.refine: affine ECC from candidate M (probe -> gallery); if the result stretches more than
 * MAX_STRETCH, Euclidean ECC continuing from the affine result (the Python binding updates the
 * warp array in place). Any failure keeps the candidate. */
static void
refine (EccWork *w, const E0903Feat *p, const E0903Feat *g, double *M)
{
  double map[6], Wm[6], smax, smin;

  affine_invert (M, map);   /* gallery coords -> probe coords */
  if (!ecc (w, g->n, p->n, p->mask, map, 0))
    return;
  affine_invert (map, Wm);
  singular_values_2x2 (Wm, &smax, &smin);
  if (smax > MAX_STRETCH || smin < 1.0 / MAX_STRETCH)
    {
      if (!ecc (w, g->n, p->n, p->mask, map, 1))
        return;
      affine_invert (map, Wm);
    }
  memcpy (M, Wm, sizeof (Wm));
}

/* ------------------------------------------------------------------ alignment candidates */

typedef struct
{
  double M[N_ANGLES][6];                         /* full-res rotation about (40, 40) */
  float  pn_re[N_ANGLES][FNPIX], pn_im[N_ANGLES][FNPIX];   /* conj spectra of rotated n2*m2 */
  float  pm_re[N_ANGLES][FNPIX], pm_im[N_ANGLES][FNPIX];   /* conj spectra of rotated m2 */
  double zr[FNPIX], zi[FNPIX];                   /* scratch */
} ProbePack;

/* matcher2._make_pack */
static void
probe_pack_init (ProbePack *pk, const E0903Feat *p)
{
  float n2[HW * HW], rn[HW * HW], a[HW * HW], b[HW * HW];
  unsigned char m2[HW * HW], rm[HW * HW];

  half_res (p->n, p->mask, n2, m2);
  for (int k = 0; k < N_ANGLES; k++)
    {
      double ang = ANGLE_MIN + k * ANGLE_STEP, R2[6], inv[6];
      rotation_matrix (HW / 2.0, HW / 2.0, ang, R2);
      affine_invert (R2, inv);
      warp_linear_inv_sz (n2, rn, HW, HW, inv);
      warp_nearest_inv_u8_sz (m2, rm, HW, HW, inv);
      for (int i = 0; i < HW * HW; i++)
        {
          a[i] = rn[i] * rm[i];
          b[i] = rm[i];
        }
      spectra_pair (a, b, pk->pn_re[k], pk->pn_im[k], pk->pm_re[k], pk->pm_im[k], 1);
      rotation_matrix (W / 2.0, H / 2.0, ang, pk->M[k]);
    }
}

static inline int
fft_shift_value (int i)
{
  return i < FN / 2 ? i : i - FN;     /* numpy fftfreq(64, 1/64) */
}

/* matcher2.candidates: returns the number of candidate transforms written to out */
static int
candidates (ProbePack *pk, const E0903Feat *g, double out[TOP_K][6])
{
  double scs[N_ANGLES];
  int idx[N_ANGLES], used[N_ANGLES] = { 0 }, nout = 0;
  double acc_ang[TOP_K], acc_dx[TOP_K], acc_dy[TOP_K];

  for (int k = 0; k < N_ANGLES; k++)
    {
      double best = -1e300;
      int bi = 0;
      /* ov + i num = IFFT(Gm conj(Pm) + i Gn conj(Pn)) / 64^2 */
      for (int i = 0; i < FNPIX; i++)
        {
          double ar = g->gm_re[i] * pk->pm_re[k][i] - g->gm_im[i] * pk->pm_im[k][i];
          double ai = g->gm_re[i] * pk->pm_im[k][i] + g->gm_im[i] * pk->pm_re[k][i];
          double br = g->gn_re[i] * pk->pn_re[k][i] - g->gn_im[i] * pk->pn_im[k][i];
          double bi_ = g->gn_re[i] * pk->pn_im[k][i] + g->gn_im[i] * pk->pn_re[k][i];
          pk->zr[i] = ar - bi_;
          pk->zi[i] = ai + br;
        }
      fft2d64 (pk->zr, pk->zi, +1);
      for (int i = 0; i < FNPIX; i++)
        {
          double ov = pk->zr[i] / FNPIX, num = pk->zi[i] / FNPIX;
          double s = ov >= MIN_OVERLAP / 4.0 ? num / (ov > 1.0 ? ov : 1.0) : -2.0;
          if (s > best)
            {
              best = s;
              bi = i;
            }
        }
      scs[k] = best;
      idx[k] = bi;
    }
  /* descending by score, ties in angle order */
  for (int it = 0; it < N_ANGLES && nout < TOP_K; it++)
    {
      int k = -1, ok = 1;
      double dx, dy, ang;
      for (int j = 0; j < N_ANGLES; j++)
        if (!used[j] && (k < 0 || scs[j] > scs[k]))
          k = j;
      used[k] = 1;
      if (scs[k] < MIN_FFT)
        break;
      dy = fft_shift_value (idx[k] / FN) * 2;
      dx = fft_shift_value (idx[k] % FN) * 2;
      ang = ANGLE_MIN + k * ANGLE_STEP;
      for (int j = 0; j < nout; j++)
        if (!(fabs (ang - acc_ang[j]) > 8 || hypot (dx - acc_dx[j], dy - acc_dy[j]) > 8))
          ok = 0;
      if (!ok)
        continue;
      memcpy (out[nout], pk->M[k], sizeof (double) * 6);
      out[nout][2] += dx;
      out[nout][5] += dy;
      acc_ang[nout] = ang;
      acc_dx[nout] = dx;
      acc_dy[nout] = dy;
      nout++;
    }
  return nout;
}

/* ------------------------------------------------------------------ comparison */

/* matcher2.compare */
static double
compare_with (EccWork *w, ProbePack *pk, const E0903Feat *p, const E0903Feat *g, double *n_out, int *ov_out)
{
  double cand[TOP_K][6], best = 0, best_n = 0;
  int nc = candidates (pk, g, cand), best_ov = 0;

  for (int c = 0; c < nc; c++)
    {
      double *M = cand[c], n, f1, f2, sc;
      float wv[NPIX];
      unsigned char wm[NPIX], ov[NPIX];
      int npx = 0;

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
      n = masked_corr (wv, g->n, ov);
      if (n < N_MIN)
        continue;
      warp_linear (p->res, wv, M);
      f1 = masked_corr (wv, g->res, ov);
      warp_linear (p->r2, wv, M);
      f2 = masked_corr (wv, g->r2, ov);
      sc = sqrt ((f1 > 0 ? f1 : 0) * (f2 > 0 ? f2 : 0));
      if (sc > best)
        {
          best = sc;
          best_n = n;
          best_ov = npx;
        }
    }
  if (n_out)
    *n_out = best_n;
  if (ov_out)
    *ov_out = best_ov;
  return best;
}

double
e0903_compare (const E0903Feat *probe, const E0903Feat *gallery, double *n_out, int *ov_out)
{
  ProbePack *pk = malloc (sizeof (ProbePack));
  EccWork *w = malloc (sizeof (EccWork));
  double r;

  probe_pack_init (pk, probe);
  r = compare_with (w, pk, probe, gallery, n_out, ov_out);
  free (w);
  free (pk);
  return r;
}

double
e0903_score (const E0903Feat *probe, const E0903Feat *gallery, int n_gallery)
{
  ProbePack *pk = malloc (sizeof (ProbePack));
  EccWork *w = malloc (sizeof (EccWork));
  double best = 0;

  probe_pack_init (pk, probe);
  for (int i = 0; i < n_gallery; i++)
    {
      double s = compare_with (w, pk, probe, &gallery[i], NULL, NULL);
      if (s > best)
        best = s;
    }
  free (w);
  free (pk);
  return best;
}
