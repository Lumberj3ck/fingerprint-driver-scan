/*
 * Host-side matcher for the ELAN 04f3:0903 80x80 press sensor.
 *
 * Plain C (libm only) so it can be unit-tested outside libfprint.
 * Algorithm (see analysis/matcher2.py in the research repo, commit 10eebd9):
 *   finger mask -> local contrast normalisation -> ridge orientation -> two fine-detail residuals
 *   (pores, ridge-edge shape): r1 = n - global oriented Gabor (P 6.5), r2 = n - locally fitted
 *   oriented Gabor (P 9.5, cancels plain parallel ridges).
 *   Compare: half-resolution masked FFT search over 13 rotations -> affine ECC (Euclidean
 *   fallback) -> coarse ridge correlation gate -> score sqrt(corr(r1) * corr(r2)).
 *
 * Copyright (C) 2026
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 */

#pragma once

#include <stdint.h>

#define E0903_W 80
#define E0903_H 80
#define E0903_NPIX (E0903_W * E0903_H)
#define E0903_HALF 40     /* half-resolution side used by the alignment search */
#define E0903_FFT_N 64    /* zero-padded FFT side of the alignment search */

/* Decision threshold on the score (own genuine ~0.65-0.9, other fingers / strangers <= ~0.45). */
#define E0903_MATCH_THRESHOLD 0.55

/* Quality gate for a captured touch */
#define E0903_MIN_FG_FRACTION 0.35
#define E0903_MIN_SHARPNESS   200000.0

typedef struct
{
  float         n[E0903_NPIX];   /* normalised image */
  float         res[E0903_NPIX]; /* fine-detail residual r1 */
  float         r2[E0903_NPIX];  /* locally projected residual r2 */
  unsigned char mask[E0903_NPIX];/* finger area */
  /* spectra of the half-resolution masked n and mask (used when this is a gallery entry) */
  float         gn_re[E0903_FFT_N * E0903_FFT_N], gn_im[E0903_FFT_N * E0903_FFT_N];
  float         gm_re[E0903_FFT_N * E0903_FFT_N], gm_im[E0903_FFT_N * E0903_FFT_N];
} E0903Feat;

/* Background-subtract and pick the sharpest frame with clear finger contact.
 * frames: nframes * NPIX little-endian uint16 values (host order already). Returns frame index or -1. */
int e0903_select_frame (const uint16_t *frames,
                        int             nframes,
                        const uint16_t *background,
                        float          *out_img);

/* Quality measures of a background-subtracted image */
void e0903_quality (const float *img,
                    double      *fg_fraction,
                    double      *sharpness);

int e0903_quality_ok (const float *img);

/* Compute features of a background-subtracted image */
void e0903_feat_compute (E0903Feat   *f,
                         const float *img);

/* Score of a probe against one gallery entry / a whole gallery (max). n_out/ov_out optional. */
double e0903_compare (const E0903Feat *probe,
                      const E0903Feat *gallery,
                      double          *n_out,
                      int             *ov_out);

double e0903_score (const E0903Feat *probe,
                    const E0903Feat *gallery,
                    int              n_gallery);
