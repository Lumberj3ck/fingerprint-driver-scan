/*
 * Host-side matcher for the ELAN 04f3:0903 80x80 press sensor.
 *
 * Plain C (libm only) so it can be unit-tested outside libfprint.
 * Algorithm (see analysis/matcher2.py in the research repo):
 *   finger mask -> local contrast normalisation -> ridge orientation -> oriented Gabor
 *   "ridge pattern" -> residual = fine detail (pores, ridge-edge shape).
 *   Compare: rotation search + phase correlation -> affine ECC refinement ->
 *   coarse correlation gate -> fine-detail correlation = score.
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

/* Decision threshold on the fine-detail correlation (genuine ~0.6-0.85, others <= ~0.5). */
#define E0903_MATCH_THRESHOLD 0.55

/* Quality gate for a captured touch */
#define E0903_MIN_FG_FRACTION 0.35
#define E0903_MIN_SHARPNESS   200000.0

typedef struct
{
  float         n[E0903_NPIX];   /* normalised image */
  float         res[E0903_NPIX]; /* fine-detail residual */
  unsigned char mask[E0903_NPIX];/* finger area */
  double        spec_re[E0903_NPIX]; /* FFT of Hanning-windowed n (used when this is a gallery entry) */
  double        spec_im[E0903_NPIX];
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
