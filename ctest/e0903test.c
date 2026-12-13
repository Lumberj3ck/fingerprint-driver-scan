/* Standalone test for the elan0903 matcher: score recorded touches against an exported template.
 * Usage: e0903test template.f32 touch_dir [touch_dir ...]
 *   template.f32: K * 80*80 float32 background-subtracted images
 *   touch_dir: dataset/<label>/<session>/touchNN (frameNN.raw files, ../background.raw)
 * Output per touch: <dir> <quality_ok> <score> <ms> */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "e0903-match.h"

static int load(const char *path, void *buf, size_t n)
{
  FILE *f = fopen(path, "rb");
  size_t r;
  if (!f) return 0;
  r = fread(buf, 1, n, f);
  fclose(f);
  return r == n;
}

int main(int argc, char **argv)
{
  FILE *tf;
  long sz;
  int k;
  float *timg;
  E0903Feat *gal;

  if (argc < 3) { fprintf(stderr, "usage: %s template.f32 touch_dir...\n", argv[0]); return 2; }
  tf = fopen(argv[1], "rb");
  if (!tf) { perror(argv[1]); return 1; }
  fseek(tf, 0, SEEK_END); sz = ftell(tf); fseek(tf, 0, SEEK_SET);
  k = (int)(sz / (E0903_NPIX * sizeof(float)));
  timg = malloc(sz);
  if (fread(timg, 1, sz, tf) != (size_t)sz) return 1;
  fclose(tf);
  gal = malloc(sizeof(E0903Feat) * k);
  for (int i = 0; i < k; i++) e0903_feat_compute(&gal[i], timg + i * E0903_NPIX);

  for (int a = 2; a < argc; a++) {
    char path[4096];
    uint16_t bg[E0903_NPIX], *frames = malloc(sizeof(uint16_t) * E0903_NPIX * 64);
    float img[E0903_NPIX];
    int nf = 0;
    struct timespec t0, t1;
    snprintf(path, sizeof path, "%s/../background.raw", argv[a]);
    if (!load(path, bg, sizeof bg)) { printf("%s ERR-bg\n", argv[a]); continue; }
    for (; nf < 64; nf++) {
      snprintf(path, sizeof path, "%s/frame%02d.raw", argv[a], nf);
      if (!load(path, frames + nf * E0903_NPIX, sizeof(uint16_t) * E0903_NPIX)) break;
    }
    if (e0903_select_frame(frames, nf, bg, img) < 0) { printf("%s -1 0.0000 0\n", argv[a]); free(frames); continue; }
    if (!e0903_quality_ok(img)) { printf("%s 0 0.0000 0\n", argv[a]); free(frames); continue; }
    clock_gettime(CLOCK_MONOTONIC, &t0);
    E0903Feat *p = malloc(sizeof(E0903Feat));
    e0903_feat_compute(p, img);
    double s = e0903_score(p, gal, k);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("%s 1 %.4f %.0f\n", argv[a], s, (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6);
    free(p); free(frames);
  }
  return 0;
}
