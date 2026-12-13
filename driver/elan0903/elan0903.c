/*
 * ELAN 04f3:0903 press sensor driver with host-side matching.
 *
 * The sensor is a small (80x80 px, ~500 dpi, ~4x4 mm) capacitive press sensor. The generic
 * image-device path (NBIS minutiae + bozorth3) cannot match such small partial prints, so this
 * driver is a full FpDevice that does its own enroll/verify/identify using e0903-match.c.
 *
 * USB protocol (observed from the vendor's Windows driver 3.5.11001.11201 behaviour):
 *   EP 0x01 OUT commands, EP 0x83 IN short replies, EP 0x82 IN image data.
 *   init:   00 0b | 40 21 08 (1) | 40 21 09 (1) | 40 21 0a (1) x2 | 40 19 (2, fw) | 40 2a (2) |
 *           40 1c (1) | 40 46 (1) | 40 47 (1) | 00 09 (12800, background) | 40 24 (2)
 *   touch:  40 31 (arm) | 40 3f -> 0x55 when a finger touches | 00 09 x N (frames) | 00 0b (stop)
 *   frame:  80x80 uint16 little endian
 *
 * Copyright (C) 2026
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 */

#define FP_COMPONENT "elan0903"

#include <math.h>

#include "drivers_api.h"
#include "e0903-match.h"

#define EP_CMD_OUT   (0x01 | FPI_USB_ENDPOINT_OUT)
#define EP_IMG_IN    (0x02 | FPI_USB_ENDPOINT_IN)
#define EP_REPLY_IN  (0x03 | FPI_USB_ENDPOINT_IN)

#define FRAME_BYTES       (E0903_NPIX * 2)
#define FRAMES_PER_TOUCH  20
#define ENROLL_STAGES     12
#define CMD_TIMEOUT       1000
#define FRAME_TIMEOUT     2000
#define LIFT_POLL_MS      50
#define LIFT_MAX_POLLS    200      /* ~10 s, then carry on anyway */
#define DUPLICATE_OVERLAP (0.85 * E0903_NPIX)
#define TEMPLATE_VERSION  1

struct _FpiDeviceElan0903
{
  FpDevice   parent;

  FpiSsm    *task_ssm;
  guint16   *background;   /* heap buffers: GObject instances must stay below 64 KiB */
  guint16   *frames;       /* FRAMES_PER_TOUCH frames of the current touch */
  guint16   *lift_frame;
  int        frame_idx;
  int        lift_polls;
  double     lift_threshold;
  guint16    fw_version;

  /* command runner */
  int        cmd_idx;

  /* enrollment */
  GPtrArray *enroll_imgs;    /* float[NPIX] each */
  GPtrArray *enroll_feats;   /* E0903Feat each */
};

G_DECLARE_FINAL_TYPE (FpiDeviceElan0903, fpi_device_elan0903, FPI, DEVICE_ELAN0903, FpDevice);
G_DEFINE_TYPE (FpiDeviceElan0903, fpi_device_elan0903, FP_TYPE_DEVICE);

static const FpIdEntry id_table[] = {
  { .vid = 0x04f3, .pid = 0x0903, },
  { .vid = 0,      .pid = 0, },
};

/* ------------------------------------------------------------------ init command list */

typedef struct
{
  guint8 cmd[3];
  guint8 cmd_len;
  guint8 reply_len;   /* bytes from EP 0x83 */
  guint8 frame_dest;  /* 0 none, 1 background, 2 noise frame (12800 bytes from EP 0x82) */
} InitCmd;

static const InitCmd init_cmds[] = {
  { { 0x00, 0x0b }, 2, 0, 0 },
  { { 0x40, 0x21, 0x08 }, 3, 1, 0 },
  { { 0x40, 0x21, 0x09 }, 3, 1, 0 },
  { { 0x40, 0x21, 0x0a }, 3, 1, 0 },
  { { 0x40, 0x21, 0x0a }, 3, 1, 0 },
  { { 0x40, 0x19 }, 2, 2, 0 },        /* firmware version */
  { { 0x40, 0x2a }, 2, 2, 0 },
  { { 0x40, 0x1c }, 2, 1, 0 },
  { { 0x40, 0x46 }, 2, 1, 0 },
  { { 0x40, 0x47 }, 2, 1, 0 },
  { { 0x00, 0x09 }, 2, 0, 1 },        /* background (no finger) frame */
  { { 0x40, 0x24 }, 2, 2, 0 },
  { { 0x00, 0x09 }, 2, 0, 2 },        /* second empty frame: noise level for lift detection */
  { { 0x00, 0x0b }, 2, 0, 0 },
};

/* ------------------------------------------------------------------ helpers */

static void
send_cmd (FpiSsm *ssm, FpDevice *dev, const guint8 *cmd, gsize len)
{
  FpiUsbTransfer *t = fpi_usb_transfer_new (dev);

  fpi_usb_transfer_fill_bulk (t, EP_CMD_OUT, len);
  memcpy (t->buffer, cmd, len);
  t->ssm = ssm;
  t->short_is_error = TRUE;
  fpi_usb_transfer_submit (t, CMD_TIMEOUT, NULL, fpi_ssm_usb_transfer_cb, NULL);
}

static void
recv_bulk (FpiSsm *ssm, FpDevice *dev, guint8 ep, gsize len, guint timeout,
           GCancellable *cancellable, FpiUsbTransferCallback cb, gpointer user_data)
{
  FpiUsbTransfer *t = fpi_usb_transfer_new (dev);

  fpi_usb_transfer_fill_bulk (t, ep, len);
  t->ssm = ssm;
  t->short_is_error = TRUE;
  fpi_usb_transfer_submit (t, timeout, cancellable, cb, user_data);
}

static double
frame_contact (const guint16 *frame, const guint16 *bg)
{
  double s = 0;

  for (int i = 0; i < E0903_NPIX; i++)
    s += fabs ((double) frame[i] - (double) bg[i]);
  return s / E0903_NPIX;
}

static void
le16_to_host (guint16 *dst, const guint8 *src, int n)
{
  for (int i = 0; i < n; i++)
    dst[i] = GUINT16_FROM_LE (((const guint16 *) src)[i]);
}

/* ------------------------------------------------------------------ template (de)serialisation */

static GVariant *
images_to_variant (float * const *imgs, guint n)
{
  g_autofree gint16 *buf = g_new (gint16, (gsize) n * E0903_NPIX);
  GVariant *data;

  for (guint k = 0; k < n; k++)
    for (int i = 0; i < E0903_NPIX; i++)
      {
        float v = roundf (imgs[k][i]);
        v = CLAMP (v, -32768.0f, 32767.0f);
        buf[k * E0903_NPIX + i] = GINT16_TO_LE ((gint16) v);
      }
  data = g_variant_new_fixed_array (G_VARIANT_TYPE_BYTE, buf, (gsize) n * E0903_NPIX * 2, 1);
  return g_variant_new ("(uqq@ay)", TEMPLATE_VERSION, E0903_W, E0903_H, data);
}

static void
print_set_images (FpPrint *print, float * const *imgs, guint n)
{
  fpi_print_set_type (print, FPI_PRINT_RAW);
  fpi_print_set_device_stored (print, FALSE);
  g_object_set (print, "fpi-data", images_to_variant (imgs, n), NULL);
}

/* Returns newly allocated gallery features, or NULL if the print is not ours / corrupt */
static E0903Feat *
print_get_feats (FpPrint *print, guint *n_out)
{
  g_autoptr(GVariant) data = NULL;
  g_autoptr(GVariant) arr = NULL;
  const gint16 *raw;
  gsize len;
  guint32 version;
  guint16 w, h;
  guint n;
  E0903Feat *feats;
  float img[E0903_NPIX];

  g_object_get (print, "fpi-data", &data, NULL);
  if (!data || !g_variant_check_format_string (data, "(uqq@ay)", FALSE))
    return NULL;
  g_variant_get (data, "(uqq@ay)", &version, &w, &h, &arr);
  if (version != TEMPLATE_VERSION || w != E0903_W || h != E0903_H)
    return NULL;
  raw = g_variant_get_fixed_array (arr, &len, 1);
  if (len == 0 || len % FRAME_BYTES != 0)
    return NULL;
  n = len / FRAME_BYTES;
  feats = g_new (E0903Feat, n);
  for (guint k = 0; k < n; k++)
    {
      for (int i = 0; i < E0903_NPIX; i++)
        img[i] = (float) GINT16_FROM_LE (raw[k * E0903_NPIX + i]);
      e0903_feat_compute (&feats[k], img);
    }
  *n_out = n;
  return feats;
}

/* ------------------------------------------------------------------ open: init sequence */

enum {
  INIT_SEND,
  INIT_RECV,
  INIT_NEXT,
  INIT_NUM_STATES,
};

static void
init_frame_cb (FpiUsbTransfer *t, FpDevice *dev, gpointer user_data, GError *error)
{
  FpiDeviceElan0903 *self = FPI_DEVICE_ELAN0903 (dev);
  const InitCmd *c = &init_cmds[self->cmd_idx];

  if (error)
    {
      fpi_ssm_mark_failed (t->ssm, error);
      return;
    }
  if (c->frame_dest == 1)
    {
      le16_to_host (self->background, t->buffer, E0903_NPIX);
    }
  else
    {
      guint16 noise[E0903_NPIX];
      le16_to_host (noise, t->buffer, E0903_NPIX);
      self->lift_threshold = MAX (40.0, 4.0 * frame_contact (noise, self->background));
    }
  fpi_ssm_next_state (t->ssm);
}

static void
init_reply_cb (FpiUsbTransfer *t, FpDevice *dev, gpointer user_data, GError *error)
{
  FpiDeviceElan0903 *self = FPI_DEVICE_ELAN0903 (dev);
  const InitCmd *c = &init_cmds[self->cmd_idx];

  if (error)
    {
      fpi_ssm_mark_failed (t->ssm, error);
      return;
    }
  if (c->cmd[1] == 0x19 && t->actual_length == 2)
    {
      self->fw_version = (t->buffer[0] << 8) | t->buffer[1];
      fp_dbg ("firmware version 0x%04x", self->fw_version);
    }
  fpi_ssm_next_state (t->ssm);
}

static void
init_run_state (FpiSsm *ssm, FpDevice *dev)
{
  FpiDeviceElan0903 *self = FPI_DEVICE_ELAN0903 (dev);
  const InitCmd *c = &init_cmds[self->cmd_idx];

  switch (fpi_ssm_get_cur_state (ssm))
    {
    case INIT_SEND:
      send_cmd (ssm, dev, c->cmd, c->cmd_len);
      break;

    case INIT_RECV:
      if (c->reply_len)
        recv_bulk (ssm, dev, EP_REPLY_IN, c->reply_len, CMD_TIMEOUT, NULL, init_reply_cb, NULL);
      else if (c->frame_dest)
        recv_bulk (ssm, dev, EP_IMG_IN, FRAME_BYTES, FRAME_TIMEOUT, NULL, init_frame_cb, NULL);
      else
        fpi_ssm_next_state (ssm);
      break;

    case INIT_NEXT:
      self->cmd_idx++;
      if (self->cmd_idx < (int) G_N_ELEMENTS (init_cmds))
        fpi_ssm_jump_to_state (ssm, INIT_SEND);
      else
        fpi_ssm_mark_completed (ssm);
      break;
    }
}

static void
open_done (FpiSsm *ssm, FpDevice *dev, GError *error)
{
  FpiDeviceElan0903 *self = FPI_DEVICE_ELAN0903 (dev);

  self->task_ssm = NULL;
  if (error)
    g_usb_device_release_interface (fpi_device_get_usb_device (dev), 0, 0, NULL);
  else
    fp_dbg ("ready, fw 0x%04x, lift threshold %.0f", self->fw_version, self->lift_threshold);
  fpi_device_open_complete (dev, error);
}

static void
elan0903_open (FpDevice *dev)
{
  FpiDeviceElan0903 *self = FPI_DEVICE_ELAN0903 (dev);
  GError *error = NULL;

  if (!g_usb_device_claim_interface (fpi_device_get_usb_device (dev), 0, 0, &error))
    {
      fpi_device_open_complete (dev, error);
      return;
    }
  self->cmd_idx = 0;
  self->task_ssm = fpi_ssm_new (dev, init_run_state, INIT_NUM_STATES);
  fpi_ssm_start (self->task_ssm, open_done);
}

/* ------------------------------------------------------------------ close */

static void
close_cmd_cb (FpiUsbTransfer *t, FpDevice *dev, gpointer user_data, GError *error)
{
  GError *rel_error = NULL;

  /* ignore errors of the stop command, the device may already be gone */
  g_clear_error (&error);
  g_usb_device_release_interface (fpi_device_get_usb_device (dev), 0, 0, &rel_error);
  fpi_device_close_complete (dev, rel_error);
}

static void
elan0903_close (FpDevice *dev)
{
  FpiUsbTransfer *t = fpi_usb_transfer_new (dev);

  fpi_usb_transfer_fill_bulk (t, EP_CMD_OUT, 2);
  t->buffer[0] = 0x00;
  t->buffer[1] = 0x0b;
  fpi_usb_transfer_submit (t, CMD_TIMEOUT, NULL, close_cmd_cb, NULL);
}

/* ------------------------------------------------------------------ touch capture sub-machine */

enum {
  CAP_STOP_PREV,
  CAP_ARM,
  CAP_WAIT_SEND,
  CAP_WAIT_RECV,
  CAP_FRAME_SEND,
  CAP_FRAME_RECV,
  CAP_STOP,
  CAP_NUM_STATES,
};

static void
cap_wait_cb (FpiUsbTransfer *t, FpDevice *dev, gpointer user_data, GError *error)
{
  if (error)
    {
      fpi_ssm_mark_failed (t->ssm, error);
      return;
    }
  if (t->buffer[0] != 0x55)
    {
      fp_dbg ("unexpected finger-wait reply 0x%02x, re-arming", t->buffer[0]);
      fpi_ssm_jump_to_state (t->ssm, CAP_ARM);
      return;
    }
  fpi_device_report_finger_status_changes (dev, FP_FINGER_STATUS_PRESENT, FP_FINGER_STATUS_NONE);
  fpi_ssm_next_state (t->ssm);
}

static void
cap_frame_cb (FpiUsbTransfer *t, FpDevice *dev, gpointer user_data, GError *error)
{
  FpiDeviceElan0903 *self = FPI_DEVICE_ELAN0903 (dev);

  if (error)
    {
      fpi_ssm_mark_failed (t->ssm, error);
      return;
    }
  le16_to_host (&self->frames[self->frame_idx * E0903_NPIX], t->buffer, E0903_NPIX);
  self->frame_idx++;
  if (self->frame_idx < FRAMES_PER_TOUCH)
    fpi_ssm_jump_to_state (t->ssm, CAP_FRAME_SEND);
  else
    fpi_ssm_next_state (t->ssm);
}

static void
cap_run_state (FpiSsm *ssm, FpDevice *dev)
{
  FpiDeviceElan0903 *self = FPI_DEVICE_ELAN0903 (dev);
  static const guint8 stop[] = { 0x00, 0x0b }, arm[] = { 0x40, 0x31 }, wait[] = { 0x40, 0x3f },
                      frame[] = { 0x00, 0x09 };

  switch (fpi_ssm_get_cur_state (ssm))
    {
    case CAP_STOP_PREV:
    case CAP_STOP:
      send_cmd (ssm, dev, stop, sizeof stop);
      break;

    case CAP_ARM:
      send_cmd (ssm, dev, arm, sizeof arm);
      break;

    case CAP_WAIT_SEND:
      fpi_device_report_finger_status_changes (dev, FP_FINGER_STATUS_NEEDED, FP_FINGER_STATUS_NONE);
      send_cmd (ssm, dev, wait, sizeof wait);
      break;

    case CAP_WAIT_RECV:
      recv_bulk (ssm, dev, EP_REPLY_IN, 1, 0, fpi_device_get_cancellable (dev), cap_wait_cb, NULL);
      break;

    case CAP_FRAME_SEND:
      if (fpi_ssm_get_cur_state (ssm) == CAP_FRAME_SEND && self->frame_idx == 0)
        fpi_device_report_finger_status_changes (dev, FP_FINGER_STATUS_NONE, FP_FINGER_STATUS_NEEDED);
      send_cmd (ssm, dev, frame, sizeof frame);
      break;

    case CAP_FRAME_RECV:
      recv_bulk (ssm, dev, EP_IMG_IN, FRAME_BYTES, FRAME_TIMEOUT, NULL, cap_frame_cb, NULL);
      break;
    }
}

/* ------------------------------------------------------------------ wait-for-lift sub-machine */

enum {
  LIFT_SEND,
  LIFT_RECV,
  LIFT_STOP,
  LIFT_NUM_STATES,
};

static void
lift_frame_cb (FpiUsbTransfer *t, FpDevice *dev, gpointer user_data, GError *error)
{
  FpiDeviceElan0903 *self = FPI_DEVICE_ELAN0903 (dev);
  double c;

  if (error)
    {
      fpi_ssm_mark_failed (t->ssm, error);
      return;
    }
  le16_to_host (self->lift_frame, t->buffer, E0903_NPIX);
  c = frame_contact (self->lift_frame, self->background);
  if (c >= self->lift_threshold && ++self->lift_polls < LIFT_MAX_POLLS)
    {
      fpi_ssm_jump_to_state_delayed (t->ssm, LIFT_SEND, LIFT_POLL_MS);
      return;
    }
  fpi_device_report_finger_status_changes (dev, FP_FINGER_STATUS_NONE, FP_FINGER_STATUS_PRESENT);
  fpi_ssm_next_state (t->ssm);
}

static void
lift_run_state (FpiSsm *ssm, FpDevice *dev)
{
  static const guint8 frame[] = { 0x00, 0x09 }, stop[] = { 0x00, 0x0b };

  switch (fpi_ssm_get_cur_state (ssm))
    {
    case LIFT_SEND:
      send_cmd (ssm, dev, frame, sizeof frame);
      break;

    case LIFT_RECV:
      recv_bulk (ssm, dev, EP_IMG_IN, FRAME_BYTES, FRAME_TIMEOUT, NULL, lift_frame_cb, NULL);
      break;

    case LIFT_STOP:
      send_cmd (ssm, dev, stop, sizeof stop);
      break;
    }
}

static void
start_capture (FpiSsm *parent, FpDevice *dev)
{
  FpiDeviceElan0903 *self = FPI_DEVICE_ELAN0903 (dev);

  self->frame_idx = 0;
  fpi_ssm_start_subsm (parent, fpi_ssm_new (dev, cap_run_state, CAP_NUM_STATES));
}

static void
start_lift (FpiSsm *parent, FpDevice *dev)
{
  FpiDeviceElan0903 *self = FPI_DEVICE_ELAN0903 (dev);

  self->lift_polls = 0;
  fpi_ssm_start_subsm (parent, fpi_ssm_new (dev, lift_run_state, LIFT_NUM_STATES));
}

/* Pick the best frame of the last touch and check quality. Returns a retry error or NULL. */
static GError *
process_touch (FpiDeviceElan0903 *self, float *img)
{
  double fg, sharp;

  if (e0903_select_frame (self->frames, FRAMES_PER_TOUCH, self->background, img) < 0)
    return fpi_device_retry_new (FP_DEVICE_RETRY_REMOVE_FINGER);
  e0903_quality (img, &fg, &sharp);
  fp_dbg ("touch quality: finger area %.2f, sharpness %.0f", fg, sharp);
  if (fg < E0903_MIN_FG_FRACTION)
    return fpi_device_retry_new (FP_DEVICE_RETRY_CENTER_FINGER);
  if (sharp < E0903_MIN_SHARPNESS)
    return fpi_device_retry_new (FP_DEVICE_RETRY_GENERAL);
  return NULL;
}

/* ------------------------------------------------------------------ enroll */

enum {
  ENROLL_CAPTURE,
  ENROLL_PROCESS,
  ENROLL_LIFT,
  ENROLL_LOOP,
  ENROLL_NUM_STATES,
};

static void
enroll_run_state (FpiSsm *ssm, FpDevice *dev)
{
  FpiDeviceElan0903 *self = FPI_DEVICE_ELAN0903 (dev);

  switch (fpi_ssm_get_cur_state (ssm))
    {
    case ENROLL_CAPTURE:
      start_capture (ssm, dev);
      break;

    case ENROLL_PROCESS:
      {
        g_autofree float *img = g_new (float, E0903_NPIX);
        GError *retry = process_touch (self, img);
        E0903Feat *feat;

        if (retry)
          {
            fpi_device_enroll_progress (dev, self->enroll_imgs->len, NULL, retry);
            fpi_ssm_next_state (ssm);
            return;
          }
        feat = g_new (E0903Feat, 1);
        e0903_feat_compute (feat, img);
        /* touches of (almost) the same spot add nothing: ask for another part of the finger */
        for (guint i = 0; i < self->enroll_feats->len; i++)
          {
            int ov = 0;
            double f = e0903_compare (feat, g_ptr_array_index (self->enroll_feats, i), NULL, &ov);
            if (f >= E0903_MATCH_THRESHOLD && ov >= DUPLICATE_OVERLAP)
              {
                fp_dbg ("enroll touch duplicates stage %u (f %.2f, overlap %d)", i, f, ov);
                g_free (feat);
                fpi_device_enroll_progress (dev, self->enroll_imgs->len, NULL,
                                            fpi_device_retry_new (FP_DEVICE_RETRY_CENTER_FINGER));
                fpi_ssm_next_state (ssm);
                return;
              }
          }
        g_ptr_array_add (self->enroll_imgs, g_steal_pointer (&img));
        g_ptr_array_add (self->enroll_feats, feat);
        fpi_device_enroll_progress (dev, self->enroll_imgs->len, NULL, NULL);
        if (self->enroll_imgs->len >= ENROLL_STAGES)
          {
            FpPrint *print = NULL;

            fpi_device_get_enroll_data (dev, &print);
            print_set_images (print, (float * const *) self->enroll_imgs->pdata, self->enroll_imgs->len);
            fpi_ssm_mark_completed (ssm);
            return;
          }
        fpi_ssm_next_state (ssm);
      }
      break;

    case ENROLL_LIFT:
      start_lift (ssm, dev);          /* parent advances to ENROLL_LOOP when the finger is gone */
      break;

    case ENROLL_LOOP:
      fpi_ssm_jump_to_state (ssm, ENROLL_CAPTURE);
      break;
    }
}

static void
enroll_done (FpiSsm *ssm, FpDevice *dev, GError *error)
{
  FpiDeviceElan0903 *self = FPI_DEVICE_ELAN0903 (dev);
  FpPrint *print = NULL;

  self->task_ssm = NULL;
  g_clear_pointer (&self->enroll_imgs, g_ptr_array_unref);
  g_clear_pointer (&self->enroll_feats, g_ptr_array_unref);
  if (error)
    {
      fpi_device_enroll_complete (dev, NULL, error);
      return;
    }
  fpi_device_get_enroll_data (dev, &print);
  fpi_device_enroll_complete (dev, g_object_ref (print), NULL);
}

static void
elan0903_enroll (FpDevice *dev)
{
  FpiDeviceElan0903 *self = FPI_DEVICE_ELAN0903 (dev);

  self->enroll_imgs = g_ptr_array_new_with_free_func (g_free);
  self->enroll_feats = g_ptr_array_new_with_free_func (g_free);
  self->task_ssm = fpi_ssm_new (dev, enroll_run_state, ENROLL_NUM_STATES);
  fpi_ssm_start (self->task_ssm, enroll_done);
}

/* ------------------------------------------------------------------ verify / identify */

enum {
  MATCH_CAPTURE,
  MATCH_PROCESS,
  MATCH_NUM_STATES,
};

static FpPrint *
scanned_print (FpDevice *dev, float *img)
{
  FpPrint *p = fp_print_new (dev);

  print_set_images (p, &img, 1);
  return p;
}

static double
score_print (FpPrint *print, const E0903Feat *probe)
{
  guint n = 0;
  g_autofree E0903Feat *gal = print_get_feats (print, &n);

  if (!gal)
    {
      fp_warn ("ignoring a print with unknown or corrupt data");
      return 0.0;
    }
  return e0903_score (probe, gal, n);
}

static void
match_run_state (FpiSsm *ssm, FpDevice *dev)
{
  FpiDeviceElan0903 *self = FPI_DEVICE_ELAN0903 (dev);

  switch (fpi_ssm_get_cur_state (ssm))
    {
    case MATCH_CAPTURE:
      start_capture (ssm, dev);
      break;

    case MATCH_PROCESS:
      {
        float img[E0903_NPIX];
        g_autofree E0903Feat *probe = NULL;
        GError *retry = process_touch (self, img);
        gboolean verify = fpi_device_get_current_action (dev) == FPI_DEVICE_ACTION_VERIFY;

        if (retry)
          {
            if (verify)
              fpi_device_verify_report (dev, FPI_MATCH_ERROR, NULL, retry);
            else
              fpi_device_identify_report (dev, NULL, NULL, retry);
            fpi_ssm_mark_completed (ssm);
            return;
          }
        probe = g_new (E0903Feat, 1);
        e0903_feat_compute (probe, img);

        if (verify)
          {
            FpPrint *enrolled = NULL;
            double s;

            fpi_device_get_verify_data (dev, &enrolled);
            s = score_print (enrolled, probe);
            fp_dbg ("verify score %.3f (threshold %.2f)", s, E0903_MATCH_THRESHOLD);
            /* libfprint expects the reported print to equal the enrolled one on success (host
             * matching has no device-side id), so report the template itself; libfprint sinks a ref. */
            if (s >= E0903_MATCH_THRESHOLD)
              fpi_device_verify_report (dev, FPI_MATCH_SUCCESS, enrolled, NULL);
            else
              fpi_device_verify_report (dev, FPI_MATCH_FAIL, scanned_print (dev, img), NULL);
          }
        else
          {
            GPtrArray *prints = NULL;
            FpPrint *best = NULL;
            double best_s = 0;

            fpi_device_get_identify_data (dev, &prints);
            for (guint i = 0; i < prints->len; i++)
              {
                FpPrint *p = g_ptr_array_index (prints, i);
                double s = score_print (p, probe);
                fp_dbg ("identify: print %u score %.3f", i, s);
                if (s >= E0903_MATCH_THRESHOLD && s > best_s)
                  {
                    best_s = s;
                    best = p;
                  }
              }
            fpi_device_identify_report (dev, best, best ? best : scanned_print (dev, img), NULL);
          }
        fpi_ssm_mark_completed (ssm);
      }
      break;
    }
}

static void
match_done (FpiSsm *ssm, FpDevice *dev, GError *error)
{
  FpiDeviceElan0903 *self = FPI_DEVICE_ELAN0903 (dev);

  self->task_ssm = NULL;
  if (fpi_device_get_current_action (dev) == FPI_DEVICE_ACTION_VERIFY)
    fpi_device_verify_complete (dev, error);
  else
    fpi_device_identify_complete (dev, error);
}

static void
elan0903_match (FpDevice *dev)
{
  FpiDeviceElan0903 *self = FPI_DEVICE_ELAN0903 (dev);

  self->task_ssm = fpi_ssm_new (dev, match_run_state, MATCH_NUM_STATES);
  fpi_ssm_start (self->task_ssm, match_done);
}

/* ------------------------------------------------------------------ GObject */

static void
fpi_device_elan0903_init (FpiDeviceElan0903 *self)
{
  self->background = g_new0 (guint16, E0903_NPIX);
  self->frames = g_new0 (guint16, FRAMES_PER_TOUCH * E0903_NPIX);
  self->lift_frame = g_new0 (guint16, E0903_NPIX);
}

static void
fpi_device_elan0903_finalize (GObject *object)
{
  FpiDeviceElan0903 *self = FPI_DEVICE_ELAN0903 (object);

  g_free (self->background);
  g_free (self->frames);
  g_free (self->lift_frame);
  g_clear_pointer (&self->enroll_imgs, g_ptr_array_unref);
  g_clear_pointer (&self->enroll_feats, g_ptr_array_unref);
  G_OBJECT_CLASS (fpi_device_elan0903_parent_class)->finalize (object);
}

static void
fpi_device_elan0903_class_init (FpiDeviceElan0903Class *klass)
{
  FpDeviceClass *dev_class = FP_DEVICE_CLASS (klass);
  GObjectClass *object_class = G_OBJECT_CLASS (klass);

  object_class->finalize = fpi_device_elan0903_finalize;
  dev_class->id = FP_COMPONENT;
  dev_class->full_name = "ELAN 04f3:0903 press sensor (host matching)";
  dev_class->type = FP_DEVICE_TYPE_USB;
  dev_class->scan_type = FP_SCAN_TYPE_PRESS;
  dev_class->id_table = id_table;
  dev_class->nr_enroll_stages = ENROLL_STAGES;
  dev_class->temp_hot_seconds = -1;

  dev_class->open = elan0903_open;
  dev_class->close = elan0903_close;
  dev_class->enroll = elan0903_enroll;
  dev_class->verify = elan0903_match;
  dev_class->identify = elan0903_match;

  fpi_device_class_auto_initialize_features (dev_class);
}
