/* Minimal C99 bridge over omnivoice.h so Python ctypes stays ABI-safe. */

#include "omnivoice.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

void *tyrone_init(const char *model_path, const char *codec_path, char *err_buf, int err_len) {
    struct ov_init_params p;
    ov_init_default_params(&p);
    p.model_path = model_path;
    p.codec_path = codec_path;
    p.use_fa = false;
    p.clamp_fp16 = false;
    p.device = "CPU";

    struct ov_context *ctx = ov_init(&p);
    if (!ctx && err_buf && err_len > 0) {
        const char *msg = ov_last_error();
        snprintf(err_buf, (size_t)err_len, "%s", msg ? msg : "ov_init failed");
    }
    return ctx;
}

int tyrone_speak(
    void *ctx_ptr,
    const char *text,
    const char *lang,
    const char *instruct,
    int steps,
    uint64_t seed,
    int16_t **out_pcm,
    int *out_samples,
    int *out_rate,
    char *err_buf,
    int err_len
) {
    if (!ctx_ptr || !text || !out_pcm || !out_samples || !out_rate) {
        return -1;
    }
    struct ov_context *ctx = (struct ov_context *)ctx_ptr;
    struct ov_tts_params p;
    ov_tts_default_params(&p);
    p.text = text;
    p.lang = (lang && lang[0]) ? lang : "th";
    p.instruct = (instruct && instruct[0]) ? instruct : "male, middle-aged, low pitch";
    p.mg_num_step = steps > 0 ? steps : 8;
    p.mg_seed = seed;
    p.postproc = true;

    struct ov_audio audio = {0};
    enum ov_status rc = ov_synthesize(ctx, &p, &audio);
    if (rc != OV_STATUS_OK || !audio.samples || audio.n_samples <= 0) {
        if (err_buf && err_len > 0) {
            const char *msg = ov_last_error();
            snprintf(err_buf, (size_t)err_len, "%s", msg ? msg : "ov_synthesize failed");
        }
        ov_audio_free(&audio);
        return rc == OV_STATUS_OK ? -3 : (int)rc;
    }

    int16_t *pcm = (int16_t *)malloc((size_t)audio.n_samples * sizeof(int16_t));
    if (!pcm) {
        ov_audio_free(&audio);
        return -4;
    }
    for (int i = 0; i < audio.n_samples; i++) {
        float s = audio.samples[i];
        if (s > 1.0f) s = 1.0f;
        if (s < -1.0f) s = -1.0f;
        pcm[i] = (int16_t)lrintf(s * 32767.0f);
    }

    *out_pcm = pcm;
    *out_samples = audio.n_samples;
    *out_rate = audio.sample_rate > 0 ? audio.sample_rate : 24000;
    ov_audio_free(&audio);
    return 0;
}

void tyrone_free_pcm(int16_t *pcm) {
    free(pcm);
}

void tyrone_free(void *ctx) {
    if (ctx) {
        ov_free((struct ov_context *)ctx);
    }
}
