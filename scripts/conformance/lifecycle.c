/* Build as both ISO C and C++ against the installed-style public header. */
#include "onnx_genai.h"
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct Counts {
    size_t calls, drops;
} Counts;

static uint32_t sample(void *data, const float *scores, size_t n,
                       const uint32_t *tokens, size_t len, size_t step) {
    Counts *counts = (Counts *)data;
    assert(!counts->drops && scores && n && (!len || tokens));
    assert(step == counts->calls && len == step);
    counts->calls++;
    uint32_t best = 0;
    for (size_t i = 1; i < n; i++)
        if (scores[i] > scores[best]) best = (uint32_t)i;
    return best;
}

static void release(void *data) {
    Counts *counts = (Counts *)data;
    assert(!counts->drops);
    counts->drops++;
}

static OgeSampler *make_sampler(Counts *counts) {
    OgeSamplerVTable table = {counts, sample, "lifecycle", release};
    OgeSampler *result = oge_sampler_new(table);
    assert(result);
    return result;
}

static void *drop_unused(void *sampler) {
    oge_sampler_free((OgeSampler *)sampler);
    return NULL;
}

int main(int argc, char **argv) {
    assert(argc == 2);
    for (int i = 0; i < 4; i++) {
        Counts unused = {0, 0}, rejected = {0, 0}, accepted = {0, 0};
        pthread_t thread;
        assert(!pthread_create(&thread, NULL, drop_unused, make_sampler(&unused)));
        assert(!pthread_join(thread, NULL));
        assert(!unused.calls && unused.drops == 1);
        assert(!oge_engine_load(NULL) && oge_last_error());
        OgeEngine *engine = oge_engine_load(argv[1]);
        if (!engine) {
            fprintf(stderr, "load failed: %s\n", oge_last_error());
            return EXIT_FAILURE;
        }
        assert(!oge_engine_generate_with_sampler(engine, NULL, 2, make_sampler(&rejected)));
        assert(oge_last_error() && !rejected.calls && rejected.drops == 1);
        char *text = oge_engine_generate_with_sampler(engine, "a", 2, make_sampler(&accepted));
        if (!text) {
            /* Native single-session explicitly rejects custom sampling. */
            assert(oge_last_error() && strstr(oge_last_error(), "custom samplers are not supported"));
            assert(!accepted.calls && accepted.drops == 1);
            text = oge_engine_generate(engine, "a", 2);
        } else {
            assert(accepted.calls && accepted.drops == 1);
        }
        if (!text) {
            fprintf(stderr, "generation failed: %s\n", oge_last_error());
            return EXIT_FAILURE;
        }
        oge_engine_free(engine);
        oge_string_free(text);
    }
    return EXIT_SUCCESS;
}
