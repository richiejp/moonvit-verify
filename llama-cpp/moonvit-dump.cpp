// Standalone MoonViT tap-dump harness.
// Loads the mmproj GGUF, feeds an externally-provided normalized pixel buffer
// (HWC-interleaved f32, identical to the PyTorch reference), runs the vision
// encoder on CPU, and dumps every "tap:*" node via the MOONVIT_DUMP_DIR path in
// clip.cpp.  Usage: moonvit-dump <mmproj.gguf> <pixels.bin> <H> <W>
#include "clip.h"
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s <mmproj.gguf> <pixels.bin HWC f32> <H> <W>\n", argv[0]);
        return 1;
    }
    const char * gguf = argv[1];
    const char * pix  = argv[2];
    const int H = atoi(argv[3]);
    const int W = atoi(argv[4]);

    std::vector<float> img(size_t(H) * W * 3);
    FILE * f = fopen(pix, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", pix); return 1; }
    size_t n = fread(img.data(), sizeof(float), img.size(), f);
    fclose(f);
    if (n != img.size()) { fprintf(stderr, "pixel size mismatch: got %zu want %zu\n", n, img.size()); return 1; }

    clip_context_params cp{};
    cp.use_gpu = false;
    cp.warmup  = false;
    cp.image_min_tokens = -1;
    cp.image_max_tokens = -1;
    clip_init_result r = clip_init(gguf, cp);
    clip_ctx * ctx = r.ctx_v;
    if (!ctx) { fprintf(stderr, "clip_init failed\n"); return 1; }

    const int n_embd = clip_n_mmproj_embd(ctx);
    // upper bound on tokens for a 448x448 image: 32x32/4 = 256
    std::vector<float> vec(size_t(n_embd) * 1024, 0.0f);
    bool ok = clip_encode_float_image(ctx, 4, img.data(), H, W, vec.data());
    fprintf(stderr, "encode %s (n_embd=%d)\n", ok ? "OK" : "FAIL", n_embd);
    clip_free(ctx);
    return ok ? 0 : 1;
}
