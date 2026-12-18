#include <dlfcn.h>
#include <emscripten.h>
#include <stdint.h>

static void loaded(void* opaque, void* library) {
  const int request = (int)(intptr_t)opaque;
  EM_ASM({ Module.nxrtDriftLibraryLoaded($0, $1, null); }, request, library);
}

static void failed(void* opaque) {
  const int request = (int)(intptr_t)opaque;
  const char* error = dlerror();
  EM_ASM({
    const detail = $1 ? UTF8ToString($1) : 'unknown loader error';
    Module.nxrtDriftLibraryLoaded($0, 0, detail);
  }, request, error);
}

EMSCRIPTEN_KEEPALIVE void nxrt_drift_browser_open_library(const char* path,
                                                         int request) {
  // Emscripten copies the path before returning. The successful handle stays
  // open for the lifetime of the main module.
  emscripten_dlopen(path, RTLD_NOW | RTLD_NODELETE, (void*)(intptr_t)request,
                   loaded, failed);
}
