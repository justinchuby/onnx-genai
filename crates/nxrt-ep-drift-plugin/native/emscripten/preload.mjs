// Populate the native Emscripten loader before entering synchronous Session
// code. Loading an Emscripten side module through JS alone does not populate
// libc's dlopen handle cache.
const loaders = new WeakMap();

function loaderFor(module) {
  let loader = loaders.get(module);
  if (loader) return loader;

  loader = { nextRequest: 1, pending: new Map(), libraries: new Map() };
  module.nxrtDriftLibraryLoaded = (request, handle, error) => {
    const pending = loader.pending.get(request);
    loader.pending.delete(request);
    if (!pending) return;
    if (handle) pending.resolve(handle);
    else pending.reject(Error(error ?? 'Emscripten returned an empty library handle'));
  };
  loaders.set(module, loader);
  return loader;
}

// `libraries` is ordered by dependency and specifies each download URL and
// the absolute virtual filesystem path passed to Session or the provider.
export async function preloadDriftLibraries(module, libraries) {
  const loader = loaderFor(module);
  for (const { url, path } of libraries) {
    if (!path.startsWith('/') || path.endsWith('/') ||
        path.split('/').slice(1).some(part => part === '' || part === '.' || part === '..')) {
      throw Error('Expected a normalized absolute library path, got ' + path);
    }

    let loaded = loader.libraries.get(path);
    if (!loaded) {
      loaded = openLibrary(module, loader, url, path);
      loader.libraries.set(path, loaded);
    }
    try {
      await loaded;
    } catch (error) {
      if (loader.libraries.get(path) === loaded) loader.libraries.delete(path);
      throw error;
    }
  }
}

async function openLibrary(module, loader, url, path) {
  const response = await fetch(url);
  if (!response.ok) throw Error('Could not fetch ' + url + ' (HTTP ' + response.status + ')');
  const bytes = new Uint8Array(await response.arrayBuffer());

  const parent = path.slice(0, path.lastIndexOf('/'));
  if (parent) module.FS.mkdirTree(parent);
  module.FS.writeFile(path, bytes, { canOwn: true });

  return new Promise((resolve, reject) => {
    const request = loader.nextRequest++;
    loader.pending.set(request, { resolve, reject });
    try {
      module.ccall('nxrt_drift_browser_open_library', null, ['string', 'number'], [path, request]);
    } catch (error) {
      loader.pending.delete(request);
      reject(error);
    }
  });
}
