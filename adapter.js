function browserHint() {
  const agent = navigator.userAgent;
  if (/Android/i.test(agent))
    return 'Mettez Chrome à jour, puis rouvrez la démo. Le mode de compatibilité OpenGL ES est disponible dans Chrome pour Android depuis la version 146.';
  if (/Linux/i.test(agent) && /Chrom(?:e|ium)\//.test(agent))
    return 'Vérifiez l’accélération graphique dans chrome://settings/system, puis la section Dawn Info de chrome://gpu.';
  return 'Essayez un navigateur à jour avec l’accélération graphique activée.';
}

export async function openHardwareGPU(descriptor) {
  if (!globalThis.isSecureContext)
    throw Error('WebGPU nécessite une connexion HTTPS ou localhost.');
  const gpu = navigator.gpu;
  if (!gpu) throw Error('Ce navigateur n’expose pas WebGPU. ' + browserHint());

  let software = false,
    failure;
  // Core first to retain the optimized Vulkan/Metal/D3D path. Some Android
  // drivers expose compute only through the OpenGL ES compatibility adapter.
  for (const options of [
    undefined,
    { powerPreference: 'high-performance' },
    { featureLevel: 'compatibility' },
  ]) {
    try {
      const adapter = await gpu.requestAdapter(options);
      if (!adapter) continue;
      if (adapter.info?.isFallbackAdapter ?? adapter.isFallbackAdapter) {
        software = true;
        continue;
      }
      const device = await adapter.requestDevice(descriptor(adapter));
      return { device, info: adapter.info ?? {} };
    } catch (error) {
      failure = error;
    }
  }
  const reason = failure
    ? 'Échec de l’initialisation WebGPU : ' + failure.message
    : software
      ? 'Le navigateur propose uniquement un adaptateur WebGPU logiciel.'
      : 'Le navigateur ne fournit aucun adaptateur WebGPU matériel, même en mode de compatibilité.';
  throw Error(reason + ' ' + browserHint());
}
