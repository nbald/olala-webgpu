// Device Memory reports approximate installed RAM in GiB when available.
// These are preset cache ceilings, not measurements of free system memory.
export function mobileMemoryMode(browser = globalThis.navigator) {
  return Boolean(
    browser?.userAgentData?.mobile ||
      /Android|iPhone|iPad|iPod/i.test(browser?.userAgent ?? '') ||
      (browser?.platform === 'MacIntel' && browser.maxTouchPoints > 1),
  );
}

export function defaultMemoryBudgets(
  deviceGiB = globalThis.navigator?.deviceMemory,
  mobile = mobileMemoryMode(),
) {
  if (mobile) return { gpuMiB: 64, ramMiB: 128 };
  if (Number.isFinite(deviceGiB) && deviceGiB >= 8)
    return { gpuMiB: 768, ramMiB: 1536 };
  if (Number.isFinite(deviceGiB) && deviceGiB >= 4)
    return { gpuMiB: 384, ramMiB: 768 };
  return { gpuMiB: 128, ramMiB: 256 };
}
