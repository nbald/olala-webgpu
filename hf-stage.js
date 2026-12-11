// Temporary HTTP bodies are invisible to the model cache until EOF and length
// validation. Each file is owned by a Web Lock so a fresh tab can reclaim
// leftovers from a previous crash while another tab is still preloading.
export const WRITE_BYTES = 512 * 1024;
const prefix = 'olala-range-';
let opening;

async function stageDirectory(storage, locks) {
  const root = await storage.getDirectory();
  const dir = await root.getDirectoryHandle('olala-http-staging', {
    create: true,
  });
  for await (const name of dir.keys()) {
    if (!name.startsWith(prefix)) continue;
    await locks.request(name, { ifAvailable: true }, async (lock) => {
      if (lock) await removeFile(dir, name);
    });
  }
  return dir;
}

async function removeFile(dir, name) {
  try {
    await dir.removeEntry(name);
  } catch (error) {
    if (error.name !== 'NotFoundError') throw error;
  }
}

export async function withStagingFile(useFile, withoutFile) {
  const storage = globalThis.navigator?.storage,
    locks = globalThis.navigator?.locks;
  if (
    !storage?.getDirectory ||
    !locks?.request ||
    !globalThis.crypto?.randomUUID
  )
    return withoutFile();
  opening ??= stageDirectory(storage, locks).catch((error) => {
    opening = undefined;
    if (error.name === 'QuotaExceededError') throw error;
    return null;
  });
  const dir = await opening;
  if (!dir) return withoutFile();
  const name = prefix + crypto.randomUUID();
  return locks.request(name, async () => {
    let handle, writer;
    try {
      try {
        handle = await dir.getFileHandle(name, { create: true });
        writer = await handle.createWritable();
      } catch (error) {
        if (error.name === 'QuotaExceededError') throw error;
        return await withoutFile();
      }
      try {
        return await useFile(handle, writer);
      } finally {
        // abort() rejects if the caller already closed the stream successfully.
        await writer.abort().catch(() => {});
      }
    } finally {
      if (handle) await removeFile(dir, name);
    }
  });
}
