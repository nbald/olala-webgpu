// The chat submits one tokenizer operation at a time. Parsing the vocabulary
// and encoding a long prompt take place off the browser's UI thread.
export class TokenizerClient {
  constructor() {
    this.worker = new Worker(
      new URL('./tokenizer-worker.js', import.meta.url),
      {
        type: 'module',
        name: 'Tokeniseur Olala',
      },
    );
    this.worker.onmessage = ({ data }) => {
      if (data.error) this.pending?.reject(Error(data.error));
      else this.pending?.resolve(data.result);
    };
    this.worker.onerror = (event) =>
      this.close(Error(event.message || 'Le tokeniseur a été interrompu.'));
    this.worker.onmessageerror = () =>
      this.close(Error('Réponse illisible du tokeniseur.'));
  }

  close(reason) {
    this.closed = true;
    this.worker.terminate();
    this.pending?.reject(reason);
  }

  async request(method, value, signal) {
    signal.throwIfAborted();
    if (this.closed || this.pending) throw Error('Tokeniseur indisponible.');
    const abort = () => this.close(signal.reason);
    signal.addEventListener('abort', abort, { once: true });
    try {
      return await new Promise((resolve, reject) => {
        this.pending = { resolve, reject };
        this.worker.postMessage(
          { method, value },
          method === 'init' ? [value] : [],
        );
      });
    } finally {
      this.pending = null;
      signal.removeEventListener('abort', abort);
    }
  }
}
