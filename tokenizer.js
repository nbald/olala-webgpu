// Byte-level BPE for the pinned Qwen-family tokenizer shipped with Olala.
const split =
  /'(?:s|t|re|ve|m|ll|d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/giu;
const encoder = new TextEncoder();
export const special = {
  bos: 151643,
  start: 151644,
  end: 151645,
  channel: 151646,
  close: 151647,
  content: 151654,
};
export class ChatTokenizer {
  constructor(spec) {
    this.vocab = spec.model.vocab;
    this.merges = new Map(
      spec.model.merges.map(([a, b], i) => [a + ' ' + b, i]),
    );
    this.tokens = [];
    for (const [text, id] of Object.entries(this.vocab)) this.tokens[id] = text;
    this.byteMap = [];
    this.inverse = new Map();
    this.memo = new Map();
    let extra = 256;
    for (let n = 0; n < 256; n++) {
      const code =
        (n >= 33 && n <= 126) || (n >= 161 && n <= 172) || n >= 174
          ? n
          : extra++;
      const letter = String.fromCodePoint(code);
      this.byteMap[n] = letter;
      this.inverse.set(letter, n);
    }
  }
  piece(text) {
    if (this.memo.has(text)) return this.memo.get(text);
    let units = Array.from(encoder.encode(text), (n) => this.byteMap[n]);
    while (units.length > 1) {
      let best = Infinity,
        a,
        b;
      for (let i = 1; i < units.length; i++) {
        const rank = this.merges.get(units[i - 1] + ' ' + units[i]);
        if (rank < best) {
          best = rank;
          a = units[i - 1];
          b = units[i];
        }
      }
      if (best === Infinity) break;
      const next = [];
      for (let i = 0; i < units.length; i++) {
        if (units[i] === a && units[i + 1] === b) {
          next.push(a + b);
          i++;
        } else next.push(units[i]);
      }
      units = next;
    }
    const ids = units.map((k) => this.vocab[k]);
    if (this.memo.size > 8192) this.memo.clear();
    this.memo.set(text, ids);
    return ids;
  }
  encode(text) {
    return Array.from(text.normalize('NFC').matchAll(split), (m) =>
      this.piece(m[0]),
    ).flat();
  }
  bytes(id) {
    const text = this.tokens[id];
    if (text === undefined)
      throw Error('Token de contrôle inattendu (' + id + ').');
    return Uint8Array.from(text, (c) => this.inverse.get(c));
  }
  prompt(messages) {
    const s = special,
      ids = [s.bos];
    const channel = (role, name) => [
      s.start,
      ...this.encode(role),
      s.channel,
      ...this.encode(name),
      s.content,
    ];
    // A compact system message keeps cold prefill practical on an iGPU. Model
    // control tokens are inserted here only; user text always goes through BPE.
    ids.push(
      ...channel('system', 'instructions'),
      ...this.encode(
        'You are Olala, a helpful AI assistant.\nReasoning effort: disabled',
      ),
      s.close,
      s.end,
    );
    const assistant = () => [
      ...channel('assistant', 'analysis'),
      s.close,
      s.channel,
      ...this.encode('final'),
      s.content,
    ];
    for (const m of messages) {
      ids.push(
        ...(m.role === 'user' ? channel('user', 'text') : assistant()),
        ...(m.ids ?? this.encode(m.content)),
        s.close,
        s.end,
      );
    }
    ids.push(...assistant());
    return ids;
  }
}
