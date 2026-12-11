import { ChatTokenizer } from './tokenizer.js';

let tokenizer;
self.onmessage = ({ data: { method, value } }) => {
  try {
    if (method === 'init') {
      tokenizer = new ChatTokenizer(
        JSON.parse(new TextDecoder().decode(value)),
      );
      self.postMessage({});
    } else if (method === 'prompt') {
      self.postMessage({ result: tokenizer.prompt(value) });
    } else if (method === 'bytes') {
      const result = tokenizer.bytes(value);
      self.postMessage({ result }, [result.buffer]);
    }
  } catch (error) {
    self.postMessage({ error: error.message });
  }
};
