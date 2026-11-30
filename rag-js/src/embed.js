// Эмбеддинги: текст → вектор из 384 чисел. Та же модель, что была в Python
// (paraphrase-multilingual-MiniLM-L12-v2), только в формате ONNX для JS —
// проверено, что векторы совпадают с sentence-transformers до 4-го знака.
// Модель работает локально, без API: скачивается один раз и кэшируется.

import { AutoModel, AutoTokenizer, mean_pooling } from '@huggingface/transformers';

const MODEL = 'Xenova/paraphrase-multilingual-MiniLM-L12-v2';
const BATCH_SIZE = 32;
const MAX_TOKENS = 128; // max_seq_length исходной модели SentenceTransformer

let extractorPromise = null;

function getExtractor() {
  // Грузим модель один раз на весь процесс (как get_model() в Python).
  extractorPromise ??= Promise.all([AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL)]);
  return extractorPromise;
}

// mean pooling = среднее по векторам всех токенов (так делает sentence-transformers);
// normalize = длина вектора 1, тогда косинусное сходство — это просто скалярное произведение.
export async function embed(texts) {
  const [tokenizer, model] = await getExtractor();
  const vectors = [];
  for (let i = 0; i < texts.length; i += BATCH_SIZE) {
    const inputs = tokenizer(texts.slice(i, i + BATCH_SIZE), {
      padding: true,
      truncation: true,
      max_length: MAX_TOKENS,
    });
    const { last_hidden_state } = await model(inputs);
    const pooled = mean_pooling(last_hidden_state, inputs.attention_mask);
    vectors.push(...pooled.normalize(2, -1).tolist());
  }
  return vectors;
}

export async function warmUp() {
  await getExtractor();
}
