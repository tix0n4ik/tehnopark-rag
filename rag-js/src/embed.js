// Эмбеддинги: текст → вектор из 384 чисел. Та же модель, что была в Python
// (paraphrase-multilingual-MiniLM-L12-v2), только в формате ONNX для JS —
// проверено, что векторы совпадают с sentence-transformers до 4-го знака.
// Модель работает локально, без API: скачивается один раз и кэшируется.

import { pipeline } from '@huggingface/transformers';

const MODEL = 'Xenova/paraphrase-multilingual-MiniLM-L12-v2';
const BATCH_SIZE = 32;

let extractorPromise = null;

function getExtractor() {
  // Грузим модель один раз на весь процесс (как get_model() в Python).
  extractorPromise ??= pipeline('feature-extraction', MODEL);
  return extractorPromise;
}

// mean pooling = среднее по векторам всех токенов (так делает sentence-transformers);
// normalize = длина вектора 1, тогда косинусное сходство — это просто скалярное произведение.
export async function embed(texts) {
  const extractor = await getExtractor();
  const vectors = [];
  for (let i = 0; i < texts.length; i += BATCH_SIZE) {
    const out = await extractor(texts.slice(i, i + BATCH_SIZE), { pooling: 'mean', normalize: true });
    vectors.push(...out.tolist());
  }
  return vectors;
}

export async function warmUp() {
  await getExtractor();
}
