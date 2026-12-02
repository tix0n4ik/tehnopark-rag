import assert from 'node:assert/strict';
import test from 'node:test';
import { callLLM, splitAnswerAndSources } from '../src/llm.js';
import { VectorStore } from '../src/vectorStore.js';

test('резервируется последнее место для лучшего BM25 вне гибридного топа', () => {
  const store = new VectorStore();
  const target = 'Турбины: завод «Маяк» выпустил 246 изделий';
  const distractors = Array.from({ length: 20 }, (_, index) => ({
    text: `Турбины: справка ${index}`, source: 'Справки', vector: [1 - index / 25],
  }));
  store.add([...distractors, { text: target, source: 'Производство', vector: [-1] }]);

  const query = 'турбины Маяк';
  const options = { reserveLexical: true };
  const baseline = store.search([1], 3, query);
  const reserved = store.search([1], 3, query, options);
  assert.equal(baseline.some(({ text }) => text === target), false);
  assert.deepEqual(reserved.slice(0, 2), baseline.slice(0, 2));
  assert.equal(reserved[2].text, target);
  assert.deepEqual(store.search([1], 3, undefined, options), store.search([1], 3));
  assert.deepEqual(store.search([1], 3, 'метеорит', options), store.search([1], 3, 'метеорит'));

  store.removeSource('Производство');
  assert.equal(store.search([1], 3, query, options).some(({ text }) => text === target), false);
});

test('повторные строки цитат убираются, источники из них объединяются', () => {
  const raw = 'Первый факт.\nИСПОЛЬЗОВАНО: [1]\n\nВторой факт.\n**использовано:** 2, 2, 8.';
  assert.deepEqual(splitAnswerAndSources(raw, ['a', 'b', 'c']), {
    answer: 'Первый факт.\n\nВторой факт.',
    sources: ['a', 'b'],
  });
});

test('модель может вернуть экранированные переводы строк', () => {
  const raw = 'Ответ по второй части.\\nИСПОЛЬЗОВАНО: 2';
  assert.deepEqual(splitAnswerAndSources(raw, ['a', 'b']), {
    answer: 'Ответ по второй части.', sources: ['b'],
  });
});

test('для текста без явной цитаты источники не подставляются', () => {
  assert.deepEqual(splitAnswerAndSources('Ответ без ссылки.', ['a', 'b']), {
    answer: 'Ответ без ссылки.', sources: [],
  });
  assert.deepEqual(splitAnswerAndSources('Нет данных.\nИСПОЛЬЗОВАНО: нет', ['a']), {
    answer: 'Нет данных.', sources: [],
  });
});

test('метки фактов дополняют итоговый список ссылок и убираются из текста', () => {
  const raw = 'Прирост составил 30 визитов [[2]]. Рассылку отправляли дважды в неделю [[1]].\nИСПОЛЬЗОВАНО: 1';
  assert.deepEqual(splitAnswerAndSources(raw, ['a', 'b', 'c']), {
    answer: 'Прирост составил 30 визитов. Рассылку отправляли дважды в неделю.',
    sources: ['a', 'b'],
  });
  assert.deepEqual(splitAnswerAndSources('Факт [[2]]. Число [1].', ['a', 'b']), {
    answer: 'Факт. Число [1].',
    sources: ['b'],
  });
});

test('исчерпание дневной квоты OpenRouter не повторяет запрос', async (context) => {
  const key = process.env.OPENROUTER_API_KEY;
  process.env.OPENROUTER_API_KEY = 'test-key';
  context.after(() => {
    if (key === undefined) delete process.env.OPENROUTER_API_KEY;
    else process.env.OPENROUTER_API_KEY = key;
  });
  const fetchMock = context.mock.method(globalThis, 'fetch', async () => Response.json({
    error: { message: 'Rate limit exceeded: free-models-per-day.' },
  }, { status: 429 }));
  await assert.rejects(callLLM('Проверочный вопрос'), /Дневной лимит бесплатных запросов OpenRouter исчерпан/);
  assert.equal(fetchMock.mock.callCount(), 1);
});
