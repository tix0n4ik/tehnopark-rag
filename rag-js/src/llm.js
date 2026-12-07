// Генерация: промпт из найденных кусков + вопрос → LLM через OpenRouter.
// Перенос app/generate.py: тот же промпт, те же ретраи, то же разделение
// ответа и списка реально использованных источников.

const OPENROUTER_URL = 'https://openrouter.ai/api/v1/chat/completions';
export const MODEL = process.env.OPENROUTER_MODEL || 'nvidia/nemotron-3-ultra-550b-a55b:free';
export const CHAT_MODELS = Object.freeze({
  default: MODEL,
  auto: 'openrouter/free',
  'gemma-26b': 'google/gemma-4-26b-a4b-it:free',
  'gemma-31b': 'google/gemma-4-31b-it:free',
  nemotron: 'nvidia/nemotron-3-ultra-550b-a55b:free',
});

const CITATION_MARKER = 'ИСПОЛЬЗОВАНО:';
const MAX_RETRIES = 4;
const RETRYABLE = new Set([429, 500, 502, 503]);
const TIMEOUT_MS = 90_000;

export function buildPrompt(topic, context, question, history = []) {
  const conversation = history.length
    ? `Предыдущие реплики (помогают понять уточнение; факты бери из источников выше):\n${JSON.stringify(history)}\n\n`
    : '';

  return `Ты — ассистент, отвечающий на вопросы по теме "${topic}".

Отвечай ТОЛЬКО на основе текста ниже, не придумывай факты. Если в приведённом тексте нет ответа, скажи: «Я не нашёл ответа в доступных источниках». Не используй слова "фрагмент" и "контекст" — говори "источники" или "файлы".

Пиши живым, простым языком. Начинай с прямого ответа, затем добавь пару деталей, если они помогают понять главное. В уточнениях продолжай мысль собеседника и избегай повторов. Если в источнике есть оговорка вроде «вероятно» или «считается», сохрани её. Избегай канцелярита, дежурных вступлений и лишних вопросов в конце.

Отвечай на языке вопроса, если пользователь не попросил другой язык. При прямом обращении к пользователю используй вежливую форму «вы». Если в вопросе несколько частей, ответь на каждую. Если для какой-то части данных нет, скажи об этом отдельно. Если спрашивают разницу между числами, проверь вычитание и укажи исходные значения.

Текст (номер источника указан в квадратных скобках):
${context}

${conversation}Вопрос: ${question}

После каждого факта поставь метку его источника, например [[2]]. После полного ответа добавь ровно одну строку "${CITATION_MARKER}" и перечисли через запятую все номера, которыми воспользовался. Например: "${CITATION_MARKER} 1, 2". Если ответа не нашлось, напиши "${CITATION_MARKER} нет".

Ответ:`;
}

// Убираем служебные строки и показываем только явно указанные источники.
export function splitAnswerAndSources(raw, available) {
  const text = !raw.includes('\n') && /\\n[ \t]*(?:\*\*)?ИСПОЛЬЗОВАНО:/i.test(raw)
    ? raw.replaceAll('\\n', '\n')
    : raw;
  const sourceNumbers = new Set();
  const withoutCitationLines = text.replace(/^[ \t]*(?:\*\*)?ИСПОЛЬЗОВАНО:[ \t]*(.*)$(?:\r?\n)?/gim, (_, cited) => {
    for (const item of cited.replaceAll('**', '').split(',')) {
      const match = item.trim().match(/^(?:([1-9]\d*)|\[([1-9]\d*)\])\.?$/);
      if (match) sourceNumbers.add(Number(match[1] ?? match[2]));
    }
    return '';
  });
  const answer = withoutCitationLines.replace(/[ \t]*\[\[([1-9]\d*)\]\]/g, (_, number) => {
    sourceNumbers.add(Number(number));
    return '';
  });
  return {
    answer: answer.trim(),
    sources: available.filter((_, index) => sourceNumbers.has(index + 1)),
  };
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export async function callLLM(prompt, model = MODEL) {
  const apiKey = process.env.OPENROUTER_API_KEY;
  if (!apiKey) throw new Error('OPENROUTER_API_KEY is not set (add it to код/.env)');

  for (let attempt = 1; attempt <= MAX_RETRIES; attempt++) {
    const wait = 15_000 * attempt;
    const last = attempt === MAX_RETRIES;

    let resp;
    let body;
    try {
      resp = await fetch(OPENROUTER_URL, {
        method: 'POST',
        headers: { Authorization: `Bearer ${apiKey}`, 'Content-Type': 'application/json' },
        body: JSON.stringify({ model, messages: [{ role: 'user', content: prompt }] }),
        signal: AbortSignal.timeout(TIMEOUT_MS),
      });
      body = await resp.text();
    } catch (err) {
      const codes = [err.cause?.code, ...(err.cause?.errors ?? []).map((error) => error.code)].filter(Boolean);
      const reason = [...new Set(codes)].join(', ') || err.name;
      if (last) throw new Error(`OpenRouter request failed (${reason})`, { cause: err });
      console.log(`  OpenRouter request failed (${reason}), retrying in ${wait / 1000}s (${attempt}/${MAX_RETRIES})`);
      await sleep(wait);
      continue;
    }

    if (resp.status === 429 && body.includes('free-models-per-day')) {
      throw new Error('Дневной лимит бесплатных запросов OpenRouter исчерпан');
    }

    if (RETRYABLE.has(resp.status) && !last) {
      console.log(`  OpenRouter ${resp.status}, retrying in ${wait / 1000}s (${attempt}/${MAX_RETRIES})`);
      await sleep(wait);
      continue;
    }

    let data;
    try {
      data = JSON.parse(body);
    } catch {
      throw new Error(`OpenRouter ${resp.status}: non-JSON response: ${body.slice(0, 300)}`);
    }

    if (!resp.ok) {
      // Настоящая причина (например, "model is unavailable for free") лежит в теле ответа.
      throw new Error(`OpenRouter ${resp.status} (model ${model}): ${data?.error?.message ?? body.slice(0, 300)}`);
    }

    // Иногда OpenRouter отвечает 200, но вместо "choices" присылает {"error": ...} — перегрузка бесплатного провайдера.
    if (!data.choices) {
      if (last) throw new Error(`OpenRouter returned no 'choices' after ${MAX_RETRIES} attempts: ${body.slice(0, 300)}`);
      console.log(`  OpenRouter 200 without choices, retrying in ${wait / 1000}s (${attempt}/${MAX_RETRIES})`);
      await sleep(wait);
      continue;
    }

    const answer = data.choices[0]?.message?.content;
    if (typeof answer !== 'string' || !answer.trim()) throw new Error(`OpenRouter returned empty text (model ${model})`);
    const reported = typeof data.model === 'string' ? data.model.trim() : '';
    return { text: answer.trim(), model: reported || (model === CHAT_MODELS.auto ? null : model) };
  }
  throw new Error('unreachable');
}
