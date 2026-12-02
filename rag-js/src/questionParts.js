// Разделяем явные вопросы и сочинённые вопросительные части.
const QUESTION_BOUNDARY = /\?\s+|(?:,\s*|\s+)(?:и|а)\s+(?=(?:как|како[йяе]|какие|каких|каким|в каком|когда|где|почему|зачем|кто|что|сколько|на сколько|можно ли)\s)/iu;
const MAX_PARTS = 4;

export function splitQuestion(question) {
  const parts = question.split(QUESTION_BOUNDARY)
    .map((part) => part.trim())
    .filter((part) => part.split(/\s+/).length >= 3);
  const unique = [...new Set(parts)];
  return unique.length > 1 ? unique.slice(0, MAX_PARTS) : [];
}
