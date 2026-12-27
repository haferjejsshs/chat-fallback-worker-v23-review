// Canonical Cloudflare Worker v24: sequential provider fallback (Gemini, then Groq models,
// then OpenRouter models). v8 adds Groq openai/gpt-oss-20b and qwen/qwen3.8-27b on the
// existing GROQ_API_KEY and OpenRouter z-ai/glm-5.3:free on the existing OPENROUTER_API_KEY;
// no new secret is required and existing secrets stay untouched. v9 adds optional model
// targeting: a request field "targetProvider" or the TARGET_PROVIDER secret names one
// provider (gemini, gemini-3.1-flash-lite, gemini-2.5-flash-lite, gemini-3.8-flash, gemini-3.6-flash, gemini-3.5-flash, gemini-3-flash-preview, gemini-helium, gemini-4-hydrogen, groq, groq-gpt-oss-20b, groq-qwen3.8-27b, groq-gpt-oss-safeguard-20b,
// nvidia-llama-3.3-70b, cloudflare-workers-ai, openrouter, openrouter-glm-5.3,
// openrouter-intellect-4, openrouter-flint-v1-1, openrouter-toolcall,
// openrouter-lfm-3-1-7b, openrouter-particle-1, openrouter-nemotron-3-5-super-vl,
// openrouter-nemotron-3-5-lightning, openrouter-nemotron-3-ultra-550b,
// openrouter-nemotron-3-nano-omni-30b, openrouter-gemma-4-26b,
// openrouter-gemma-4-31b) to try
// first; the rest remain fallback in the original order.
// v10 adds models whose request quotas are separate from the existing pools: a second
// Gemini model (gemini-3.1-flash-lite) on the same GEMINI_API_KEY (Gemini limits are per
// project and vary by model, so each model variation carries its own daily quota);
// Cloudflare Workers AI (@cf/qwen/qwen3-30b-a3b-fp8) through the optional AI binding
// (env.AI), using the account free allocation of 10,000 Neurons/day shared across
// Workers AI models and reset daily at 00:00 UTC, skipped when no binding is set; and
// NVIDIA NIM (meta/llama-3.3-70b-instruct) on the optional NVIDIA_API_KEY secret (free
// NVIDIA Developer Program prototyping access), skipped when the secret is absent.
// The independent pools run before the shared OpenRouter free pool.
// v11 adds the remaining free text/chat Gemini models to the same GEMINI_API_KEY, each
// under its own provider name and its own per-model project quota: gemini-2.5-flash-lite,
// gemini-3.8-flash, gemini-3.6-flash, gemini-3.5-flash, gemini-3-flash-preview,
// gemini-helium and gemini-4-hydrogen. No new secret is required; quota exhaustion on an
// earlier Gemini model fails over to the next Gemini model before Groq. Exact per-model
// daily request numbers are the ones shown for this project in AI Studio (limits are per
// project, vary by model, and RPD resets at midnight Pacific time); no fixed number is
// assumed here. Specialist image/audio/live/TTS/embedding models and *-latest aliases
// are intentionally excluded because they do not fit this text chat call format or name
// the same variation as an already-listed model.
// v12 adds the remaining Groq chat-completions model from Groq's official rate-limits
// table, openai/gpt-oss-safeguard-20b, on the same GROQ_API_KEY under its own provider
// name and quota row (3 RPM, 100 RPD, 2K TPM, 200K TPD, at organization level). It is a
// safety-classification fine-tune of GPT-OSS 20B served by the same chat completions
// endpoint, so it runs last inside the Groq block and is selectable as a target; its
// replies may be classification-flavored rather than general answers. The former Llama
// models llama-3.1-8b-instant and llama-3.3-70b-versatile are intentionally NOT added:
// Groq's deprecation page shut them down on 2026-08-16 for free and developer tiers and
// its supported-models page lists them as enterprise contact-sales only. Orpheus TTS,
// Llama Prompt Guard classifier models and Whisper transcription models are likewise
// excluded as non-chat specialists, as are enterprise-only preview models absent from
// the rate-limits table (meta-models/muse-spark-open, minimaxai/minimax-m2.7).
// v13 adds the remaining zero-pricing text-output OpenRouter free models verified in
// OpenRouter's official model catalog on 2026-12-27, on the same OPENROUTER_API_KEY:
// prime-intellect/intellect-4:free, recursive/flint-v1.1:free, scaledown/toolcall:free,
// liquid/lfm-3-1.7b:free, particle-ai/particle-1:free,
// nvidia/nemotron-3.5-super-vl:free, nvidia/nemotron-3.5-lightning:free,
// nvidia/nemotron-3-ultra-550b-a55b:free,
// nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free, google/gemma-4-26b-a4b-it:free
// and google/gemma-4-31b-it:free. They run after openrouter-glm-5.3 so earlier pools
// keep their precedence in automatic mode, and each is selectable as a target. All
// :free models share OpenRouter's platform free counter (20 requests/minute and
// 50/day below 10 lifetime credits, 1000/day at 10+ credits), so they add model
// variety and per-model upstream spreading, not a new daily quota. The google/lyria-*
// zero-pricing models are excluded because they output audio, and the
// ~recursive/flint-latest:free and ~z-ai/glm-latest:free aliases are excluded because
// they name the same variations already listed under their concrete ids.
// plus deep mode (one free web search before replying) and agent mode. In agent mode the
// client sends {"agentStep": true} once per step with accumulated agentState; the model
// answers with one JSON action (search queries, read one https page URL, or final answer)
// and the worker actually executes the search/read in that same step (Wikipedia and
// DuckDuckGo Instant Answer only, no new keys) and returns the result for the next step.
// Budgets: max 3 searches and max 4 model steps per user task; search/read failure fails
// open with a plain note in context. The client shows every executed step live.
// Transfer this file as a file attachment, never as formatted chat text:
// chat and WhatsApp formatting corrupt backticks, braces and identifiers in pasted code.
// Secrets are entered by the account owner only, interactively, via wrangler secret put.
// Required secret: CLIENT_TOKEN (always; the worker fails closed without it).
// Optional build-tool secret: GITHUB_TOKEN (fine-grained PAT scoped to the one build
// repo: Contents read/write + Actions read/write) enables real in-agent Android APK
// builds; optional var GITHUB_BUILD_REPO defaults below. Without GITHUB_TOKEN the
// build tool reports not-configured and the agent falls back to files + commands.
// Optional secret BUILD_LINK_SECRET signs /build-download links (defaults to CLIENT_TOKEN).
// Provider keys enable providers; a provider with no key is skipped and logged.
// Models were verified against provider documentation; availability inside the owner's
// own accounts must still be confirmed there before any live request. Nothing is deployed yet.
const GEMINI_MODEL = 'gemini-3.5-flash-lite';
const GEMINI_MODEL_2 = 'gemini-3.1-flash-lite';
const GEMINI_MODEL_25_LITE = 'gemini-2.5-flash-lite';
const GEMINI_MODEL_38 = 'gemini-3.8-flash';
const GEMINI_MODEL_36 = 'gemini-3.6-flash';
const GEMINI_MODEL_35 = 'gemini-3.5-flash';
const GEMINI_MODEL_3_PREVIEW = 'gemini-3-flash-preview';
const GEMINI_MODEL_HELIUM = 'gemini-helium';
const GEMINI_MODEL_4_HYDROGEN = 'gemini-4-hydrogen';
const GROQ_MODEL = 'openai/gpt-oss-120b';
const GROQ_MODEL_20B = 'openai/gpt-oss-20b';
const GROQ_MODEL_QWEN = 'qwen/qwen3.8-27b';
const GROQ_MODEL_SAFEGUARD = 'openai/gpt-oss-safeguard-20b';
const OPENROUTER_MODEL = 'openrouter/free';
const OPENROUTER_MODEL_GLM = 'z-ai/glm-5.3:free';
const OPENROUTER_MODEL_INTELLECT = 'prime-intellect/intellect-4:free';
const OPENROUTER_MODEL_FLINT = 'recursive/flint-v1.1:free';
const OPENROUTER_MODEL_TOOLCALL = 'scaledown/toolcall:free';
const OPENROUTER_MODEL_LFM = 'liquid/lfm-3-1.7b:free';
const OPENROUTER_MODEL_PARTICLE = 'particle-ai/particle-1:free';
const OPENROUTER_MODEL_NEMOTRON_VL = 'nvidia/nemotron-3.5-super-vl:free';
const OPENROUTER_MODEL_NEMOTRON_LIGHTNING = 'nvidia/nemotron-3.5-lightning:free';
const OPENROUTER_MODEL_NEMOTRON_ULTRA = 'nvidia/nemotron-3-ultra-550b-a55b:free';
const OPENROUTER_MODEL_NEMOTRON_NANO = 'nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free';
const OPENROUTER_MODEL_GEMMA_26B = 'google/gemma-4-26b-a4b-it:free';
const OPENROUTER_MODEL_GEMMA_31B = 'google/gemma-4-31b-it:free';
const NVIDIA_MODEL = 'meta/llama-3.3-70b-instruct';
const CLOUDFLARE_AI_MODEL = '@cf/qwen/qwen3-30b-a3b-fp8';

const FAILOVER_STATUSES = new Set([400, 404, 429, 500, 502, 503, 504]);
const DEFAULT_TIMEOUT_MS = 8000;
const MAX_MESSAGES = 200;
const MAX_CONTENT_CHARS = 20000;
const ROLES = new Set(['system', 'user', 'assistant']);

function jsonResponse(data, status) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function authorized(request, token) {
  const header = request.headers.get('Authorization');
  if (!header) return false;
  const expected = 'Bearer ' + token;
  if (header.length !== expected.length) return false;
  let diff = 0;
  header.split('').forEach((ch, index) => {
    diff |= ch.charCodeAt(0) ^ expected.charCodeAt(index);
  });
  return diff === 0;
}

function parseTimeoutMs(env) {
  const n = Number(env && env.WORKER_TIMEOUT_MS);
  if (!Number.isFinite(n)) return DEFAULT_TIMEOUT_MS;
  return Math.max(100, Math.min(30000, Math.floor(n)));
}

function validateMessages(payload) {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) return null;
  const messages = payload.messages;
  if (!Array.isArray(messages) || messages.length === 0 || messages.length > MAX_MESSAGES) return null;
  const normalized = [];
  for (const m of messages) {
    if (!m || typeof m !== 'object' || Array.isArray(m)) return null;
    if (!ROLES.has(m.role)) return null;
    if (typeof m.content !== 'string' || m.content.length === 0 || m.content.length > MAX_CONTENT_CHARS) return null;
    normalized.push({ role: m.role, content: m.content });
  }
  return normalized;
}

async function cancelBody(res) {
  try {
    await res.body?.cancel();
  } catch (e) {
    // Body already consumed or unavailable; nothing to release.
  }
}

function extractGeminiText(data) {
  const parts = data?.candidates?.[0]?.content?.parts;
  if (!Array.isArray(parts)) throw new Error('malformed gemini response');
  const text = parts.map((p) => (typeof p?.text === 'string' ? p.text : '')).join('');
  if (!text) throw new Error('empty gemini response');
  return text;
}

function extractWorkersAiText(data) {
  if (typeof data?.response === 'string' && data.response.trim()) return data.response;
  return extractOpenAiText(data);
}

function extractOpenAiText(data) {
  const content = data?.choices?.[0]?.message?.content;
  if (typeof content === 'string' && content) return content;
  if (Array.isArray(content)) {
    const text = content
      .map((p) => (typeof p?.text === 'string' ? p.text : typeof p?.content === 'string' ? p.content : ''))
      .join('');
    if (text) return text;
  }
  throw new Error('malformed openai-style response');
}

function callGemini(messages, apiKey, signal, model) {
  const systemTexts = messages.filter((m) => m.role === 'system').map((m) => m.content);
  const contents = messages
    .filter((m) => m.role !== 'system')
    .map((m) => ({
      role: m.role === 'assistant' ? 'model' : 'user',
      parts: [{ text: m.content }],
    }));
  if (contents.length === 0) {
    contents.push({ role: 'user', parts: [{ text: systemTexts.join('\n') }] });
  }
  const body = { contents };
  if (systemTexts.length > 0) {
    body.systemInstruction = { parts: [{ text: systemTexts.join('\n') }] };
  }
  return fetch('https://generativelanguage.googleapis.com/v1beta/models/' + (model || GEMINI_MODEL) + ':generateContent', {
    method: 'POST',
    signal,
    headers: { 'Content-Type': 'application/json', 'x-goog-api-key': apiKey },
    body: JSON.stringify(body),
  });
}

function callOpenAiStyle(url, model, messages, apiKey, signal) {
  return fetch(url, {
    method: 'POST',
    signal,
    headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + apiKey },
    body: JSON.stringify({ model, messages }),
  });
}


const SEARCH_TIMEOUT_DEFAULT_MS = 8000;
const MAX_SOURCES = 5;
const MAX_SNIPPET_CHARS = 600;
const MAX_SOURCES_CHARS = 4000;
const MAX_QUERY_CHARS = 300;

function parseSearchTimeoutMs(env) {
  const n = Number(env && env.SEARCH_TIMEOUT_MS);
  if (!Number.isFinite(n)) return SEARCH_TIMEOUT_DEFAULT_MS;
  return Math.max(100, Math.min(20000, Math.floor(n)));
}

function stripTags(value) {
  const tagPattern = new RegExp('<' + '[^>]*' + '>', 'g');
  return String(value || '')
    .replace(tagPattern, ' ')
    .replace(/&amp;/g, '&')
    .replace(/&quot;/g, '"')
    .replace(/\s+/g, ' ')
    .trim();
}

function safeHttpsUrl(value) {
  try {
    const parsed = new URL(String(value || ''));
    return parsed.protocol === 'https:' ? parsed.href : null;
  } catch (e) {
    return null;
  }
}

function wikipediaApiBase(query) {
  const lang = /[\u0600-\u06FF]/.test(query) ? 'ar' : 'en';
  return 'https://' + lang + '.wikipedia.org/w/api.php';
}

async function searchWikipedia(query, signal) {
  const params = new URLSearchParams({
    action: 'query', generator: 'search', gsrsearch: query,
    gsrlimit: String(MAX_SOURCES), prop: 'extracts|info',
    exintro: '1', explaintext: '1', exsentences: '3',
    inprop: 'url', format: 'json', formatversion: '2',
  });
  const url = wikipediaApiBase(query) + '?' + params.toString();
  const res = await fetch(url, {
    signal, headers: { 'User-Agent': 'chat-fallback-worker/3.0' },
  });
  if (!res.ok) throw new Error('wikipedia status ' + res.status);
  const data = await res.json();
  const pages = data && data.query && Array.isArray(data.query.pages) ? data.query.pages : [];
  pages.sort((a, b) => (a.index || 99) - (b.index || 99));
  const out = [];
  for (const p of pages) {
    const url2 = safeHttpsUrl(p.fullurl);
    const title = stripTags(p.title);
    const snippet = stripTags(p.extract).slice(0, MAX_SNIPPET_CHARS);
    if (url2 && title) out.push({ title, snippet, url: url2 });
  }
  return out;
}

async function searchInstantAnswer(query, signal) {
  const params = new URLSearchParams({ q: query, format: 'json', no_html: '1', skip_disambig: '1' });
  const res = await fetch('https://api.duckduckgo.com/?' + params.toString(), {
    signal, headers: { 'User-Agent': 'chat-fallback-worker/3.0' },
  });
  if (!res.ok) throw new Error('instant answer status ' + res.status);
  const data = await res.json();
  const out = [];
  const heading = stripTags(data && data.Heading);
  const abstract = stripTags(data && data.AbstractText);
  const abstractUrl = safeHttpsUrl(data && data.AbstractURL);
  if (abstract && abstractUrl) {
    out.push({ title: heading || 'DuckDuckGo', snippet: abstract.slice(0, MAX_SNIPPET_CHARS), url: abstractUrl });
  }
  const answer = stripTags(data && data.Answer);
  if (answer) {
    out.push({ title: heading || 'DuckDuckGo Answer', snippet: answer.slice(0, MAX_SNIPPET_CHARS), url: abstractUrl || 'https://duckduckgo.com/' });
  }
  const definition = stripTags(data && data.Definition);
  const definitionUrl = safeHttpsUrl(data && data.DefinitionURL);
  if (definition && definitionUrl) {
    out.push({ title: heading || 'Definition', snippet: definition.slice(0, MAX_SNIPPET_CHARS), url: definitionUrl });
  }
  return out;
}

async function collectSources(query, timeoutMs) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const settled = await Promise.allSettled([
      searchWikipedia(query, controller.signal),
      searchInstantAnswer(query, controller.signal),
    ]);
    const merged = [];
    const seen = new Set();
    for (const result of settled) {
      if (result.status !== 'fulfilled') continue;
      for (const source of result.value) {
        if (seen.has(source.url)) continue;
        seen.add(source.url);
        merged.push(source);
        if (merged.length >= MAX_SOURCES) break;
      }
      if (merged.length >= MAX_SOURCES) break;
    }
    if (settled.every((r) => r.status === 'rejected')) {
      console.error('search_failed reason=all_sources_failed');
    }
    return merged;
  } catch (e) {
    console.error('search_failed reason=network');
    return [];
  } finally {
    clearTimeout(timer);
  }
}

function buildDeepSystemMessage(sources) {
  const lines = sources.map((s, i) => (i + 1) + '. ' + s.title + ' - ' + s.url + (s.snippet ? '\n' + s.snippet : ''));
  const content =
    'Deep research mode is on. Use the web sources below when they are relevant, prefer them over general knowledge for current or factual claims, and cite the source title or URL for claims taken from them. If the sources do not cover the question, say so plainly instead of inventing details.\n\nSources:\n' +
    lines.join('\n\n').slice(0, MAX_SOURCES_CHARS);
  return { role: 'system', content };
}

const MAX_AGENT_SEARCHES = 3;
const MAX_AGENT_STEPS = 4;
const MAX_AGENT_SOURCES = 10;
const MAX_AGENT_CONTEXT_CHARS = 12000;
const MAX_BUILD_FILES = 40;
const MAX_BUILD_FILE_CHARS = 120000;
const MAX_BUILD_TOTAL_CHARS = 900000;
const MAX_BUILD_POLL_MS = 30000;
const AGENT_SYSTEM = 'You are an autonomous research agent inside a chat server. Answer by outputting ONLY one JSON object and nothing else: {"action":"search","queries":["..."]} to request web sources, {"action":"read","url":"https://..."} to read one web page, {"action":"build_app","appName":"...","files":{"App.js":"...","package.json":"...","app.json":"...","babel.config.js":"..."}} to start a real Android APK build on the build server for a complete Expo React Native project, {"action":"build_status","runId":"123456789"} to check one started build, or {"action":"final","answer":"..."} to finish. Queries must be in the user language. For factual, informational, or current-events questions your FIRST action MUST be search; do not answer those from memory alone when a search is possible. Only skip search for a pure greeting or short courtesy message with no question or task. EXECUTE THE TASK: when the user asks you to build, create, fix, write, prepare, design, implement, code, or send something, DO THAT THING NOW. Never reply with a list of what you can or cannot do, and never end by asking whether the user agrees or for any approval. In final, deliver the complete requested output: full code, exact commands, and file contents ready to copy and run. If you cannot literally run, compile, deploy, or control a device from here, do not make that the answer and do not list those inabilities; give the complete executable deliverable and the exact commands to run, build, or deploy it. At most one short sentence after the deliverable may mention a material limitation. ANDROID APP BUILDS: this chat environment itself has no Android SDK, JDK, or Gradle and cannot compile an APK here; a separate build server tool does the compiling. When the user explicitly asks you to build an Android app and give or attach the APK (not merely explain code), your FIRST action must be build_app with the complete Expo React Native project files and nothing else: {"action":"build_app","appName":"short name","files":{"App.js":"full code","package.json":"full json","app.json":"full json","babel.config.js":"full config"}}. package.json main must be "index.js" and the files must include index.js that imports the root App component and calls registerRootComponent from expo; never point main at a file that is not included in files. package.json must use the proven versions expo ~52.0.0, react 18.3.1, react-native 0.76.9, @babel/core ^7.20.0, babel-preset-expo ~12.0.0 and expo-asset ~11.0.5 (required by the Expo bundler even when the code does not import it), plus @react-native-async-storage/async-storage 1.23.1 only if the code uses it; include any other imported package with an exact npm version. app.json must be a valid Expo config with a unique slug and android.package. NEVER use a placeholder or invented network endpoint: no your-server-url.com, api.yourserver.com, your-domain, your_api_url, example.com, and no localhost or 127.0.0.1 API, and never fetch, axios, or XMLHttpRequest to any URL the user did not give you exactly; the server rejects projects containing those strings and no build starts. Every screen, button, and feature in the generated app must work completely on the phone offline with the Expo packages included in package.json (for example expo-av video playback and audio recording, expo-speech text-to-speech, expo-image-picker, expo-camera, expo-file-system, expo-sharing, AsyncStorage, expo-location). If the requested feature normally needs a backend server or a translation or speech-to-text service that is not available on-device, implement the closest complete on-device behavior instead and state that single limit in one short sentence. Merging a recorded voice clip into a video file IS available on-device: use ffmpeg-kit-react-native 6.0.2 exactly, copy the picked video and the captured recording to real file paths with expo-file-system, run FFmpegKit.executeAsync with a completion callback and await completion through that callback before reading the return code (never bare-await executeAsync and then call getReturnCode, because executeAsync resolves when execution starts, not when it finishes) with -y -i videoPath -i audioPath -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -shortest outputPath, check ReturnCode.isSuccess on the completed session return code, then play the output file in a Video component and share it with Sharing.shareAsync; expo-speech spoken text cannot be captured into the merged file, so recorded clips are the exportable audio; never deliver a stub that only picks or uploads a file and then shows a fake success or error alert. Picking a video, document, or image and then showing a processing-complete or success alert without actually playing, opening, recording over, reading, converting, or sharing that picked file with a real imported library is also a forbidden fake stub, even when no URL is involved. Never claim FFmpeg processing unless a real ffmpeg package is included in package.json and actually called in code. For a video dubbing app, import expo-av, play the picked video in a Video component, record voice clips with Audio.Recording capturing the finished clip URI into state, merge the last recorded clip into a real dubbed video file on-device with FFmpegKit.executeAsync awaited to completion through its completion callback from ffmpeg-kit-react-native 6.0.2 (real file paths from expo-file-system, ReturnCode.isSuccess checked on the completed session; never bare-await executeAsync and then read getReturnCode), play clip previews with Audio.Sound, use expo-speech only for spoken lines that play aloud but are not captured into the file, render the picked file and the created dubbed file in the UI, and share the created file with Sharing.shareAsync; never stop at a timeline preview or a spoken line instead of creating the dubbed video file when the user asked for one. The server runs a completeness audit before any build: every imported package must be declared in package.json, every onPress handler must exist and perform a real operation, a picked file result must be rendered or actually played, read, recorded, or shared, every success message must follow a real implemented operation, and the capability for the requested app type must be invoked in code, not only imported or named in a comment (dubbing is judged by the app you actually generate, including its own UI text and code, even when the user only said build an app: a dubber needs video playback with source, Audio.Recording whose finished clip URI is captured from stopAndUnloadAsync or getURI and stored in state, and either clip playback with Audio.Sound loadAsync and playAsync or a real FFmpegKit.executeAsync merge of the captured clip into an output video file awaited to completion through its completion callback, with the success check on the completed session return code, plus any Speech.speak text taken from user input or state (never a hardcoded literal greeting) and never a success alert for processing that did not happen; a video player needs a Video with source; notes need AsyncStorage persistence). A return-null screen or an unused import does not count as implementation. If the audit rejects the project, fix every listed issue in the rewrite. Before emitting build_app, audit the project: every imported package is in package.json with an exact Expo SDK 52 version, every button performs a real action, and there is no placeholder domain, TODO, dummy, or fake callback anywhere. Include only text project files: never .github files, android or ios folders, node_modules, or .env files. The server executes build_app and tells you the result in the next step: if it says BUILD_STARTED, finish by telling the user in their language that the build started, quote the run number exactly, and say the result will be checked automatically and the APK download link will be delivered here in this chat when the build completes, with no follow-up message needed from them; never say the APK is ready. If it says the build tool is not configured, BUILD_FAILED, BUILD_UNAVAILABLE, or a GitHub error, deliver the complete project files organized by filename in final plus exact external commands for a machine or build service with JDK 17, Android SDK, and the Gradle wrapper (./gradlew assembleDebug or ./gradlew assembleRelease from the gradlew directory), and say plainly in one sentence that the automatic build did not start or failed. Never claim an APK exists, was built, signed, or attached unless a build_status result in context says BUILD_COMPLETED with a DOWNLOAD_URL. If the user writes the follow-up-build words plus a number (for example the Arabic for follow up the build followed by digits), output {"action":"build_status","runId":"that number"}. If a build_status result says BUILD_COMPLETED, finish by saying the APK is ready and include the DOWNLOAD_URL from the result exactly as given; the download link also appears under the answer. If it says BUILD_RUNNING, say it is still building and the download link will be delivered here automatically when it completes. If it says BUILD_FAILED, say plainly that the build failed and give the run link from the result without inventing a cause. Never invent a run number, URL, APK path, or download link. For build or code tasks, do not search unless one specific external fact or documentation detail is truly needed and can be named as a precise query; never use the whole task sentence or a generic phrase like build an app as a search query, and a search must never replace delivering the requested code and files in the final answer. Read a page only when its full content is needed and you already have its URL from sources. In final, write plain text in the user language, prefer the provided sources and page contents for factual or current claims, cite source titles or URLs, and say plainly what is unknown instead of inventing details or URLs. Do not use Markdown emphasis characters anywhere in final: no double-asterisk bold, no hash headings, and no asterisk bullets; use plain lines or simple numbering only.';
const AGENT_CORRECTION = 'Correction: your previous answer only listed things you say you cannot do and/or asked the user for approval instead of doing the task. That is not acceptable here. Answer now in plain text in the user language (no JSON, no Markdown emphasis characters) and deliver the complete requested thing: full code, exact commands, and file contents ready to copy and run. Do not list abilities or inabilities, do not narrate limitations before the deliverable, and do not ask whether the user agrees. If a step cannot literally run here, give the exact run or deploy commands instead of explaining that you cannot run it. Do not refer the user to a previous answer in place of delivering the complete thing in this answer.';
const AGENT_LAST_STEP = 'This is your last step. Answer now in plain text (no JSON and no Markdown emphasis characters) in the user language using the sources above. If the sources do not cover part of the question, say so instead of inventing details.';
const AGENT_BUILD_DELIVERY = 'Correction: this is a build or create request. Do not search the web for it and do not use the task sentence as a search query. Answer now in plain text in the user language (no JSON, no Markdown emphasis characters) and deliver the complete requested thing in this answer: full code, exact commands, and file contents ready to copy and run, organized by file name when more than one file is needed. Do not refer the user to a previous answer instead of delivering it here, do not list abilities or inabilities, and do not ask whether the user agrees. For an Android app or APK request, state in one short sentence in the user language that this chat has no Android SDK, JDK, or Gradle execution environment and cannot compile or attach an APK, then deliver all project files in this answer and the exact external build commands for a machine or build service with JDK 17, Android SDK, and the Gradle wrapper: ./gradlew assembleDebug from the gradlew directory for debug, or ./gradlew assembleRelease for release. Never claim the tools were installed or the build was run here. If the user explicitly asked for an actual built APK to be delivered, output only the build_app JSON action with the complete Expo React Native project files instead of plain text, because the build server compiles it. Otherwise deliver plain text as above.';

const AGENT_BUDGET_MSG = 'Agent step budget exhausted before a final answer was produced. Sources collected so far are listed below.';

const TRIVIAL_AGENT_TURNS = new Set([
  'hi', 'hello', 'hey', 'thanks', 'thank you', 'ok', 'okay', 'yes', 'no', 'test', 'testing',
  'سلام', 'السلام عليكم', 'السلام عليكم ورحمة الله', 'مرحبا', 'أهلا', 'اهلا', 'أهلاً', 'هلا',
  'شكرا', 'شكراً', 'تمام', 'نعم', 'لا', 'من انت', 'من أنت', 'انت من', 'ما اسمك', 'كيف حالك', 'اخبارك', 'أخبارك',
  'تجربة', 'اختبار', 'السلام',
]);

function lastUserText(messages) {
  for (let i = messages.length - 1; i >= 0; i--) {
    if (messages[i].role === 'user') return messages[i].content;
  }
  return '';
}

function isTrivialAgentTurn(text) {
  const normalized = String(text || '')
    .trim()
    .toLowerCase()
    .replace(/[?.!؟،,؛:]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
  if (!normalized) return true;
  if (TRIVIAL_AGENT_TURNS.has(normalized)) return true;
  return false;
}

function normalizeForAgentMatch(text) {
  return String(text || '')
    .toLowerCase()
    .replace(/[أإآ]/g, 'ا')
    .replace(/ة/g, 'ه')
    .replace(/ى/g, 'ي')
    .replace(/[ً-ٰٟ]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

const BUILD_TASK_HINTS = [
  'ابنِ', 'ابني', 'أنشئ', 'انشئ', 'اصنع', 'صمم', 'صلح', 'أصلح', 'اكتب كود', 'اكتب لي كود', 'برمج', 'نفذ', 'نفّذ', 'جهز', 'حضّر', 'حضر',
  'build', 'create', 'make me', 'write code', 'implement', 'fix this', 'code for', 'app for', 'سوي', 'اعمل', 'ابني تطبيق', 'بناء تطبيق', 'flutter', 'fastapi', 'apk',
];

function isBuildTaskTurn(text) {
  const t = normalizeForAgentMatch(text);
  return BUILD_TASK_HINTS.some((h) => t.includes(normalizeForAgentMatch(h)));
}

const INABILITY_PHRASES = [
  'لا أستطيع', 'لا استطيع', 'لا يمكنني', 'لا يمكن لي', 'لا أقدر', 'غير قادر', 'لست قادرا', 'لست قادرًا', 'لا أملك', 'لا املك',
  "i can't", 'i cannot', "i'm unable", 'i am unable', 'unable to', 'not able to',
];

const APPROVAL_ASK_PATTERN = /هل توافق|هل تؤيد|إن وافقت|ان وافقت|إذا وافقت|اذا وافقت|بموافقتك|do you agree|if you agree|if you approve|shall i|should i proceed/i;

function inabilityCount(text) {
  const t = String(text || '').toLowerCase();
  let total = 0;
  for (const phrase of INABILITY_PHRASES) {
    total += t.split(phrase).length - 1;
  }
  return total;
}

function isRefusalStyleFinal(text) {
  if (typeof text !== 'string' || !text.trim()) return false;
  const count = inabilityCount(text);
  if (count >= 2) return true;
  return count >= 1 && APPROVAL_ASK_PATTERN.test(text);
}

function isReferralStyleFinal(text) {
  if (typeof text !== 'string' || !text.trim()) return false;
  const t = normalizeForAgentMatch(text);
  const refersBack =
    t.includes('في الرد السابق') ||
    t.includes('في الرسالة السابقه') ||
    t.includes('كما ذكرت سابقا') ||
    t.includes('كما في الرد السابق') ||
    t.includes('from the previous answer') ||
    t.includes('in the previous answer') ||
    t.includes('see my previous');
  if (!refersBack) return false;
  return !/(from\s+\w+\s+import|import\s+\w+|function\s+\w+\s*\(|def\s+\w+\s*\(|flutter\s+build|npm\s+run|pip\s+install|uvicorn)/.test(text);
}

function shouldForceAgentSearch(messages, state) {
  if (!state || state.searches > 0) return false;
  const last = lastUserText(messages);
  return !!String(last || '').trim() && !isTrivialAgentTurn(last) && !isBuildTaskTurn(last);
}


function parseAgentAction(text) {
  if (typeof text !== 'string') return null;
  const start = text.indexOf('{');
  const end = text.lastIndexOf('}');
  if (start < 0 || end <= start) return null;
  let obj;
  try {
    obj = JSON.parse(text.slice(start, end + 1));
  } catch (e) {
    return null;
  }
  if (!obj || typeof obj !== 'object' || Array.isArray(obj)) return null;
  if (obj.action === 'search') {
    const queries = Array.isArray(obj.queries)
      ? obj.queries
          .filter((q) => typeof q === 'string' && q.trim())
          .map((q) => q.trim().slice(0, MAX_QUERY_CHARS))
          .slice(0, 2)
      : [];
    return queries.length > 0 ? { action: 'search', queries } : null;
  }
  if (obj.action === 'read') {
    const url = typeof obj.url === 'string' ? obj.url.trim() : '';
    return url ? { action: 'read', url: url.slice(0, 1000) } : null;
  }
  if (obj.action === 'build_status') {
    const runId = typeof obj.runId === 'string' || typeof obj.runId === 'number' ? String(obj.runId).trim() : '';
    return /^\d{5,20}$/.test(runId) ? { action: 'build_status', runId } : null;
  }
  if (obj.action === 'build_app') {
    if (!obj.files || typeof obj.files !== 'object' || Array.isArray(obj.files)) return null;
    const files = {};
    for (const entry of Object.entries(obj.files)) {
      const path = entry[0];
      const content = entry[1];
      if (typeof path !== 'string' || typeof content !== 'string') continue;
      if (Object.keys(files).length >= MAX_BUILD_FILES) break;
      files[path.slice(0, 200)] = content.slice(0, MAX_BUILD_FILE_CHARS + 1);
    }
    if (Object.keys(files).length === 0) return null;
    return {
      action: 'build_app',
      appName: typeof obj.appName === 'string' ? obj.appName.trim().slice(0, 80) : '',
      files,
    };
  }
  if (obj.action === 'final' && typeof obj.answer === 'string' && obj.answer.trim()) {
    return { action: 'final', answer: obj.answer.slice(0, MAX_CONTENT_CHARS) };
  }
  return null;
}


const BUILD_ARTIFACT_NAME = 'app-apk';
const BUILD_DEFAULT_REPO = 'haferjejsshs/chatfallback-builds';
const BUILD_WORKFLOW_FILE = 'build-apk.yml';

function buildConfig(env) {
  const token = env && env.GITHUB_TOKEN ? String(env.GITHUB_TOKEN).trim() : '';
  let repo = env && env.GITHUB_BUILD_REPO ? String(env.GITHUB_BUILD_REPO).trim() : BUILD_DEFAULT_REPO;
  if (!/^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(repo)) repo = BUILD_DEFAULT_REPO;
  return { token, repo, configured: Boolean(token) };
}

function sleepMs(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function githubApi(env, method, path, body) {
  const cfg = buildConfig(env);
  if (!cfg.token) return { status: 0, data: null };
  const headers = {
    Authorization: 'Bearer ' + cfg.token,
    Accept: 'application/vnd.github+json',
    'X-GitHub-Api-Version': '2022-11-28',
    'User-Agent': 'chat-fallback-worker/24',
  };
  if (body) headers['Content-Type'] = 'application/json';
  const res = await fetch('https://api.github.com' + path, {
    method,
    headers,
    body: body ? JSON.stringify(body) : undefined,
  });
  const text = await res.text().catch(() => '');
  let data = null;
  if (text) {
    try { data = JSON.parse(text); } catch (e) { data = null; }
  }
  return { status: res.status, data };
}

function sanitizeBuildFiles(rawFiles) {
  const rejected = [];
  const files = [];
  let total = 0;
  if (!rawFiles || typeof rawFiles !== 'object' || Array.isArray(rawFiles)) {
    return { files, rejected: ['invalid_files_object'] };
  }
  for (const entry of Object.entries(rawFiles)) {
    const path = String(entry[0] || '').trim().replace(/\\/g, '/');
    const content = entry[1];
    const reject = (why) => rejected.push(path + ' (' + why + ')');
    if (!path || path.length > 180) { reject('bad_path'); continue; }
    if (path.startsWith('/') || path.indexOf('\0') >= 0) { reject('bad_path'); continue; }
    const parts = path.split('/');
    if (parts.some((part) => !part || part === '.' || part === '..')) { reject('bad_path'); continue; }
    const lowerParts = parts.map((part) => part.toLowerCase());
    if (
      lowerParts[0] === '.github' ||
      lowerParts.indexOf('.git') >= 0 ||
      lowerParts.indexOf('node_modules') >= 0 ||
      lowerParts.indexOf('android') >= 0 ||
      lowerParts.indexOf('ios') >= 0
    ) { reject('blocked_path'); continue; }
    const base = lowerParts[lowerParts.length - 1];
    if (base.startsWith('.env')) { reject('env_file'); continue; }
    if (typeof content !== 'string') { reject('not_text'); continue; }
    if (content.length > MAX_BUILD_FILE_CHARS) { reject('too_large'); continue; }
    total += content.length;
    if (total > MAX_BUILD_TOTAL_CHARS) { reject('total_too_large'); continue; }
    if (files.length >= MAX_BUILD_FILES) { reject('too_many_files'); continue; }
    files.push({ path, content });
  }
  const paths = new Set(files.map((file) => file.path));
  const hasEntry = ['App.js', 'app.js', 'App.tsx', 'app.tsx', 'index.js'].some((name) => paths.has(name));
  if (!paths.has('package.json') || !hasEntry) {
    return { files: [], rejected: rejected.concat(['missing_package_or_entry']) };
  }
  const placeholderRe = /your[-_]?server|your[-_]?api|your[-_]?domain|your[-_]?website|example\.com|https?:\/\/(localhost|127\.0\.0\.1)([:/]|$)/i;
  const placeholderFiles = files.filter((file) => placeholderRe.test(file.content)).map((file) => file.path);
  if (placeholderFiles.length) {
    return { files: [], rejected: rejected.concat(['placeholder_server_url:' + placeholderFiles.join(',')]), placeholder: true };
  }
  const pkgText = (files.find((file) => file.path === 'package.json') || {}).content || '';
  const allText = files.map((file) => file.content).join('\n');
  const pickerRe = /getDocumentAsync|getImageAsync|launchImageLibraryAsync|launchCameraAsync|DocumentPicker|ImagePicker|getAudioAsync/;
  const successClaimRe = /تمت المعالجة بنجاح|تمت معالجته بنجاح|نجحت المعالجة|معالجة محلي|يتم (?:دمج|معالجة)|تم بنجاح|Dubbing complete|Processing complete|processing complete|dubbing complete/i;
  const capabilityRe = /expo-av|expo-speech|expo-file-system|expo-sharing|expo-image-manipulator|ffmpeg-kit|react-native-ffmpeg|Audio\.Recording|Speech\.speak|createAudioPlayer|useVideoPlayer|shareAsync|readAsStringAsync|getInfoAsync/;
  const tagCapabilityRe = new RegExp(String.fromCharCode(60) + '(Video|Image)[\\s>]');
  const mentionsFfmpeg = /ffmpeg/i.test(allText);
  const fakeFfmpegClaim = mentionsFfmpeg && !/ffmpeg/i.test(pkgText) && (successClaimRe.test(allText) || pickerRe.test(allText));
  const fakePickerSuccess = pickerRe.test(allText) && successClaimRe.test(allText) && !capabilityRe.test(allText) && !tagCapabilityRe.test(allText);
  if (fakeFfmpegClaim || fakePickerSuccess) {
    const fakeFiles = files.filter((file) => successClaimRe.test(file.content) || /ffmpeg/i.test(file.content)).map((file) => file.path);
    return { files: [], rejected: rejected.concat(['fake_success_stub:' + (fakeFiles.join(',') || 'App.js')]), fakeStub: true };
  }
  return { files, rejected };
}


function validateBuildQuality(files, requestText, appName) {
  const issues = [];
  const add = (code) => { if (issues.indexOf(code) === -1) issues.push(code); };
  const list = Array.isArray(files) ? files : [];
  const codeFiles = list.filter((file) => /\.(js|jsx|ts|tsx)$/i.test(file.path));
  const allCode = codeFiles.map((file) => file.content).join("\n");
  const codeNoBlockComments = allCode.replace(/\/\*[\s\S]*?\*\//g, "");
  const lt = String.fromCharCode(60);
  const pkgFile = list.find((file) => file.path === "package.json") || null;
  let pkg = {};
  if (pkgFile) {
    try { pkg = JSON.parse(pkgFile.content); } catch (e) { add("invalid_package_json"); pkg = {}; }
  } else {
    add("invalid_package_json");
  }
  const depVersions = {};
  const collectDeps = (obj) => {
    if (obj && typeof obj === "object" && !Array.isArray(obj)) {
      for (const entry of Object.entries(obj)) depVersions[entry[0]] = String(entry[1] || "");
    }
  };
  collectDeps(pkg.dependencies);
  collectDeps(pkg.devDependencies);
  const deps = new Set(Object.keys(depVersions));
  for (const dep of Object.keys(depVersions)) {
    const version = depVersions[dep].trim();
    if (!version || /^(latest|\*|x)$/i.test(version)) add("unpinned_dependency:" + dep);
  }
  const packageNameOf = (spec) => {
    if (!spec || spec.charAt(0) === "." || spec.charAt(0) === "/") return "";
    const parts = spec.split("/");
    if (spec.charAt(0) === "@") return parts.slice(0, 2).join("/");
    return parts[0] || "";
  };
  const importSpecs = [];
  const importRe = /import\s+(?:type\s+)?(?:[^'";]*?\s+from\s+)?['"]([^'"]+)['"]/g;
  let match;
  while ((match = importRe.exec(allCode)) !== null) importSpecs.push(match[1]);
  const requireRe = /require\(\s*['"]([^'"]+)['"]\s*\)/g;
  while ((match = requireRe.exec(allCode)) !== null) importSpecs.push(match[1]);
  const corePackages = new Set(["react", "react-native", "expo"]);
  for (const spec of importSpecs) {
    const name = packageNameOf(spec);
    if (name && !deps.has(name) && !corePackages.has(name)) add("missing_dependency:" + name);
  }
  const defined = new Set();
  const definedRe = /(?:function\s+|const\s+|let\s+|var\s+|class\s+)([A-Za-z_$][\w$]*)/g;
  while ((match = definedRe.exec(allCode)) !== null) defined.add(match[1]);
  const destructureRe = /(?:const|let|var)\s*\[([^\]]*)\]/g;
  while ((match = destructureRe.exec(allCode)) !== null) {
    for (const part of match[1].split(",")) {
      const clean = part.trim().split("=")[0].trim();
      if (/^[A-Za-z_$][\w$]*$/.test(clean)) defined.add(clean);
    }
  }
  const keywords = new Set(["if", "for", "while", "switch", "catch", "return", "else", "function", "async", "await", "new", "typeof"]);
  const methodRe = /(?:^|\n)\s*(?:async\s+)?([A-Za-z_$][\w$]*)\s*\([^)\n]*\)\s*\{/g;
  while ((match = methodRe.exec(allCode)) !== null) {
    if (!keywords.has(match[1])) defined.add(match[1]);
  }
  const importStmtRe = /import\s+([^'";]+?)\s+from\s+['"][^'"]+['"]/g;
  while ((match = importStmtRe.exec(allCode)) !== null) {
    const clause = match[1];
    const ns = clause.match(/\*\s+as\s+([A-Za-z_$][\w$]*)/);
    if (ns) defined.add(ns[1]);
    const named = clause.match(/\{([^}]*)\}/);
    if (named) {
      for (const part of named[1].split(",")) {
        const clean = part.trim().replace(/^type\s+/, "");
        if (!clean) continue;
        const local = clean.split(/\s+as\s+/).pop().trim();
        if (/^[A-Za-z_$][\w$]*$/.test(local)) defined.add(local);
      }
    }
    const def = clause.trim().match(/^([A-Za-z_$][\w$]*)/);
    if (def && def[1] !== "type") defined.add(def[1]);
  }
  const handlerRe = /on(?:Press|Click|LongPress)\s*[:=]\s*(?:\{\s*)?([A-Za-z_$][\w$]*)/g;
  while ((match = handlerRe.exec(allCode)) !== null) {
    const name = match[1];
    if (name === "async" || name === "function" || name === "this") continue;
    if (!defined.has(name)) add("unresolved_handler:" + name);
  }
  const hasVideoPlayback = (() => {
    const tagRe = new RegExp(lt + "Video\\b[\\s\\S]{0,350}?source\\s*=", "g");
    if (tagRe.test(allCode)) return true;
    const createRe = /createElement\(\s*Video\b[\s\S]{0,350}?source\s*:/g;
    if (createRe.test(allCode)) return true;
    return /useVideoPlayer\s*\(/.test(allCode);
  })();
  const hasImageRender = (() => {
    const tagRe = new RegExp(lt + "Image\\b[\\s\\S]{0,350}?source\\s*=", "g");
    if (tagRe.test(allCode)) return true;
    return /createElement\(\s*Image\b[\s\S]{0,350}?source\s*:/.test(allCode);
  })();
  const mediaTagRe = new RegExp(lt + "(Video|Image|Camera|CameraView)\\b");
  const hasMediaUi = mediaTagRe.test(allCode) || /createElement\(\s*(Video|Image|Camera|CameraView)\b/.test(allCode);
  const interactiveRe = /TouchableOpacity|TouchableHighlight|Pressable|\bButton\b|TextInput|\bSwitch\b|\bSlider\b|FlatList|SectionList/;
  if (!interactiveRe.test(allCode) && !hasMediaUi) add("no_interactive_ui");
  if (/ActivityIndicator/.test(allCode) && !interactiveRe.test(allCode) && !hasMediaUi) add("spinner_only_ui");
  const pickerRe = /getDocumentAsync|getImageAsync|launchImageLibraryAsync|launchCameraAsync|DocumentPicker|ImagePicker/;
  const pickerResultRe = /\.assets\b|\bassets\s*\[|\.uri\b|\.fileName\b|result\.cancelled|asset\.uri|file\.uri/;
  const pickerUseRe = /\.assets\b|\bassets\s*\[|\.uri\b|source\s*[:=]|shareAsync\(|readAsStringAsync\(|writeAsStringAsync\(|getInfoAsync\(|loadAsync\(|playAsync\(|Speech\.speak\(|Audio\.Recording|createAudioPlayer\(|useVideoPlayer\(|manipulateAsync\(/;
  const processOpRe = /Speech\.speak\(|Audio\.Recording|createAudioPlayer\(|useAudioPlayer\(|useVideoPlayer\(|loadAsync\(|playAsync\(|startAsync\(|stopAndUnloadAsync\(|readAsStringAsync\(|writeAsStringAsync\(|getInfoAsync\(|shareAsync\(|manipulateAsync\(/;
  if (pickerRe.test(allCode) && !pickerResultRe.test(allCode) && !pickerUseRe.test(allCode)) add("picker_result_unused");
  const successWordsRe = /تمت المعالجة|تمت معالجته|نجحت المعالجة|معالجة (?:محلية|محليا|محلي)|تم بنجاح|بنجاح|اكتملت الدبلجة|دبلجة ناجحة|تم الحفظ بنجاح|processing complete|dubbing complete|completed successfully|saved successfully|created successfully|done successfully/i;
  if (pickerRe.test(allCode) && successWordsRe.test(allCode) && !processOpRe.test(allCode) && !hasVideoPlayback) add("picker_fake_success");
  const realOpRe = /FFmpegKit\.execute|DocumentPicker\.|ImagePicker\.|Audio\.Recording|Speech\.speak\(|FileSystem\.|Sharing\.|shareAsync\(|AsyncStorage\.|SecureStore\.|takePictureAsync\(|Location\.|manipulateAsync\(|createAudioPlayer\(|useVideoPlayer\(|loadAsync\(|playAsync\(|startAsync\(|stopAndUnloadAsync\(|readAsStringAsync\(|writeAsStringAsync\(|navigation\.navigate\(|router\.push\(|Linking\.openURL\(|parseFloat\(|Number\(|eval\(/;
  const callRe = /(?:Alert\.alert|set[A-Z][A-Za-z0-9_$]*)\s*\(/g;
  while ((match = callRe.exec(allCode)) !== null) {
    const after = allCode.slice(match.index, match.index + 320);
    if (!successWordsRe.test(after)) continue;
    const around = allCode.slice(Math.max(0, match.index - 700), match.index + 500);
    const hasAwaitCall = /\bawait\s+[A-Za-z_$][\w$.]*\s*\(/.test(around);
    if (!realOpRe.test(around) && !hasAwaitCall && !hasVideoPlayback && !processOpRe.test(around)) {
      add("fake_success_without_operation");
      break;
    }
  }
  if (/ffmpeg/i.test(codeNoBlockComments)) {
    const ffmpegDeps = Array.from(deps).filter((dep) => /ffmpeg/i.test(dep));
    if (!ffmpegDeps.length) add("ffmpeg_claim_without_package");
    else if (!/FFmpegKit|execute\s*\(|getMediaInformation\s*\(/.test(allCode)) add("ffmpeg_package_not_called");
  }
  const sttClaimRe = /(?:speech[- ]to[- ]text|voice recognition|auto transcription|transcribing|جارٍ التفريغ|يتم التفريغ|تفريغ تلقائي)/i;
  if (sttClaimRe.test(codeNoBlockComments)) {
    const hasStt = importSpecs.some((spec) => /whisper|speech-recognition|voice|stt|transcrib/i.test(spec)) || /SpeechRecognition|Whisper|transcribe\s*\(/.test(allCode);
    if (!hasStt) add("unsupported_speech_to_text_claim");
  }
  const intentText = String(requestText || "") + " " + String(appName || "");
  const recordingRe = /Audio\.Recording|stopAndUnloadAsync\s*\(|Recording\.createAsync|new\s+[A-Za-z_$][\w$]*Recording/;
  const dubbingWordsRe = /(دبلج|تعليق صوتي|voice\s*-?\s*over|dubbing|dubber|\bdub\b)/i;
  const wantsDubbing = dubbingWordsRe.test(intentText) || dubbingWordsRe.test(allCode);
  if (wantsDubbing) {
    if (!hasVideoPlayback) add("dubbing_missing_video_playback");
    if (!recordingRe.test(allCode)) add("dubbing_missing_recording");
    const hasFfmpegExport = /FFmpegKit\.execute/.test(allCode);
    if (/FFmpegKit\.executeAsync\s*\(\s*[A-Za-z_$][\w$]*\s*\)\s*;/.test(allCode)) add("ffmpeg_async_no_completion");
    if (!hasFfmpegExport && !/Speech\.speak\s*\(|createAudioPlayer\s*\(|useAudioPlayer\s*\(|\bloadAsync\s*\(|\bplayAsync\s*\(/.test(allCode)) add("dubbing_missing_speech_or_clip_playback");
    const clipPlaybackRe = /Audio\.Sound|Sound\.createAsync|\bloadAsync\s*\(|\bplayAsync\s*\(|createAudioPlayer\s*\(|useAudioPlayer\s*\(/;
    if (!clipPlaybackRe.test(allCode) && !hasFfmpegExport) add("dubbing_missing_clip_playback");
    const capturesRecording = /=\s*await[^;]{0,140}stopAndUnloadAsync\s*\(/.test(allCode) || /\.getURI\s*\(\s*\)/.test(allCode);
    if (/stopAndUnloadAsync\s*\(/.test(allCode) && !capturesRecording) add("recording_result_discarded");
    const speakCalls = allCode.match(/Speech\.speak\s*\([^)]*\)/g) || [];
    const speakUsesVariable = speakCalls.some((call) => !/Speech\.speak\s*\(\s*['"`]/.test(call));
    if (speakCalls.length && !speakUsesVariable) add("hardcoded_speech_text");
  }
  const speakCallsAll = allCode.match(/Speech\.speak\s*\([^)]*\)/g) || [];
  const speakVarAll = speakCallsAll.some((call) => !/Speech\.speak\s*\(\s*['"`]/.test(call));
  if (speakCallsAll.length && !speakVarAll && (wantsDubbing || successWordsRe.test(allCode))) add("hardcoded_speech_text");
  if (/(مشغل فيديو|تشغيل الفيديو|video player|play videos?)/i.test(intentText) && !hasVideoPlayback) add("video_player_missing_playback");
  if (/(مسجل صوت|تسجيل صوت|تسجيل صوتي|audio recorder|voice recorder|record audio|record voice)/i.test(intentText) && !recordingRe.test(allCode)) add("recorder_missing_recording");
  if (/(نطق|يقرأ بصوت|قراءة صوتية|تحويل النص (?:إلى|الى) صوت|text[- ]to[- ]speech|\btts\b|read aloud|speak the text)/i.test(intentText) && !/Speech\.speak\s*\(/.test(allCode)) add("tts_missing_speech");
  if (/(التقاط صورة|تصوير صورة|take a picture|take picture|camera app|تطبيق كاميرا)/i.test(intentText) && !/CameraView|takePictureAsync\s*\(|launchCameraAsync\s*\(/.test(allCode)) add("camera_capture_missing_camera");
  if (/(معرض صور|عارض صور|photo gallery|image viewer|view photos?)/i.test(intentText) && !hasImageRender) add("gallery_missing_image_render");
  if (/(ملاحظات|قائمة مهام|مهام يومية|\bnotes?\b|\btodo\b|to-do)/i.test(intentText) && !/AsyncStorage\.(?:setItem|multiSet)\s*\(|SecureStore\.setItem\s*\(|FileSystem\.writeAsStringAsync\s*\(/.test(allCode)) add("notes_missing_persistence");
  if (/(حاسبة|calculator)/i.test(intentText)) {
    const hasCompute = /(?:parseFloat|Number|eval|Function)\s*\(/.test(allCode);
    const hasOutput = /set[A-Z][A-Za-z0-9_$]*\s*\(/.test(allCode);
    if (!hasCompute || !hasOutput) add("calculator_missing_compute");
  }
  return { ok: issues.length === 0, issues };
}


function normalizeBuildProject(files) {
  const list = (files || []).map((file) => ({ path: file.path, content: file.content }));
  const paths = new Set(list.map((file) => file.path));
  const pkgFile = list.find((file) => file.path === 'package.json') || null;
  let pkg = null;
  if (pkgFile) {
    try { pkg = JSON.parse(pkgFile.content); } catch (e) { pkg = null; }
  }
  const appEntry = ['App.js', 'app.js', 'App.tsx', 'app.tsx'].find((name) => paths.has(name)) || '';
  let injectedIndex = false;
  if (!paths.has('index.js') && appEntry) {
    const importFrom = './' + appEntry.replace(/\.(js|tsx)$/, '');
    list.push({
      path: 'index.js',
      content: "import { registerRootComponent } from 'expo';\nimport App from '" + importFrom + "';\n\nregisterRootComponent(App);\n",
    });
    paths.add('index.js');
    injectedIndex = true;
  }
  if (pkg && typeof pkg === 'object' && !Array.isArray(pkg)) {
    const main = typeof pkg.main === 'string' ? pkg.main.replace(/^\.\//, '') : '';
    const mainExists = main ? paths.has(main) : false;
    const isExpoEntry = main.indexOf('expo/AppEntry') >= 0;
    if ((injectedIndex && main !== 'index.js') || (main && !mainExists && !isExpoEntry)) {
      pkg.main = 'index.js';
      if (pkgFile) pkgFile.content = JSON.stringify(pkg, null, 2) + '\n';
    }
  }
  const appFile = list.find((file) => file.path === 'app.json') || null;
  if (appFile) {
    try {
      const cfg = JSON.parse(appFile.content);
      if (cfg && typeof cfg === 'object' && cfg.expo && typeof cfg.expo === 'object') {
        let changed = false;
        const rawSlug = typeof cfg.expo.slug === 'string' && cfg.expo.slug ? cfg.expo.slug : (pkg && pkg.name ? String(pkg.name) : 'agent-app');
        const slug = rawSlug.toLowerCase().replace(/[^a-z0-9-]+/g, '-').replace(/^-+|-+$/g, '') || 'agent-app';
        if (cfg.expo.slug !== slug) { cfg.expo.slug = slug; changed = true; }
        if (!cfg.expo.android || typeof cfg.expo.android !== 'object' || Array.isArray(cfg.expo.android)) cfg.expo.android = {};
        const pkgName = typeof cfg.expo.android.package === 'string' ? cfg.expo.android.package : '';
        if (!/^[a-zA-Z][a-zA-Z0-9_]*(\.[a-zA-Z][a-zA-Z0-9_]*)+$/.test(pkgName)) {
          cfg.expo.android.package = 'com.chatfallback.' + slug.replace(/[^a-z0-9]/g, '');
          changed = true;
        }
        if (!cfg.expo.name && pkg && pkg.name) { cfg.expo.name = String(pkg.name); changed = true; }
        if (changed) appFile.content = JSON.stringify(cfg, null, 2) + '\n';
      }
    } catch (e) {}
  }
  return list;
}

function parsePriorBuildContext(context) {
  const text = String(context || '');
  let last = null;
  let match = null;
  const re = /BUILD_(STARTED|RUNNING|COMPLETED|FAILED|STATUS_ERROR|UNAVAILABLE)\b/g;
  while ((match = re.exec(text)) !== null) last = match;
  if (!last) return null;
  const tail = text.slice(last.index);
  const runIdMatch = tail.match(/runId=([0-9]+|unknown)/);
  const runUrlMatch = tail.match(/runUrl=(\S+)/);
  const downloadMatch = tail.match(/DOWNLOAD_URL=(\S+)/);
  return {
    state: last[1] === 'STATUS_ERROR' ? 'error' : last[1].toLowerCase(),
    runId: runIdMatch && runIdMatch[1] !== 'unknown' ? runIdMatch[1] : '',
    runUrl: runUrlMatch ? runUrlMatch[1] : '',
    downloadUrl: downloadMatch ? downloadMatch[1] : '',
  };
}

function buildOutcomeFinalText(outcome, action, userText) {
  if (!outcome || outcome.state === 'unavailable') return '';
  const name = (action && action.appName) || outcome.label || 'تطبيقك';
  const runId = outcome.runId ? String(outcome.runId) : '';
  const runUrl = outcome.runUrl || outcome.sourceUrl || '';
  const arabic = /[\u0600-\u06FF]/.test(String(userText || '') + ' ' + name);
  if (outcome.state === 'started') {
    if (!arabic) {
      return 'The automatic Android build for ' + name + ' has started on the build server. The APK is not ready yet.' +
        (runId
          ? '\nRun number: ' + runId + '\nI will check the result automatically and deliver the APK download link here as soon as the build completes; you do not need to write a follow-up. The run link is below.'
          : '\nI will check the result automatically and deliver the download link here as soon as the build completes. The run link is below.');
    }
    return 'بدأ بناء تطبيق ' + name + ' على خادم البناء، والـAPK ليس جاهزًا بعد.' +
      (runId
        ? '\nرقم التشغيل: ' + runId + '\nسأتحقق من النتيجة تلقائيًا وأسلّمك رابط تحميل الـAPK هنا فور اكتمال البناء، دون أن تحتاج لكتابة متابعة. رابط متابعة التشغيل موجود أيضًا أسفل هذه الرسالة.'
        : '\nسأتحقق من النتيجة تلقائيًا وأسلّمك رابط التحميل هنا فور اكتمال البناء. رابط متابعة التشغيل موجود أسفل هذه الرسالة.');
  }
  if (outcome.state === 'running') {
    return arabic
      ? 'بناء الـAPK ما زال جاريًا على خادم البناء ولم يجهز بعد.\nرقم التشغيل: ' + runId + '\nسأواصل التحقق تلقائيًا وأسلّمك رابط التحميل هنا فور اكتماله.'
      : 'The APK build is still running and is not ready yet.\nRun number: ' + runId + '\nI will keep checking automatically and deliver the download link here as soon as it completes.';
  }
  if (outcome.state === 'completed') {
    if (outcome.downloadUrl) {
      return arabic
        ? 'اكتمل بناء الـAPK بنجاح.\nرابط التحميل: ' + outcome.downloadUrl + '\nنفس الرابط موجود أسفل الرسالة كرابط قابل للضغط بعنوان تحميل APK.'
        : 'The APK build completed successfully.\nDownload link: ' + outcome.downloadUrl;
    }
    return arabic
      ? 'اكتمل بناء الـAPK بنجاح على خادم البناء. لم أتمكن من إنشاء رابط تحميل مباشر هنا، لكن ملف الـAPK موجود في نتيجة التشغيل ضمن artifact باسم app-apk:\n' + runUrl
      : 'The APK build completed successfully. The APK artifact named app-apk is on the run page:\n' + runUrl;
  }
  if (outcome.state === 'artifact_missing') {
    return arabic
      ? 'أظهر GitHub أن البناء نجح، لكن لم أجد ملف APK مرفقًا بنتيجة التشغيل، لذلك لا أستطيع إعطاء رابط تحميل ولا أدّعي أن التطبيق جاهز.\nرابط التشغيل: ' + runUrl
      : 'GitHub reported a successful build, but no APK artifact was found for this run, so I cannot give a download link or claim the APK is ready.\nRun link: ' + runUrl;
  }
  if (outcome.state === 'failed') {
    return arabic
      ? 'فشل بناء الـAPK على خادم البناء' + (runId ? ' في التشغيل ' + runId : '') + '.\nرابط سجل التشغيل: ' + runUrl + '\nلا أختلق سببًا للفشل، فالتفاصيل الكاملة في السجل.'
      : 'The APK build failed on the build server' + (runId ? ' (run ' + runId + ')' : '') + '.\nRun log: ' + runUrl;
  }
  if (outcome.state === 'error') {
    return arabic
      ? 'تعذر عليّ تأكيد حالة البناء الآن' + (runId ? ' للتشغيل ' + runId : '') + '.\nسأفحص نفس التشغيل من جديد عند سؤالك وين التطبيق، ولن أختلق حالة قبل التحقق.'
      : 'I could not confirm the build state right now' + (runId ? ' for run ' + runId : '') + '.\nAsk where the app is and I will check the same run again; I will not invent a state before checking.';
  }
  return '';
}

function buildFilesFinalText(action) {
  const sanitized = sanitizeBuildFiles(action && action.files ? action.files : {});
  const parts = ['أداة البناء التلقائي غير مهيأة أو تعذر بدء البناء من هنا، لذلك هذه ملفات المشروع كاملة لتبنيها على أي جهاز أو خدمة بناء فيها JDK 17 وAndroid SDK وGradle wrapper.'];
  for (const file of sanitized.files) parts.push(file.path + '\n' + file.content);
  parts.push('أوامر البناء بعد توليد الغلاف الأصلي: من مجلد المشروع نفذ ./gradlew assembleDebug للنسخة التجريبية، أو ./gradlew assembleRelease للنسخة النهائية.');
  return parts.join('\n\n');
}

function isBuildWhereIntent(text) {
  const v = String(text || '');
  const whereWord = /(وين|فين|أين|وينه|وينها|وينهه)/.test(v);
  const appWord = /(تطبيق|APK|ابك|تحميل|رابط|نتيجة|بناء)/i.test(v);
  const buildImperative = /(ابني|ابنِ|أنشئ|انشئ|اصنع|صمم|سوي|اعمل|build|create|make me|implement)/i.test(v);
  if (buildImperative && !whereWord) return false;
  if (whereWord && appWord) return true;
  if (/^\s*(وينه|فينه|وينها|وينهه)\s*[؟?]?\s*$/.test(v)) return true;
  if (/(اكتمل البناء|خلص البناء|سلمني|سلم التطبيق|رابط تحميل)/.test(v)) return true;
  if (/(تطبيق|APK|ابك).{0,12}(جاهز|اكتمل|خلص)|(جاهز|اكتمل).{0,12}(تطبيق|APK|البناء)/.test(v)) return true;
  if (/\b(where is|is it ready|deliver me|deliver the|download link)\b/i.test(v) && /\b(app|apk|build|download|link)\b/i.test(v)) return true;
  return false;
}

function matchBuildStatusRunId(messages, currentText) {
  if (!isBuildWhereIntent(currentText)) return '';
  const list = Array.isArray(messages) ? messages : [];
  let lastUserIndex = -1;
  for (let i = list.length - 1; i >= 0; i--) {
    if (list[i] && list[i].role === 'user') { lastUserIndex = i; break; }
  }
  if (lastUserIndex === -1) return '';
  for (let i = lastUserIndex - 1; i >= 0; i--) {
    const m = list[i];
    if (!m || m.role !== 'assistant') continue;
    const t = String(m.content || '');
    if (!/(بناء|تشغيل|APK|build|run|تحميل)/i.test(t)) continue;
    const mm = t.match(/(?:رقم التشغيل|Run number|runId)[:\s]*(\d{9,20})/) || t.match(/\b(\d{9,20})\b/);
    if (mm) return mm[1];
  }
  return '';
}

function matchBuildFollowUp(text) {
  const value = String(text || '');
  let match = value.match(/(?:تابع|تحقق من|واصل|حالة)\s+البناء\D{0,24}?(\d{6,20})/);
  if (match) return match[1];
  match = value.match(/build\s*(?:status|run)?\D{0,12}?(\d{6,20})/i);
  return match ? match[1] : '';
}

async function hmacSha256Hex(secret, message) {
  const enc = new TextEncoder();
  const key = await crypto.subtle.importKey('raw', enc.encode(secret), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']);
  const mac = await crypto.subtle.sign('HMAC', key, enc.encode(message));
  return Array.from(new Uint8Array(mac)).map((byte) => byte.toString(16).padStart(2, '0')).join('');
}

async function signBuildDownloadUrl(env, origin, runId) {
  const secret = env && (env.BUILD_LINK_SECRET || env.CLIENT_TOKEN) ? String(env.BUILD_LINK_SECRET || env.CLIENT_TOKEN) : '';
  if (!secret || !origin) return '';
  const exp = Math.floor(Date.now() / 1000) + 7 * 24 * 60 * 60;
  const sig = await hmacSha256Hex(secret, String(runId) + '.' + exp);
  return origin + '/build-download?run=' + encodeURIComponent(runId) + '&exp=' + exp + '&sig=' + sig;
}

function buildUnavailableBlock(reason, rejected) {
  return (
    'BUILD_UNAVAILABLE reason=' + reason + ' rejectedFiles=' + (rejected && rejected.length ? rejected.join(', ') : 'none') +
    '. The automatic Android build did not start. Instruction: finish now in the user language with the complete project files organized by filename and the exact external build commands for a machine or build service with JDK 17, Android SDK and the Gradle wrapper: ./gradlew assembleDebug for debug or ./gradlew assembleRelease for release. Say in one short sentence that the automatic build is not set up or could not start here. Never claim an APK was built or attached.'
  );
}

const DUBBER_TEMPLATE_APP_JS = `import React, { useState } from 'react';
import { Alert, Button, ScrollView, StyleSheet, Text, TextInput, View } from 'react-native';
import { Audio, Video } from 'expo-av';
import * as DocumentPicker from 'expo-document-picker';
import * as FileSystem from 'expo-file-system';
import * as Sharing from 'expo-sharing';
import * as Speech from 'expo-speech';
import { FFmpegKit, ReturnCode } from 'ffmpeg-kit-react-native';

export default function App() {
  const [videoPath, setVideoPath] = useState(null);
  const [videoUri, setVideoUri] = useState(null);
  const [subtitle, setSubtitle] = useState('');
  const [recording, setRecording] = useState(null);
  const [clips, setClips] = useState([]);
  const [busy, setBusy] = useState(false);
  const [dubbedUri, setDubbedUri] = useState(null);
  const [status, setStatus] = useState('اختر فيديو ثم سجّل صوتك ثم أنشئ الفيديو المدبلج.');

  const pickVideo = async () => {
    try {
      const result = await DocumentPicker.getDocumentAsync({ type: 'video/*', copyToCacheDirectory: true });
      if (result.canceled) return;
      const asset = result.assets[0];
      let localPath = asset.uri;
      if (!asset.uri.startsWith('file://')) {
        localPath = FileSystem.documentDirectory + 'input-video.mp4';
        await FileSystem.copyAsync({ from: asset.uri, to: localPath });
      }
      setVideoPath(localPath);
      setVideoUri(asset.uri);
      setDubbedUri(null);
      setStatus('تم اختيار الفيديو. سجّل صوتك ثم اضغط إنشاء الفيديو المدبلج.');
    } catch (e) {
      Alert.alert('خطأ', 'تعذر اختيار الفيديو');
    }
  };

  const startRecording = async () => {
    try {
      const permission = await Audio.requestPermissionsAsync();
      if (!permission.granted) {
        Alert.alert('تنبيه', 'يلزم إذن الميكروفون للتسجيل');
        return;
      }
      await Audio.setAudioModeAsync({ allowsRecordingIOS: true, playsInSilentModeIOS: true });
      const rec = new Audio.Recording();
      await rec.prepareToRecordAsync(Audio.RECORDING_OPTIONS_PRESET_HIGH_QUALITY);
      await rec.startAsync();
      setRecording(rec);
      setStatus('التسجيل جارٍ الآن. تكلّم ثم أوقف التسجيل.');
    } catch (e) {
      Alert.alert('خطأ', 'تعذر بدء التسجيل');
    }
  };

  const stopRecording = async () => {
    try {
      const rec = recording;
      if (!rec) return;
      const stopped = await rec.stopAndUnloadAsync();
      const clipUri = (stopped && stopped.uri) || rec.getURI();
      setRecording(null);
      if (clipUri) {
        setClips((prev) => prev.concat([{ uri: clipUri }]));
        setStatus('تم حفظ المقطع الصوتي. يمكنك إنشاء الفيديو المدبلج الآن.');
      }
    } catch (e) {
      Alert.alert('خطأ', 'تعذر إيقاف التسجيل');
    }
  };

  const playLastClip = async () => {
    const clip = clips[clips.length - 1];
    if (!clip) {
      Alert.alert('تنبيه', 'سجّل مقطعًا صوتيًا أولًا');
      return;
    }
    try {
      const sound = new Audio.Sound();
      await sound.loadAsync({ uri: clip.uri });
      await sound.playAsync();
    } catch (e) {
      Alert.alert('خطأ', 'تعذر تشغيل المقطع');
    }
  };

  const speakLine = () => {
    const spokenText = subtitle.trim();
    if (!spokenText) {
      Alert.alert('تنبيه', 'اكتب النص أولًا في خانة النص');
      return;
    }
    Speech.speak(spokenText, { language: 'ar' });
  };

  const createDubbedVideo = async () => {
    const clip = clips[clips.length - 1];
    if (!videoPath) {
      Alert.alert('تنبيه', 'اختر فيديو أولًا');
      return;
    }
    if (!clip) {
      Alert.alert('تنبيه', 'سجّل صوتك أولًا ثم أنشئ الفيديو المدبلج');
      return;
    }
    try {
      setBusy(true);
      setStatus('جارٍ إنشاء الفيديو المدبلج داخل الهاتف...');
      const outputPath = FileSystem.documentDirectory + 'dubbed-video.mp4';
      const command = '-y -i "' + videoPath + '" -i "' + clip.uri + '" -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -shortest "' + outputPath + '"';
      const session = await new Promise((resolve) => { FFmpegKit.executeAsync(command, (completedSession) => resolve(completedSession)); });
      const returnCode = await session.getReturnCode();
      if (ReturnCode.isSuccess(returnCode)) {
        setDubbedUri(outputPath);
        setStatus('تم إنشاء الفيديو المدبلج. شغّله أو شاركه من الأسفل.');
        Alert.alert('تم', 'تم إنشاء الفيديو المدبلج');
      } else {
        const logs = await session.getAllLogsAsString();
        setStatus('فشل إنشاء الفيديو المدبلج. آخر التفاصيل: ' + String(logs || '').slice(-300));
        Alert.alert('خطأ', 'فشل إنشاء الفيديو المدبلج');
      }
    } catch (e) {
      setStatus('فشل إنشاء الفيديو المدبلج');
      Alert.alert('خطأ', 'فشل إنشاء الفيديو المدبلج');
    }
    setBusy(false);
  };

  const shareDubbed = async () => {
    if (!dubbedUri) {
      Alert.alert('تنبيه', 'أنشئ الفيديو المدبلج أولًا');
      return;
    }
    await Sharing.shareAsync(dubbedUri);
  };

  const shownUri = dubbedUri || videoUri;
  return React.createElement(
    ScrollView,
    { style: styles.container },
    React.createElement(Text, { style: styles.title }, 'Video Dubber'),
    shownUri
      ? React.createElement(Video, { source: { uri: shownUri }, style: styles.video, useNativeControls: true })
      : React.createElement(Text, { style: styles.meta }, 'لا يوجد فيديو بعد. اختر فيديو للبدء.'),
    React.createElement(TextInput, { style: styles.input, value: subtitle, onChangeText: setSubtitle, placeholder: 'اكتب نص النطق للتشغيل الصوتي' }),
    React.createElement(Button, { title: 'اختيار فيديو', onPress: pickVideo }),
    React.createElement(Button, { title: recording ? 'إيقاف التسجيل وحفظ المقطع' : 'بدء التسجيل', onPress: recording ? stopRecording : startRecording }),
    React.createElement(Button, { title: 'تشغيل آخر مقطع صوتي', onPress: playLastClip }),
    React.createElement(Button, { title: 'نطق النص', onPress: speakLine }),
    React.createElement(Text, { style: styles.meta }, clips.length + ' مقطع صوتي مسجل'),
    React.createElement(Button, { title: busy ? 'جارٍ الإنشاء...' : 'إنشاء الفيديو المدبلج', onPress: createDubbedVideo }),
    React.createElement(Button, { title: 'مشاركة الفيديو المدبلج', onPress: shareDubbed }),
    React.createElement(Text, { style: styles.meta }, status),
    React.createElement(Text, { style: styles.meta }, 'التصدير يدمج آخر مقطع صوتي مسجل داخل الفيديو لينشئ ملف فيديو مدبلجًا. النص المنطوق بجهاز الهاتف للتشغيل فقط ولا يُحفظ داخل الملف.')
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, padding: 16, backgroundColor: '#ffffff' },
  title: { fontSize: 24, fontWeight: 'bold', marginBottom: 12, textAlign: 'center' },
  video: { width: '100%', height: 240, backgroundColor: '#000000', marginBottom: 12 },
  input: { borderWidth: 1, borderColor: '#999999', borderRadius: 6, padding: 10, marginBottom: 12 },
  meta: { fontSize: 14, color: '#555555', marginTop: 10, marginBottom: 10, textAlign: 'center' },
});
`;
function dubberTemplateAction(appName) {
  const safeName = String(appName || 'VideoDubber').slice(0, 60) || 'VideoDubber';
  return {
    action: 'build_app',
    appName: safeName,
    files: {
      'App.js': DUBBER_TEMPLATE_APP_JS,
      'package.json': JSON.stringify({ name: 'video-dubber', version: '1.0.0', main: 'index.js', scripts: { start: 'expo start' }, dependencies: { expo: '~52.0.0', react: '18.3.1', 'react-native': '0.76.9', '@babel/core': '^7.20.0', 'babel-preset-expo': '~12.0.0', 'expo-asset': '~11.0.5', 'expo-av': '~15.0.1', 'expo-document-picker': '~13.0.3', 'expo-file-system': '~18.0.5', 'expo-sharing': '~13.0.1', 'expo-speech': '~13.0.0', 'ffmpeg-kit-react-native': '6.0.2' } }, null, 2),
      'app.json': JSON.stringify({ expo: { name: safeName, slug: 'video-dubber-studio', version: '1.0.0', orientation: 'portrait', scheme: 'videodubber', android: { package: 'com.chatfallback.videodubber' } } }, null, 2),
      'babel.config.js': ['module.exports = function (api) {', '  api.cache(true);', '  return { presets: [\'babel-preset-expo\'] };', '};'].join(String.fromCharCode(10)) + String.fromCharCode(10),
      'index.js': ['import { registerRootComponent } from \'expo\';', 'import App from \'./App\';', 'registerRootComponent(App);'].join(String.fromCharCode(10)) + String.fromCharCode(10),
    },
  };
}
async function startAgentBuild(env, action, origin, requestText) {
  const cfg = buildConfig(env);
  const unavailable = (reason, rejected) => ({
    ok: false, state: 'unavailable', reason, runId: '', runUrl: '', sourceUrl: '', sourceTitle: '', label: 'بناء تطبيق أندرويد',
    contextBlock: buildUnavailableBlock(reason, rejected),
  });
  const sanitized = sanitizeBuildFiles(action.files);
  if (sanitized.placeholder) {
    return {
      ok: false, state: 'rejected', reason: 'placeholder_server_url', runId: '', runUrl: '', sourceUrl: '', sourceTitle: '', label: action.appName || 'بناء تطبيق أندرويد',
      contextBlock:
        'BUILD_REJECTED reason=placeholder_server_url rejectedFiles=' + sanitized.rejected.join(', ') +
        '. No build was started and no GitHub calls were made. Instruction: do not finish and do not explain limitations as the whole answer. Immediately output build_app again with a complete rewritten project: remove every placeholder or invented endpoint (your-server-url.com, api.yourserver.com, your-domain, example.com, localhost API) and every upload-only stub. Every feature must work completely on the phone offline using only the Expo packages included in package.json with exact SDK 52 versions (expo-av playback/recording, expo-speech text-to-speech, expo-file-system, expo-sharing, AsyncStorage, expo-image-picker, expo-camera, expo-location). If the original request needs a backend or a speech-to-text or translation service, implement the closest complete on-device behavior instead and mention that single limit in one short sentence after the build starts. Merging a recorded clip into a video file is available on-device with ffmpeg-kit-react-native 6.0.2: use FFmpegKit.executeAsync with a completion callback awaited before any getReturnCode read (never bare-await executeAsync, which resolves at start) with real expo-file-system paths (map video stream from the picked video and audio stream from the captured recording, -c:v copy -c:a aac -shortest), check ReturnCode.isSuccess on the completed session, then play and share the created file. Never invent a URL the user did not give exactly.',
    };
  }
  if (sanitized.fakeStub) {
    return {
      ok: false, state: 'rejected', reason: 'fake_success_stub', runId: '', runUrl: '', sourceUrl: '', sourceTitle: '', label: action.appName || 'بناء تطبيق أندرويد',
      contextBlock:
        'BUILD_REJECTED reason=fake_success_stub rejectedFiles=' + sanitized.rejected.join(', ') +
        '. No build was started and no GitHub calls were made. Instruction: do not finish and do not explain limitations as the whole answer. Immediately output build_app again with a complete rewritten project that actually uses the picked file: never pick a video, document, or image and then show a processing-complete or success alert without playing, opening, recording over, reading, converting, or sharing that file with a real imported library; that fake local processing stub is rejected even with no URL. Never mention FFmpeg unless a real ffmpeg package is included in package.json and actually called in code. For a video dubbing app use expo-av plus ffmpeg-kit-react-native 6.0.2: play the picked video in a Video component, record voice clips with Audio.Recording capturing each finished URI into state, merge the last recorded clip into a created dubbed video file with FFmpegKit.executeAsync awaited to completion through its completion callback (never bare-await then read getReturnCode) using real expo-file-system paths and a ReturnCode.isSuccess check on the completed session, play clip previews with Audio.Sound, use expo-speech only for lines that play aloud, render the picked file and the created file in the UI, and share the created file with expo-sharing. Every imported package must be in package.json with an exact Expo SDK 52 version.',
    };
  }
  if (!cfg.configured) return unavailable('build_not_configured');
  if (sanitized.files.length === 0) return unavailable('invalid_project_files', sanitized.rejected);
  const quality = validateBuildQuality(sanitized.files, requestText || "", action.appName || "");
  if (!quality.ok) {
    return {
      ok: false, state: "rejected", reason: "incomplete_app", issues: quality.issues, runId: "", runUrl: "", sourceUrl: "", sourceTitle: "", label: action.appName || "بناء تطبيق أندرويد",
      contextBlock:
        "BUILD_REJECTED reason=incomplete_app issues=" + quality.issues.join(",") + " rejectedFiles=" + sanitized.rejected.join(", ") +
        ". No build was started and no GitHub calls were made for this project. Instruction: do not finish and do not explain limitations as the whole answer. Immediately output build_app again with a complete rewritten project that fixes every listed issue: declare every imported package in package.json with an exact version, define every onPress handler used in the UI and make it perform a real operation, render or actually play, read, record, or share any picked file result, never show a success or processing-complete message without a real implemented operation behind it, and invoke the real capability for the requested app type in code (for dubbing, whenever the generated app itself presents as a dubber even if the user request was generic: a Video with source, Audio.Recording whose finished clip URI you capture from stopAndUnloadAsync or getURI and store in state, and either playback of the captured clip with Audio.Sound loadAsync and playAsync or a real FFmpegKit.executeAsync merge of that clip into a created output video file awaited to completion through its completion callback (ffmpeg-kit-react-native 6.0.2, real expo-file-system paths, ReturnCode.isSuccess check on the completed session, then play and share the created file), plus any Speech.speak with text from user input or state and never a hardcoded literal or a success alert for processing that did not happen; for a video player: a Video with source; for notes: AsyncStorage persistence). An unused import, a comment naming a library, or a return-null screen does not count as implementation.",
    };
  }

  try {
    const refRes = await githubApi(env, 'GET', '/repos/' + cfg.repo + '/git/ref/heads/main');
    if (refRes.status !== 200 || !refRes.data || !refRes.data.object || !refRes.data.object.sha) {
      return unavailable('github_ref_failed_' + refRes.status, sanitized.rejected);
    }
    const headSha = refRes.data.object.sha;
    const commitRes = await githubApi(env, 'GET', '/repos/' + cfg.repo + '/git/commits/' + headSha);
    if (commitRes.status !== 200 || !commitRes.data || !commitRes.data.tree || !commitRes.data.tree.sha) {
      return unavailable('github_commit_failed_' + commitRes.status, sanitized.rejected);
    }
    const projectFiles = normalizeBuildProject(sanitized.files);
    const treeRes = await githubApi(env, 'POST', '/repos/' + cfg.repo + '/git/trees', {
      base_tree: commitRes.data.tree.sha,
      tree: projectFiles.map((file) => ({ path: file.path, mode: '100644', type: 'blob', content: file.content })),
    });
    if (treeRes.status !== 201 || !treeRes.data || !treeRes.data.sha) {
      return unavailable('github_tree_failed_' + treeRes.status, sanitized.rejected);
    }
    const newCommitRes = await githubApi(env, 'POST', '/repos/' + cfg.repo + '/git/commits', {
      message: (action.repairOfRunId ? 'Agent repair of run ' + action.repairOfRunId + ' for ' : 'Agent build ') + (action.appName || 'app'),
      tree: treeRes.data.sha,
      parents: [headSha],
    });
    if (newCommitRes.status !== 201 || !newCommitRes.data || !newCommitRes.data.sha) {
      return unavailable('github_new_commit_failed_' + newCommitRes.status, sanitized.rejected);
    }
    const commitSha = newCommitRes.data.sha;
    const stamp = Date.now().toString(36) + Math.floor(Math.random() * 1000000).toString(36);
    const branch = 'build/' + stamp;
    const refCreate = await githubApi(env, 'POST', '/repos/' + cfg.repo + '/git/refs', {
      ref: 'refs/heads/' + branch,
      sha: commitSha,
    });
    if (refCreate.status !== 201) return unavailable('github_branch_failed_' + refCreate.status, sanitized.rejected);
    const dispatch = await githubApi(env, 'POST', '/repos/' + cfg.repo + '/actions/workflows/' + BUILD_WORKFLOW_FILE + '/dispatches', { ref: branch });
    if (dispatch.status !== 204) return unavailable('github_dispatch_failed_' + dispatch.status, sanitized.rejected);
    let run = null;
    const deadline = Date.now() + 25000;
    while (Date.now() <= deadline) {
      const runsRes = await githubApi(
        env,
        'GET',
        '/repos/' + cfg.repo + '/actions/runs?branch=' + encodeURIComponent(branch) + '&event=workflow_dispatch&per_page=10'
      );
      const runs = runsRes.data && Array.isArray(runsRes.data.workflow_runs) ? runsRes.data.workflow_runs : [];
      run = runs.find((candidate) => candidate && candidate.head_sha === commitSha) || null;
      if (run) break;
      await sleepMs(4000);
    }
    const runId = run && run.id ? String(run.id) : '';
    const runUrl = run && run.html_url
      ? run.html_url
      : 'https://github.com/' + cfg.repo + '/actions?query=branch%3A' + encodeURIComponent(branch);
    const followUp = runId
      ? ' Quote the run number exactly: ' + runId + '. Tell the user the APK is not ready yet, the result will be checked automatically, and the APK download link will be delivered here in this chat as soon as the build completes; the user does not need to write any follow-up message.'
      : ' Give the run link above, and tell the user the APK is not ready yet and the download link will be delivered here automatically when the build completes.';
    return {
      ok: true, state: 'started', reason: '', branch, runId, runUrl,
      sourceUrl: runUrl, sourceTitle: 'متابعة البناء في GitHub', label: action.appName || 'بناء تطبيق أندرويد',
      contextBlock:
        'BUILD_STARTED branch=' + branch + ' runId=' + (runId || 'unknown') + ' runUrl=' + runUrl +
        ' rejectedFiles=' + (sanitized.rejected.join(', ') || 'none') +
        '\nInstruction: finish now in the user language. Say the automatic Android build has started on the build server and the APK is not ready yet.' +
        followUp + ' Do not say an APK is attached or ready.',
    };
  } catch (error) {
    console.error('build_start_failed');
    return unavailable('github_request_failed', sanitized.rejected);
  }
}

const BUILD_REPAIR_SYSTEM = "You repair a failed Expo React Native Android build. Output only one build_app JSON object with the complete corrected project files. Fix exactly the errors in the log while keeping the same app and features. Use the proven SDK 52 versions, declare every imported package in package.json, include index.js registering the root App, and never use placeholder endpoints or fake stubs.";

async function githubText(env, method, path) {
  const cfg = buildConfig(env);
  if (!cfg.token) return { status: 0, text: "" };
  try {
    const res = await fetch("https://api.github.com" + path, {
      method,
      headers: {
        Authorization: "Bearer " + cfg.token,
        Accept: "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "chat-fallback-worker/24",
      },
    });
    const text = await res.text().catch(() => "");
    return { status: res.status, text };
  } catch (e) {
    return { status: 0, text: "" };
  }
}

function decodeBase64Text(b64) {
  const clean = String(b64 || "").replace(/\s+/g, "");
  const bin = atob(clean);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; bin.length > i; i += 1) bytes[i] = bin.charCodeAt(i);
  return new TextDecoder().decode(bytes);
}

function extractBuildErrorExcerpt(logText) {
  const lines = String(logText || "").split("\n");
  const hits = lines.filter((line) => /(error|failed|failure|exception|cannot find|not found|unable to resolve|BUILD FAILED|What went wrong|Execution failed|SyntaxError|TypeError)/i.test(line));
  const chosen = (hits.length ? hits : lines.slice(-60)).slice(-80);
  return chosen.join("\n").slice(-12000);
}

async function fetchBranchProjectFiles(env, repo, branch) {
  const files = {};
  const treeRes = await githubApi(env, "GET", "/repos/" + repo + "/git/trees/" + encodeURIComponent(branch) + "?recursive=1");
  const entries = treeRes.data && Array.isArray(treeRes.data.tree) ? treeRes.data.tree : [];
  const wanted = [];
  for (const entry of entries) {
    if (!entry || entry.type !== "blob" || typeof entry.path !== "string") continue;
    const p = entry.path;
    const lower = p.toLowerCase();
    const parts = lower.split("/");
    if (parts[0] === ".github" || parts.indexOf("node_modules") >= 0 || parts.indexOf("android") >= 0 || parts.indexOf("ios") >= 0) continue;
    if (lower.startsWith(".env")) continue;
    if (!/\.(js|jsx|ts|tsx|json)$/.test(lower)) continue;
    let priority = 5;
    if (p === "package.json") priority = 0;
    else if (p === "App.js" || p === "app.js" || p === "App.tsx" || p === "app.tsx") priority = 1;
    else if (p === "app.json") priority = 2;
    else if (p === "index.js") priority = 3;
    else if (p === "babel.config.js") priority = 4;
    wanted.push({ path: p, sha: entry.sha, size: entry.size || 0, priority });
  }
  wanted.sort((a, b) => a.priority - b.priority);
  const chosen = wanted.slice(0, 12);
  for (const item of chosen) {
    if (!item.sha || item.size > 120000) continue;
    const blobRes = await githubApi(env, "GET", "/repos/" + repo + "/git/blobs/" + item.sha);
    const data = blobRes.data || {};
    if (!data.content) continue;
    try { files[item.path] = decodeBase64Text(data.content); } catch (e) {}
  }
  return files;
}

async function attemptBuildRepair(env, failedOutcome, action, origin, messages, targetProvider) {
  try {
    const cfg = buildConfig(env);
    if (!cfg.configured) return null;
    const runId = String((failedOutcome && failedOutcome.runId) || (action && action.runId) || "");
    if (!/^\d{5,20}$/.test(runId)) return null;
    const runRes = await githubApi(env, "GET", "/repos/" + cfg.repo + "/actions/runs/" + runId);
    const run = runRes.data || {};
    const branch = run.head_branch || (failedOutcome && failedOutcome.branch) || "";
    const commitMessage = run.head_commit && run.head_commit.message ? String(run.head_commit.message) : "";
    if (!branch || commitMessage.indexOf("Agent repair of run") !== -1) return null;
    const jobsRes = await githubApi(env, "GET", "/repos/" + cfg.repo + "/actions/runs/" + runId + "/jobs?per_page=20");
    const jobs = jobsRes.data && Array.isArray(jobsRes.data.jobs) ? jobsRes.data.jobs : [];
    const job = jobs.find((item) => item && item.conclusion === "failure") || jobs[0] || null;
    let logText = "";
    if (job && job.id) {
      const logRes = await githubText(env, "GET", "/repos/" + cfg.repo + "/actions/jobs/" + job.id + "/logs");
      if (logRes.status >= 200 && 300 > logRes.status) logText = logRes.text || "";
    }
    const excerpt = extractBuildErrorExcerpt(logText) || "No readable log lines were returned by GitHub.";
    const files = await fetchBranchProjectFiles(env, cfg.repo, branch);
    const names = Object.keys(files);
    const hasEntry = ["App.js", "app.js", "App.tsx", "app.tsx", "index.js"].some((name) => names.indexOf(name) >= 0);
    if (!files["package.json"] || !hasEntry) return null;
    let repairKvKey = "";
    try {
      const kvStore = env && env.BUILD_STATE_KV ? env.BUILD_STATE_KV : null;
      if (kvStore && typeof kvStore.get === "function") {
        let slug = "";
        try { const parsedPkg = JSON.parse(files["package.json"]); slug = String(parsedPkg.name || ""); } catch (e) { slug = ""; }
        if (!slug && files["app.json"]) { try { const parsedApp = JSON.parse(files["app.json"]); slug = String((parsedApp.expo && parsedApp.expo.slug) || ""); } catch (e) { slug = ""; } }
        slug = slug.trim().toLowerCase();
        if (slug) {
          repairKvKey = "build-repair:" + slug;
          const priorRepair = await kvStore.get(repairKvKey);
          if (priorRepair && Number(priorRepair) >= 1) return null;
        }
      }
    } catch (e) { repairKvKey = ""; }
    const repairMessages = [
      { role: "system", content: BUILD_REPAIR_SYSTEM },
      { role: "system", content: "BUILD_REPAIR repairOfRunId=" + runId + " branch=" + branch + "\nGitHub build log errors:\n" + excerpt + "\nCurrent project files:\n" + JSON.stringify(files).slice(0, 70000) + "\nInstruction: output only build_app JSON with the complete corrected project. Fix the logged errors, keep the same app and features, declare every imported package, include index.js registering App, and do not repeat a placeholder or fake stub." },
      { role: "user", content: lastUserText(messages) || ("Fix build " + runId) },
    ];
    const repairedResult = await runProviderChain(repairMessages, env, targetProvider);
    if (repairedResult.response) return null;
    const repairedAction = parseAgentAction(repairedResult.text);
    if (!repairedAction || repairedAction.action !== "build_app") return null;
    repairedAction.repairOfRunId = runId;
    const repairedOutcome = await startAgentBuild(env, repairedAction, origin, lastUserText(messages));
    if (repairedOutcome.state !== "started") return null;
    if (repairKvKey) {
      try {
        const kvStore2 = env && env.BUILD_STATE_KV ? env.BUILD_STATE_KV : null;
        if (kvStore2 && typeof kvStore2.put === "function") await kvStore2.put(repairKvKey, "1", { expirationTtl: 3600 });
      } catch (e) {}
    }
    repairedOutcome.contextBlock = "BUILD_REPAIR_STARTED repairOfRunId=" + runId + " " + repairedOutcome.contextBlock;
    repairedOutcome.repairedFromRunId = runId;
    return repairedOutcome;
  } catch (e) {
    console.error("build_repair_failed");
    return null;
  }
}


async function checkAgentBuild(env, runId, origin) {
  const cfg = buildConfig(env);
  const base = { ok: false, state: 'error', reason: '', runId: String(runId || ''), runUrl: '', sourceUrl: '', sourceTitle: '', label: 'التحقق من البناء ' + runId };
  if (!cfg.configured) {
    return Object.assign({}, base, { reason: 'build_not_configured', contextBlock: buildUnavailableBlock('build_not_configured') });
  }
  if (!/^\d{5,20}$/.test(String(runId))) {
    return Object.assign({}, base, {
      reason: 'bad_run_id',
      contextBlock: 'BUILD_STATUS_ERROR reason=bad_run_id. Instruction: say in the user language that you could not read a valid build run number from the message, and ask them to write the follow-up-build words plus the exact run number.',
    });
  }
  try {
    let run = null;
    let lastStatus = 0;
    const deadline = Date.now() + MAX_BUILD_POLL_MS;
    while (true) {
      const res = await githubApi(env, 'GET', '/repos/' + cfg.repo + '/actions/runs/' + runId);
      lastStatus = res.status;
      if (res.status === 200 && res.data) run = res.data;
      if (run && run.status === 'completed') break;
      if (Date.now() >= deadline) break;
      await sleepMs(6000);
    }
    if (!run) {
      return Object.assign({}, base, {
        reason: 'github_run_failed_' + lastStatus,
        contextBlock: 'BUILD_STATUS_ERROR reason=github_run_failed_' + lastStatus + ' runId=' + runId + '. Instruction: say in the user language that the build state could not be confirmed right now and to try the same follow-up message again later. Do not invent a state.',
      });
    }
    const runUrl = run.html_url || 'https://github.com/' + cfg.repo + '/actions/runs/' + runId;
    if (run.status !== 'completed') {
      return Object.assign({}, base, {
        ok: true, state: 'running', runUrl, sourceUrl: runUrl, sourceTitle: 'متابعة البناء في GitHub',
        contextBlock:
          'BUILD_RUNNING runId=' + runId + ' runUrl=' + runUrl +
          '\nInstruction: finish now in the user language. Say the build is still running and the APK is not ready yet, and the download link will be delivered here automatically when it completes.',
      });
    }
    if (run.conclusion === 'success') {
      const artifactsRes = await githubApi(env, 'GET', '/repos/' + cfg.repo + '/actions/runs/' + runId + '/artifacts?per_page=20');
      const artifactsList = artifactsRes.data && Array.isArray(artifactsRes.data.artifacts) ? artifactsRes.data.artifacts : [];
      const readyArtifact = artifactsList.find((item) => item && item.name === BUILD_ARTIFACT_NAME && !item.expired && item.size_in_bytes !== 0) || null;
      if (!readyArtifact) {
        return Object.assign({}, base, {
          ok: true, state: 'artifact_missing', runUrl, sourceUrl: runUrl, sourceTitle: 'صفحة نتيجة البناء في GitHub',
          contextBlock:
            'BUILD_ARTIFACT_MISSING runId=' + runId + ' runUrl=' + runUrl +
            '\nInstruction: finish now in the user language. Say plainly that GitHub reported success but no app-apk artifact containing app-release.apk was found, so no APK download link can be given and no APK is ready to deliver. Give the run link exactly and do not invent a cause.',
        });
      }
      let apkConfirmed = false;
      try {
        apkConfirmed = await zipGateHasApkEntry(cfg, readyArtifact);
      } catch (e) { apkConfirmed = false; }
      if (!apkConfirmed) {
        return Object.assign({}, base, {
          ok: true, state: 'artifact_missing', runUrl, sourceUrl: runUrl, sourceTitle: 'صفحة نتيجة البناء في GitHub',
          contextBlock:
            'BUILD_ARTIFACT_MISSING runId=' + runId + ' runUrl=' + runUrl +
            '\nInstruction: finish now in the user language. Say plainly that GitHub reported success and an app-apk artifact exists, but the artifact zip does not contain a non-empty app-release.apk, so no APK download link can be given and no APK is ready to deliver. Give the run link exactly and do not invent a cause.',
        });
      }
      const downloadUrl = await signBuildDownloadUrl(env, origin, runId);
      if (!downloadUrl) {
        return Object.assign({}, base, {
          ok: true, state: 'completed', runUrl, sourceUrl: runUrl, sourceTitle: 'صفحة نتيجة البناء في GitHub',
          contextBlock:
            'BUILD_COMPLETED runId=' + runId + ' runUrl=' + runUrl +
            '\nInstruction: finish now in the user language. Say the APK build completed successfully. The signed download link could not be created here, so give the run link above exactly and tell the user the APK artifact named app-apk is on that page.',
        });
      }
      return Object.assign({}, base, {
        ok: true, state: 'completed', runUrl, sourceUrl: downloadUrl, sourceTitle: 'تحميل APK', downloadUrl,
        contextBlock:
          'BUILD_COMPLETED runId=' + runId + ' runUrl=' + runUrl + ' DOWNLOAD_URL=' + downloadUrl +
          '\nInstruction: finish now in the user language. Say the APK build completed successfully and include DOWNLOAD_URL exactly as written above in your answer. The same download link appears as a tappable link under your answer. Do not change any character of the URL.',
      });
    }
    return Object.assign({}, base, {
      ok: true, state: 'failed', runUrl, sourceUrl: runUrl, sourceTitle: 'سجل البناء في GitHub',
      alreadyRepair: Boolean(run.head_commit && run.head_commit.message && String(run.head_commit.message).indexOf('Agent repair of run') !== -1), branch: run.head_branch || '', headSha: run.head_sha || '',
      contextBlock:
        'BUILD_FAILED runId=' + runId + ' conclusion=' + (run.conclusion || 'unknown') + ' runUrl=' + runUrl +
        '\nInstruction: finish now in the user language. Say plainly that the build failed, give the run link above exactly, and do not invent a cause or claim an APK exists.',
    });
  } catch (error) {
    console.error('build_status_failed');
    return Object.assign({}, base, {
      reason: 'github_request_failed',
      contextBlock: 'BUILD_STATUS_ERROR reason=github_request_failed runId=' + runId + '. Instruction: say in the user language that the build state could not be confirmed right now. Do not invent a state.',
    });
  }
}

const ZIP_GATE_MAX_FULL_BYTES = 83886080;
const ZIP_TAIL_BYTES = 70000;

function responseIsRedirect(res) {
  return !!(res && (res.status === 301 || res.status === 302 || res.status === 303 || res.status === 307 || res.status === 308));
}

async function cancelResponseBody(res) {
  try { if (res && res.body && typeof res.body.cancel === 'function') await res.body.cancel(); } catch (e) {}
}

async function fetchArtifactZipFirstResponse(cfg, artifactId) {
  try {
    return await fetch('https://api.github.com/repos/' + cfg.repo + '/actions/artifacts/' + artifactId + '/zip', {
      headers: {
        Authorization: 'Bearer ' + cfg.token,
        Accept: 'application/vnd.github+json',
        'X-GitHub-Api-Version': '2022-11-28',
        'User-Agent': 'chat-fallback-worker/24',
      },
      redirect: 'manual',
    });
  } catch (e) { return null; }
}

async function fetchArtifactZipFollowResponse(cfg, artifactId) {
  try {
    return await fetch('https://api.github.com/repos/' + cfg.repo + '/actions/artifacts/' + artifactId + '/zip', {
      headers: {
        Authorization: 'Bearer ' + cfg.token,
        Accept: 'application/vnd.github+json',
        'X-GitHub-Api-Version': '2022-11-28',
        'User-Agent': 'chat-fallback-worker/24',
      },
    });
  } catch (e) { return null; }
}

async function zipGateParseFullResponse(res, total) {
  const declared = Number(res.headers.get('content-length'));
  const knownTotal = Number(total) > 0 ? Number(total) : 0;
  if (declared > ZIP_GATE_MAX_FULL_BYTES || knownTotal > ZIP_GATE_MAX_FULL_BYTES) {
    await cancelResponseBody(res);
    return false;
  }
  const buf = await res.arrayBuffer();
  return buf.byteLength > 0 && buf.byteLength <= ZIP_GATE_MAX_FULL_BYTES && zipHasApkEntry(buf);
}

async function extractApkFromFullResponse(res, total) {
  const declared = Number(res.headers.get('content-length'));
  const knownTotal = Number(total) > 0 ? Number(total) : 0;
  if (declared > ZIP_GATE_MAX_FULL_BYTES || knownTotal > ZIP_GATE_MAX_FULL_BYTES) {
    await cancelResponseBody(res);
    return null;
  }
  const buf = await res.arrayBuffer();
  if (!(buf.byteLength > 0 && buf.byteLength <= ZIP_GATE_MAX_FULL_BYTES)) return null;
  return extractApkFromZip(buf);
}

function parseZipEocd(buffer, tailStart) {
  try {
    const bytes = new Uint8Array(buffer);
    const view = new DataView(buffer);
    let eocd = -1;
    const minPos = Math.max(0, bytes.length - 66000);
    for (let pos = bytes.length - 22; pos >= minPos; pos -= 1) {
      if (view.getUint32(pos, true) === 0x06054b50) { eocd = pos; break; }
    }
    if (eocd === -1) return null;
    const count = view.getUint16(eocd + 10, true);
    const cdSize = view.getUint32(eocd + 12, true);
    const cdOffset = view.getUint32(eocd + 16, true);
    if (count === 0xffff || cdSize === 0xffffffff || cdOffset === 0xffffffff) return null;
    if (cdOffset + cdSize > tailStart + eocd) return null;
    return { count: count, cdSize: cdSize, cdOffset: cdOffset, eocdPos: eocd };
  } catch (e) { return null; }
}

function parseCentralEntries(buffer, start, count) {
  try {
    const bytes = new Uint8Array(buffer);
    const view = new DataView(buffer);
    const entries = [];
    let offset = start;
    for (let i = 0; i < count; i += 1) {
      if (offset + 46 > bytes.length) break;
      if (view.getUint32(offset, true) !== 0x02014b50) break;
      const nameLen = view.getUint16(offset + 28, true);
      if (offset + 46 + nameLen > bytes.length) break;
      entries.push({
        name: new TextDecoder().decode(bytes.subarray(offset + 46, offset + 46 + nameLen)),
        method: view.getUint16(offset + 10, true),
        compSize: view.getUint32(offset + 20, true),
        uncompSize: view.getUint32(offset + 24, true),
        localOffset: view.getUint32(offset + 42, true),
      });
      offset += 46 + nameLen + view.getUint16(offset + 30, true) + view.getUint16(offset + 32, true);
    }
    return entries.length ? entries : null;
  } catch (e) { return null; }
}

async function fetchExactRange(url, start, end) {
  let res = null;
  try { res = await fetch(url, { headers: { Range: 'bytes=' + start + '-' + end } }); } catch (e) { return null; }
  if (res.status === 206) {
    const buf = await res.arrayBuffer();
    return buf.byteLength === end - start + 1 ? { buffer: buf } : null;
  }
  if (res.status === 200) return { fullResponse: res };
  await cancelResponseBody(res);
  return null;
}

async function fetchSignedZipEntries(signedUrl, total) {
  const tailStart = Math.max(0, total - ZIP_TAIL_BYTES);
  const tail = await fetchExactRange(signedUrl, tailStart, total - 1);
  if (!tail) return null;
  if (tail.fullResponse) return { fullResponse: tail.fullResponse };
  const parsed = parseZipEocd(tail.buffer, tailStart);
  if (!parsed) return null;
  if (parsed.cdOffset >= tailStart) {
    const entries = parseCentralEntries(tail.buffer, parsed.cdOffset - tailStart, parsed.count);
    return entries ? { entries: entries } : null;
  }
  if (!(parsed.cdSize > 0 && parsed.cdSize <= 1048576)) return null;
  const cd = await fetchExactRange(signedUrl, parsed.cdOffset, parsed.cdOffset + parsed.cdSize - 1);
  if (!cd) return null;
  if (cd.fullResponse) return { fullResponse: cd.fullResponse };
  const entries = parseCentralEntries(cd.buffer, 0, parsed.count);
  return entries ? { entries: entries } : null;
}

async function zipGateHasApkEntry(cfg, artifact) {
  const total = Number(artifact && artifact.size_in_bytes) > 0 ? Number(artifact.size_in_bytes) : 0;
  const first = await fetchArtifactZipFirstResponse(cfg, artifact.id);
  if (!first) return false;
  if (responseIsRedirect(first)) {
    const signedUrl = first.headers.get('location');
    await cancelResponseBody(first);
    if (!signedUrl) return false;
    if (!(total > 0)) {
      let res = null;
      try { res = await fetch(signedUrl); } catch (e) { return false; }
      if (!res || !res.ok) { if (res) await cancelResponseBody(res); return false; }
      return zipGateParseFullResponse(res, total);
    }
    const fetched = await fetchSignedZipEntries(signedUrl, total);
    if (!fetched) return false;
    if (fetched.fullResponse) return zipGateParseFullResponse(fetched.fullResponse, total);
    return fetched.entries.some((entry) => {
      const n = entry.name.toLowerCase();
      return (n === 'app-release.apk' || n.endsWith('/app-release.apk')) && entry.uncompSize > 0;
    });
  }
  if (first.ok) return zipGateParseFullResponse(first, total);
  if (first.status === 0) {
    const fb = await fetchArtifactZipFollowResponse(cfg, artifact.id);
    if (fb && fb.ok) return zipGateParseFullResponse(fb, total);
    if (fb) await cancelResponseBody(fb);
    return false;
  }
  await cancelResponseBody(first);
  return false;
}

async function extractApkEntryViaRange(signedUrl, entry) {
  if (!(entry.localOffset >= 0) || !(entry.compSize > 0) || (entry.method !== 0 && entry.method !== 8)) return null;
  const head = await fetchExactRange(signedUrl, entry.localOffset, entry.localOffset + 29);
  if (!head) return null;
  if (head.fullResponse) return { fullResponse: head.fullResponse };
  try {
    const headView = new DataView(head.buffer);
    if (headView.getUint32(0, true) !== 0x04034b50) return null;
    const dataStart = entry.localOffset + 30 + headView.getUint16(26, true) + headView.getUint16(28, true);
    const data = await fetchExactRange(signedUrl, dataStart, dataStart + entry.compSize - 1);
    if (!data) return null;
    if (data.fullResponse) return { fullResponse: data.fullResponse };
    if (entry.method === 0) return { apk: new Uint8Array(data.buffer) };
    const stream = new Blob([data.buffer]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
    const inflated = await new Response(stream).arrayBuffer();
    return { apk: new Uint8Array(inflated) };
  } catch (e) { return null; }
}

function zipHasApkEntry(buffer) {
  try {
    const bytes = new Uint8Array(buffer);
    const view = new DataView(buffer);
    let eocd = -1;
    const minPos = Math.max(0, bytes.length - 66000);
    for (let pos = bytes.length - 22; pos >= minPos; pos -= 1) {
      if (view.getUint32(pos, true) === 0x06054b50) { eocd = pos; break; }
    }
    if (eocd === -1) return false;
    const count = view.getUint16(eocd + 10, true);
    let offset = view.getUint32(eocd + 16, true);
    for (let index = 0; index !== count; index += 1) {
      if (offset + 46 > bytes.length) break;
      if (view.getUint32(offset, true) !== 0x02014b50) break;
      const uncompSize = view.getUint32(offset + 24, true);
      const nameLen = view.getUint16(offset + 28, true);
      const extraLen = view.getUint16(offset + 30, true);
      const commentLen = view.getUint16(offset + 32, true);
      const rawName = new TextDecoder().decode(bytes.subarray(offset + 46, offset + 46 + nameLen));
      const name = rawName.toLowerCase();
      if ((name === 'app-release.apk' || name.endsWith('/app-release.apk')) && uncompSize > 0) return true;
      offset += 46 + nameLen + extraLen + commentLen;
    }
    return false;
  } catch (e) {
    return false;
  }
}

async function extractApkFromZip(buffer) {
  const bytes = new Uint8Array(buffer);
  const view = new DataView(buffer);
  let eocd = -1;
  const minPos = Math.max(0, bytes.length - 66000);
  for (let pos = bytes.length - 22; pos >= minPos; pos -= 1) {
    if (view.getUint32(pos, true) === 0x06054b50) { eocd = pos; break; }
  }
  if (eocd < 0) return null;
  const count = view.getUint16(eocd + 10, true);
  let offset = view.getUint32(eocd + 16, true);
  let best = null;
  for (let index = 0; index < count; index += 1) {
    if (offset + 46 > bytes.length || view.getUint32(offset, true) === 0) break;
    if (view.getUint32(offset, true) !== 0x02014b50) break;
    const method = view.getUint16(offset + 10, true);
    const compSize = view.getUint32(offset + 20, true);
    const uncompSize = view.getUint32(offset + 24, true);
    const nameLen = view.getUint16(offset + 28, true);
    const extraLen = view.getUint16(offset + 30, true);
    const commentLen = view.getUint16(offset + 32, true);
    const localOffset = view.getUint32(offset + 42, true);
    const name = new TextDecoder().decode(bytes.subarray(offset + 46, offset + 46 + nameLen));
    if (name.toLowerCase().endsWith('.apk') && compSize !== 0xffffffff && localOffset !== 0xffffffff) {
      const candidate = { name, method, compSize, uncompSize, localOffset };
      if (!best || candidate.uncompSize > best.uncompSize) best = candidate;
    }
    offset += 46 + nameLen + extraLen + commentLen;
  }
  if (!best) return null;
  if (best.localOffset + 30 > bytes.length || view.getUint32(best.localOffset, true) !== 0x04034b50) return null;
  const localNameLen = view.getUint16(best.localOffset + 26, true);
  const localExtraLen = view.getUint16(best.localOffset + 28, true);
  const dataStart = best.localOffset + 30 + localNameLen + localExtraLen;
  const compressed = bytes.subarray(dataStart, dataStart + best.compSize);
  if (compressed.length !== best.compSize) return null;
  if (best.method === 0) return compressed.slice();
  if (best.method === 8 && typeof DecompressionStream !== 'undefined') {
    const stream = new Blob([compressed]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
    const inflated = await new Response(stream).arrayBuffer();
    return new Uint8Array(inflated);
  }
  return null;
}

function constantTimeEqual(a, b) {
  const sa = String(a || '');
  const sb = String(b || '');
  if (sa.length !== sb.length) return false;
  let diff = 0;
  for (let i = 0; i < sa.length; i++) diff |= sa.charCodeAt(i) ^ sb.charCodeAt(i);
  return diff === 0;
}

async function handleBuildDownload(requestUrl, env) {
  const cfg = buildConfig(env);
  const runId = requestUrl.searchParams.get('run') || '';
  const expRaw = requestUrl.searchParams.get('exp') || '';
  const sig = (requestUrl.searchParams.get('sig') || '').toLowerCase();
  const exp = Number(expRaw);
  const secret = env && (env.BUILD_LINK_SECRET || env.CLIENT_TOKEN) ? String(env.BUILD_LINK_SECRET || env.CLIENT_TOKEN) : '';
  if (!/^\d{5,20}$/.test(runId) || !/^\d+$/.test(expRaw) || !Number.isFinite(exp) || exp < Math.floor(Date.now() / 1000) || !secret) {
    return jsonResponse({ error: 'Link expired or invalid' }, 403);
  }
  const expected = await hmacSha256Hex(secret, runId + '.' + expRaw);
  if (!sig || !constantTimeEqual(sig, expected)) {
    return jsonResponse({ error: 'Link expired or invalid' }, 403);
  }
  if (!cfg.configured) return jsonResponse({ error: 'Service unavailable' }, 503);
  try {
    const artifactsRes = await githubApi(env, 'GET', '/repos/' + cfg.repo + '/actions/runs/' + runId + '/artifacts?per_page=20');
    const artifacts = artifactsRes.data && Array.isArray(artifactsRes.data.artifacts) ? artifactsRes.data.artifacts : [];
    const artifact = artifacts.find((item) => item && item.name === BUILD_ARTIFACT_NAME && !item.expired) || null;
    if (!artifact) return jsonResponse({ error: 'APK artifact not found' }, 404);
    const artifactTotal = Number(artifact.size_in_bytes) > 0 ? Number(artifact.size_in_bytes) : 0;
    const first = await fetchArtifactZipFirstResponse(cfg, artifact.id);
    if (!first) return jsonResponse({ error: 'APK download failed' }, 502);
    let apk = null;
    if (responseIsRedirect(first)) {
      const signedUrl = first.headers.get('location');
      await cancelResponseBody(first);
      if (!signedUrl) return jsonResponse({ error: 'APK download failed' }, 502);
      if (artifactTotal > 0) {
        const fetched = await fetchSignedZipEntries(signedUrl, artifactTotal);
        if (fetched && fetched.fullResponse) {
          apk = await extractApkFromFullResponse(fetched.fullResponse, artifactTotal);
        } else if (fetched && fetched.entries) {
          const entry = fetched.entries.find((item) => item.name.toLowerCase().endsWith('app-release.apk') && item.uncompSize > 0) || null;
          if (entry) {
            const extracted = await extractApkEntryViaRange(signedUrl, entry);
            if (extracted && extracted.fullResponse) apk = await extractApkFromFullResponse(extracted.fullResponse, artifactTotal);
            else if (extracted && extracted.apk) apk = extracted.apk;
          }
        }
      } else {
        const signedRes = await fetch(signedUrl);
        if (!signedRes.ok) return jsonResponse({ error: 'APK download failed' }, 502);
        apk = await extractApkFromFullResponse(signedRes, artifactTotal);
      }
    } else if (first.ok) {
      apk = await extractApkFromFullResponse(first, artifactTotal);
    } else if (first.status === 0) {
      const fb = await fetchArtifactZipFollowResponse(cfg, artifact.id);
      if (!fb || !fb.ok) return jsonResponse({ error: 'APK download failed' }, 502);
      apk = await extractApkFromFullResponse(fb, artifactTotal);
    } else {
      return jsonResponse({ error: 'APK download failed' }, 502);
    }
    if (!apk) return jsonResponse({ error: 'APK not found in artifact' }, 404);
    return new Response(apk, {
      headers: {
        'Content-Type': 'application/vnd.android.package-archive',
        'Content-Disposition': 'attachment; filename="app-release.apk"',
        'Cache-Control': 'no-store',
      },
    });
  } catch (error) {
    console.error('build_download_failed');
    return jsonResponse({ error: 'APK download failed' }, 502);
  }
}

function buildAgentSourcesBlock(query, sources) {
  if (!sources || sources.length === 0) {
    return 'Web search for "' + query + '" returned no results. Rely on general knowledge and say what is unknown instead of inventing details.';
  }
  const lines = sources.map((s, i) => (i + 1) + '. ' + s.title + ' - ' + s.url + (s.snippet ? '\n' + s.snippet : ''));
  return ('Web sources for "' + query + '":\n' + lines.join('\n\n')).slice(0, MAX_SOURCES_CHARS);
}

function isSafeHttpsUrl(value) {
  let u;
  try {
    u = new URL(String(value || ''));
  } catch (e) {
    return null;
  }
  if (u.protocol !== 'https:') return null;
  const h = u.hostname.toLowerCase();
  if (h === 'localhost' || h === 'metadata.google.internal' || h === 'metadata') return null;
  if (h.endsWith('.local') || h.endsWith('.internal') || h.includes(':')) return null;
  if (/^\d+\.\d+\.\d+\.\d+$/.test(h)) {
    const p = h.split('.').map(Number);
    if (p[0] === 10 || p[0] === 127 || p[0] === 0) return null;
    if (p[0] === 192 && p[1] === 168) return null;
    if (p[0] === 172 && p[1] >= 16 && p[1] <= 31) return null;
    if (p[0] === 169 && p[1] === 254) return null;
  }
  return u.href;
}

async function fetchPageText(rawUrl, timeoutMs) {
  const url = isSafeHttpsUrl(rawUrl);
  if (!url) return { ok: false, reason: 'invalid_or_blocked_url', text: '', url: '' };
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      signal: controller.signal,
      headers: { 'User-Agent': 'chat-fallback-worker/4.0' },
    });
    if (!res.ok) return { ok: false, reason: 'status_' + res.status, text: '', url };
    const ct = (res.headers.get('content-type') || '').toLowerCase();
    if (ct && !ct.includes('text/html') && !ct.includes('text/plain') && !ct.includes('application/xhtml')) {
      return { ok: false, reason: 'unsupported_content_type', text: '', url };
    }
    let text = '';
    const reader = res.body && res.body.getReader ? res.body.getReader() : null;
    if (reader) {
      const decoder = new TextDecoder();
      let bytes = 0;
      while (bytes < 200000) {
        const chunk = await reader.read();
        if (chunk.done) break;
        bytes += chunk.value.length;
        text += decoder.decode(chunk.value, { stream: true });
        if (text.length >= 30000) break;
      }
      try { await reader.cancel(); } catch (e) {}
    } else {
      text = await res.text();
    }
    const cleaned = stripTags(
      text.replace(/<script[\s\S]*?<\/script>/gi, ' ').replace(/<style[\s\S]*?<\/style>/gi, ' ')
    ).slice(0, MAX_SOURCES_CHARS);
    if (!cleaned) return { ok: false, reason: 'empty_page', text: '', url };
    return { ok: true, reason: '', text: cleaned, url };
  } catch (e) {
    return { ok: false, reason: 'fetch_failed', text: '', url };
  } finally {
    clearTimeout(timer);
  }
}

function normalizeAgentState(raw) {
  const state = { searches: 0, steps: 0, sources: [], context: '' };
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return state;
  const searches = Number(raw.searches);
  if (Number.isFinite(searches)) state.searches = Math.max(0, Math.min(MAX_AGENT_SEARCHES, Math.floor(searches)));
  const steps = Number(raw.steps);
  if (Number.isFinite(steps)) state.steps = Math.max(0, Math.min(MAX_AGENT_STEPS, Math.floor(steps)));
  if (Array.isArray(raw.sources)) {
    for (const s of raw.sources) {
      if (s && typeof s.title === 'string' && typeof s.url === 'string' && s.url && state.sources.length < MAX_AGENT_SOURCES) {
        state.sources.push({ title: s.title.slice(0, 300), url: s.url.slice(0, 1000) });
      }
    }
  }
  if (typeof raw.context === 'string') {
    state.context = raw.context.slice(-MAX_AGENT_CONTEXT_CHARS);
  }
  return state;
}

function publicSources(sources) {
  return sources.map((s) => ({ title: s.title, url: s.url }));
}

function successBody(provider, text, sources, agent) {
  const body = {
    provider,
    choices: [{ message: { role: 'assistant', content: text } }],
  };
  if (sources && sources.length > 0) {
    body.sources = publicSources(sources);
  }
  if (agent) {
    body.agent = agent;
  }
  return body;
}

const KNOWN_PROVIDERS = new Set([
  'gemini',
  'gemini-3.1-flash-lite',
  'gemini-2.5-flash-lite',
  'gemini-3.8-flash',
  'gemini-3.6-flash',
  'gemini-3.5-flash',
  'gemini-3-flash-preview',
  'gemini-helium',
  'gemini-4-hydrogen',
  'groq',
  'groq-gpt-oss-20b',
  'groq-qwen3.8-27b',
  'groq-gpt-oss-safeguard-20b',
  'nvidia-llama-3.3-70b',
  'cloudflare-workers-ai',
  'openrouter',
  'openrouter-glm-5.3',
  'openrouter-intellect-4',
  'openrouter-flint-v1-1',
  'openrouter-toolcall',
  'openrouter-lfm-3-1-7b',
  'openrouter-particle-1',
  'openrouter-nemotron-3-5-super-vl',
  'openrouter-nemotron-3-5-lightning',
  'openrouter-nemotron-3-ultra-550b',
  'openrouter-nemotron-3-nano-omni-30b',
  'openrouter-gemma-4-26b',
  'openrouter-gemma-4-31b',
]);

function normalizeTargetProvider(value) {
  if (typeof value !== 'string') return null;
  const v = value.trim().toLowerCase();
  return KNOWN_PROVIDERS.has(v) ? v : null;
}

async function runProviderChain(messages, env, targetProvider) {
  const providers = [];
  if (env.GEMINI_API_KEY) {
    providers.push({
      name: 'gemini',
      call: (signal) => callGemini(messages, env.GEMINI_API_KEY, signal),
      extract: extractGeminiText,
    });
    providers.push({
      name: 'gemini-3.1-flash-lite',
      call: (signal) => callGemini(messages, env.GEMINI_API_KEY, signal, GEMINI_MODEL_2),
      extract: extractGeminiText,
    });
    providers.push({
      name: 'gemini-2.5-flash-lite',
      call: (signal) => callGemini(messages, env.GEMINI_API_KEY, signal, GEMINI_MODEL_25_LITE),
      extract: extractGeminiText,
    });
    providers.push({
      name: 'gemini-3.8-flash',
      call: (signal) => callGemini(messages, env.GEMINI_API_KEY, signal, GEMINI_MODEL_38),
      extract: extractGeminiText,
    });
    providers.push({
      name: 'gemini-3.6-flash',
      call: (signal) => callGemini(messages, env.GEMINI_API_KEY, signal, GEMINI_MODEL_36),
      extract: extractGeminiText,
    });
    providers.push({
      name: 'gemini-3.5-flash',
      call: (signal) => callGemini(messages, env.GEMINI_API_KEY, signal, GEMINI_MODEL_35),
      extract: extractGeminiText,
    });
    providers.push({
      name: 'gemini-3-flash-preview',
      call: (signal) => callGemini(messages, env.GEMINI_API_KEY, signal, GEMINI_MODEL_3_PREVIEW),
      extract: extractGeminiText,
    });
    providers.push({
      name: 'gemini-helium',
      call: (signal) => callGemini(messages, env.GEMINI_API_KEY, signal, GEMINI_MODEL_HELIUM),
      extract: extractGeminiText,
    });
    providers.push({
      name: 'gemini-4-hydrogen',
      call: (signal) => callGemini(messages, env.GEMINI_API_KEY, signal, GEMINI_MODEL_4_HYDROGEN),
      extract: extractGeminiText,
    });
  } else {
    console.error('provider_skipped name=gemini reason=missing_key');
    console.error('provider_skipped name=gemini-3.1-flash-lite reason=missing_key');
    console.error('provider_skipped name=gemini-2.5-flash-lite reason=missing_key');
    console.error('provider_skipped name=gemini-3.8-flash reason=missing_key');
    console.error('provider_skipped name=gemini-3.6-flash reason=missing_key');
    console.error('provider_skipped name=gemini-3.5-flash reason=missing_key');
    console.error('provider_skipped name=gemini-3-flash-preview reason=missing_key');
    console.error('provider_skipped name=gemini-helium reason=missing_key');
    console.error('provider_skipped name=gemini-4-hydrogen reason=missing_key');
  }
  if (env.GROQ_API_KEY) {
    providers.push({
      name: 'groq',
      call: (signal) =>
        callOpenAiStyle('https://api.groq.com/openai/v1/chat/completions', GROQ_MODEL, messages, env.GROQ_API_KEY, signal),
      extract: extractOpenAiText,
    });
    providers.push({
      name: 'groq-gpt-oss-20b',
      call: (signal) =>
        callOpenAiStyle('https://api.groq.com/openai/v1/chat/completions', GROQ_MODEL_20B, messages, env.GROQ_API_KEY, signal),
      extract: extractOpenAiText,
    });
    providers.push({
      name: 'groq-qwen3.8-27b',
      call: (signal) =>
        callOpenAiStyle('https://api.groq.com/openai/v1/chat/completions', GROQ_MODEL_QWEN, messages, env.GROQ_API_KEY, signal),
      extract: extractOpenAiText,
    });
    providers.push({
      name: 'groq-gpt-oss-safeguard-20b',
      call: (signal) =>
        callOpenAiStyle('https://api.groq.com/openai/v1/chat/completions', GROQ_MODEL_SAFEGUARD, messages, env.GROQ_API_KEY, signal),
      extract: extractOpenAiText,
    });
  } else {
    console.error('provider_skipped name=groq reason=missing_key');
    console.error('provider_skipped name=groq-gpt-oss-20b reason=missing_key');
    console.error('provider_skipped name=groq-qwen3.8-27b reason=missing_key');
    console.error('provider_skipped name=groq-gpt-oss-safeguard-20b reason=missing_key');
  }
  if (env.NVIDIA_API_KEY) {
    providers.push({
      name: 'nvidia-llama-3.3-70b',
      call: (signal) =>
        callOpenAiStyle('https://integrate.api.nvidia.com/v1/chat/completions', NVIDIA_MODEL, messages, env.NVIDIA_API_KEY, signal),
      extract: extractOpenAiText,
    });
  } else {
    console.error('provider_skipped name=nvidia-llama-3.3-70b reason=missing_key');
  }
  if (env.AI && typeof env.AI.run === 'function') {
    providers.push({
      name: 'cloudflare-workers-ai',
      call: async (signal) => {
        const runPromise = env.AI.run(CLOUDFLARE_AI_MODEL, { messages });
        let data;
        if (signal) {
          data = await Promise.race([
            runPromise,
            new Promise((_, reject) => {
              const abortError = () => {
                const e = new Error('aborted');
                e.name = 'AbortError';
                return e;
              };
              if (signal.aborted) reject(abortError());
              else signal.addEventListener('abort', () => reject(abortError()), { once: true });
            }),
          ]);
        } else {
          data = await runPromise;
        }
        return { ok: true, status: 200, json: async () => data };
      },
      extract: extractWorkersAiText,
    });
  } else {
    console.error('provider_skipped name=cloudflare-workers-ai reason=missing_binding');
  }
  if (env.OPENROUTER_API_KEY) {
    providers.push({
      name: 'openrouter',
      call: (signal) =>
        callOpenAiStyle('https://openrouter.ai/api/v1/chat/completions', OPENROUTER_MODEL, messages, env.OPENROUTER_API_KEY, signal),
      extract: extractOpenAiText,
    });
    providers.push({
      name: 'openrouter-glm-5.3',
      call: (signal) =>
        callOpenAiStyle('https://openrouter.ai/api/v1/chat/completions', OPENROUTER_MODEL_GLM, messages, env.OPENROUTER_API_KEY, signal),
      extract: extractOpenAiText,
    });
    providers.push({
      name: 'openrouter-intellect-4',
      call: (signal) =>
        callOpenAiStyle('https://openrouter.ai/api/v1/chat/completions', OPENROUTER_MODEL_INTELLECT, messages, env.OPENROUTER_API_KEY, signal),
      extract: extractOpenAiText,
    });
    providers.push({
      name: 'openrouter-flint-v1-1',
      call: (signal) =>
        callOpenAiStyle('https://openrouter.ai/api/v1/chat/completions', OPENROUTER_MODEL_FLINT, messages, env.OPENROUTER_API_KEY, signal),
      extract: extractOpenAiText,
    });
    providers.push({
      name: 'openrouter-toolcall',
      call: (signal) =>
        callOpenAiStyle('https://openrouter.ai/api/v1/chat/completions', OPENROUTER_MODEL_TOOLCALL, messages, env.OPENROUTER_API_KEY, signal),
      extract: extractOpenAiText,
    });
    providers.push({
      name: 'openrouter-lfm-3-1-7b',
      call: (signal) =>
        callOpenAiStyle('https://openrouter.ai/api/v1/chat/completions', OPENROUTER_MODEL_LFM, messages, env.OPENROUTER_API_KEY, signal),
      extract: extractOpenAiText,
    });
    providers.push({
      name: 'openrouter-particle-1',
      call: (signal) =>
        callOpenAiStyle('https://openrouter.ai/api/v1/chat/completions', OPENROUTER_MODEL_PARTICLE, messages, env.OPENROUTER_API_KEY, signal),
      extract: extractOpenAiText,
    });
    providers.push({
      name: 'openrouter-nemotron-3-5-super-vl',
      call: (signal) =>
        callOpenAiStyle('https://openrouter.ai/api/v1/chat/completions', OPENROUTER_MODEL_NEMOTRON_VL, messages, env.OPENROUTER_API_KEY, signal),
      extract: extractOpenAiText,
    });
    providers.push({
      name: 'openrouter-nemotron-3-5-lightning',
      call: (signal) =>
        callOpenAiStyle('https://openrouter.ai/api/v1/chat/completions', OPENROUTER_MODEL_NEMOTRON_LIGHTNING, messages, env.OPENROUTER_API_KEY, signal),
      extract: extractOpenAiText,
    });
    providers.push({
      name: 'openrouter-nemotron-3-ultra-550b',
      call: (signal) =>
        callOpenAiStyle('https://openrouter.ai/api/v1/chat/completions', OPENROUTER_MODEL_NEMOTRON_ULTRA, messages, env.OPENROUTER_API_KEY, signal),
      extract: extractOpenAiText,
    });
    providers.push({
      name: 'openrouter-nemotron-3-nano-omni-30b',
      call: (signal) =>
        callOpenAiStyle('https://openrouter.ai/api/v1/chat/completions', OPENROUTER_MODEL_NEMOTRON_NANO, messages, env.OPENROUTER_API_KEY, signal),
      extract: extractOpenAiText,
    });
    providers.push({
      name: 'openrouter-gemma-4-26b',
      call: (signal) =>
        callOpenAiStyle('https://openrouter.ai/api/v1/chat/completions', OPENROUTER_MODEL_GEMMA_26B, messages, env.OPENROUTER_API_KEY, signal),
      extract: extractOpenAiText,
    });
    providers.push({
      name: 'openrouter-gemma-4-31b',
      call: (signal) =>
        callOpenAiStyle('https://openrouter.ai/api/v1/chat/completions', OPENROUTER_MODEL_GEMMA_31B, messages, env.OPENROUTER_API_KEY, signal),
      extract: extractOpenAiText,
    });
  } else {
    console.error('provider_skipped name=openrouter reason=missing_key');
    console.error('provider_skipped name=openrouter-glm-5.3 reason=missing_key');
    console.error('provider_skipped name=openrouter-intellect-4 reason=missing_key');
    console.error('provider_skipped name=openrouter-flint-v1-1 reason=missing_key');
    console.error('provider_skipped name=openrouter-toolcall reason=missing_key');
    console.error('provider_skipped name=openrouter-lfm-3-1-7b reason=missing_key');
    console.error('provider_skipped name=openrouter-particle-1 reason=missing_key');
    console.error('provider_skipped name=openrouter-nemotron-3-5-super-vl reason=missing_key');
    console.error('provider_skipped name=openrouter-nemotron-3-5-lightning reason=missing_key');
    console.error('provider_skipped name=openrouter-nemotron-3-ultra-550b reason=missing_key');
    console.error('provider_skipped name=openrouter-nemotron-3-nano-omni-30b reason=missing_key');
    console.error('provider_skipped name=openrouter-gemma-4-26b reason=missing_key');
    console.error('provider_skipped name=openrouter-gemma-4-31b reason=missing_key');
  }

  const target = normalizeTargetProvider(targetProvider) || normalizeTargetProvider(env && env.TARGET_PROVIDER);
  if (target) {
    const idx = providers.findIndex((p) => p.name === target);
    if (idx > 0) {
      const [first] = providers.splice(idx, 1);
      providers.unshift(first);
    } else if (idx === -1) {
      console.error('provider_target_skipped name=' + target + ' reason=not_configured');
    }
  }

  if (providers.length === 0) {
    console.error('config_error reason=no_providers_configured');
    return { response: jsonResponse({ error: 'Service unavailable' }, 503) };
  }

  const timeoutMs = parseTimeoutMs(env);

  for (const provider of providers) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await provider.call(controller.signal);
      if (res.ok) {
        const data = await res.json();
        const text = provider.extract(data);
        return { provider: provider.name, text };
      }
      console.error('provider_error name=' + provider.name + ' status=' + res.status);
      await cancelBody(res);
      if (!FAILOVER_STATUSES.has(res.status)) {
        return { response: jsonResponse({ error: 'Upstream provider error' }, res.status) };
      }
    } catch (error) {
      const reason = error && error.name === 'AbortError' ? 'timeout' : 'network_or_malformed';
      console.error('provider_failed name=' + provider.name + ' reason=' + reason);
    } finally {
      clearTimeout(timer);
    }
  }

  return { response: jsonResponse({ error: 'All providers unavailable or rate limited' }, 503) };
}

export default {
  async fetch(request, env = {}) {
    let requestUrl = null;
    try { requestUrl = new URL(request.url); } catch (e) { requestUrl = null; }
    if (requestUrl && requestUrl.pathname === '/build-download') {
      return handleBuildDownload(requestUrl, env || {});
    }
    if (request.method !== 'POST') {
      return jsonResponse({ error: 'Method Not Allowed' }, 405);
    }

    const token = env && env.CLIENT_TOKEN;
    if (!token) {
      console.error('config_error reason=missing_client_token');
      return jsonResponse({ error: 'Service unavailable' }, 503);
    }
    if (!authorized(request, token)) {
      return jsonResponse({ error: 'Unauthorized Access' }, 401);
    }

    let payload;
    try {
      payload = await request.json();
    } catch (e) {
      return jsonResponse({ error: 'Invalid JSON payload' }, 400);
    }

    const messages = validateMessages(payload);
    if (!messages) {
      return jsonResponse({ error: 'Missing or invalid messages array' }, 400);
    }
    const targetProvider = normalizeTargetProvider(payload.targetProvider);

    // Agent mode: one stateless step per request. The client drives the loop,
    // sends back accumulated sources/context, and shows each executed step live.
    // The model either finishes (final/plain text) or asks the server to actually
    // search the web or read one page; the server executes it and returns the
    // result in the same step. Budgets: max 3 searches, max 4 model steps.
    if (payload.agentStep === true) {
      const state = normalizeAgentState(payload.agentState);
      const searchTimeoutMs = parseSearchTimeoutMs(env);
      const isLastStep = state.steps >= MAX_AGENT_STEPS - 1 || state.searches >= MAX_AGENT_SEARCHES;
      const agentMessages = [{ role: 'system', content: AGENT_SYSTEM }, ...messages];
      if (state.context) {
        agentMessages.push({ role: 'system', content: state.context });
      }
      if (isLastStep) {
        agentMessages.push({ role: 'system', content: AGENT_LAST_STEP });
      }
      const buildFollowUpRunId = matchBuildFollowUp(lastUserText(messages));
      const buildWhereRunId = buildFollowUpRunId ? '' : matchBuildStatusRunId(messages, lastUserText(messages));
      let result;
      let action;
      if (buildFollowUpRunId || buildWhereRunId) {
        result = { provider: 'github-actions', text: '' };
        action = { action: 'build_status', runId: buildFollowUpRunId || buildWhereRunId };
      } else {
        result = await runProviderChain(agentMessages, env, targetProvider);
        if (result.response) return result.response;
        action = parseAgentAction(result.text);
      }
      const finalCandidate = !action
        ? result.text
        : action.action === 'final'
          ? action.answer
          : null;
      if (finalCandidate && (isRefusalStyleFinal(finalCandidate) || isReferralStyleFinal(finalCandidate))) {
        const correction = await runProviderChain(
          [...agentMessages, { role: 'system', content: AGENT_CORRECTION }],
          env,
          targetProvider
        );
        if (!correction.response) {
          const correctedAction = parseAgentAction(correction.text);
          if (
            !isLastStep &&
            correctedAction &&
            (correctedAction.action === 'search' || correctedAction.action === 'read' || correctedAction.action === 'build_app' || correctedAction.action === 'build_status')
          ) {
            result = correction;
            action = correctedAction;
          } else if (!correctedAction || correctedAction.action === 'final') {
            const correctedText = correctedAction ? correctedAction.answer : correction.text;
            if (correctedText && String(correctedText).trim() && !isRefusalStyleFinal(correctedText)) {
              console.error('agent_corrected_refusal provider=' + correction.provider);
              result = { provider: correction.provider, text: correctedText };
              action = { action: 'final', answer: correctedText };
            }
          }
        }
      }
      // Build requests must not spend a step searching the web for the task
      // sentence itself: that returns unrelated pages (for example biography
      // articles for a literal build request) and delays the deliverable.
      // Intercept a voluntary search action on a build turn once and require
      // the complete deliverable in this same step instead.
      if (!isLastStep && action && action.action === 'search' && isBuildTaskTurn(lastUserText(messages))) {
        const buildCorrection = await runProviderChain(
          [...agentMessages, { role: 'system', content: AGENT_BUILD_DELIVERY }],
          env,
          targetProvider
        );
        if (!buildCorrection.response) {
          const correctedAction = parseAgentAction(buildCorrection.text);
          if (!correctedAction || correctedAction.action === 'final') {
            const correctedText = correctedAction ? correctedAction.answer : buildCorrection.text;
            if (correctedText && String(correctedText).trim() && !isRefusalStyleFinal(correctedText) && !isReferralStyleFinal(correctedText)) {
              console.error('agent_build_search_blocked provider=' + buildCorrection.provider);
              result = { provider: buildCorrection.provider, text: correctedText };
              action = { action: 'final', answer: correctedText };
            }
          } else if (correctedAction && (correctedAction.action === 'build_app' || correctedAction.action === 'build_status')) {
            console.error('agent_build_tool_from_correction provider=' + buildCorrection.provider);
            result = { provider: buildCorrection.provider, text: buildCorrection.text };
            action = correctedAction;
          }
        }
        if (action && action.action === 'search') {
          return jsonResponse(
            {
              provider: result.provider,
              final: false,
              action: 'search',
              queries: action.queries,
              stepResults: [],
              contextBlock: 'Search skipped for this build request. Deliver the complete requested code, files, and commands now in plain text. Do not search, and do not refer to a previous answer.',
              sources: publicSources(state.sources),
              agent: { searches: state.searches, steps: state.steps + 1 },
            },
            200
          );
        }
      }
      if (!isLastStep && action && (action.action === 'build_app' || action.action === 'build_status')) {
        const origin = requestUrl ? requestUrl.origin : '';
        const priorBuild = parsePriorBuildContext(state.context);
        if (priorBuild) {
          const priorOutcome = Object.assign({}, priorBuild, {
            sourceUrl: priorBuild.downloadUrl || priorBuild.runUrl,
            sourceTitle: priorBuild.downloadUrl ? 'تحميل APK' : 'متابعة البناء في GitHub',
            label: action.appName || 'بناء تطبيق أندرويد',
          });
          const priorAnswer = priorBuild.state === 'unavailable'
            ? (action.action === 'build_app'
              ? buildFilesFinalText(action)
              : 'أداة البناء التلقائي غير مهيأة على الخادم حاليًا. لبناء التطبيق يدويًا استخدم JDK 17 وAndroid SDK وGradle wrapper ثم نفذ ./gradlew assembleDebug للنسخة التجريبية أو ./gradlew assembleRelease للنسخة النهائية.')
            : buildOutcomeFinalText(priorOutcome, action, lastUserText(messages));
          if (priorAnswer) {
            const mergedPrior = [...state.sources];
            if (priorOutcome.sourceUrl && !mergedPrior.some((source) => source.url === priorOutcome.sourceUrl) && mergedPrior.length  < MAX_AGENT_SOURCES) {
              mergedPrior.push({ title: priorOutcome.sourceTitle, url: priorOutcome.sourceUrl });
            }
            const priorBody = successBody(result.provider, priorAnswer, mergedPrior, { searches: state.searches, steps: state.steps + 1 });
            priorBody.final = true;
            priorBody.action = action.action;
            priorBody.runId = priorBuild.runId || '';
            priorBody.stepResults = [{ kind: 'build', query: action.appName || priorOutcome.label, url: priorOutcome.sourceUrl || '', count: priorBuild.runId ? 1 : 0 }];
            return jsonResponse(priorBody, 200);
          }
        }
        let outcome = action.action === 'build_app'
          ? await startAgentBuild(env, action, origin, lastUserText(messages))
          : await checkAgentBuild(env, action.runId, origin);
        if (outcome.state === 'failed' && action.action === 'build_status' && payload.buildRepair === true && !isLastStep && !outcome.alreadyRepair) {
          const repairedOutcome = await attemptBuildRepair(env, outcome, action, origin, messages, targetProvider);
          if (repairedOutcome && repairedOutcome.state === 'started') outcome = repairedOutcome;
        }
        if (outcome.state === 'rejected' && outcome.reason === 'incomplete_app' && action.action === 'build_app' && !isLastStep) {
          const priorRejCount = (String(state.context || '').match(/BUILD_REJECTED\b/g) || []).length;
          const dubbingWordsRe2 = /(دبلج|تعليق صوتي|voice\s*-?\s*over|dubbing|dubber|\bdub\b)/i;
          const dubbingIntent = dubbingWordsRe2.test(String(lastUserText(messages) || '') + ' ' + String(action.appName || '')) || (outcome.issues || []).some((issue) => String(issue).startsWith('dubbing_'));
          if (priorRejCount >= 2 && dubbingIntent) {
            const templateAction = dubberTemplateAction(action.appName);
            const templateOutcome = await startAgentBuild(env, templateAction, origin, lastUserText(messages));
            if (templateOutcome.state === 'started') { outcome = templateOutcome; action = templateAction; }
          }
        }
        const mergedBuildSources = [...state.sources];
        if (outcome.sourceUrl && !mergedBuildSources.some((source) => source.url === outcome.sourceUrl) && mergedBuildSources.length < MAX_AGENT_SOURCES) {
          mergedBuildSources.push({ title: outcome.sourceTitle || 'نتيجة البناء', url: outcome.sourceUrl });
        }
        const buildFinalAnswer = buildOutcomeFinalText(outcome, action, lastUserText(messages));
        if (outcome.state === 'rejected') {
          const priorRejections = (String(state.context || '').match(/BUILD_REJECTED\b/g) || []).length;
          if (priorRejections >= 2) {
            const rejectedIsFake = outcome.reason === 'fake_success_stub';
            const rejectedIsIncomplete = outcome.reason === "incomplete_app";
          const rejectedText = /[\u0600-\u06FF]/.test(String(lastUserText(messages) || "") + " " + (action.appName || ""))
            ? (rejectedIsIncomplete
              ? "رفضت أداة البناء هذا المشروع في كل محاولاته لأنه غير مكتمل أو يدّعي وظائف غير موجودة في الكود، لذلك لم يبدأ أي بناء ولم يُنتج أي APK. اطلب منه بناء تطبيق يعمل كاملًا داخل الهاتف مع تنفيذ فعلي لكل زر وميزة مطلوبة."
              : rejectedIsFake
                ? "رفضت أداة البناء هذا المشروع في كل محاولاته لأنه يدّعي معالجة وهمية: يختار الفيديو ثم يعرض نجاحًا دون أي دبلجة أو تشغيل أو تسجيل حقيقي، لذلك لم يبدأ أي بناء ولم يُنتج أي APK. اطلب من الوكيل بناء تطبيق يعمل كاملًا داخل الهاتف: مشغل فيديو حقيقي مع تسجيل مقاطع صوتية ونطق نصي متزامن."
                : "رفضت أداة البناء هذا المشروع في كل محاولاته لأنه يستخدم عنوان خادم وهميًا، لذلك لم يبدأ أي بناء ولم يُنتج أي APK. الكود الذي ولّده الوكيل فيه رفع إلى عنوان غير موجود، وهذا سبب ظهور «Upload failed» في التطبيق السابق. اطلب من الوكيل بناء تطبيق يعمل كاملًا داخل الهاتف بدون أي خادم وهمي.")
            : (rejectedIsIncomplete
              ? "The build tool rejected this project on every attempt because it is incomplete or claims features that are not implemented in the code, so no build was started and no APK was produced. Ask for a complete on-device app where every button and requested feature is really implemented."
              : rejectedIsFake
                ? "The build tool rejected this project on every attempt because it claims fake processing: it picks a video and then shows success without any real dubbing, playback, or recording, so no build was started and no APK was produced. Ask for a complete on-device app with a real video player, recorded voice clips, and spoken lines in sync."
                : "The build tool rejected this project on every attempt because its code uses a placeholder server address, so no build was started and no APK was produced. Ask for a complete on-device app with no invented server endpoint.");
            const rejectedBody = successBody(result.provider, rejectedText, mergedBuildSources, { searches: state.searches, steps: state.steps + 1 });
            rejectedBody.final = true;
            rejectedBody.action = action.action;
            rejectedBody.appName = action.appName || '';
            rejectedBody.runId = '';
            rejectedBody.stepResults = [{ kind: 'build', query: action.appName || outcome.label || 'بناء تطبيق أندرويد', url: '', count: 0 }];
            return jsonResponse(rejectedBody, 200);
          }
        }
        if (buildFinalAnswer) {
          const finalBody = successBody(result.provider, buildFinalAnswer, mergedBuildSources, { searches: state.searches, steps: state.steps + 1 });
          finalBody.final = true;
          finalBody.action = action.action;
          finalBody.appName = action.appName || '';
          finalBody.runId = outcome.runId || action.runId || '';
          finalBody.stepResults = [{ kind: 'build', query: action.appName || outcome.label || 'بناء تطبيق أندرويد', url: outcome.sourceUrl || '', count: outcome.runId ? 1 : 0 }];
          return jsonResponse(finalBody, 200);
        }
        return jsonResponse(
          {
            provider: result.provider,
            final: false,
            action: action.action,
            appName: action.appName || '',
            runId: outcome.runId || action.runId || '',
            stepResults: [
              {
                kind: 'build',
                query: action.appName || outcome.label || 'بناء تطبيق أندرويد',
                url: outcome.sourceUrl || '',
                count: outcome.runId ? 1 : 0,
              },
            ],
            contextBlock: outcome.contextBlock.slice(0, MAX_SOURCES_CHARS),
            sources: publicSources(mergedBuildSources),
            agent: { searches: state.searches, steps: state.steps + 1 },
          },
          200
        );
      }
      const nextSteps = state.steps + 1;
      if (isLastStep) {
        const answer =
          action && action.action === 'final'
            ? action.answer
            : action && (action.action === 'search' || action.action === 'read' || action.action === 'build_app' || action.action === 'build_status')
              ? AGENT_BUDGET_MSG
              : result.text;
        const body = successBody(result.provider, answer, state.sources, { searches: state.searches, steps: nextSteps });
        body.final = true;
        return jsonResponse(body, 200);
      }
      if ((!action || action.action === 'final') && shouldForceAgentSearch(messages, state)) {
        // The model tried to finish before any search was executed. Do not accept
        // that final: the worker itself executes one real search on the last user
        // message in this same step and returns the sources for the next step.
        // This guarantees at least one executed search for factual/task turns,
        // while trivial greetings above are exempt and may finish directly.
        action = {
          action: 'search',
          queries: [lastUserText(messages).trim().slice(0, MAX_QUERY_CHARS)],
        };
      }
      if (!action || action.action === 'final') {
        const answer = action ? action.answer : result.text;
        const body = successBody(result.provider, answer, state.sources, { searches: state.searches, steps: nextSteps });
        body.final = true;
        return jsonResponse(body, 200);
      }
      const merged = [...state.sources];
      const seenUrls = new Set(merged.map((s) => s.url));
      if (action.action === 'read') {
        const page = await fetchPageText(action.url, searchTimeoutMs);
        let contextBlock;
        if (page.ok) {
          if (!seenUrls.has(page.url) && merged.length < MAX_AGENT_SOURCES) {
            seenUrls.add(page.url);
            merged.push({ title: page.url, url: page.url });
          }
          contextBlock = ('Page content from ' + page.url + ':\n' + page.text).slice(0, MAX_SOURCES_CHARS);
        } else {
          contextBlock = 'Could not read ' + action.url + ' (' + page.reason + '). Do not invent its contents.';
        }
        return jsonResponse(
          {
            provider: result.provider,
            final: false,
            action: 'read',
            stepResults: [{ kind: 'read', url: page.url || action.url, count: page.ok ? page.text.length : 0 }],
            contextBlock,
            sources: publicSources(merged),
            agent: { searches: state.searches, steps: nextSteps },
          },
          200
        );
      }
      const stepResults = [];
      let contextBlock = '';
      for (const query of action.queries) {
        const found = await collectSources(query, searchTimeoutMs);
        stepResults.push({ kind: 'search', query, count: found.length });
        contextBlock += buildAgentSourcesBlock(query, found) + '\n\n';
        for (const source of found) {
          if (!seenUrls.has(source.url) && merged.length < MAX_AGENT_SOURCES) {
            seenUrls.add(source.url);
            merged.push({ title: source.title, url: source.url });
          }
        }
      }
      return jsonResponse(
        {
          provider: result.provider,
          final: false,
          action: 'search',
          queries: action.queries,
          stepResults,
          contextBlock: contextBlock.slice(0, MAX_SOURCES_CHARS),
          sources: publicSources(merged),
          agent: { searches: state.searches + 1, steps: nextSteps },
        },
        200
      );
    }

    const deep = payload.deep === true;
    let sources = [];
    let effectiveMessages = messages;
    if (deep) {
      const lastUser = [...messages].reverse().find((m) => m.role === 'user');
      const query = lastUser ? lastUser.content.slice(0, MAX_QUERY_CHARS) : '';
      if (query) {
        sources = await collectSources(query, parseSearchTimeoutMs(env));
      }
      if (sources.length > 0) {
        effectiveMessages = [buildDeepSystemMessage(sources), ...messages];
      }
    }

    const result = await runProviderChain(effectiveMessages, env, targetProvider);
    if (result.response) return result.response;
    return jsonResponse(successBody(result.provider, result.text, sources, null), 200);
  },
};
