import 'dotenv/config';
import express from 'express';
import type { Request, Response } from 'express';
import path from 'path';
import http from 'http';
import { fileURLToPath } from 'url';
import { GoogleGenAI } from '@google/genai';
import WebSocket, { WebSocketServer } from 'ws';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const ALLOWED_STAGES = new Set(['opener', 'motivation', 'property', 'price', 'next_step']);
const ALLOWED_TONES = new Set(['warm', 'direct', 'calm']);
const ALLOWED_LENGTHS = new Set(['short', 'standard']);

// Fastest low-latency Gemini model available here: minimal thinking = no thinking overhead.
const GEMINI_MODEL = 'gemini-3.5-flash-lite';
const SERVER_TIMEOUT_MS = 6500;
const MAX_TRANSCRIPT_ITEMS = 8;
const MAX_KB_DOCS = 2;
const MAX_KB_TOTAL_CHARS = 1400;

type CallStage = 'opener' | 'motivation' | 'property' | 'price' | 'next_step';

interface IncomingTranscriptEntry {
  speaker: 'seller' | 'caller';
  text: string;
  timestamp?: string;
}

interface IncomingDoc {
  title: string;
  category: string;
  content: string;
  isDefault?: boolean;
}

interface ValidatedSuggestRequest {
  transcript: IncomingTranscriptEntry[];
  stage: CallStage;
  tone: 'warm' | 'direct' | 'calm';
  replyLength: 'short' | 'standard';
  callerFirstName: string;
  callerGroupLabel: string;
  sellerName: string;
  countyState: string;
  acreage: string;
  documents: IncomingDoc[];
}

interface ParsedLabeledReply {
  detectedTopic: string;
  suggestedStage: CallStage;
  sourceTitle: string;
  replyText: string;
  romanUrduMeaning: string;
  toneTip: string;
  primaryQuestion: string;
  primaryQuestionPurpose: string;
  primaryQuestionStage: CallStage;
}

// Reuse one server-side client so HTTP keep-alive avoids repeated setup/TLS latency.
let cachedClient: GoogleGenAI | null = null;
let cachedApiKey = '';

function getGeminiClient(): GoogleGenAI | null {
  const apiKey = process.env.GEMINI_API_KEY?.trim() ?? '';
  if (!apiKey) return null;
  if (!cachedClient || cachedApiKey !== apiKey) {
    cachedApiKey = apiKey;
    cachedClient = new GoogleGenAI({
      apiKey,
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
  }
  return cachedClient;
}

function cleanString(value: unknown, maxLen: number): string {
  if (typeof value !== 'string') return '';
  return value.replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F]/g, '').trim().slice(0, maxLen);
}

function stripWrappingQuotes(value: string): string {
  return value.trim().replace(/^["“”]+|["“”]+$/g, '').trim();
}

function normalizeStage(value: unknown, fallback: CallStage): CallStage {
  if (typeof value === 'string') {
    const clean = value.trim().toLowerCase();
    if (ALLOWED_STAGES.has(clean)) {
      return clean as CallStage;
    }
  }
  return fallback;
}

function pickMostRelevantDocs(
  rawDocs: unknown[],
  latestSellerText: string
): IncomingDoc[] {
  const sellerTokens = latestSellerText
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter((w) => w.length >= 4);

  const candidates: Array<{ doc: IncomingDoc; score: number }> = [];
  for (const item of rawDocs.slice(0, 10)) {
    if (!item || typeof item !== 'object') continue;
    const raw = item as Record<string, unknown>;
    const title = cleanString(raw.title, 100);
    const category = cleanString(raw.category, 50);
    const content = cleanString(raw.content, 700);
    if (!title || !content) continue;
    const isDefault = Boolean(raw.isDefault);

    const hay = `${title} ${content}`.toLowerCase();
    let score = isDefault ? 0 : 2;
    for (const tok of sellerTokens) {
      if (hay.includes(tok)) score += 1;
    }
    candidates.push({ doc: { title, category, content, isDefault }, score });
  }

  candidates.sort((a, b) => b.score - a.score);

  const picked: IncomingDoc[] = [];
  let usedChars = 0;
  for (const { doc, score } of candidates) {
    // Skip zero-relevance default docs to keep prompt ultra-compact for live speed.
    if (doc.isDefault && score === 0) continue;
    if (picked.length >= MAX_KB_DOCS) break;
    if (usedChars + doc.content.length > MAX_KB_TOTAL_CHARS) {
      const remaining = MAX_KB_TOTAL_CHARS - usedChars;
      if (remaining > 120) {
        picked.push({ ...doc, content: doc.content.slice(0, remaining) });
      }
      break;
    }
    picked.push(doc);
    usedChars += doc.content.length;
  }
  return picked;
}

function validateSuggestRequest(body: unknown): ValidatedSuggestRequest | { error: string } {
  if (!body || typeof body !== 'object') {
    return { error: 'Invalid request body.' };
  }
  const obj = body as Record<string, unknown>;

  const rawTranscript = Array.isArray(obj.transcript) ? obj.transcript : [];
  const transcript: IncomingTranscriptEntry[] = [];
  for (const item of rawTranscript.slice(-MAX_TRANSCRIPT_ITEMS)) {
    if (!item || typeof item !== 'object') continue;
    const entry = item as Record<string, unknown>;
    const speaker =
      entry.speaker === 'seller' ? 'seller' : entry.speaker === 'caller' ? 'caller' : null;
    const text = cleanString(entry.text, 350);
    if (!speaker || !text) continue;
    transcript.push({
      speaker,
      text,
      timestamp: cleanString(entry.timestamp, 12) || undefined,
    });
  }

  const latestSeller = [...transcript].reverse().find((entry) => entry.speaker === 'seller');
  if (!latestSeller) {
    return { error: 'At least one final Seller said line is required.' };
  }

  const rawStage =
    typeof obj.stage === 'string' && ALLOWED_STAGES.has(obj.stage) ? obj.stage : 'opener';
  const rawTone =
    typeof obj.tone === 'string' && ALLOWED_TONES.has(obj.tone) ? obj.tone : 'warm';
  const rawLength =
    typeof obj.replyLength === 'string' && ALLOWED_LENGTHS.has(obj.replyLength)
      ? obj.replyLength
      : 'short';

  const rawDocs = Array.isArray(obj.documents) ? obj.documents : [];
  const documents = pickMostRelevantDocs(rawDocs, latestSeller.text);

  return {
    transcript,
    stage: rawStage as CallStage,
    tone: rawTone as ValidatedSuggestRequest['tone'],
    replyLength: rawLength as ValidatedSuggestRequest['replyLength'],
    callerFirstName: cleanString(obj.callerFirstName, 40) || 'Sam',
    callerGroupLabel: cleanString(obj.callerGroupLabel, 80) || 'a small private land buyer',
    sellerName: cleanString(obj.sellerName, 50),
    countyState: cleanString(obj.countyState, 60),
    acreage: cleanString(obj.acreage, 40),
    documents,
  };
}

function buildCompactSystemInstruction(req: ValidatedSuggestRequest): string {
  const toneWord =
    req.tone === 'direct'
      ? 'friendly and direct'
      : req.tone === 'calm'
        ? 'extra calm and zero-pressure'
        : 'warm and calm';
  const lenWord = req.replyLength === 'short' ? '1-2 short lines' : '2-3 short lines';

  return [
    `Live U.S. land cold-call coach for Sam (non-native English speaker).`,
    `Respond ONLY to the latest "Seller said:" line. Use "Sam said:" as context so you do not repeat Sam.`,
    `Style: simple natural American English, ${lenWord}, ${toneWord}, easy to read aloud.`,
    `Handle any situation (interested, not interested, quick comment, question, objection, or unclear speech—give a polite clarifying line if unclear). Always give a safe line so Sam never gets stuck.`,
    `Rules: NEVER mention listing, agents, assigning a contract, wholesaling, or strategy. NEVER make a price offer or name any dollar number; if asked price, keep talking without a number. Use provided KB notes only when relevant; never invent script facts.`,
    `Output ONLY these 6 lines in this exact order (no markdown, no extra text):`,
    `REPLY: <spoken English>`,
    `URDU: <short Roman Urdu meaning in Latin letters>`,
    `NEXT: <1 short follow-up question, no price number>`,
    `WHY: <short reason>`,
    `TOPIC: <3-6 words>`,
    `STAGE: <opener|motivation|property|price|next_step>`,
  ].join('\n');
}

function buildCompactUserPrompt(req: ValidatedSuggestRequest): string {
  const lines = req.transcript.map(
    (entry) => `${entry.speaker === 'seller' ? 'Seller said' : 'Sam said'}: ${entry.text}`
  );
  const metaParts = [`Caller: ${req.callerFirstName}`];
  if (req.sellerName) metaParts.push(`Seller: ${req.sellerName}`);
  if (req.countyState) metaParts.push(`County: ${req.countyState}`);
  if (req.acreage) metaParts.push(`Lot: ${req.acreage}`);
  metaParts.push(`Stage: ${req.stage}`);

  const parts = [metaParts.join(' | '), 'Recent timeline:', ...lines];

  if (req.documents.length > 0) {
    parts.push('KB guidance:');
    for (const doc of req.documents) {
      parts.push(`[${doc.title}] ${doc.content}`);
    }
  }

  parts.push('Reply to the latest Seller said line:');
  return parts.join('\n');
}

function parseLabeledText(
  rawText: string,
  fallbackStage: CallStage,
  defaultSourceTitle: string
): ParsedLabeledReply | null {
  const fields: Record<string, string> = {};
  let currentKey = '';

  for (const rawLine of rawText.split(/\r?\n/)) {
    const match = rawLine.match(/^(REPLY|URDU|NEXT|WHY|TOPIC|STAGE)\s*:\s*(.*)$/i);
    if (match) {
      currentKey = match[1].toUpperCase();
      fields[currentKey] = match[2].trim();
    } else if (currentKey && rawLine.trim()) {
      fields[currentKey] = `${fields[currentKey]} ${rawLine.trim()}`.trim();
    }
  }

  const replyText = stripWrappingQuotes(fields.REPLY || '');
  if (!replyText) return null;

  const suggestedStage = normalizeStage(fields.STAGE, fallbackStage);

  return {
    replyText: replyText.slice(0, 420),
    romanUrduMeaning:
      (fields.URDU || '').trim().slice(0, 420) ||
      'Roman Urdu matlab load ho raha hai.',
    primaryQuestion:
      stripWrappingQuotes(fields.NEXT || '').slice(0, 220) ||
      'Could you tell me a little more about the land?',
    primaryQuestionPurpose:
      (fields.WHY || '').trim().slice(0, 160) || 'Keeps the conversation moving naturally.',
    primaryQuestionStage: suggestedStage,
    detectedTopic: (fields.TOPIC || '').trim().slice(0, 80) || 'Live seller reply',
    suggestedStage,
    sourceTitle: defaultSourceTitle,
    toneTip: 'Keep your voice calm, warm, and unhurried.',
  };
}

function mapGeminiError(err: unknown): { status: number; message: string } {
  const rawMessage = err instanceof Error ? err.message : String(err);
  if (/timeout|timed out|abort/i.test(rawMessage)) {
    return {
      status: 504,
      message: 'Gemini took longer than 6.5s. Showing local fallback so you do not wait.',
    };
  }
  if (/429|RESOURCE_EXHAUSTED|quota|rate/i.test(rawMessage)) {
    return {
      status: 429,
      message: 'Gemini rate limit or quota reached. Showing local fallback.',
    };
  }
  if (/403|PERMISSION_DENIED|API_KEY_INVALID|401/i.test(rawMessage)) {
    return {
      status: 502,
      message: 'Gemini API key was rejected. Check Settings > Secrets. Showing local fallback.',
    };
  }
  if (/404|NOT_FOUND/i.test(rawMessage)) {
    return {
      status: 502,
      message: `Configured Gemini model (${GEMINI_MODEL}) was not found. Showing local fallback.`,
    };
  }
  return {
    status: 502,
    message: 'Gemini could not generate a reply right now. Showing local fallback.',
  };
}

function writeSseEvent(res: Response, event: string, data: Record<string, unknown>): void {
  if (res.writableEnded || res.destroyed) return;
  res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: '48kb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({
      ok: true,
      geminiConfigured: Boolean(process.env.GEMINI_API_KEY?.trim()),
      deepgramConfigured: Boolean(process.env.DEEPGRAM_API_KEY?.trim()),
      model: GEMINI_MODEL,
      streaming: true,
      timeoutMs: SERVER_TIMEOUT_MS,
    });
  });

  // Server-side short-lived Deepgram token route (master DEEPGRAM_API_KEY never leaves the server)
  app.post('/api/deepgram/token', async (_req: Request, res: Response) => {
    const deepgramKey = process.env.DEEPGRAM_API_KEY?.trim() ?? '';
    if (!deepgramKey) {
      res.status(503).json({
        error:
          'Deepgram API key is not configured on the server (add DEEPGRAM_API_KEY in Settings > Secrets). Using browser speech recognition fallback.',
        code: 'missing_key',
      });
      return;
    }

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 6000);

    try {
      const dgRes = await fetch('https://api.deepgram.com/v1/auth/grant', {
        method: 'POST',
        headers: {
          Authorization: `Token ${deepgramKey}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ ttl_seconds: 30 }),
        signal: controller.signal,
      });

      if (!dgRes.ok) {
        if (dgRes.status === 401) {
          res.status(502).json({
            error:
              'Deepgram rejected the server API key (401). Check that the key in Settings > Secrets is valid. Using browser speech recognition fallback.',
            code: 'invalid_key',
          });
          return;
        }
        if (dgRes.status === 403) {
          res.status(502).json({
            error:
              'Deepgram key does not have permission to mint temporary tokens (403 — Member role or higher required). Using browser speech recognition fallback.',
            code: 'insufficient_scope',
          });
          return;
        }
        if (dgRes.status === 429) {
          res.status(429).json({
            error:
              'Deepgram rate limit reached. Using browser speech recognition fallback.',
          });
          return;
        }
        res.status(502).json({
          error:
            `Deepgram could not issue a temporary streaming token (HTTP ${dgRes.status}). Using browser speech recognition fallback.`,
        });
        return;
      }

      const payload = (await dgRes.json().catch(() => null)) as {
        access_token?: string;
        expires_in?: number;
      } | null;

      if (!payload?.access_token || typeof payload.access_token !== 'string') {
        res.status(502).json({
          error:
            'Deepgram returned an invalid token response. Using browser speech recognition fallback.',
        });
        return;
      }

      res.setHeader('Cache-Control', 'no-store');
      res.json({
        accessToken: payload.access_token,
        expiresIn: typeof payload.expires_in === 'number' ? payload.expires_in : 30,
      });
    } catch (err) {
      const isAbort = err instanceof Error && err.name === 'AbortError';
      res.status(isAbort ? 504 : 502).json({
        error: isAbort
          ? 'Deepgram token request timed out. Using browser speech recognition fallback.'
          : 'Could not reach Deepgram to start captions. Using browser speech recognition fallback.',
      });
    } finally {
      clearTimeout(timeoutId);
    }
  });

  // Fast streaming SSE endpoint for live calls
  app.post('/api/suggest/stream', async (req: Request, res: Response) => {
    const validated = validateSuggestRequest(req.body);
    if ('error' in validated) {
      res.status(400).json({ error: validated.error });
      return;
    }

    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error: 'Gemini API key is not configured on the server. Showing local fallback.',
      });
      return;
    }

    res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
    res.setHeader('Cache-Control', 'no-cache, no-transform');
    res.setHeader('Connection', 'keep-alive');
    res.setHeader('X-Accel-Buffering', 'no');
    res.flushHeaders();

    let clientClosed = false;
    let timedOut = false;
    const t0 = Date.now();
    let firstTokenMs: number | null = null;

    const timer = setTimeout(() => {
      timedOut = true;
      if (!clientClosed && !res.writableEnded) {
        writeSseEvent(res, 'error', {
          error: 'Gemini took longer than 6.5s. Showing local fallback so you do not wait.',
        });
        res.end();
      }
    }, SERVER_TIMEOUT_MS);

    res.on('close', () => {
      if (!res.writableEnded) {
        clientClosed = true;
        clearTimeout(timer);
      }
    });

    const sourceTitle =
      validated.documents[0]?.title || `Gemini (${GEMINI_MODEL})`;

    try {
      const stream = await ai.interactions.create({
        model: GEMINI_MODEL,
        input: buildCompactUserPrompt(validated),
        system_instruction: buildCompactSystemInstruction(validated),
        generation_config: {
          thinking_level: 'minimal',
          max_output_tokens: 320,
        },
        stream: true,
        store: false,
      });

      let fullText = '';

      for await (const event of stream) {
        if (clientClosed || timedOut || res.writableEnded) {
          break;
        }
        if (event.event_type === 'step.delta' && event.delta.type === 'text' && event.delta.text) {
          if (firstTokenMs === null) {
            firstTokenMs = Date.now() - t0;
          }
          fullText += event.delta.text;
          writeSseEvent(res, 'delta', {
            delta: event.delta.text,
            firstTokenMs,
            elapsedMs: Date.now() - t0,
          });
        }
      }

      clearTimeout(timer);
      if (clientClosed || timedOut || res.writableEnded) {
        return;
      }

      const parsed = parseLabeledText(fullText, validated.stage, sourceTitle);
      if (!parsed) {
        writeSseEvent(res, 'error', {
          error: 'Gemini returned an incomplete reply. Showing local fallback.',
        });
        res.end();
        return;
      }

      writeSseEvent(res, 'done', {
        engine: 'gemini-adapter',
        model: GEMINI_MODEL,
        firstTokenMs: firstTokenMs ?? Date.now() - t0,
        latencyMs: Date.now() - t0,
        ...parsed,
      });
      res.end();
    } catch (err) {
      clearTimeout(timer);
      if (clientClosed || timedOut || res.writableEnded) return;
      const mapped = mapGeminiError(err);
      writeSseEvent(res, 'error', { error: mapped.message });
      res.end();
    }
  });

  // Non-streaming JSON fallback endpoint (also uses fast gemini-3.5-flash-lite + compact format)
  app.post('/api/suggest', async (req: Request, res: Response) => {
    const validated = validateSuggestRequest(req.body);
    if ('error' in validated) {
      res.status(400).json({ error: validated.error });
      return;
    }

    const ai = getGeminiClient();
    if (!ai) {
      res.status(503).json({
        error: 'Gemini API key is not configured on the server. Showing local fallback.',
      });
      return;
    }

    const t0 = Date.now();
    let timeoutHandle: ReturnType<typeof setTimeout> | null = null;
    try {
      const timeoutPromise = new Promise<never>((_resolve, reject) => {
        timeoutHandle = setTimeout(() => {
          reject(new Error('Gemini request timed out'));
        }, SERVER_TIMEOUT_MS);
      });

      const interaction = await Promise.race([
        ai.interactions.create({
          model: GEMINI_MODEL,
          input: buildCompactUserPrompt(validated),
          system_instruction: buildCompactSystemInstruction(validated),
          generation_config: {
            thinking_level: 'minimal',
            max_output_tokens: 320,
          },
          store: false,
        }),
        timeoutPromise,
      ]);

      const rawOutput = interaction.output_text;
      const sourceTitle =
        validated.documents[0]?.title || `Gemini (${GEMINI_MODEL})`;
      const parsed = rawOutput ? parseLabeledText(rawOutput, validated.stage, sourceTitle) : null;
      if (!parsed) {
        res.status(502).json({
          error: 'Gemini returned an incomplete reply. Showing local fallback.',
        });
        return;
      }

      res.json({
        engine: 'gemini-adapter',
        model: GEMINI_MODEL,
        latencyMs: Date.now() - t0,
        ...parsed,
      });
    } catch (err) {
      const mapped = mapGeminiError(err);
      res.status(mapped.status).json({ error: mapped.message });
    } finally {
      if (timeoutHandle) clearTimeout(timeoutHandle);
    }
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get(/.*/, (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const port = Number(process.env.PORT) || 3000;
  const httpServer = http.createServer(app);

  // Same-origin server-side Deepgram Nova-3 WebSocket proxy.
  // Used automatically when the server API key lacks Member role for /v1/auth/grant (403)
  // so the real key never leaves the server.
  const MAX_DEEPGRAM_PROXY_CLIENTS = 4;
  let activeProxyClients = 0;
  const deepgramWss = new WebSocketServer({ noServer: true });

  httpServer.on('upgrade', (req, socket, head) => {
    const reqUrl = new URL(req.url || '/', `http://${req.headers.host || 'localhost'}`);
    if (reqUrl.pathname !== '/ws/deepgram') {
      // Leave any other upgrade path (e.g., Vite) untouched
      return;
    }

    const deepgramKey = process.env.DEEPGRAM_API_KEY?.trim() ?? '';
    if (!deepgramKey) {
      socket.write('HTTP/1.1 503 Service Unavailable\r\n\r\n');
      socket.destroy();
      return;
    }

    // Require same-origin when Origin header is present (handles reverse proxies safely)
    const originHeader = req.headers.origin;
    if (originHeader) {
      try {
        const originHost = new URL(originHeader).hostname;
        const fwdHostRaw = (req.headers['x-forwarded-host'] as string | undefined)
          ?.split(',')[0]
          ?.trim();
        const fwdHostName = fwdHostRaw ? fwdHostRaw.split(':')[0] : undefined;
        const reqHostName = req.headers.host?.split(':')[0];
        if (
          originHost &&
          originHost !== fwdHostName &&
          originHost !== reqHostName
        ) {
          socket.write('HTTP/1.1 403 Forbidden\r\n\r\n');
          socket.destroy();
          return;
        }
      } catch {
        socket.write('HTTP/1.1 403 Forbidden\r\n\r\n');
        socket.destroy();
        return;
      }
    }

    if (activeProxyClients >= MAX_DEEPGRAM_PROXY_CLIENTS) {
      socket.write('HTTP/1.1 429 Too Many Requests\r\n\r\n');
      socket.destroy();
      return;
    }

    deepgramWss.handleUpgrade(req, socket, head, (clientWs) => {
      activeProxyClients += 1;

      const rawLang = reqUrl.searchParams.get('language') || 'en-US';
      const safeLang = /^[a-zA-Z-]{2,12}$/.test(rawLang) ? rawLang : 'en-US';
      const rawRate = Number.parseInt(reqUrl.searchParams.get('sample_rate') || '16000', 10);
      const safeRate =
        Number.isFinite(rawRate) && rawRate >= 8000 && rawRate <= 48000 ? rawRate : 16000;

      const dgParams = new URLSearchParams({
        model: 'nova-3',
        language: safeLang,
        encoding: 'linear16',
        sample_rate: String(safeRate),
        channels: '1',
        smart_format: 'true',
        punctuate: 'true',
        interim_results: 'true',
        endpointing: '300',
        utterance_end_ms: '1000',
        vad_events: 'true',
      });

      const keyterms = reqUrl.searchParams.getAll('keyterm').slice(0, 12);
      for (const term of keyterms) {
        const cleaned = term.trim().slice(0, 32);
        if (cleaned) dgParams.append('keyterm', cleaned);
      }

      const upstreamUrl = `wss://api.deepgram.com/v1/listen?${dgParams.toString()}`;
      const sessionTag = `dg-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 5)}`;
      console.log(
        `[deepgram-proxy:${sessionTag}] open rate=${safeRate} lang=${safeLang} keyterms=${keyterms.length}`
      );

      const upstreamWs = new WebSocket(upstreamUrl, {
        headers: {
          Authorization: `Token ${deepgramKey}`,
        },
        handshakeTimeout: 6000,
      });

      const normalizeToBuffer = (raw: WebSocket.RawData): Buffer => {
        if (Buffer.isBuffer(raw)) return raw;
        if (Array.isArray(raw)) return Buffer.concat(raw);
        return Buffer.from(raw);
      };

      const logPcmStats = (buf: Buffer, frameNum: number) => {
        const sampleCount = Math.floor(buf.byteLength / 2);
        if (sampleCount <= 0) return;
        let sumSq = 0;
        let maxAbs = 0;
        let nonZero = 0;
        for (let i = 0; i < sampleCount; i++) {
          const s = buf.readInt16LE(i * 2);
          if (s !== 0) nonZero++;
          const abs = s < 0 ? -s : s;
          if (abs > maxAbs) maxAbs = abs;
          const n = s / 32768;
          sumSq += n * n;
        }
        const rms = Math.sqrt(sumSq / sampleCount);
        const peak = maxAbs / 32767;
        const nzPct = Math.round((nonZero / sampleCount) * 100);
        console.log(
          `[deepgram-proxy:${sessionTag}] pcm frame=${frameNum} bytes=${buf.byteLength} rms=${rms.toFixed(4)} peak=${peak.toFixed(4)} nonZero=${nzPct}%`
        );
      };

      let cleanedUp = false;
      const pendingFrames: Array<{ payload: Buffer | string; isBinary: boolean }> = [];
      let upstreamOpen = false;
      let framesForwarded = 0;
      let bytesForwarded = 0;
      let resultsCount = 0;
      let nonEmptyResultsCount = 0;

      const cleanup = (closeCode?: number, closeReason?: string) => {
        if (cleanedUp) return;
        cleanedUp = true;
        activeProxyClients = Math.max(0, activeProxyClients - 1);
        pendingFrames.length = 0;
        console.log(
          `[deepgram-proxy:${sessionTag}] close code=${closeCode ?? 1000} frames=${framesForwarded} bytes=${bytesForwarded} results=${resultsCount} nonEmpty=${nonEmptyResultsCount}`
        );

        if (upstreamWs.readyState === WebSocket.OPEN || upstreamWs.readyState === WebSocket.CONNECTING) {
          try {
            if (upstreamWs.readyState === WebSocket.OPEN) {
              upstreamWs.send(JSON.stringify({ type: 'CloseStream' }));
            }
            upstreamWs.close();
          } catch {
            // ignore
          }
        }
        if (clientWs.readyState === WebSocket.OPEN || clientWs.readyState === WebSocket.CONNECTING) {
          try {
            clientWs.close(
              closeCode && closeCode >= 1000 && closeCode <= 4999 ? closeCode : 1000,
              closeReason?.slice(0, 100)
            );
          } catch {
            // ignore
          }
        }
      };

      upstreamWs.on('open', () => {
        upstreamOpen = true;
        while (pendingFrames.length > 0 && upstreamWs.readyState === WebSocket.OPEN) {
          const item = pendingFrames.shift();
          if (item) {
            upstreamWs.send(item.payload, { binary: item.isBinary });
          }
        }
      });

      upstreamWs.on('message', (data, isBinary) => {
        if (!isBinary) {
          const text = data.toString();
          try {
            const parsed = JSON.parse(text) as {
              type?: string;
              is_final?: boolean;
              speech_final?: boolean;
              start?: number;
              duration?: number;
              description?: string;
              err_msg?: string;
              channel?: {
                alternatives?: Array<{ transcript?: string; confidence?: number }>;
              };
            };
            if (parsed.type === 'Results') {
              resultsCount++;
              const alts = parsed.channel?.alternatives ?? [];
              const tr = alts[0]?.transcript ?? '';
              const conf = typeof alts[0]?.confidence === 'number' ? alts[0].confidence : 0;
              if (tr.trim()) nonEmptyResultsCount++;
              if (tr.trim() || resultsCount <= 3 || resultsCount % 10 === 0) {
                console.log(
                  `[deepgram-proxy:${sessionTag}] Results #${resultsCount} is_final=${parsed.is_final} speech_final=${parsed.speech_final} start=${parsed.start} dur=${parsed.duration} alts=${alts.length} conf=${conf.toFixed(3)} len=${tr.length} text=${JSON.stringify(tr.slice(0, 80))}`
                );
              }
            } else if (parsed.type === 'Error' || parsed.err_msg) {
              console.log(
                `[deepgram-proxy:${sessionTag}] Error ${parsed.description || parsed.err_msg || 'unknown'}`
              );
            } else if (parsed.type) {
              console.log(`[deepgram-proxy:${sessionTag}] msg type=${parsed.type}`);
            }
          } catch {
            // non-JSON upstream message
          }
          if (clientWs.readyState === WebSocket.OPEN) {
            clientWs.send(text, { binary: false });
          }
          return;
        }
        if (clientWs.readyState === WebSocket.OPEN) {
          clientWs.send(normalizeToBuffer(data), { binary: true });
        }
      });

      upstreamWs.on('unexpected-response', (_uReq, uRes) => {
        const status = uRes.statusCode ?? 502;
        const msg =
          status === 401 || status === 403
            ? `Deepgram rejected server key (HTTP ${status}).`
            : `Deepgram rejected stream (HTTP ${status}).`;
        if (clientWs.readyState === WebSocket.OPEN) {
          try {
            clientWs.send(JSON.stringify({ type: 'Error', description: msg }));
          } catch {
            // ignore
          }
        }
        cleanup(1011, msg);
      });

      upstreamWs.on('error', () => {
        cleanup(1011, 'Deepgram upstream connection error.');
      });

      upstreamWs.on('close', (code) => {
        cleanup(code === 1000 ? 1000 : 1011, 'Deepgram stream closed.');
      });

      clientWs.on('message', (data, isBinary) => {
        const payload = isBinary ? normalizeToBuffer(data) : data.toString();
        if (isBinary && Buffer.isBuffer(payload)) {
          framesForwarded++;
          bytesForwarded += payload.byteLength;
          if (framesForwarded === 1 || framesForwarded % 25 === 0) {
            logPcmStats(payload, framesForwarded);
          }
        }
        if (upstreamOpen && upstreamWs.readyState === WebSocket.OPEN) {
          upstreamWs.send(payload, { binary: isBinary });
        } else if (!upstreamOpen && pendingFrames.length < 60) {
          pendingFrames.push({ payload, isBinary });
        }
      });

      clientWs.on('error', () => cleanup(1011));
      clientWs.on('close', () => cleanup(1000));
    });
  });

  httpServer.listen(port, '0.0.0.0', () => {
    console.log(`Land Acquisition AI Assistant server listening on http://0.0.0.0:${port}`);
  });
}

void createServer();
