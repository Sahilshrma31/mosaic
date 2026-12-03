export {}; // makes this file a module, so its names don't clash with home.ts in the global scope

// Mirrors the Pydantic models in main.py, so the compiler catches a mismatch between
// what the page sends/reads and what the API expects (e.g. a typo like `data.answr`).
interface ChatRequest {
  question: string;
  conversation_id: string;
}

interface Source {
  n: number;
  source: "gmail" | "notion";
  title: string;
  url: string | null;
  date: string | null;
}

interface TraceStep {
  round: number;
  call: string;
  result: string;
  ms?: number | null; // how long the tool took; null for the agent's own tools
}

interface ProposedAction {
  id: string;
  title: string;
  from_status: string;
  to_status: string;
  evidence: { title: string | null; from: string | null; date: string | null; url: string | null } | null;
}

interface Usage {
  rounds: number;
  tool_calls: number;
  input_tokens: number;
  output_tokens: number;
}

interface ChatResponse {
  answer: string;
  sources: Source[];
  plan: string[];
  trace: TraceStep[];
  actions: ProposedAction[];
  model: string;
  status: "ok" | "incomplete" | "overloaded" | "timeout" | "limited";
  usage: Usage;
  elapsed_ms: number;
  cached: boolean;
}

// Progress events from POST /chat/stream (see EventCallback in agent.py), one per SSE message.
type StreamEvent =
  | { type: "thinking"; round: number }
  | { type: "step"; round: number; tool: string; args: Record<string, unknown>; result: string }
  | { type: "retry" }
  | ({ type: "answer" } & ChatResponse)
  | { type: "error"; text: string };

interface AppConfig {
  data: "mock" | "live";
  demo: boolean;
  today: string | null; // the pinned "today" on sample data, e.g. "2026-10-24"
}

interface Fact {
  id: number;
  fact: string;
}

/** Look up a required element by id, failing loudly if the HTML and the script drift apart. */
function byId<T extends HTMLElement>(id: string): T {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Missing #${id} in chat.html`);
  return element as T;
}

const messages = byId<HTMLDivElement>("messages");
const form = byId<HTMLFormElement>("chat-form");
const input = byId<HTMLTextAreaElement>("question");
const sendButton = byId<HTMLButtonElement>("send");
const welcomeTemplate = byId<HTMLTemplateElement>("welcome-template");

// One id per conversation. Every question sends it, so the server can load this chat's
// earlier turns (short-term memory). It's kept in localStorage, so a reload reopens the same
// chat; "New chat" starts a fresh one. Storage can be unavailable (private mode, blocked
// cookies), so every access is guarded and the chat simply isn't restored then.
const CHAT_KEY = "mosaic.conversation";

function savedChatId(): string | null {
  try {
    return localStorage.getItem(CHAT_KEY);
  } catch {
    return null;
  }
}

function rememberChat(id: string): void {
  try {
    localStorage.setItem(CHAT_KEY, id);
  } catch {
    /* storage blocked: the chat just won't survive a reload */
  }
}

let conversationId = savedChatId() ?? crypto.randomUUID();
let busy = false; // one question at a time
let controller: AbortController | null = null; // aborts the running question (Stop, New chat)
const asked: string[] = []; // questions of this chat, so follow-up chips don't repeat them
let showMemory = false; // the "What Mosaic remembers" panel: live data outside the demo only

/** Create an element with a class and optional text. Text always goes in via textContent. */
function el<K extends keyof HTMLElementTagNameMap>(tag: K, className = "", text = ""): HTMLElementTagNameMap[K] {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

// Line icons (24x24, drawn with the current text colour). Built as SVG elements, not markup
// strings, so nothing is ever parsed as HTML.
const ICONS = {
  send: "M12 19V5M5 12l7-7 7 7",
  stop: "M7 7h10v10H7z",
  copy: "M9 9h11v11H9zM5 15H4V4h11v1",
  check: "M5 12l5 5L20 7",
  arrow: "M5 12h14M13 6l6 6-6 6",
  retry: "M4 12a8 8 0 1 0 2.4-5.7M4 4v4h4",
  close: "M6 6l12 12M18 6L6 18",
  steps: "M4 6h16M4 12h10M4 18h6",
};

function icon(name: keyof typeof ICONS): SVGSVGElement {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("aria-hidden", "true");
  svg.classList.add("icon", `icon-${name}`);
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d", ICONS[name]);
  svg.append(path);
  return svg;
}

/** A small text button with an icon, used in the answer's toolbar and the error card. */
function toolButton(iconName: keyof typeof ICONS, label: string): HTMLButtonElement {
  const button = el("button", "tool");
  button.type = "button";
  button.append(icon(iconName), el("span", "", label));
  return button;
}

/** Only real web links become hrefs, so a javascript: URL from data can never be clicked. */
function safeUrl(url: string | null): string | null {
  return url && /^https?:\/\//.test(url) ? url : null;
}

function linkTo<T extends HTMLElement>(node: T, url: string | null): T {
  if (node instanceof HTMLAnchorElement && url) {
    node.href = url;
    node.target = "_blank";
    node.rel = "noopener noreferrer";
  }
  return node;
}

/** A small "GMAIL" / "NOTION" tag naming where an item came from. */
function sourceTag(source: "gmail" | "notion"): HTMLSpanElement {
  return el("span", `src ${source}`, source === "gmail" ? "Gmail" : "Notion");
}

function formatDate(value: string | null): string {
  if (!value) return "";
  // A bare date ("2026-10-24") is read by Date() as UTC midnight, which shows as 23 Oct in
  // timezones behind UTC. Build it as a local date instead; full timestamps parse as usual.
  const dateOnly = value.match(/^(\d{4})-(\d{2})-(\d{2})$/);
  const parsed = dateOnly ? new Date(Number(dateOnly[1]), Number(dateOnly[2]) - 1, Number(dateOnly[3])) : new Date(value);
  return isNaN(parsed.getTime()) ? value : parsed.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
}

function scrollToEnd(): void {
  messages.scrollTop = messages.scrollHeight;
}

/**
 * Render the inline parts of one line: **bold**, *italic*, `code` and [n] citations, everything
 * else as text. This is a tiny Markdown subset built from DOM nodes, never innerHTML, so the
 * LLM's output is formatted without ever being able to inject markup. Bold is matched before
 * italic so "**x**" is never read as two italics; italic must start with a non-space, so a
 * "* " bullet marker is never mistaken for it.
 */
function renderInline(line: string, sources: Map<number, Source>): Node[] {
  const nodes: Node[] = [];
  for (const piece of line.split(/(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`|\[\d+\])/g)) {
    if (!piece) continue;
    const bold = piece.match(/^\*\*([^*]+)\*\*$/);
    const italic = piece.match(/^\*([^*]+)\*$/);
    const code = piece.match(/^`([^`]+)`$/);
    const cite = piece.match(/^\[(\d+)\]$/);
    // Bold and italic text is parsed again, so citations or code inside them still render,
    // e.g. *(Note: Razorpay [5] is a general SDE role)* keeps [5] as a clickable chip.
    if (bold) {
      const strong = el("strong");
      strong.append(...renderInline(bold[1], sources));
      nodes.push(strong);
    } else if (italic) {
      const em = el("em");
      em.append(...renderInline(italic[1], sources));
      nodes.push(em);
    } else if (code) {
      nodes.push(el("code", "inline", code[1]));
    } else if (cite && sources.has(Number(cite[1]))) {
      const source = sources.get(Number(cite[1]))!;
      const url = safeUrl(source.url);
      const chip = linkTo(el(url ? "a" : "span", "cite", cite[1]), url);
      chip.title = `${source.source === "gmail" ? "Gmail" : "Notion"}: ${source.title}`;
      nodes.push(chip);
    } else {
      nodes.push(document.createTextNode(piece));
    }
  }
  return nodes;
}

/**
 * Turn the answer into block elements: "#"-style headings, "---" dividers, bullet / numbered
 * lists (lines starting "- ", "* " or "1. ") and paragraphs for everything else.
 */
function renderAnswer(answer: string, sources: Map<number, Source>): HTMLDivElement {
  const body = el("div", "answer");
  let list: HTMLUListElement | HTMLOListElement | null = null;
  for (const raw of answer.split("\n")) {
    const line = raw.trim();
    const heading = line.match(/^#{1,6}\s+(.*)$/);
    const bullet = line.match(/^[-*]\s+(.*)$/);
    const numbered = line.match(/^\d+\.\s+(.*)$/);
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(line)) {
      list = null;
      body.append(el("hr"));
    } else if (heading) {
      list = null;
      const title = el("h4");
      title.append(...renderInline(heading[1], sources));
      body.append(title);
    } else if (bullet || numbered) {
      const tag = bullet ? "ul" : "ol";
      if (!list || list.tagName.toLowerCase() !== tag) {
        list = el(tag);
        body.append(list);
      }
      const item = el("li");
      item.append(...renderInline((bullet ?? numbered)![1], sources));
      list.append(item);
    } else if (line) {
      list = null;
      const paragraph = el("p");
      paragraph.append(...renderInline(line, sources));
      body.append(paragraph);
    } else {
      list = null;
    }
  }
  return body;
}

/** "Sources": one compact card per cited item, numbered like the [n] chips, linking to the original. */
function renderSources(sources: Source[]): HTMLElement {
  const section = el("section", "reply-sources");
  section.append(el("h5", "reply-label", "Sources"));
  const grid = el("div", "source-grid");
  for (const source of sources) {
    const url = safeUrl(source.url);
    const card = linkTo(el(url ? "a" : "div", "source-card"), url);
    const head = el("div", "source-head");
    head.append(el("span", "cite", String(source.n)), sourceTag(source.source));
    card.append(head, el("b", "", source.title), el("span", "meta", formatDate(source.date)));
    grid.append(card);
  }
  section.append(grid);
  return section;
}

/**
 * A tracker update waiting for the student's decision. Nothing changes until "Update" is clicked.
 * Every word comes from the server's evidence, not the model's prose, so the card shows exactly
 * what will change and which mail it's based on.
 */
function renderAction(action: ProposedAction): HTMLDivElement {
  const card = el("div", "action-card");
  card.append(el("h5", "reply-label", "Needs your approval"));
  card.append(el("div", "action-title", `Update ${action.title} in your tracker?`));
  const change = el("div", "action-change");
  change.append(el("span", "chip", action.from_status), icon("arrow"), el("span", "chip warn", action.to_status));
  card.append(change);

  const proof = action.evidence;
  const url = safeUrl(proof?.url ?? null);
  const basis = linkTo(el(url ? "a" : "div", "action-basis"), url);
  basis.textContent = proof
    ? `Based on: ${proof.title ?? "a mail"} · ${proof.from ?? "unknown sender"} · ${formatDate(proof.date)}`
    : "You asked for this change.";
  card.append(basis);

  const yes = el("button", "pill dark sm", "Update tracker");
  const no = el("button", "pill sm", "Not now");
  yes.type = no.type = "button";
  const buttons = el("div", "action-buttons");
  buttons.append(yes, no);
  card.append(buttons);

  const decide = async (approve: boolean) => {
    yes.disabled = no.disabled = true;
    let message: string;
    let ok = false;
    try {
      const response = await fetch(`/actions/${encodeURIComponent(action.id)}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ conversation_id: conversationId, approve }),
      });
      ok = response.ok;
      message = response.ok
        ? ((await response.json()) as { message: string }).message
        : "This update has expired or was already decided. Ask again if it's still needed.";
    } catch {
      message = "Couldn't reach the server, so nothing was changed.";
    }
    buttons.replaceWith(el("div", `action-result${ok ? "" : " failed"}`, message));
  };
  yes.addEventListener("click", () => void decide(true));
  no.addEventListener("click", () => void decide(false));
  return card;
}

/** The plan (if any) and every tool call per round, hidden until "Steps" is clicked. */
function renderTrace(data: ChatResponse): HTMLDivElement {
  const panel = el("div", "trace-panel");
  panel.hidden = true;
  if (data.plan.length) {
    panel.append(el("h5", "reply-label", "Plan"));
    const steps = el("ol", "trace-plan");
    for (const question of data.plan) steps.append(el("li", "", question));
    panel.append(steps);
  }
  panel.append(el("h5", "reply-label", "Tool calls"));
  const list = el("ol", "trace-steps");
  for (const step of data.trace) {
    const item = el("li");
    const took = step.ms == null ? "" : step.ms >= 1000 ? ` · ${(step.ms / 1000).toFixed(1)}s` : ` · ${step.ms}ms`;
    item.append(el("span", "round", `R${step.round}`), el("code", "", step.call), el("span", "result", step.result + took));
    list.append(item);
  }
  panel.append(list);
  return panel;
}

/** The answer as plain text for the clipboard, with its sources listed underneath. */
function plainText(data: ChatResponse): string {
  const lines = data.sources.map(
    (s) => `[${s.n}] ${s.source === "gmail" ? "Gmail" : "Notion"}: ${s.title}${s.date ? ` (${formatDate(s.date)})` : ""}${s.url ? ` ${s.url}` : ""}`,
  );
  return lines.length ? `${data.answer}\n\nSources:\n${lines.join("\n")}` : data.answer;
}

/** "2 searches · 9.8s · gemini-3.5-flash", plus Copy and Steps. What the answer cost, at a glance. */
function renderToolbar(data: ChatResponse, trace: HTMLDivElement): HTMLDivElement {
  const bar = el("div", "reply-toolbar");
  const searches = data.trace.filter((step) => /^(search_emails|query_notion)\(/.test(step.call)).length;
  const facts = data.cached
    ? ["Instant", "cached answer"]
    : [
        `${searches} search${searches === 1 ? "" : "es"}`,
        `${(data.elapsed_ms / 1000).toFixed(1)}s`,
        ...(data.model ? [data.model] : []),
      ];
  bar.append(el("span", "reply-facts", facts.join(" · ")));

  const copy = toolButton("copy", "Copy");
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(plainText(data));
      copy.replaceChildren(icon("check"), el("span", "", "Copied"));
    } catch {
      copy.replaceChildren(icon("close"), el("span", "", "Copy failed"));
    }
    window.setTimeout(() => copy.replaceChildren(icon("copy"), el("span", "", "Copy")), 1800);
  });
  bar.append(copy);

  if (data.trace.length || data.plan.length) {
    const steps = toolButton("steps", "Steps");
    steps.setAttribute("aria-expanded", "false");
    steps.addEventListener("click", () => {
      trace.hidden = !trace.hidden;
      steps.setAttribute("aria-expanded", String(!trace.hidden));
    });
    bar.append(steps);
  }
  return bar;
}

/** One assistant turn: a small "Mosaic" header and a body that's filled as the answer arrives. */
function addReply(): { reply: HTMLElement; body: HTMLDivElement; head: HTMLDivElement } {
  document.getElementById("welcome")?.remove(); // the welcome screen goes away with the first question
  const reply = el("article", "reply");
  const head = el("div", "reply-head");
  const mark = el("span", "logo-mark small");
  for (let i = 0; i < 4; i++) mark.append(el("span"));
  head.append(mark, el("b", "", "Mosaic"));
  const body = el("div", "reply-body");
  reply.append(head, body);
  messages.append(reply);
  scrollToEnd();
  return { reply, body, head };
}

function addUserMessage(question: string): void {
  document.getElementById("welcome")?.remove();
  messages.append(el("div", "msg user", question));
  scrollToEnd();
}

/**
 * POST the question to /chat/stream and call `onEvent` for every progress event as it arrives.
 * Resolves with the final answer; throws on network errors, non-200 replies and "error" events.
 *
 * The reply is a stream of Server-Sent Events ("data: {json}" blocks separated by a blank
 * line). EventSource can't send a POST body, so the body is read chunk by chunk with fetch.
 * A chunk can end in the middle of an event, so the unfinished tail is kept for the next one.
 * Aborting `signal` closes the connection, and the server then cancels the agent.
 */
async function askMosaic(question: string, onEvent: (event: StreamEvent) => void, signal: AbortSignal): Promise<ChatResponse> {
  const body: ChatRequest = { question, conversation_id: conversationId };
  const response = await fetch("/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok || !response.body) {
    // 429 (rate limit) and 422 (bad input) carry a readable explanation in `detail`.
    const detail = await response.json().then((d: { detail?: unknown }) => d.detail).catch(() => null);
    throw new Error(typeof detail === "string" ? detail : `The server answered ${response.status}. Please try again.`);
  }

  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() ?? "";
    for (const block of blocks) {
      if (!block.startsWith("data: ")) continue;
      const event = JSON.parse(block.slice(6)) as StreamEvent;
      if (event.type === "answer") return event;
      if (event.type === "error") throw new Error(event.text);
      onEvent(event);
    }
  }
  throw new Error("The connection closed before the answer arrived. Please try again.");
}

/** "2 results" → "2 mails" / "10 rows"; errors become "failed"; anything else is hidden. */
function friendlyResult(tool: string, result: string): string {
  if (result.startsWith("ERROR")) return "failed";
  const count = result.match(/^(\d+) results?/);
  if (!count) return "";
  const n = Number(count[1]);
  const noun = tool === "search_emails" ? "mail" : "row";
  return `${n} ${noun}${n === 1 ? "" : "s"}`;
}

/** One live step line, e.g. [GMAIL] Searching "swiggy"  2 mails. */
function renderLiveStep(event: Extract<StreamEvent, { type: "step" }>): HTMLLIElement {
  const item = el("li", "appear");
  const { tool, args } = event;
  if (tool === "search_emails") {
    item.append(sourceTag("gmail"), el("span", "what", `Searching “${String(args.query ?? "")}”`));
  } else if (tool === "query_notion") {
    const status = args.status ? ` · ${String(args.status)}` : "";
    item.append(sourceTag("notion"), el("span", "what", `Reading ${String(args.database ?? "")}${status}`));
  } else if (tool === "plan") {
    const count = Array.isArray(args.sub_questions) ? args.sub_questions.length : 0;
    item.append(el("span", "what", `Split the question into ${count} parts`));
  } else if (tool === "remember") {
    item.append(el("span", "what", "Saving to memory"));
  } else if (tool === "propose_status_update") {
    item.append(sourceTag("notion"), el("span", "what", "Preparing a tracker update for you to approve"));
  } else {
    item.append(el("span", "what", tool));
  }
  item.append(el("span", "result", friendlyResult(tool, event.result)));
  return item;
}

/**
 * The "working on it" panel: live step lines, what the agent is doing now, and a timer.
 * Every line comes from a real event (a model call starting, a tool call finishing), so the
 * page never shows progress that didn't happen.
 */
function startLivePanel(body: HTMLDivElement): { handle: (event: StreamEvent) => void; stop: () => void } {
  const panel = el("div", "live-panel");
  const steps = el("ol", "live-steps");
  const label = el("span", "label", "Understanding your question");
  const timer = el("span", "timer", "0s");
  const status = el("div", "live-status");
  status.append(el("span", "spinner"), label, timer);
  panel.append(steps, status);
  body.append(panel);

  const started = performance.now();
  const tick = window.setInterval(() => {
    timer.textContent = `${Math.round((performance.now() - started) / 1000)}s`;
  }, 1000);

  const handle = (event: StreamEvent) => {
    if (event.type === "thinking") {
      label.textContent = event.round === 1 ? "Understanding your question" : "Reading what it found";
    } else if (event.type === "step") {
      steps.append(renderLiveStep(event));
    } else if (event.type === "retry") {
      // The next model starts over, so the steps so far no longer apply.
      steps.replaceChildren(el("li", "note appear", "Retrying with a backup model"));
      label.textContent = "Understanding your question";
    }
    scrollToEnd();
  };
  return { handle, stop: () => window.clearInterval(tick) };
}

/** A failed or stopped answer, with a button that asks the same question again. */
function renderProblem(message: string, question: string, kind: "error" | "stopped" = "error"): HTMLDivElement {
  const card = el("div", `reply-problem ${kind}`);
  card.append(el("p", "", message));
  const retry = toolButton("retry", "Try again");
  retry.addEventListener("click", () => submitQuestion(question));
  card.append(retry);
  return card;
}

// Questions that work well on the sample data. After each answer, up to three whose topic
// hasn't come up yet are offered, so a visitor always has an easy next thing to try.
// The topic is matched loosely, so "What's happening with Swiggy?" also retires the Swiggy one.
const SAMPLE_QUESTIONS: { question: string; topic: RegExp }[] = [
  { question: "When is my Razorpay interview?", topic: /razorpay/i },
  { question: "What do I need to submit this week?", topic: /submit|due|deadline|week/i },
  { question: "What's the status of my Swiggy application?", topic: /swiggy/i },
  { question: "Which companies have rejected me?", topic: /reject/i },
  { question: "Do I have any internship offers?", topic: /offer/i },
  { question: "Is there anything I need to do for my Google application?", topic: /google/i },
];

function showRelated(): void {
  document.querySelector(".related")?.remove();
  const next = SAMPLE_QUESTIONS.filter(({ topic }) => !asked.some((question) => topic.test(question)))
    .map(({ question }) => question)
    .slice(0, 3);
  if (!next.length) return;
  const section = el("section", "related appear");
  section.append(el("h5", "reply-label", "Related"));
  for (const question of next) {
    const row = el("button", "related-row suggestion");
    row.type = "button";
    row.dataset.question = question;
    row.append(el("span", "", question), icon("arrow"));
    row.addEventListener("click", () => submitQuestion(question));
    section.append(row);
  }
  messages.append(section);
}

/** Switch the send button between "Send" and "Stop" while a question is running. */
function setBusy(value: boolean): void {
  busy = value;
  sendButton.replaceChildren(icon(value ? "stop" : "send"));
  sendButton.classList.toggle("stop", value);
  sendButton.setAttribute("aria-label", value ? "Stop" : "Send");
  sendButton.title = value ? "Stop answering" : "Send";
}

/** Grow the textarea with its content, up to the max height set in CSS. */
function autoGrow(): void {
  input.style.height = "auto";
  input.style.height = `${input.scrollHeight}px`;
}

function submitQuestion(question: string): void {
  if (busy) return;
  input.value = question;
  autoGrow();
  form.requestSubmit();
}

// On submit: show the question and a live progress panel, then replace it with the formatted
// answer, its sources, any approval card and the toolbar, or a readable error.
form.addEventListener("submit", async (event: SubmitEvent) => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question || busy) return;
  setBusy(true);
  controller = new AbortController();

  document.querySelector(".related")?.remove();
  asked.push(question);
  addUserMessage(question);
  input.value = "";
  autoGrow();
  const { body, head } = addReply();
  const live = startLivePanel(body);

  try {
    const data = await askMosaic(question, live.handle, controller.signal);
    const sources = new Map(data.sources.map((source) => [source.n, source]));
    const trace = renderTrace(data);
    if (data.cached) head.append(el("span", "reply-badge", "Cached"));
    body.replaceChildren(renderAnswer(data.answer, sources));
    if (data.sources.length) body.append(renderSources(data.sources));
    for (const action of data.actions ?? []) body.append(renderAction(action));
    if (data.status === "overloaded" || data.status === "timeout") {
      body.append(renderProblem("You can ask again in a moment.", question));
    } else {
      body.append(renderToolbar(data, trace), trace);
    }
    showRelated();
    if (showMemory) {
      void loadMemories(); // the answer may have saved a new fact
      void loadRecentChats();
    }
  } catch (error) {
    const stopped = error instanceof DOMException && error.name === "AbortError";
    body.replaceChildren(
      stopped
        ? renderProblem("Stopped. Nothing more will be searched for this question.", question, "stopped")
        : renderProblem(error instanceof Error ? error.message : String(error), question),
    );
  } finally {
    live.stop();
    controller = null;
    setBusy(false);
    input.focus();
    scrollToEnd();
  }
});

// While a question runs, the send button is a stop button: aborting the request closes the
// stream, and the server cancels the agent so no more model quota is spent on it.
sendButton.addEventListener("click", (event) => {
  if (!busy) return;
  event.preventDefault();
  controller?.abort();
});

// Enter sends, Shift+Enter starts a new line. isComposing: don't send halfway through an
// IME composition (e.g. typing Hindi with a phonetic keyboard).
input.addEventListener("keydown", (event: KeyboardEvent) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});
input.addEventListener("input", autoGrow);

/** Show the welcome screen and wire its example questions. */
function showWelcome(): void {
  messages.replaceChildren(welcomeTemplate.content.cloneNode(true));
  for (const button of messages.querySelectorAll<HTMLButtonElement>(".starter")) {
    button.addEventListener("click", () => submitQuestion(button.dataset.question ?? ""));
  }
}

// "New chat": stop anything running, forget this chat's id (the server keeps its history, but
// the next question starts a new conversation with no earlier turns), and show the welcome.
function startNewChat(): void {
  controller?.abort();
  conversationId = crypto.randomUUID();
  rememberChat(conversationId);
  asked.length = 0;
  showWelcome();
  input.value = "";
  autoGrow();
  if (showMemory) void loadRecentChats();
}

byId<HTMLButtonElement>("new-chat").addEventListener("click", () => {
  startNewChat();
  input.focus();
});

interface StoredMessage {
  role: "user" | "assistant";
  content: string;
  sources: Source[];
}

/**
 * Show a saved chat again: its questions and answers, with each answer's citations and source
 * cards. The live steps, toolbar and approval cards aren't stored, so they don't come back.
 * Returns false if the server doesn't know the chat (never asked anything, or a fresh database).
 */
async function openChat(id: string, onlyIfIdle = false): Promise<boolean> {
  const response = await fetch(`/conversations/${encodeURIComponent(id)}`).catch(() => null);
  if (!response?.ok) return false;
  const stored: StoredMessage[] = await response.json();
  // The restore on page load is skipped if the student already asked something meanwhile;
  // a click on a recent chat is a deliberate switch, so it stops the running question.
  if (onlyIfIdle && (busy || asked.length)) return false;
  controller?.abort();
  conversationId = id;
  rememberChat(id);
  asked.length = 0;
  messages.replaceChildren();
  for (const message of stored) {
    if (message.role === "user") {
      asked.push(message.content);
      addUserMessage(message.content);
    } else {
      const { body } = addReply();
      body.append(renderAnswer(message.content, new Map(message.sources.map((source) => [source.n, source]))));
      if (message.sources.length) body.append(renderSources(message.sources));
    }
  }
  showRelated();
  if (showMemory) void loadRecentChats();
  return true;
}

/** The side panel's "Recent chats" (live data outside the demo), the current one marked. */
async function loadRecentChats(): Promise<void> {
  const response = await fetch("/conversations").catch(() => null);
  if (!response?.ok) return;
  const chats: { id: string; title: string; turns: number }[] = await response.json();
  const list = byId<HTMLUListElement>("recent-list");
  list.replaceChildren();
  for (const chat of chats) {
    const button = el("button", `recent-chat${chat.id === conversationId ? " current" : ""}`);
    button.type = "button";
    button.append(el("span", "", chat.title || "Untitled chat"),
                  el("small", "", `${chat.turns} question${chat.turns === 1 ? "" : "s"}`));
    button.addEventListener("click", () => void openChat(chat.id));
    const item = el("li");
    item.append(button);
    list.append(item);
  }
  byId<HTMLElement>("recent-section").hidden = chats.length === 0;
}

/** The long-term facts, each with a button to forget it (DELETE /memories/{id}). */
async function loadMemories(): Promise<void> {
  const response = await fetch("/memories");
  if (!response.ok) return;
  const facts: Fact[] = await response.json();
  const list = byId<HTMLUListElement>("memory-list");
  list.replaceChildren();
  for (const fact of facts) {
    const item = el("li");
    const forget = el("button", "forget");
    forget.type = "button";
    forget.title = "Forget this";
    forget.setAttribute("aria-label", `Forget: ${fact.fact}`);
    forget.append(icon("close"));
    forget.addEventListener("click", async () => {
      forget.disabled = true;
      const result = await fetch(`/memories/${fact.id}`, { method: "DELETE" }).catch(() => null);
      if (result?.ok || result?.status === 404) item.remove();
      else forget.disabled = false;
      byId<HTMLParagraphElement>("memory-empty").hidden = list.children.length > 0;
    });
    item.append(el("span", "", fact.fact), forget);
    list.append(item);
  }
  byId<HTMLParagraphElement>("memory-empty").hidden = facts.length > 0;
}

/**
 * Describe what Mosaic is answering from: a "Sample data" badge with the pinned date, and the
 * matching side-panel section. On sample data the date matters: "due today" means 24 Oct 2026,
 * not the visitor's real date, and the page says so.
 */
async function showDataSource(): Promise<void> {
  const response = await fetch("/config");
  if (!response.ok) return;
  const config: AppConfig = await response.json();
  const badge = byId<HTMLSpanElement>("data-badge");
  if (config.data === "mock") {
    const day = config.today ? formatDate(config.today) : "";
    badge.textContent = day ? `Sample data · today is ${day}` : "Sample data";
    byId<HTMLParagraphElement>("today-note").textContent = day
      ? `The sample data is set on ${day}, so "today" and "this week" are counted from that date.`
      : "";
  } else {
    badge.textContent = "Live · Gmail + Notion";
  }
  badge.hidden = false;
  for (const section of document.querySelectorAll<HTMLElement>("[data-mode]")) {
    section.hidden = section.dataset.mode !== config.data;
  }
  showMemory = config.data === "live" && !config.demo;
  byId<HTMLElement>("memory-section").hidden = !showMemory;
  if (showMemory) await Promise.all([loadMemories(), loadRecentChats()]);
}

setBusy(false);
showWelcome();
showDataSource().catch(() => {}); // the chat works without it; only the description is missing

// A question passed in the link (the landing page's examples open /chat?q=...) starts a new chat
// and is asked right away. It's removed from the address bar first, so a reload doesn't ask it
// again. Without one, the last chat of this browser is reopened, if the server still has it.
const linkedQuestion = new URLSearchParams(location.search).get("q");
if (linkedQuestion) {
  history.replaceState(null, "", location.pathname);
  startNewChat();
  submitQuestion(linkedQuestion);
} else {
  rememberChat(conversationId);
  void openChat(conversationId, true);
}
