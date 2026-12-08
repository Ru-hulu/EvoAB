// EvoAB Studio v2 — Shell, sidebar, launch screen, popovers & settings views.
"use strict";

// ── Shared DOM & formatting helpers (also used by steps.js and stage.js) ────

const $ = (id) => document.getElementById(id);

function el(tag, attrs = {}, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k === "html") node.innerHTML = v;
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else if (k === "style") node.style.cssText = v;
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const kid of kids.flat(Infinity)) {
    if (kid != null && kid !== false) node.append(kid instanceof Node ? kid : String(kid));
  }
  return node;
}

function put(node, ...kids) {
  if (!node) return;
  node.replaceChildren(...kids.flat(Infinity).filter((k) => k != null && k !== false));
}

async function api(path, options = {}) {
  const init = { cache: "no-store", ...options };
  if (options.json !== undefined) {
    init.body = JSON.stringify(options.json);
    init.headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  }
  const res = await fetch(path, init);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
  return body;
}

let _toastTimer = null;
function toast(message, error = false) {
  const node = $("toast");
  if (!node) return;
  node.textContent = message;
  node.className = `toast${error ? " error" : ""}`;
  node.hidden = false;
  clearTimeout(_toastTimer);
  _toastTimer = setTimeout(() => { node.hidden = true; }, error ? 6000 : 2800);
}

const ICONS = {
  sidebar: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2.5"/><path d="M9 4v16"/></svg>',
  plus: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>',
  sun: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/></svg>',
  moon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>',
  cube: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2 3 7l9 5 9-5-9-5z"/><path d="M3 17l9 5 9-5M3 12l9 5 9-5"/></svg>',
  map: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="8.5" cy="9.5" r="1.5"/><path d="m21 16-5-5-6 6-3-3-4 4"/></svg>',
  sliders: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 6h16M4 12h16M4 18h16"/><circle cx="9" cy="6" r="2" fill="var(--bg)"/><circle cx="15" cy="12" r="2" fill="var(--bg)"/><circle cx="11" cy="18" r="2" fill="var(--bg)"/></svg>',
  spark: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3z"/></svg>',
  chart: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 19h16M7 16v-5M12 16V7M17 16v-8"/></svg>',
  chevDown: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m6 9 6 6 6-6"/></svg>',
  arrowUp: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19V5M6 11l6-6 6 6"/></svg>',
  arrowDown: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 5v14M6 13l6 6 6-6"/></svg>',
  copy: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>',
  shield: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>',
  filter: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><path d="M4 6h16M7 12h10M10 18h4"/></svg>',
  bell: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/></svg>',
  bolt: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M13 2 3 14h8l-1 8 10-12h-8l1-8z"/></svg>',
  wrench: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/></svg>',
  code: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="m8 9-4 3 4 3M16 9l4 3-4 3M13 6l-2 12"/></svg>',
  eye: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12s3.8-7 10-7 10 7 10 7-3.8 7-10 7-10-7-10-7z"/><circle cx="12" cy="12" r="3"/></svg>',
  note: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z"/></svg>',
  flag: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M4 22V4M4 4h12l-2 4 2 4H4"/></svg>',
  check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m5 12 5 5L20 7"/></svg>',
  clock: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
  play: '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M7 5v14l12-7z"/></svg>',
  pause: '<svg viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/></svg>',
  close: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M6 6l12 12M18 6 6 18"/></svg>',
  panel: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2.5"/><path d="M15 4v16"/></svg>',
  repeat: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M17 2l4 4-4 4"/><path d="M3 11V9a4 4 0 0 1 4-4h14"/><path d="M7 22l-4-4 4-4"/><path d="M21 13v2a4 4 0 0 1-4 4H3"/></svg>',
};

function ico(name) {
  const s = document.createElement("span");
  s.style.display = "inline-flex";
  s.innerHTML = ICONS[name] || "";
  return s;
}

const RUN_STATUS = {
  success: "成功", unverified: "未判定", failure: "未完成", error: "出错",
  running: "运行中", starting: "启动中", failed: "启动失败", interrupted: "已中断",
};
const BENCH_STATUS = { ready: "已就绪", not_prepared: "未部署", preparing: "部署中", setup_failed: "部署失败" };
const METHOD_CN = {
  tools: { label: "工具控制", sub: "多轮视觉观察 + 定位 / 移动 / 抓取工具" },
  code: { label: "代码控制", sub: "编写并运行 Python 控制脚本调用机械臂" },
  action: { label: "Direct Control", sub: "无状态视觉闭环，直接预测连续末端动作块" },
};

const pad2 = (v) => String(v).padStart(2, "0");
const fmtInt = (n) => (n == null ? "—" : Number(n).toLocaleString("zh-CN"));

function fmtTokens(n) {
  if (n == null) return "—";
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return fmtInt(n);
}

function fmtDuration(s) {
  if (s == null || !isFinite(s)) return "—";
  s = Math.max(0, Math.round(s));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${s % 60}s`;
  return `${Math.floor(m / 60)}h ${m % 60}m`;
}

function secsShort(s) {
  if (s == null || !isFinite(s)) return "—";
  if (s < 1) return `${Math.round(s * 1000)}ms`;
  if (s < 60) return `${Number(s).toFixed(1)}s`;
  return fmtDuration(s);
}

function fmtTime(epoch) {
  if (!epoch) return "—";
  const d = new Date(epoch * 1000);
  return `${d.getMonth() + 1}-${pad2(d.getDate())} ${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
}

function fmtHourMin(epoch) {
  if (!epoch) return "";
  const d = new Date(epoch * 1000);
  return `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
}

function fmtClock(seconds) {
  if (seconds == null || !isFinite(seconds)) return "--:--";
  seconds = Math.max(0, Math.floor(seconds));
  return `${pad2(Math.floor(seconds / 60))}:${pad2(seconds % 60)}`;
}

function simClock(s) {
  if (s == null || !isFinite(s)) return "0:00.0";
  return `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;
}

function ago(epoch) {
  if (!epoch) return "";
  const s = Math.max(0, Date.now() / 1000 - epoch);
  if (s < 60) return "刚刚";
  if (s < 3600) return `${Math.floor(s / 60)} 分钟前`;
  if (s < 86400) return `${Math.floor(s / 3600)} 小时前`;
  return fmtTime(epoch);
}

function effortLabel(value) {
  return ({ none: "关", minimal: "最低", low: "低", medium: "中", high: "高", xhigh: "很高", max: "最高" })[value] || value || "";
}

function methodLabel(value) {
  return String(value || "").split(" · ").map((part) => ({
    native: "原生 Agent", codex: "Codex",
  })[part] || part).join(" · ");
}

function cameraLabel(name, idx) {
  return ({
    agentview: "全景视角", wrist: "腕部相机", gripper: "腕部相机", robot0_eye_in_hand: "腕部相机",
    static: "固定视角", frontview: "正面视角", sideview: "侧面视角",
  })[name] || `相机 ${idx + 1}`;
}

const taskShortName = (task) => String(task || "").split("/").pop().replace(/_/g, " ");
const isLive = (run) => Boolean(run && (run.status === "running" || run.status === "starting"));
const traceFileUrl = (runId, relPath, width) =>
  `/api/trace/${encodeURIComponent(runId)}/files/${relPath}${width ? `?width=${width}` : ""}`;

function runTarget(run) {
  if (run.robot) return `${run.robot} / ${run.backend}`;
  const custom = run.integration === "custom";
  const bench = S.benchmarks.find((b) => b.integration === run.integration && (!custom || b.name === run.profile));
  return bench?.title || (custom && run.profile) || run.integration || "—";
}

function runDisplayTitle(run) {
  if (run.instruction) return run.instruction;
  if (run.task) return taskShortName(run.task);
  if (run.recording_only) return `录像 #${run.short_id}`;
  return `运行 #${run.short_id || "—"}`;
}

function runSceneTag(run) {
  const target = runTarget(run);
  const suite = run.benchmark || (run.task && run.task.includes("/") ? run.task.split("/")[0] : "");
  return [target, suite].filter(Boolean).join(" · ");
}

// ── Lightbox & Modal helpers ────────────────────────────────────────────────

function openLightbox(src, title) {
  $("lightboxTitle").textContent = title || "相机原图";
  $("lightboxImg").src = src;
  $("lightbox").hidden = false;
}

function closeLightbox() {
  $("lightbox").hidden = true;
  $("lightboxImg").removeAttribute("src");
}

function openModal({ title, render }) {
  const root = $("modalRoot");
  const tabs = el("div", { class: "modal-tabs", hidden: true });
  const body = el("div", { class: "modal-body" });
  const close = () => { root.hidden = true; put(root); };
  const sheet = el("div", { class: "modal-sheet", role: "dialog", "aria-label": title },
    el("div", { class: "modal-head" },
      el("span", { class: "modal-title", text: title }),
      el("button", { class: "icon-btn", type: "button", "aria-label": "关闭", onclick: close }, ico("close")),
    ),
    tabs,
    body,
  );
  root.onclick = (e) => { if (e.target === root) close(); };
  put(root, sheet);
  root.hidden = false;
  const result = render(body, tabs, close);
  const showTabs = () => { tabs.hidden = !tabs.childElementCount; };
  if (result && typeof result.then === "function") result.finally(showTabs);
  else showTabs();
}

async function openFileModal(run, relPath) {
  openModal({
    title: relPath,
    render: async (body) => {
      put(body, el("div", { class: "s-muted", text: "读取文件…" }));
      try {
        const res = await fetch(traceFileUrl(run.id, relPath));
        put(body, el("pre", { class: "modal-pre", text: res.ok ? await res.text() : `无法读取（HTTP ${res.status}）` }));
      } catch (err) {
        put(body, el("div", { class: "notice error", text: err.message }));
      }
    },
  });
}

// ── Application State ───────────────────────────────────────────────────────

const S = {
  theme: localStorage.getItem("evoab_theme") || "light",
  sidebarCollapsed: false,
  sidebarQuery: "",
  config: null,
  benchmarks: [],
  runs: [],
  totals: null,
  models: null, // /api/models payload
  tasksCache: new Map(), // "integration/profile" -> Task[]
  methodsCache: new Map(), // integration -> Method[]
  draft: {
    mode: "benchmark", // "benchmark" | "robot"
    integration: null,
    profile: null,
    taskId: null,
    seed: null,
    method: "tools",
    model: null,
    effort: "low",
    instruction: "",
    robot: null, // { robot, backend, integration, physical, url, info }
    showAdvanced: false,
    agentOptions: {},
  },
  route: { page: "new", arg: "" },
  pollTimer: null,
  buildWatch: null,
  newRunRev: 0,
  submitting: false,
};

function pruneAgentOptions(method) {
  const allowed = new Set((method?.agents?.[0]?.options || []).map((o) => o.name));
  const cleaned = {};
  for (const [k, v] of Object.entries(S.draft.agentOptions || {})) {
    if (allowed.has(k)) cleaned[k] = v;
  }
  S.draft.agentOptions = cleaned;
  return cleaned;
}

function launchableTargets() {
  const out = [];
  for (const b of S.benchmarks) {
    for (const p of b.profiles || []) {
      if (p.launchable) {
        out.push({
          integration: b.integration,
          profile: p.profile,
          title: p.profile === "default" ? b.title : `${b.title} / ${p.profile}`,
          bench: b,
          profileObj: p,
        });
      }
    }
  }
  return out;
}

async function ensureTasks(integration, profile) {
  const key = `${integration}/${profile}`;
  if (!S.tasksCache.has(key)) {
    const tasks = await api(`/api/benchmarks/${encodeURIComponent(integration)}/${encodeURIComponent(profile)}/tasks`);
    S.tasksCache.set(key, tasks);
  }
  return S.tasksCache.get(key);
}

async function ensureMethods(integration) {
  if (!integration) return S.config?.methods || [];
  if (!S.methodsCache.has(integration)) {
    try {
      const list = await api(`/api/methods?integration=${encodeURIComponent(integration)}`);
      S.methodsCache.set(integration, list);
    } catch {
      return S.config?.methods || [];
    }
  }
  return S.methodsCache.get(integration);
}

async function loadWorkspace() {
  const [config, benchmarks, runsData, models] = await Promise.all([
    api("/api/config"),
    api("/api/benchmarks"),
    api("/api/runs"),
    api("/api/models").catch(() => ({ presets: [], providers: [] })),
  ]);
  S.config = config;
  S.benchmarks = benchmarks;
  S.runs = runsData.runs || [];
  S.totals = runsData.totals || null;
  S.models = models;
  showBuildBadge(config.build);
  watchBuild(config.build?.commit);
  applySavedDefaults();
}

function applySavedDefaults() {
  const settings = S.config?.settings || {};
  const targets = launchableTargets();
  if (!S.draft.integration && targets.length) {
    S.draft.integration = targets[0].integration;
    S.draft.profile = targets[0].profile;
  }
  if (settings.default_method) S.draft.method = settings.default_method;
  if (settings.default_effort) S.draft.effort = settings.default_effort;
  if (settings.default_model && (S.models?.presets || []).some((p) => p.name === settings.default_model)) {
    S.draft.model = settings.default_model;
  } else if (!S.draft.model && S.models?.presets?.length) {
    S.draft.model = S.models.presets[0].name;
  }
}

async function refreshRuns() {
  try {
    const data = await api("/api/runs");
    S.runs = data.runs || [];
    S.totals = data.totals || null;
    renderSidebar();
    if (S.route.page === "run") {
      const match = findRun(S.route.arg);
      if (match) StageUI.syncRun(match);
    }
  } catch { /* retry on next tick */ }
}

function findRun(ref) {
  if (!ref) return null;
  const direct = S.runs.find((r) => r.key === ref || r.id === ref || (r.launch_id && ref === `launch/${r.launch_id}`));
  if (direct) return direct;
  const byDir = S.runs.filter((r) => r.directory?.split("/").pop() === ref);
  return byDir.length === 1 ? byDir[0] : null;
}

// ── Build Version Badge ─────────────────────────────────────────────────────

function showBuildBadge(build) {
  const badge = $("buildBadge");
  if (!badge) return;
  if (!build?.commit) { badge.hidden = true; return; }
  badge.textContent = build.commit.slice(0, 7) + (build.dirty ? "*" : "");
  badge.className = `build-badge${build.dirty ? " warn" : ""}`;
  badge.title = [build.branch, build.commit.slice(0, 12), build.subject].filter(Boolean).join("\n");
  badge.hidden = false;
}

function watchBuild(loaded) {
  if (!loaded || S.buildWatch) return;
  S.buildWatch = setInterval(async () => {
    try {
      const served = (await api("/api/config")).build?.commit;
      if (served && served !== loaded) {
        const badge = $("buildBadge");
        badge.textContent = `已更新 ${served.slice(0, 7)}`;
        badge.className = "build-badge warn";
        badge.title = "服务端代码已更新，点击刷新页面";
        badge.onclick = () => location.reload();
        clearInterval(S.buildWatch);
      }
    } catch { /* ignore */ }
  }, 60000);
}

// ── Left Sidebar ────────────────────────────────────────────────────────────

function groupRuns(runs) {
  const now = new Date();
  const startToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime() / 1000;
  const startYesterday = startToday - 86400;
  const groups = { live: [], today: [], yesterday: [], earlier: [] };
  for (const r of runs) {
    if (isLive(r)) groups.live.push(r);
    else if ((r.started_at || 0) >= startToday) groups.today.push(r);
    else if ((r.started_at || 0) >= startYesterday) groups.yesterday.push(r);
    else groups.earlier.push(r);
  }
  return [
    ["进行中", groups.live],
    ["今天", groups.today],
    ["昨天", groups.yesterday],
    ["更早", groups.earlier],
  ].filter(([, list]) => list.length > 0);
}

function renderSidebar() {
  const sb = $("sidebar");
  sb.classList.toggle("collapsed", S.sidebarCollapsed);
  sb.inert = S.sidebarCollapsed;
  $("btnOpenSidebar").hidden = !S.sidebarCollapsed;
  $("btnNewRun").classList.toggle("active", S.route.page === "new");

  for (const link of document.querySelectorAll(".sb-nav-link")) {
    link.classList.toggle("active", S.route.page === "settings" && (S.route.arg || "overview") === link.dataset.nav);
  }

  const q = S.sidebarQuery.trim().toLowerCase();
  const shown = q
    ? S.runs.filter((r) => [r.instruction, r.task, r.short_id, runTarget(r), r.model, r.method_id, r.directory]
        .some((v) => String(v || "").toLowerCase().includes(q)))
    : S.runs;

  const list = $("runList");
  const groups = groupRuns(shown);
  if (!groups.length) {
    put(list, el("div", { class: "sb-empty", text: S.runs.length ? "没有匹配的运行记录" : "还没有运行记录\n点上方「+ 新运行」启动" }));
  } else {
    const nodes = [];
    const activeRun = S.route.page === "run" ? (findRun(S.route.arg) || Stage.run) : null;
    for (const [label, items] of groups) {
      nodes.push(el("div", { class: "sb-group-label", text: label }));
      for (const r of items) {
        const isAct = Boolean(activeRun && (activeRun.key === r.key || (r.launch_id && activeRun.launch_id === r.launch_id)));
        const sub = [
          runTarget(r),
          r.method_id || "—",
          r.verdict_source === "vlm" ? "VLM判定" : (r.custom_instruction ? "自定义" : null),
          r.model || "—",
        ].filter(Boolean).join(" · ");
        nodes.push(el("button", {
          class: `sb-item${isAct ? " active" : ""}`,
          type: "button",
          onclick: () => { location.hash = `#${r.key}`; },
        },
          el("div", { class: "sb-item-top" },
            el("span", { class: `status-dot ${r.status}` }),
            el("span", { class: "sb-item-title", text: runDisplayTitle(r) }),
          ),
          el("div", { class: "sb-item-sub", text: sub }),
        ));
      }
    }
    put(list, ...nodes);
  }

  document.documentElement.dataset.theme = S.theme;
  $("themeLabel").textContent = S.theme === "dark" ? "深色外观" : "浅色外观";
  const ti = $("btnTheme").querySelector(".btn-ico");
  if (ti) ti.innerHTML = S.theme === "dark" ? ICONS.moon : ICONS.sun;

  const readyCount = launchableTargets().length;
  $("sidebarMeta").textContent = `${readyCount} 个评测集就绪 · ${S.runs.length} 次运行`;
}

// ── New Run Launch Screen (#new) ────────────────────────────────────────────

async function renderNewRun() {
  const rev = ++S.newRunRev;
  StageUI.closeRun();
  $("inspector").hidden = true;
  const head = $("centerHeader");
  head.classList.add("borderless");
  put($("centerTitleWrap"), el("span", { class: "ch-title", text: "新运行" }));
  put($("centerHeaderRight"));

  const body = $("centerBody");
  body.classList.remove("flush");

  const targets = launchableTargets();
  const isRobot = S.draft.mode === "robot";
  let activeTarget = null;
  let tasks = [];
  let activeTask = null;
  let availMethods = S.config?.methods || [];

  if (!isRobot) {
    activeTarget = targets.find((t) => t.integration === S.draft.integration && t.profile === S.draft.profile) || targets[0] || null;
    if (activeTarget) {
      const reqIntegration = activeTarget.integration;
      const reqProfile = activeTarget.profile;
      S.draft.integration = reqIntegration;
      S.draft.profile = reqProfile;
      const cacheKey = `${reqIntegration}/${reqProfile}`;
      if (!S.tasksCache.has(cacheKey) || !S.methodsCache.has(reqIntegration)) {
        put(body, el("div", { class: "new-run-wrap" }, el("div", { class: "s-muted", text: "加载场景与方法…" })));
        await Promise.all([
          ensureTasks(reqIntegration, reqProfile).catch(() => []),
          ensureMethods(reqIntegration).catch(() => []),
        ]);
        if (rev !== S.newRunRev || S.route.page !== "new" || S.draft.mode !== "benchmark"
            || S.draft.integration !== reqIntegration || S.draft.profile !== reqProfile) {
          return;
        }
      }
      tasks = S.tasksCache.get(cacheKey) || [];
      activeTask = tasks.find((t) => t.task === S.draft.taskId) || tasks[0] || null;
      S.draft.taskId = activeTask?.task || null;
      if (activeTask?.seeds?.length) {
        if (!activeTask.seeds.includes(S.draft.seed)) S.draft.seed = activeTask.seeds[0];
      } else {
        S.draft.seed = null;
      }
      availMethods = (S.methodsCache.get(reqIntegration) || S.config?.methods || []).filter((m) => m.agents?.length);
    }
  } else if (S.draft.robot) {
    const reqIntegration = S.draft.robot.integration;
    availMethods = (await ensureMethods(reqIntegration)).filter((m) => m.agents?.length);
    if (rev !== S.newRunRev || S.route.page !== "new" || S.draft.mode !== "robot"
        || S.draft.robot?.integration !== reqIntegration) {
      return;
    }
  }

  if (availMethods.length && !availMethods.some((m) => m.id === S.draft.method)) {
    S.draft.method = (availMethods.find((m) => m.id === "tools") || availMethods[0]).id;
  }
  const activeMethod = availMethods.find((m) => m.id === S.draft.method) || availMethods[0] || null;
  pruneAgentOptions(activeMethod);
  const presets = S.models?.presets || [];
  if (presets.length && !presets.some((p) => p.name === S.draft.model)) {
    S.draft.model = presets[0].name;
  }
  const activePreset = presets.find((p) => p.name === S.draft.model) || null;

  // Hero illustration
  const heroArt = el("div", {
    class: "hero-art",
    html: `<svg viewBox="0 0 180 78" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
      <rect x="24" y="18" width="44" height="30" rx="5"/>
      <path d="M18 52h56"/><path d="M34 27h24M34 34h16M34 41h20" opacity="0.45"/>
      <path d="M68 33c18 0 18 10 38 10" stroke="var(--accent)" stroke-width="1.8"/>
      <circle cx="88" cy="38" r="2.2" fill="var(--accent)" stroke="none"/>
      <rect x="108" y="24" width="44" height="26" rx="13"/>
      <circle cx="122" cy="37" r="2.2" fill="currentColor" stroke="none"/>
      <circle cx="138" cy="37" r="2.2" fill="currentColor" stroke="none"/>
      <circle cx="144" cy="27" r="2" fill="var(--accent)" stroke="none"/>
    </svg>`,
  });

  // Scene preview card
  let sceneCard;
  if (isRobot) {
    const rb = S.draft.robot;
    sceneCard = rb
      ? el("div", { class: "scene-preview-card" },
          el("div", { class: "scene-emblem" }, ico("cube")),
          el("div", { class: "scene-preview-info" },
            el("div", { class: "scene-preview-top" },
              el("span", { class: "scene-preview-name", text: `${rb.robot} · ${rb.physical ? "真机" : "仿真"} (${rb.backend})` }),
              el("span", { class: "scene-preview-tag", text: rb.info.episode_id }),
            ),
            el("div", { class: "scene-preview-default", text: `服务 ${rb.url} · 相机：${(rb.info.cameras || []).join("、") || "无"}` }),
          ),
          el("div", { class: "scene-preview-actions" },
            el("button", { class: "use-default-btn", type: "button", onclick: openRobotConnectModal, text: "重新检测" }),
          ),
        )
      : el("div", { class: "scene-preview-card" },
          el("div", { class: "scene-emblem" }, ico("cube")),
          el("div", { class: "scene-preview-info" },
            el("div", { class: "scene-preview-top" }, el("span", { class: "scene-preview-name", text: "连接外部机器人服务" })),
            el("div", { class: "scene-preview-default", text: "选择机器人后端并填写本机可达的回合服务地址，只读检测通过后即可下发指令。" }),
          ),
          el("button", { class: "use-default-btn", type: "button", onclick: openRobotConnectModal, text: "配置并检测" }),
        );
  } else if (!activeTarget) {
    sceneCard = el("div", { class: "scene-preview-card" },
      el("div", { class: "scene-emblem" }, ico("cube")),
      el("div", { class: "scene-preview-info" },
        el("div", { class: "scene-preview-top" }, el("span", { class: "scene-preview-name", text: "暂无已部署的 Benchmark 场景" })),
        el("div", { class: "scene-preview-default", text: "请先前往「评测集管理」部署或导入 Docker 镜像，也可以连接外部机器人服务。" }),
      ),
      el("div", { class: "scene-preview-actions" },
        el("button", { class: "use-default-btn", type: "button", onclick: () => { location.hash = "#settings/benchmarks"; }, text: "前往部署评测集" }),
      ),
    );
  } else {
    const suiteText = activeTask?.suite || "";
    const defInstr = activeTask?.instruction || "";
    sceneCard = el("div", { class: "scene-preview-card" },
      el("div", { class: "scene-emblem" }, ico("map")),
      el("div", { class: "scene-preview-info" },
        el("div", { class: "scene-preview-top" },
          el("span", { class: "scene-preview-name", text: `${activeTarget.title} · ${activeTask ? taskShortName(activeTask.task) : "无任务"}` }),
          suiteText ? el("span", { class: "scene-preview-tag", text: suiteText }) : null,
          activeTask?.max_steps ? el("span", { class: "scene-preview-tag", text: `${activeTask.max_steps} 步上限` }) : null,
        ),
        el("div", { class: "scene-preview-default", title: defInstr, text: defInstr ? `场景原生参考任务：${defInstr}` : "该场景未提供默认任务描述，请在下方直接输入自定义指令。" }),
      ),
      el("div", { class: "scene-preview-actions" },
        activeTask?.demo_url ? el("button", {
          class: "chip-btn", type: "button",
          onclick: () => openDemoModal(activeTask),
          text: "专家演示",
        }) : null,
        defInstr ? el("button", {
          class: "use-default-btn", type: "button",
          onclick: () => {
            S.draft.instruction = defInstr;
            renderNewRun();
          },
          text: "填入默认指令",
        }) : null,
      ),
    );
  }

  // 4 Capsule Pickers
  const pillBench = el("button", {
    class: "capsule-pill", type: "button",
    onclick: (e) => openBenchmarkPopover(e.currentTarget, targets),
  },
    ico("cube"),
    el("span", { class: "pill-text", text: isRobot ? (S.draft.robot ? `${S.draft.robot.robot} (外部)` : "外部机器人") : (activeTarget?.title || "选择 Benchmark") }),
    el("span", { class: "pill-chev" }, ico("chevDown")),
  );

  const pillScene = !isRobot && activeTarget ? el("button", {
    class: "capsule-pill", type: "button",
    onclick: (e) => openScenePopover(e.currentTarget, activeTarget, tasks, activeTask),
  },
    ico("map"),
    el("span", { class: "pill-text", text: activeTask ? taskShortName(activeTask.task) : "选择场景" }),
    el("span", { class: "pill-chev" }, ico("chevDown")),
  ) : null;

  const pillSeed = !isRobot && activeTask?.seeds?.length ? el("button", {
    class: "capsule-pill", type: "button",
    onclick: (e) => openSimplePopover(e.currentTarget, "评测种子",
      activeTask.seeds.map((sd) => ({ id: String(sd), title: `种子 ${sd}`, sub: "固定初始摆放种子" })),
      String(S.draft.seed),
      (val) => { S.draft.seed = Number(val); renderNewRun(); }),
  },
    el("span", { class: "pill-text", text: `种子 ${S.draft.seed}` }),
    el("span", { class: "pill-chev" }, ico("chevDown")),
  ) : null;

  const mInfo = METHOD_CN[activeMethod?.id] || { label: activeMethod?.label || "方法" };
  const pillMethod = el("button", {
    class: "capsule-pill", type: "button",
    onclick: (e) => openSimplePopover(e.currentTarget, "执行方法（Recipe）",
      availMethods.map((m) => ({
        id: m.id,
        title: `${m.id} · ${(METHOD_CN[m.id]?.label || m.label)}`,
        sub: METHOD_CN[m.id]?.sub || m.summary || "",
        tag: (m.act || []).join("+"),
      })),
      activeMethod?.id,
      (id) => {
        S.draft.method = id;
        pruneAgentOptions(availMethods.find((m) => m.id === id));
        renderNewRun();
      }),
  },
    ico("sliders"),
    el("span", { class: "pill-text" },
      activeMethod?.id || "方法",
      el("span", { class: "pill-muted", text: ` · ${mInfo.label}` }),
    ),
    el("span", { class: "pill-chev" }, ico("chevDown")),
  );

  const pillModel = el("button", {
    class: `capsule-pill${!activePreset ? " warn" : ""}`, type: "button",
    onclick: (e) => openModelPopover(e.currentTarget, activeMethod),
  },
    ico("spark"),
    el("span", { class: "pill-text" },
      activePreset ? activePreset.name : "未配置模型预设",
      activePreset && !activeMethod?.fixed_effort
        ? el("span", { class: "pill-muted", text: ` · ${effortLabel(S.draft.effort)}` })
        : null,
    ),
    el("span", { class: "pill-chev" }, ico("chevDown")),
  );

  // Free-form custom instruction textarea
  const ta = el("textarea", {
    class: "composer-input",
    rows: 2,
    placeholder: "输入想让机器人在该场景中执行的任务指令（可自由改写，无需局限于默认任务），按 Enter 启动运行…",
  });
  ta.value = S.draft.instruction;

  const canSubmit = () => Boolean(
    !S.submitting
    && ta.value.trim()
    && activeMethod
    && activePreset
    && (isRobot ? Boolean(S.draft.robot) : Boolean(activeTarget && activeTask)),
  );

  const sendBtn = el("button", {
    class: `send-btn${canSubmit() ? " ready" : ""}`,
    type: "button",
    disabled: S.submitting,
    title: "启动运行",
    "aria-label": "启动运行",
    onclick: () => submitLaunch(sendBtn, activeTarget, activeTask, activeMethod, activePreset),
  }, ico("arrowUp"));

  ta.addEventListener("input", () => {
    S.draft.instruction = ta.value;
    sendBtn.classList.toggle("ready", canSubmit());
  });
  ta.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      submitLaunch(sendBtn, activeTarget, activeTask, activeMethod, activePreset);
    }
  });

  // Subtle footer row (advanced options & quick shortcuts)
  const foot = el("div", { class: "new-run-foot" },
    el("span", { text: "Benchmark 仅提供物理场景，指令完全由你决定；自定义指令结束后将自动触发 VLM 视觉判分。" }),
    el("div", { class: "new-run-foot-links" },
      el("button", {
        class: "text-link", type: "button",
        onclick: () => { S.draft.showAdvanced = !S.draft.showAdvanced; renderNewRun(); },
        text: S.draft.showAdvanced ? "收起高级选项" : "高级选项",
      }),
    ),
  );

  let advDrawer = null;
  if (S.draft.showAdvanced && activeMethod) {
    const agent = activeMethod.agents?.[0];
    const opts = agent?.options || [];
    advDrawer = el("div", { class: "advanced-drawer" },
      opts.length ? el("div", { class: "adv-row" }, ...opts.map((opt) => el("label", { class: "adv-field" },
        el("span", { class: "adv-label", text: `${opt.label}（${opt.flag}）` }),
        el("input", {
          class: "adv-input", type: "number", min: opt.minimum, step: 1,
          placeholder: opt.help || "",
          value: S.draft.agentOptions[opt.name] ?? "",
          oninput: (e) => {
            const v = e.target.value;
            if (!v) delete S.draft.agentOptions[opt.name];
            else if (Number.isSafeInteger(Number(v))) S.draft.agentOptions[opt.name] = Number(v);
          },
        }),
      ))) : el("div", { class: "s-muted", text: "当前执行器无额外数值选项。" }),
      activePreset && agent?.probes_presets ? el("div", { class: "adv-row" },
        el("span", { class: "s-muted", text: `验证 ${activePreset.name}（${effortLabel(S.draft.effort)}）的带图工具调用连通性` }),
        el("button", {
          class: "chip-btn", type: "button",
          onclick: async (e) => {
            const btn = e.currentTarget;
            btn.disabled = true;
            btn.textContent = "验证中…";
            try {
              const r = await api("/api/models/probe", {
                method: "POST",
                json: { agent: agent.id, preset: activePreset.name, reasoning_effort: activeMethod.fixed_effort || S.draft.effort },
              });
              toast(r.status === "passed" ? "模型带图工具调用验证通过" : (r.detail || `验证结果：${r.status}`), r.status !== "passed");
            } catch (err) {
              toast(`验证失败：${err.message}`, true);
            } finally {
              btn.disabled = false;
              btn.textContent = "验证模型";
            }
          },
          text: "验证模型",
        }),
      ) : null,
    );
  }

  put(body, el("div", { class: "new-run-wrap" },
    heroArt,
    el("h1", { class: "hero-title", text: "想让机器人做什么？" }),
    el("p", { class: "hero-sub", text: "选择 Benchmark 场景与方法后直接输入任务指令；启动后中间展示多视角实时画面，右侧完整呈现每一步执行记录与用量。" }),
    sceneCard,
    el("div", { class: "capsule-row" }, pillBench, pillScene, pillSeed, pillMethod, pillModel),
    el("div", { class: "composer-box" }, ta, sendBtn),
    foot,
    advDrawer,
  ));
}

async function submitLaunch(button, activeTarget, activeTask, activeMethod, activePreset) {
  if (S.submitting) return;
  const instruction = S.draft.instruction.trim();
  if (!instruction) { toast("请先输入任务指令，或点上方「填入默认指令」", true); return; }
  if (!activeMethod) { toast("请先选择有效的执行方法", true); return; }
  if (!activePreset) { toast("请先在「模型设置」中添加模型预设", true); return; }
  const isRobot = S.draft.mode === "robot";
  if (isRobot ? !S.draft.robot : (!activeTarget || !activeTask)) {
    toast("请先选择有效的场景或连接机器人服务", true);
    return;
  }

  const payload = {
    integration: isRobot ? S.draft.robot.integration : activeTarget.integration,
    profile: isRobot ? S.draft.robot.backend : activeTarget.profile,
    task: isRobot ? (S.draft.robot.info.task || "") : activeTask.task,
    instruction,
    model: activePreset.name,
    reasoning_effort: activeMethod.fixed_effort || S.draft.effort,
    method: activeMethod.id,
  };
  if (isRobot) {
    payload.env_url = S.draft.robot.url;
    payload.episode_id = S.draft.robot.info.episode_id;
    payload.episode_instance_id = S.draft.robot.info.episode_instance_id;
  } else if (S.draft.seed != null) {
    payload.seed = S.draft.seed;
  }
  const agentOpts = pruneAgentOptions(activeMethod);
  if (Object.keys(agentOpts).length) payload.agent_options = { ...agentOpts };

  S.submitting = true;
  button.disabled = true;
  button.classList.remove("ready");
  let launched = false;
  try {
    const res = await api("/api/runs", { method: "POST", json: payload });
    launched = true;
    toast(`已启动运行 #${res.short_id}`);
    await refreshRuns().catch(() => {});
    location.hash = `#launch/${res.launch_id}`;
  } catch (err) {
    toast(`启动失败：${err.message}`, true);
  } finally {
    S.submitting = false;
    if (!launched && S.route.page === "new") {
      if (button.isConnected) {
        button.disabled = false;
        button.classList.toggle("ready", Boolean(S.draft.instruction.trim()));
      } else {
        renderNewRun();
      }
    }
  }
}

// ── Popovers ────────────────────────────────────────────────────────────────

function closePopover() {
  const root = $("popoverRoot");
  root.hidden = true;
  put(root);
}

function showPopover(anchor, buildContent, { wide = false } = {}) {
  const root = $("popoverRoot");
  const pop = el("div", { class: `popover${wide ? " wide" : ""}` });
  buildContent(pop, closePopover);
  put(root, pop);
  root.hidden = false;
  root.onclick = (e) => { if (e.target === root) closePopover(); };

  const rect = anchor.getBoundingClientRect();
  const pw = wide ? 420 : 328;
  const left = Math.max(12, Math.min(rect.left, window.innerWidth - pw - 14));
  const estH = Math.min(460, pop.scrollHeight || 340);
  const top = rect.bottom + 6 + estH > window.innerHeight - 12
    ? Math.max(12, rect.top - estH - 6)
    : rect.bottom + 6;
  pop.style.left = `${left}px`;
  pop.style.top = `${top}px`;
}

function openSimplePopover(anchor, title, items, currentId, onPick, footerActions = []) {
  showPopover(anchor, (pop, close) => {
    pop.append(el("div", { class: "pop-title", text: title }));
    const list = el("div", { class: "pop-list" });
    for (const it of items) {
      list.append(el("button", {
        class: `pop-item${it.id === currentId ? " active" : ""}`, type: "button",
        onclick: () => { close(); onPick(it.id); },
      },
        el("div", { class: "pop-item-main" },
          el("span", { class: "pop-item-title", text: it.title }),
          it.sub ? el("span", { class: "pop-item-sub", text: it.sub }) : null,
        ),
        it.tag ? el("span", { class: "pop-item-tag", text: it.tag }) : null,
      ));
    }
    pop.append(list);
    if (footerActions.length) {
      pop.append(el("div", { class: "pop-foot" }, ...footerActions.map((a) => el("button", {
        class: "pop-action", type: "button",
        onclick: () => { close(); a.onClick(); },
        text: a.label,
      }))));
    }
  });
}

function openBenchmarkPopover(anchor, targets) {
  const items = targets.map((t) => ({
    id: `${t.integration}::${t.profile}`,
    title: t.title,
    sub: [t.bench.simulator, t.bench.embodiment].filter((v) => v && v !== "—").join(" · "),
    tag: `${t.profileObj.task_count} 场景`,
  }));
  const cur = S.draft.mode === "benchmark" ? `${S.draft.integration}::${S.draft.profile}` : null;
  const foot = [
    ...(S.config?.robots?.length ? [{ label: "连接外部机器人服务…", onClick: openRobotConnectModal }] : []),
    { label: "管理 / 部署更多评测集…", onClick: () => { location.hash = "#settings/benchmarks"; } },
  ];
  openSimplePopover(anchor, "选择 Benchmark 场景库", items, cur, (val) => {
    const [integration, profile] = val.split("::");
    S.draft.mode = "benchmark";
    S.draft.integration = integration;
    S.draft.profile = profile;
    S.draft.taskId = null;
    renderNewRun();
  }, foot);
}

function openScenePopover(anchor, target, tasks, activeTask) {
  showPopover(anchor, (pop, close) => {
    let query = "";
    let suite = "all";
    const suites = [...new Set(tasks.map((t) => t.suite).filter(Boolean))];
    pop.append(el("div", { class: "pop-title", text: `${target.title} · 选择初始场景（共 ${tasks.length} 个）` }));
    const search = el("input", {
      class: "pop-search", type: "search", placeholder: "搜索场景名称或原生任务描述…",
      oninput: (e) => { query = e.target.value; renderList(); },
    });
    pop.append(search);

    const chipsWrap = el("div", { class: "pop-chips" });
    const renderChips = () => {
      if (suites.length <= 1) { chipsWrap.hidden = true; return; }
      chipsWrap.hidden = false;
      put(chipsWrap,
        el("button", { class: `pop-chip${suite === "all" ? " active" : ""}`, type: "button", onclick: () => { suite = "all"; renderChips(); renderList(); }, text: "全部" }),
        ...suites.slice(0, 12).map((s) => el("button", {
          class: `pop-chip${suite === s ? " active" : ""}`, type: "button",
          onclick: () => { suite = s; renderChips(); renderList(); }, text: s,
        })),
      );
    };
    pop.append(chipsWrap);

    const list = el("div", { class: "pop-list" });
    const renderList = () => {
      const q = query.trim().toLowerCase();
      const filtered = tasks.filter((t) =>
        (suite === "all" || t.suite === suite)
        && (!q || t.task.toLowerCase().includes(q) || (t.instruction || "").toLowerCase().includes(q)),
      );
      if (!filtered.length) {
        put(list, el("div", { class: "sb-empty", text: "没有匹配的场景" }));
        return;
      }
      put(list, ...filtered.slice(0, 120).map((t) => el("button", {
        class: `pop-item${activeTask?.task === t.task ? " active" : ""}`, type: "button",
        onclick: () => {
          S.draft.taskId = t.task;
          close();
          renderNewRun();
        },
      },
        el("div", { class: "pop-item-main" },
          el("span", { class: "pop-item-title", text: taskShortName(t.task) }),
          t.instruction ? el("span", { class: "pop-item-sub", text: t.instruction }) : null,
        ),
        t.suite ? el("span", { class: "pop-item-tag", text: t.suite }) : null,
      )));
    };
    pop.append(list);
    renderChips();
    renderList();
    setTimeout(() => search.focus(), 10);
  }, { wide: true });
}

function openModelPopover(anchor, activeMethod) {
  const presets = S.models?.presets || [];
  const providers = S.models?.providers || [];
  const efforts = S.config?.reasoning_efforts || ["low", "medium", "high"];
  const provLabel = (name) => providers.find((p) => p.name === name)?.label || name;

  showPopover(anchor, (pop, close) => {
    pop.append(el("div", { class: "pop-title", text: "模型预设与推理强度" }));

    if (!activeMethod?.fixed_effort) {
      const effBtns = el("div", { class: "pop-effort-btns" });
      const drawEff = () => put(effBtns, ...efforts.map((ef) => el("button", {
        class: `pop-effort-btn${S.draft.effort === ef ? " active" : ""}`, type: "button",
        onclick: () => { S.draft.effort = ef; drawEff(); renderNewRun(); },
        text: effortLabel(ef),
      })));
      drawEff();
      pop.append(el("div", { class: "pop-effort-bar" }, el("span", { class: "s-muted", text: "思考档位" }), effBtns));
    }

    const list = el("div", { class: "pop-list" });
    if (!presets.length) {
      list.append(el("div", { class: "sb-empty", text: "尚未配置模型预设，请先前往模型设置添加。" }));
    } else {
      const grouped = new Map();
      for (const p of presets) {
        const key = p.resolved_provider || p.provider || "其他";
        if (!grouped.has(key)) grouped.set(key, []);
        grouped.get(key).push(p);
      }
      for (const [prov, items] of grouped) {
        list.append(el("div", { class: "pop-group", text: provLabel(prov) }));
        for (const p of items) {
          list.append(el("button", {
            class: `pop-item${S.draft.model === p.name ? " active" : ""}`, type: "button",
            onclick: () => {
              S.draft.model = p.name;
              if (p.reasoning_effort && efforts.includes(p.reasoning_effort)) S.draft.effort = p.reasoning_effort;
              close();
              renderNewRun();
            },
          },
            el("div", { class: "pop-item-main" },
              el("span", { class: "pop-item-title", text: p.name }),
              el("span", { class: "pop-item-sub", text: `${p.model}${p.context_window_tokens ? ` · ${fmtTokens(p.context_window_tokens)} 上下文` : ""}` }),
            ),
            p.reasoning_effort ? el("span", { class: "pop-item-tag", text: effortLabel(p.reasoning_effort) }) : null,
          ));
        }
      }
    }
    pop.append(list);
    pop.append(el("div", { class: "pop-foot" },
      el("button", { class: "pop-action", type: "button", onclick: () => { close(); location.hash = "#settings/models"; }, text: "管理模型提供商与预设…" }),
    ));
  }, { wide: true });
}

function openDemoModal(task) {
  openModal({
    title: `专家演示 · ${taskShortName(task.task)}`,
    render: (body) => {
      put(body,
        task.instruction ? el("div", { class: "s-muted", text: task.instruction }) : null,
        el("video", { class: "stage-video", src: task.demo_url, controls: true, playsinline: true, autoplay: true }),
      );
    },
  });
}

function openRobotConnectModal() {
  const robots = S.config?.robots || [];
  if (!robots.length) { toast("当前未注册外部机器人后端", true); return; }
  openModal({
    title: "连接外部机器人服务",
    render: (body, _tabs, close) => {
      const robotNames = [...new Set(robots.map((r) => r.robot))];
      const selRobot = el("select", { class: "field-input" }, ...robotNames.map((n) => el("option", { value: n, text: n })));
      if (S.draft.robot) selRobot.value = S.draft.robot.robot;
      const selBackend = el("select", { class: "field-input" });
      const syncBackends = () => put(selBackend, ...robots.filter((r) => r.robot === selRobot.value).map((r) =>
        el("option", { value: r.backend, text: `${r.physical ? "真机" : "仿真"}（${r.backend}）` })));
      syncBackends();
      if (S.draft.robot) selBackend.value = S.draft.robot.backend;
      selRobot.onchange = syncBackends;

      const urlInput = el("input", {
        class: "field-input", type: "url", placeholder: "http://127.0.0.1:18790",
        value: S.draft.robot?.url || "http://127.0.0.1:18790",
      });
      const statusBox = el("div");
      const probeBtn = el("button", {
        class: "chip-btn primary", type: "button",
        onclick: async () => {
          const entry = robots.find((r) => r.robot === selRobot.value && r.backend === selBackend.value);
          const url = urlInput.value.trim();
          if (!entry || !url) return;
          probeBtn.disabled = true;
          put(statusBox, el("div", { class: "s-muted", text: "正在只读检测回合服务…" }));
          try {
            const info = await api("/api/episodes/probe", {
              method: "POST", json: { integration: entry.integration, profile: entry.backend, env_url: url },
            });
            if (!statusBox.isConnected) return;
            if (info.lifecycle !== "active") throw new Error("此回合已结束，请先准备新回合。");
            S.draft.mode = "robot";
            S.draft.robot = { ...entry, url, info };
            if (!S.draft.instruction && info.instruction) S.draft.instruction = info.instruction;
            close();
            toast(`已连接 ${entry.robot} 回合 ${info.episode_id}`);
            renderNewRun();
          } catch (err) {
            if (!statusBox.isConnected) return;
            put(statusBox, el("div", { class: "notice error", text: `检测失败：${err.message}` }));
            probeBtn.disabled = false;
          }
        },
        text: "只读检测并连接",
      });

      put(body,
        el("div", { class: "form-grid" },
          el("label", { class: "field" }, el("span", { class: "field-label", text: "机器人" }), selRobot),
          el("label", { class: "field" }, el("span", { class: "field-label", text: "后端" }), selBackend),
        ),
        el("label", { class: "field" },
          el("span", { class: "field-label", text: "环境服务 URL（须在 EVOAB_STUDIO_ROBOT_URLS 白名单内）" }),
          urlInput,
        ),
        el("div", { style: "display:flex;justify-content:flex-end;gap:8px;" }, probeBtn),
        statusBox,
      );
    },
  });
}

// ── Settings Views (#settings/models | benchmarks | overview) ───────────────

function renderSettings(tab) {
  StageUI.closeRun();
  $("inspector").hidden = true;
  const head = $("centerHeader");
  head.classList.remove("borderless");
  const titles = { models: "模型与提供商设置", benchmarks: "Docker 评测集管理", overview: "模型用量概览" };
  put($("centerTitleWrap"), el("span", { class: "ch-title", text: titles[tab] || "工作台设置" }));
  put($("centerHeaderRight"),
    el("button", { class: "chip-btn", type: "button", onclick: () => { location.hash = "#new"; }, text: "返回新运行" }),
  );

  const body = $("centerBody");
  if (tab === "models") {
    body.classList.add("flush");
    put(body, el("iframe", { class: "model-settings-frame", title: "模型设置", src: "/model-ui/" }));
    return;
  }
  body.classList.remove("flush");
  if (tab === "benchmarks") renderSettingsBenchmarks(body);
  else renderSettingsOverview(body);
}

function renderSettingsBenchmarks(body) {
  const CHECK_LABELS = {
    docker: "Docker", docker_access: "Docker 权限", gpu_containers: "GPU 容器",
    disk: "磁盘空间", agent_runtime: "Agent 运行时", model_presets: "模型预设", network: "下载源",
  };

  const checkCard = el("div", { class: "s-card" }, el("div", { class: "s-muted", text: "检查部署条件…" }));
  api("/api/system/check").then((r) => {
    if (!checkCard.isConnected) return;
    put(checkCard,
      el("div", { class: "s-card-title", text: r.ok ? "部署条件：全部满足" : "部署条件：存在待处理项" }),
      el("div", { class: "check-list" }, ...(r.checks || []).map((c) => el("div", { class: `check-row ${c.ok ? "ok" : "bad"}` },
        el("span", { class: "check-mark", text: c.ok ? "✓" : "✗" }),
        el("strong", { text: CHECK_LABELS[c.key] || c.key }),
        el("span", { class: "s-muted", text: c.detail }),
        c.fix ? el("div", { class: "check-fix", text: c.fix }) : null,
      ))),
    );
  }).catch((e) => put(checkCard, el("div", { class: "notice error", text: e.message })));

  const importCard = buildImageImportCard();
  const cardsHolder = el("div", { id: "settingsBenchCards", style: "display:flex;flex-direction:column;gap:12px;" });
  drawBenchmarkCards(cardsHolder);

  put(body, el("div", { class: "settings-page" },
    el("div", { class: "settings-head" },
      el("div", {}, el("h1", { text: "Docker 评测集管理" }), el("p", { text: "一键部署、离线导入镜像或卸载评测集容器；就绪后即可在「新运行」中选择场景。" })),
    ),
    checkCard,
    importCard,
    cardsHolder,
  ));
}

function buildImageImportCard() {
  const card = el("div", { class: "s-card" },
    el("div", { class: "s-card-title", text: "本地镜像导入" }),
    el("div", { class: "s-muted", text: "读取导入目录…" }),
  );
  async function load() {
    try {
      const imp = await api("/api/benchmarks/image-imports");
      if (!card.isConnected) return;
      const targets = S.benchmarks.filter((b) => b.deploy === "container").flatMap((b) =>
        (b.profiles || []).map((p) => ({ bench: b, profile: p })));
      const dirInput = el("input", {
        class: "field-input", type: "text", spellcheck: "false",
        value: imp.configured || "", placeholder: imp.default_directory,
      });
      const selTarget = el("select", { class: "field-input", disabled: !targets.length },
        ...(targets.length
          ? targets.map((t, i) => el("option", { value: i, text: t.profile.profile === "default" ? t.bench.title : `${t.bench.title} / ${t.profile.profile}` }))
          : [el("option", { value: "", text: "无可用 Docker 评测集" })]),
      );
      const selFile = el("select", { class: "field-input", disabled: !imp.files.length },
        el("option", { value: "", text: imp.files.length ? "选择镜像归档…" : "目录中暂无归档文件" }),
        ...imp.files.map((f) => el("option", { value: f.name, text: `${f.name} (${(f.size / 2 ** 30).toFixed(2)} GiB)` })),
      );
      const importBtn = el("button", {
        class: "chip-btn primary", type: "button", disabled: true,
        onclick: async () => {
          const picked = targets[Number(selTarget.value)];
          if (!picked || !selFile.value) return;
          const lic = picked.bench.container?.license;
          if (!confirm(`导入 ${selFile.value} 并校验 ${picked.bench.title}？${lic ? `\n需要接受 ${lic}。` : ""}`)) return;
          importBtn.disabled = true;
          try {
            const qs = new URLSearchParams({ image_archive: selFile.value });
            if (lic) qs.set("accept_license", lic);
            await api(`/api/benchmarks/${picked.bench.integration}/${picked.profile.profile}/setup?${qs}`, { method: "POST" });
            toast("已开始导入并校验，进度见下方评测集日志");
            S.benchmarks = await api("/api/benchmarks");
            renderSidebar();
            if (S.route.page === "settings" && S.route.arg === "benchmarks") renderSettings("benchmarks");
          } catch (err) {
            toast(`无法导入：${err.message}`, true);
            importBtn.disabled = false;
          }
        },
        text: "导入并验证",
      });
      selFile.onchange = () => { importBtn.disabled = !selFile.value || !targets.length; };

      const saveDir = async (val) => {
        try {
          const saved = await api("/api/settings", { method: "PUT", json: { image_import_dir: val } });
          S.config.settings = { ...(S.config.settings || {}), ...saved };
          toast(val ? "镜像目录已保存" : "已恢复默认目录");
          load();
        } catch (err) { toast(`保存失败：${err.message}`, true); }
      };

      put(card,
        el("div", { class: "s-card-title", text: "本地镜像导入" }),
        el("div", { class: "s-muted", text: `当前服务器目录：${imp.directory}（支持 .tar / .tar.gz / .tgz）` }),
        el("div", { style: "display:flex;gap:8px;align-items:center;" },
          el("div", { style: "flex:1;" }, dirInput),
          el("button", { class: "chip-btn", type: "button", onclick: () => saveDir(dirInput.value.trim()), text: "保存目录" }),
          imp.configured ? el("button", { class: "chip-btn", type: "button", onclick: () => saveDir(""), text: "恢复默认" }) : null,
        ),
        el("div", { class: "form-grid" },
          el("label", { class: "field" }, el("span", { class: "field-label", text: "目标评测集" }), selTarget),
          el("label", { class: "field" }, el("span", { class: "field-label", text: "镜像文件" }), selFile),
        ),
        el("div", { style: "display:flex;gap:8px;" },
          importBtn,
          el("button", { class: "chip-btn", type: "button", onclick: load, text: "刷新文件" }),
        ),
      );
    } catch (err) {
      put(card, el("div", { class: "s-card-title", text: "本地镜像导入" }), el("div", { class: "notice error", text: err.message }));
    }
  }
  load();
  return card;
}

function drawBenchmarkCards(holder) {
  const nodes = S.benchmarks.map((b) => el("article", { class: "s-card" },
    el("div", { class: "bench-card-head" },
      el("div", {},
        el("div", { class: "bench-title", text: b.title }),
        el("div", { class: "bench-specs" },
          b.simulator && b.simulator !== "—" ? el("span", { text: `仿真器：${b.simulator}` }) : null,
          b.embodiment && b.embodiment !== "—" ? el("span", { text: `本体：${b.embodiment}` }) : null,
        ),
      ),
      b.setup === "custom" ? el("span", { class: "pill", text: "自定义" }) : null,
    ),
    ...(b.profiles || []).map((p) => {
      const status = p.status === "ready" && !p.launchable ? "setup_failed" : p.status;
      const dockerMissing = b.deploy === "container" && !b.container?.docker;
      return el("div", { style: "display:flex;flex-direction:column;gap:8px;" },
        el("div", { class: "profile-row" },
          el("strong", { text: p.profile === "default" ? "运行环境" : `环境 · ${p.profile}` }),
          el("span", { class: `pill ${status}`, text: BENCH_STATUS[status] || status }),
          status === "ready" ? el("button", {
            class: "text-link", type: "button",
            onclick: () => openTaskCatalogModal(b, p),
            text: `${p.task_count} 个场景`,
          }) : null,
          p.image ? el("span", { class: "s-muted", style: "font-family:var(--font-mono);font-size:11.5px;", text: p.image }) : null,
          el("span", { class: "acts" },
            status === "ready"
              ? el("button", { class: "chip-btn", type: "button", disabled: true, text: "已部署" })
              : el("button", {
                  class: "chip-btn primary", type: "button",
                  disabled: dockerMissing || status === "preparing",
                  onclick: async (e) => {
                    const btn = e.currentTarget;
                    const lic = b.container?.license;
                    if (!confirm(`部署 ${b.title}？${lic ? `\n需要接受 ${lic}。` : ""}`)) return;
                    btn.disabled = true;
                    try {
                      const qs = lic ? `?accept_license=${encodeURIComponent(lic)}` : "";
                      await api(`/api/benchmarks/${b.integration}/${p.profile}/setup${qs}`, { method: "POST" });
                      toast(`已开始部署 ${b.title}`);
                      S.benchmarks = await api("/api/benchmarks");
                      if (holder.isConnected) drawBenchmarkCards(holder);
                      renderSidebar();
                    } catch (err) { toast(`无法部署：${err.message}`, true); btn.disabled = false; }
                  },
                  text: status === "preparing" ? "部署中…" : "部署 (Docker)",
                }),
            b.deploy === "container" ? el("button", {
              class: "chip-btn", type: "button",
              disabled: !p.installed || dockerMissing || status === "preparing",
              onclick: async (e) => {
                const btn = e.currentTarget;
                if (!confirm(`卸载 ${b.title} 的 Docker 运行镜像？\n已有运行记录、轨迹和导入归档都会保留。`)) return;
                btn.disabled = true;
                try {
                  await api(`/api/benchmarks/${b.integration}/${p.profile}/setup`, { method: "DELETE" });
                  toast(`已卸载 ${b.title}`);
                  S.benchmarks = await api("/api/benchmarks");
                  S.tasksCache.delete(`${b.integration}/${p.profile}`);
                  if (holder.isConnected) drawBenchmarkCards(holder);
                  renderSidebar();
                } catch (err) { toast(`卸载失败：${err.message}`, true); btn.disabled = false; }
              },
              text: "卸载",
            }) : null,
          ),
        ),
        p.setup_log && (status === "preparing" || status === "setup_failed" || p.last_setup_failed)
          ? el("pre", { class: "tp-code", text: p.setup_log })
          : null,
      );
    }),
  ));
  put(holder, ...nodes);
}

function openTaskCatalogModal(bench, profileObj) {
  openModal({
    title: `${bench.title} · 场景清单（${profileObj.task_count}）`,
    render: async (body, _tabs, close) => {
      put(body, el("div", { class: "s-muted", text: "加载场景列表…" }));
      let tasks;
      try {
        tasks = await ensureTasks(bench.integration, profileObj.profile);
      } catch (err) {
        put(body, el("div", { class: "notice error", text: err.message }));
        return;
      }
      let q = "";
      const list = el("div", { style: "display:flex;flex-direction:column;gap:6px;" });
      const render = () => {
        const ql = q.trim().toLowerCase();
        const rows = tasks.filter((t) => !ql || t.task.toLowerCase().includes(ql) || (t.instruction || "").toLowerCase().includes(ql));
        put(list, ...rows.slice(0, 150).map((t) => el("div", { class: "modal-item" },
          el("div", { class: "modal-item-head" },
            el("strong", { text: taskShortName(t.task) }),
            el("div", { style: "display:flex;gap:6px;align-items:center;" },
              t.suite ? el("span", { class: "pill", text: t.suite }) : null,
              t.demo_url ? el("button", { class: "tp-action-btn", type: "button", onclick: () => openDemoModal(t), text: "专家演示" }) : null,
              profileObj.launchable ? el("button", {
                class: "tp-action-btn", type: "button",
                onclick: () => {
                  S.draft.mode = "benchmark";
                  S.draft.integration = bench.integration;
                  S.draft.profile = profileObj.profile;
                  S.draft.taskId = t.task;
                  close();
                  location.hash = "#new";
                },
                text: "在此场景发起",
              }) : null,
            ),
          ),
          t.instruction ? el("div", { class: "s-muted", text: t.instruction }) : null,
        )));
      };
      put(body,
        el("input", { class: "field-input", type: "search", placeholder: "搜索场景或任务说明…", oninput: (e) => { q = e.target.value; render(); } }),
        list,
      );
      render();
    },
  });
}

async function renderSettingsOverview(body) {
  const page = el("div", { class: "settings-page" }, el("div", { class: "s-muted", text: "读取用量统计…" }));
  put(body, page);
  let u;
  try { u = await api("/api/usage"); } catch (err) {
    put(page, el("div", { class: "notice error", text: err.message }));
    return;
  }

  const kpis = [
    ["近 30 天词元", fmtTokens(u.total_tokens_30d || 0)],
    ["请求次数", fmtInt(u.requests_30d || 0)],
    ["失败请求", fmtInt(u.failed_requests_30d || 0)],
    ["缓存命中率", `${Math.round((u.cache_read_rate_30d || 0) * 100)}%`],
    ["活跃天数", fmtInt(u.active_days_30d || 0)],
  ];

  const end = new Date();
  const dates = Array.from({ length: 30 }, (_, i) => new Date(end.getTime() - (29 - i) * 86400000).toISOString().slice(0, 10));
  const byDate = new Map((u.days || []).map((d) => [d.date, d]));
  const peak = Math.max(1, ...dates.map((d) => byDate.get(d)?.total_tokens || 0));
  const bars = dates.map((d) => {
    const day = byDate.get(d);
    const cached = day?.cache_read_tokens || 0;
    const miss = Math.max(0, (day?.input_tokens || 0) - cached);
    const out = day?.output_tokens || 0;
    return el("div", { class: "day-col", title: `${d} · ${fmtTokens(day?.total_tokens || 0)} tokens · ${day?.requests || 0} 请求` },
      miss > 0 ? el("i", { class: "miss", style: `height:${(100 * miss) / peak}%` }) : null,
      cached > 0 ? el("i", { class: "cached", style: `height:${(100 * cached) / peak}%` }) : null,
      out > 0 ? el("i", { class: "out", style: `height:${(100 * out) / peak}%` }) : null,
    );
  });

  const makeTable = (title, cols, rows, nameCols) => el("div", { class: "s-card" },
    el("div", { class: "s-card-title", text: title }),
    rows.length
      ? el("table", { class: "data-table" },
          el("thead", {}, el("tr", {}, ...cols.map((c, i) => el("th", { class: i >= nameCols ? "num" : "", text: c })))),
          el("tbody", {}, ...rows.map((r) => el("tr", {}, ...r.map((v, i) => el("td", { class: i >= nameCols ? "num" : "", text: String(v) }))))),
        )
      : el("div", { class: "s-muted", text: "暂无记录。" }),
  );

  put(page,
    el("div", { class: "settings-head" }, el("div", {}, el("h1", { text: "模型用量概览" }), el("p", { text: "近 30 天提供商调用与全部评测运行 Token 统计。" }))),
    el("div", { class: "usage-kpis" }, ...kpis.map(([lbl, val]) => el("div", { class: "kpi-card" },
      el("span", { class: "kpi-val", text: val }), el("span", { class: "kpi-lbl", text: lbl })))),
    el("div", { class: "s-card" },
      el("div", { class: "s-card-title", text: "近 30 天每日词元趋势" }),
      el("div", { class: "day-columns" }, ...bars),
      el("div", { class: "usage-legend" }, el("span", { class: "miss", text: "未缓存输入" }), el("span", { class: "cached", text: "缓存命中" }), el("span", { class: "out", text: "输出" })),
    ),
    makeTable("提供商与模型调用（近 30 天）", ["提供商", "模型", "请求", "输入", "缓存", "输出", "失败"],
      (u.providers_30d || []).map((r) => [r.provider, r.model, fmtInt(r.requests), fmtTokens(r.input_tokens), fmtTokens(r.cache_read_tokens), fmtTokens(r.output_tokens), fmtInt(r.failed_requests)]), 2),
    makeTable("按模型汇总运行", ["模型", "运行数", "成功", "请求", "输入", "输出"],
      (S.totals?.by_model || []).map((r) => [r.key, fmtInt(r.runs), fmtInt(r.success), fmtInt(r.requests), fmtTokens(r.input_tokens), fmtTokens(r.output_tokens)]), 1),
  );
}

// ── Routing & Boot ──────────────────────────────────────────────────────────

function parseHash() {
  const full = location.hash.slice(1) || "new";
  const [raw, qs = ""] = full.split("?");
  const params = new URLSearchParams(qs);
  const tab = params.get("tab");
  if (tab === "details") Stage.detailsOpen = true;
  else if (tab === "steps") Stage.detailsOpen = false;
  const [head, ...rest] = raw.split("/");
  if (head === "run" || head === "launch") {
    return { page: "run", arg: head === "launch" ? raw : rest.join("/") };
  }
  if (head === "settings") {
    return { page: "settings", arg: rest[0] || "overview" };
  }
  if (head === "benchmarks") return { page: "settings", arg: "benchmarks" };
  return { page: "new", arg: "" };
}

async function route() {
  const prev = S.route;
  S.route = parseHash();
  const leavingModels = prev.page === "settings" && prev.arg === "models"
    && !(S.route.page === "settings" && S.route.arg === "models");
  if (leavingModels) {
    S.models = await api("/api/models").catch(() => S.models);
  }
  renderSidebar();
  if (S.route.page === "new") {
    await renderNewRun();
  } else if (S.route.page === "settings") {
    renderSettings(S.route.arg);
  } else if (S.route.page === "run") {
    const run = findRun(S.route.arg);
    if (!run) {
      StageUI.closeRun();
      $("inspector").hidden = true;
      put($("centerTitleWrap"), el("span", { class: "ch-title", text: "找不到运行记录" }));
      put($("centerHeaderRight"));
      put($("centerBody"), el("div", { class: "new-run-wrap" },
        el("div", { class: "notice error", text: `未找到运行记录「${S.route.arg}」` }),
        el("button", { class: "chip-btn", style: "margin-top:12px;", type: "button", onclick: () => { location.hash = "#new"; }, text: "返回新运行" }),
      ));
    } else {
      StageUI.openRun(run);
    }
  }
}

function prefillFromRun(run) {
  S.draft.mode = "benchmark";
  S.draft.integration = run.integration;
  S.draft.profile = run.profile || "default";
  S.draft.taskId = run.task || null;
  S.draft.seed = run.seed ?? null;
  S.draft.agentOptions = {};
  if (run.method_id) S.draft.method = run.method_id;
  if (run.model) S.draft.model = run.model;
  if (run.reasoning_effort) S.draft.effort = run.reasoning_effort;
  S.draft.instruction = run.instruction || "";
  location.hash = "#new";
}

function bindShellEvents() {
  $("btnToggleSidebar").innerHTML = ICONS.sidebar;
  $("btnOpenSidebar").innerHTML = ICONS.sidebar;
  $("btnNewRun").querySelector(".btn-ico").innerHTML = ICONS.plus;
  $("btnFilterKey").querySelector(".chip-ico").innerHTML = ICONS.filter;
  $("btnToggleDetails").querySelector(".chip-chev").innerHTML = ICONS.chevDown;
  $("btnToLatest").innerHTML = ICONS.arrowDown;
  $("lightboxClose").innerHTML = ICONS.close;
  for (const elIcon of document.querySelectorAll(".nav-ico[data-icon]")) {
    elIcon.innerHTML = ICONS[elIcon.dataset.icon] || "";
  }

  $("btnToggleSidebar").onclick = () => { S.sidebarCollapsed = true; renderSidebar(); };
  $("btnOpenSidebar").onclick = () => { S.sidebarCollapsed = false; renderSidebar(); };
  $("btnNewRun").onclick = () => { location.hash = "#new"; };
  $("sidebarSearch").oninput = (e) => { S.sidebarQuery = e.target.value; renderSidebar(); };

  $("btnTheme").onclick = () => {
    S.theme = S.theme === "dark" ? "light" : "dark";
    localStorage.setItem("evoab_theme", S.theme);
    renderSidebar();
  };

  $("btnToggleDetails").onclick = () => { Stage.detailsOpen = !Stage.detailsOpen; StageUI.renderInspector(); };
  $("btnFilterKey").onclick = () => { Stage.filterKey = !Stage.filterKey; StageUI.renderInspector(); };
  $("btnToLatest").onclick = () => {
    const body = $("inspectorBody");
    if (body) body.scrollTo({ top: body.scrollHeight, behavior: "smooth" });
  };
  $("inspectorBody").addEventListener("scroll", () => {
    const body = $("inspectorBody");
    const btn = $("btnToLatest");
    if (!body || !btn) return;
    const fromBottom = body.scrollHeight - body.scrollTop - body.clientHeight;
    btn.hidden = fromBottom < 140;
  });

  $("lightboxClose").onclick = closeLightbox;
  $("lightbox").onclick = (e) => { if (e.target === $("lightbox")) closeLightbox(); };
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeLightbox();
      closePopover();
      const mr = $("modalRoot");
      if (mr && !mr.hidden) { mr.hidden = true; put(mr); }
    }
  });
}

window.App = { refreshRuns, prefillFromRun };

window.addEventListener("DOMContentLoaded", async () => {
  bindShellEvents();
  document.documentElement.dataset.theme = S.theme;
  try {
    await loadWorkspace();
  } catch (err) {
    put($("centerBody"), el("div", { class: "new-run-wrap" },
      el("div", { class: "notice error", text: `无法连接 EvoAB Studio 服务：${err.message}` })));
    return;
  }
  window.addEventListener("hashchange", route);
  await route();

  S.pollTimer = setInterval(async () => {
    if (document.hidden) return;
    if (S.route.page === "settings" && S.route.arg === "benchmarks") {
      try {
        S.benchmarks = await api("/api/benchmarks");
        const h = $("settingsBenchCards");
        if (h) drawBenchmarkCards(h);
        renderSidebar();
      } catch { /* ignore */ }
    } else {
      await refreshRuns();
    }
  }, 5000);
}, { once: true });
