/* ==========================================================================
   Auto-Research v4.0 Visual Supervision & Forensic Review Studio (SPA)
   ========================================================================== */
(() => {
  "use strict";

  const DECISION_META = {
    pending:  { label: "待审核",   icon: "◌", badge: "badge-indigo" },
    approved: { label: "批准推进", icon: "✓", badge: "badge-teal" },
    revision: { label: "需补充/改", icon: "↻", badge: "badge-gold" },
    hold:     { label: "暂缓观察", icon: "⏸", badge: "badge-muted" },
    rejected: { label: "否决/止损", icon: "✕", badge: "badge-danger" },
  };

  const STAGE_META = {
    sealed:         { label: "🔒 L5 封版通过", badge: "badge-teal" },
    rework:         { label: "🔧 L3 核心重构", badge: "badge-rust" },
    staged:         { label: "🚀 L1 在途验证", badge: "badge-teal" },
    high_potential: { label: "🔥 L4 扩跑主攻", badge: "badge-rust" },
    reserve:        { label: "🟠 条件储备",     badge: "badge-gold" },
    killed:         { label: "🛑 红队撤稿",     badge: "badge-danger" },
    stopped:        { label: "⛔ 证伪止损",     badge: "badge-muted" },
  };

  const POOL_META = {
    nv_pipeline: { label: "🚀 NV 去VLA永动线", badge: "badge-teal" },
    wave2_main:  { label: "⚡ Wave2 机理线",   badge: "badge-rust" },
    bench_rua:   { label: "🛡️ 评测与系统",     badge: "badge-indigo" },
    vla_track:   { label: "VLA 历史线",        badge: "badge-muted" },
    validation:  { label: "早期验证池",        badge: "badge-muted" },
    contrarian:  { label: "剑走偏锋池",        badge: "badge-muted" },
    reference:   { label: "早期参考池",        badge: "badge-muted" },
  };

  const VIEW_META = {
    overview:    { title: "Idea 概览与进展",   sub: "核心构想 · 现有方法缺陷 · 拟定改进 · 实测阶段与下一实验 · 已止损课题自动归档沉底" },
    cockpit:     { title: "管线态势驾驶舱",     sub: "ICML · RSS · IROS 双轨冲刺 · 现役主力与全池 GPU 实时态势" },
    master:      { title: "全量台账 · v4.0 门禁", sub: "唯一事实源 master_idea_ledger.json 全量同步 · 三路查重 / 对账单 / 红队门禁矩阵" },
    ideas:       { title: "Idea 池与审核台",    sub: "按赛道、7 大方向与审核状态筛选全量课题 · 一站式人工批注与指令导出" },
    experiments: { title: "实验报告与资产",     sub: "现役实验目录、查重日志、结果 JSON、300-DPI 图表与 Report-Transit 监控页" },
    papers:      { title: "文献库与调研批次",   sub: "全量去重 2026 顶会文献台账 · 专项批次调研报告 (BATCH A–E / NV) · 本地 PDF 直读" },
    good_papers: { title: "好论文调研",         sub: "ICLR 2027 单卡可复现高分精华（已剔除纯 VLA / 大算力 WAM & LLM / 无关领域）· Idea 概览图解 · 核心方法 · 局限与迁移切口" },
    docs:        { title: "v4.0 规范与审计报告", sub: "防撞车与反虚高协议 · G1–G36 红队门禁 · PR #4 双路法医终审与重构指导书" },
    reviews:     { title: "我的批注与指令导出", sub: "集中管理人工审核意见与优先级，一键生成可粘贴给 Agent 的 Markdown 指令" },
  };

  const state = {
    snap: null,
    view: "overview",
    overviewStarOnly: false,
    search: "",
    masterFilter: "active",      // active | all | rework | staged | stopped
    masterVenue: "all",          // all | ICML | ROBOTICS
    masterLayout: "table",       // table | cards
    ideaTab: "active",           // active | all | nv | wave2 | bench_rua | legacy | falsified
    categoryFilter: "all",
    categoryMatchMode: "all",    // all | primary
    decisionFilter: "all",
    expSelectedKey: null,
    expInnerTab: "report",       // report | charts | assets | review
    expReportIdx: 0,
    paperMode: "ledger",         // ledger | batches | cards | survey
    paperVenue: "all",
    ledgerCat: "all",
    batchSelectedId: null,
    docSelectedId: "v4_protocol",
  };

  const $ = (id) => document.getElementById(id);

  function esc(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showToast(msg) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(el._timer);
    el._timer = setTimeout(() => el.classList.add("hidden"), 2500);
  }

  function findAllIdeas() {
    if (!state.snap) return [];
    if (Array.isArray(state.snap.all_ideas) && state.snap.all_ideas.length) {
      return state.snap.all_ideas;
    }
    const merged = [
      ...(state.snap.nv_pipeline_pool || []),
      ...(state.snap.wave2_main_pool || []),
      ...(state.snap.bench_rua_pool || []),
      ...(state.snap.vla_tracks || []),
      ...(state.snap.validation_pool || []),
      ...(state.snap.reference_pool || []),
      ...(state.snap.contrarian_pool || []),
    ];
    return [...merged.filter((x) => !x.is_falsified), ...merged.filter((x) => x.is_falsified)];
  }

  const STAR_STORAGE_KEY = "ar_paper_ready_stars_v1";

  function loadManualStars() {
    try {
      const raw = localStorage.getItem(STAR_STORAGE_KEY);
      const arr = raw ? JSON.parse(raw) : [];
      return new Set(Array.isArray(arr) ? arr : []);
    } catch {
      return new Set();
    }
  }

  function saveManualStars(set) {
    try {
      localStorage.setItem(STAR_STORAGE_KEY, JSON.stringify(Array.from(set)));
    } catch {
      // ignore storage errors
    }
  }

  const manualStars = loadManualStars();

  function isAutoPaperReady(item) {
    if (!item || item.is_falsified) return false;
    if (["sealed", "high_potential", "rework"].includes(item.stage_code)) return true;
    const statusBlob = `${item.master_status || ""} ${item.status_label || ""} ${item.sac_verdict || ""} ${item.evidence_level || ""}`.toUpperCase();
    if (/SALVAGE|FALSIFIED|STOPPED|KILLED|RESERVE/.test(statusBlob)) return false;
    return /WRITE_CANDIDATE|PAPER_READY|SAC_GREEN_LIT|MANUSCRIPT_DRAFT|READY_TO_WRITE/.test(statusBlob);
  }

  function isPaperReady(item) {
    if (!item || item.is_falsified) return false;
    return isAutoPaperReady(item) || manualStars.has(item.id);
  }

  function renderPaperStar(item, interactive = true) {
    if (!item || item.is_falsified) return "";
    const auto = isAutoPaperReady(item);
    const manual = manualStars.has(item.id);
    const starred = auto || manual;
    if (!interactive) {
      return starred
        ? `<span class="paper-star-pill" title="${auto ? "已进入即将成文/主力阶段（系统自动星标）" : "已标记为即将成文"}">★ 即将成文</span>`
        : "";
    }
    if (starred) {
      const title = auto
        ? "已进入即将成文/主力阶段（系统自动星标）"
        : "已标记为即将成文（点击取消星标）";
      return `<button type="button" class="paper-star-btn is-starred ${auto ? "is-auto" : ""}" data-toggle-star="${esc(item.id)}" data-stop-card="1" title="${esc(title)}" aria-label="${esc(title)}">★ 即将成文</button>`;
    }
    return `<button type="button" class="paper-star-btn" data-toggle-star="${esc(item.id)}" data-stop-card="1" title="标记为即将成文 ★" aria-label="标记为即将成文">☆</button>`;
  }

  function findIdeaById(id) {
    return findAllIdeas().find((x) => x.id === id) || null;
  }

  function findPaperById(arxivId) {
    if (!state.snap) return null;
    return (state.snap.papers || []).find((p) => p.arxiv_id === arxivId) || null;
  }

  // -------------------------------------------------------------------------
  // Badges & Micro-Components
  // -------------------------------------------------------------------------
  function decisionBadge(dec) {
    const m = DECISION_META[dec] || DECISION_META.pending;
    return `<span class="badge ${m.badge}">${m.icon} ${m.label}</span>`;
  }

  function stageBadge(item) {
    const m = STAGE_META[item.stage_code] || { label: item.evidence_level || "待定", badge: "badge-muted" };
    return `<span class="badge ${m.badge}">${esc(m.label)}</span>`;
  }

  function poolBadge(pool) {
    const m = POOL_META[pool] || { label: pool || "课题", badge: "badge-muted" };
    return `<span class="badge ${m.badge}">${esc(m.label)}</span>`;
  }

  function renderVenueTags(item) {
    const venues = (item.v4_gates && item.v4_gates.venues) || ["ICML"];
    return venues
      .slice(0, 3)
      .map((v) => {
        const cls = v === "ICML" || v === "Position" ? "v-icml" : v === "RSS" ? "v-rss" : v === "IROS" ? "v-iros" : "";
        return `<span class="venue-tag ${cls}">${esc(v)}</span>`;
      })
      .join("");
  }

  function renderV4GatePills(item, interactive = false) {
    const g = item.v4_gates || {};
    const expDir = item.exp_dir || "";
    const pills = [];

    if (g.has_novelty_log) {
      const light = g.novelty_light || "AUDITED";
      const cls = light === "GREEN" ? "ok" : light === "RED" ? "err" : "warn";
      const qTxt = g.novelty_queries ? `·${g.novelty_queries}Q` : "";
      const attr = interactive && expDir ? `data-preview-json="${esc(expDir + "/novelty_audit_log.json")}" style="cursor:pointer;"` : "";
      pills.push(`<span class="g-pill ${cls}" ${attr} title="已落盘三路查重 novelty_audit_log.json">查重:${esc(light)}${esc(qTxt)}</span>`);
    } else if (!item.is_falsified) {
      pills.push(`<span class="g-pill" title="尚未落盘 novelty_audit_log.json">待查重日志</span>`);
    }

    if (g.has_manifest) {
      const attr = interactive && expDir ? `data-preview-json="${esc(expDir + "/audit_manifest.json")}" style="cursor:pointer;"` : "";
      pills.push(`<span class="g-pill ok" ${attr} title="已落盘 audit_manifest.json 数字对账单">对账单✓</span>`);
    }

    if ((item.json_count || 0) > 0) {
      pills.push(`<span class="g-pill ok">${item.json_count} JSON</span>`);
    }

    if ((item.manuscripts || []).length > 0) {
      pills.push(`<span class="g-pill ok">PDF手稿</span>`);
    }

    if (item.is_falsified && g.has_stop_note) {
      pills.push(`<span class="g-pill">STOP_NOTE</span>`);
    }

    return pills.length ? `<div class="gate-dots">${pills.join("")}</div>` : "";
  }

  function renderCategoryChips(item, opts = {}) {
    const prim = item.primary_category;
    const secs = item.secondary_categories || [];
    const kws = opts.showKeywords ? (item.keywords || []) : [];
    if (!prim && !secs.length && !kws.length) return "";
    const parts = [];
    if (prim) {
      parts.push(
        `<button type="button" class="cat-chip" data-jump-cat="${esc(prim.id)}" data-stop-card="1" title="按 ${esc(prim.label)} 筛选">${esc(prim.icon)} ${esc(prim.label)}</button>`
      );
    }
    if (!opts.primaryOnly) {
      for (const sc of secs.slice(0, 2)) {
        parts.push(
          `<button type="button" class="cat-chip secondary" data-jump-cat="${esc(sc.id)}" data-stop-card="1">+ ${esc(sc.short || sc.label)}</button>`
        );
      }
    }
    for (const kw of kws.slice(0, 2)) {
      parts.push(`<span class="kw-chip">#${esc(kw)}</span>`);
    }
    return `<div class="cat-tags-row">${parts.join("")}</div>`;
  }

  function renderPaperChips(papers) {
    if (!papers || !papers.length) return "";
    return `
      <div class="paper-chips">
        ${papers
          .slice(0, 3)
          .map((p) => {
            const label = p.short_zh || p.title_zh || p.short_title || p.title || "";
            const cut = label.length > 20 ? label.slice(0, 20) + "…" : label;
            return `
              <button type="button" class="paper-chip" data-open-paper="${esc(p.arxiv_id)}" title="${esc(p.title)}">
                <span class="mono">${esc(p.arxiv_id)}</span>
                <span>${esc(cut)}</span>
              </button>`;
          })
          .join("")}
      </div>`;
  }

  function renderMisjudgmentBox(item) {
    const lessons = item.falsification_lessons || [];
    if (lessons.length) {
      const primary = lessons[0];
      return `
        <div class="misjudgment-box">
          <div><strong>${esc(primary.id)} 死因：</strong>${renderInline(primary.misjudgment_core)}</div>
          <div><strong>防重犯铁律：</strong>${renderInline(primary.prevention_rule)}</div>
        </div>`;
    }
    if (item.is_falsified && item.status_label) {
      return `<div class="misjudgment-box"><div><strong>归档结论：</strong>${esc(item.status_label)}</div></div>`;
    }
    return "";
  }

  // -------------------------------------------------------------------------
  // Markdown Renderer
  // -------------------------------------------------------------------------
  function prettifyLatex(tex) {
    return tex
      .replace(/\\partial/g, "∂")
      .replace(/\\nabla/g, "∇")
      .replace(/\\Delta/g, "Δ")
      .replace(/\\Sigma/g, "Σ")
      .replace(/\\pi/g, "π")
      .replace(/\\rho/g, "ρ")
      .replace(/\\sigma/g, "σ")
      .replace(/\\tau/g, "τ")
      .replace(/\\alpha/g, "α")
      .replace(/\\beta/g, "β")
      .replace(/\\theta/g, "θ")
      .replace(/\\gamma/g, "γ")
      .replace(/\\lambda/g, "λ")
      .replace(/\\phi/g, "φ")
      .replace(/\\kappa/g, "κ")
      .replace(/\\times/g, "×")
      .replace(/\\cdot/g, "·")
      .replace(/\\oplus/g, "⊕")
      .replace(/\\le(?![a-z])/g, "≤")
      .replace(/\\ge(?![a-z])/g, "≥")
      .replace(/\\neq/g, "≠")
      .replace(/\\approx/g, "≈")
      .replace(/\\equiv/g, "≡")
      .replace(/\\to(?![a-z])/g, "→")
      .replace(/\\mapsto/g, "↦")
      .replace(/\\in(?![a-z])/g, "∈")
      .replace(/\\perp/g, "⊥")
      .replace(/\\forall/g, "∀")
      .replace(/\\mathbb\{R\}/g, "ℝ")
      .replace(/\\mathbb\{E\}/g, "𝔼")
      .replace(/\\mathcal\{([A-Z])\}/g, "$1")
      .replace(/\\text\{([^}]+)\}/g, "$1")
      .replace(/\\mathrm\{([^}]+)\}/g, "$1")
      .replace(/\\\|/g, "‖");
  }

  function resolveRelPath(baseDir, rel) {
    if (!baseDir || /^(docs|ideas|experiments|papers|scripts)\//.test(rel)) {
      return rel.replace(/^\.\//, "");
    }
    const parts = baseDir.split("/").filter(Boolean);
    for (const seg of rel.split("/")) {
      if (!seg || seg === ".") continue;
      if (seg === "..") parts.pop();
      else parts.push(seg);
    }
    return parts.join("/");
  }

  function renderInline(text, baseDir = "") {
    let s = esc(text);
    const codeSlots = [];
    s = s.replace(/`([^`]+)`/g, (_, inner) => {
      codeSlots.push(`<code>${inner}</code>`);
      return `@@CODE${codeSlots.length - 1}@@`;
    });
    const mathSlots = [];
    s = s.replace(/\$([^$\n]+)\$/g, (_, inner) => {
      mathSlots.push(`<span class="math-inline">${prettifyLatex(inner)}</span>`);
      return `@@MATH${mathSlots.length - 1}@@`;
    });
    s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, url) => {
      const cleanUrl = url.replace(/&amp;/g, "&").split("#")[0];
      if (/^https?:\/\//i.test(cleanUrl)) {
        return `<a href="${cleanUrl}" target="_blank" rel="noopener">${label}</a>`;
      }
      if (/^file:\/\//i.test(cleanUrl)) {
        const mRepo = cleanUrl.match(/auto-research\/(.+)$/i);
        if (mRepo) {
          return mRepo[1].endsWith(".json")
            ? `<a href="#" data-preview-json="${esc(mRepo[1])}">${label}</a>`
            : `<a href="#" data-open-file="${esc(mRepo[1])}">${label}</a>`;
        }
        return `<span class="mono small">${label}</span>`;
      }
      const resolved = resolveRelPath(baseDir, cleanUrl);
      if (resolved.endsWith(".json")) {
        return `<a href="#" data-preview-json="${esc(resolved)}">${label}</a>`;
      }
      return `<a href="#" data-open-file="${esc(resolved)}">${label}</a>`;
    });
    s = s.replace(/&lt;br\s*\/?&gt;/gi, "<br>");
    s = s.replace(/~~([^~]+)~~/g, "<del>$1</del>");
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    s = s.replace(/@@MATH(\d+)@@/g, (_, i) => mathSlots[Number(i)]);
    s = s.replace(/@@CODE(\d+)@@/g, (_, i) => codeSlots[Number(i)]);
    return s;
  }

  function renderMarkdown(md, sourcePath = "") {
    if (!md) return `<p class="muted">暂无正文内容</p>`;
    const baseDir = sourcePath.includes("/") ? sourcePath.slice(0, sourcePath.lastIndexOf("/")) : "";
    const lines = md.replace(/\r\n/g, "\n").split("\n");
    let html = "";
    let i = 0;

    while (i < lines.length) {
      const ln = lines[i];
      const trim = ln.trim();
      if (trim.startsWith("<!--")) {
        i++;
        continue;
      }
      if (trim.startsWith("```")) {
        const lang = trim.slice(3).trim();
        const buf = [];
        i++;
        while (i < lines.length && !lines[i].trim().startsWith("```")) {
          buf.push(lines[i]);
          i++;
        }
        i++;
        html += `<pre><code class="lang-${esc(lang)}">${esc(buf.join("\n"))}</code></pre>`;
        continue;
      }
      if (trim.startsWith("$$")) {
        let buf = [trim.replace(/^\$\$/, "")];
        if (!trim.endsWith("$$") || trim === "$$") {
          i++;
          while (i < lines.length && !lines[i].trim().endsWith("$$")) {
            buf.push(lines[i]);
            i++;
          }
          if (i < lines.length) buf.push(lines[i].trim().replace(/\$\$$/, ""));
        } else {
          buf = [trim.slice(2, -2)];
        }
        i++;
        html += `<div class="math-block">${esc(buf.join("\n").trim())}</div>`;
        continue;
      }
      if (/^---+$/.test(trim)) {
        html += "<hr />";
        i++;
        continue;
      }
      const hm = trim.match(/^(#{1,4})\s+(.+)$/);
      if (hm) {
        html += `<h${hm[1].length}>${renderInline(hm[2], baseDir)}</h${hm[1].length}>`;
        i++;
        continue;
      }
      if (trim.startsWith(">")) {
        const qLines = [];
        while (i < lines.length && lines[i].trim().startsWith(">")) {
          qLines.push(lines[i].trim().replace(/^>\s?/, ""));
          i++;
        }
        html += `<blockquote>${qLines.map((q) => renderInline(q, baseDir)).join("<br>")}</blockquote>`;
        continue;
      }
      if (trim.startsWith("|") && i + 1 < lines.length && /^\|[\s:-]+\|/.test(lines[i + 1].trim())) {
        const tLines = [];
        while (i < lines.length && lines[i].trim().startsWith("|")) {
          tLines.push(lines[i].trim());
          i++;
        }
        const headers = tLines[0].replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
        const th = headers.map((h) => `<th>${renderInline(h, baseDir)}</th>`).join("");
        let tb = "";
        for (let r = 2; r < tLines.length; r++) {
          const cells = tLines[r].replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
          tb += `<tr>${headers.map((_, ci) => `<td>${renderInline(cells[ci] || "", baseDir)}</td>`).join("")}</tr>`;
        }
        html += `<div class="table-wrap"><table><thead><tr>${th}</tr></thead><tbody>${tb}</tbody></table></div>`;
        continue;
      }
      if (/^[-*]\s+/.test(trim)) {
        let items = "";
        while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
          items += `<li>${renderInline(lines[i].trim().replace(/^[-*]\s+/, ""), baseDir)}</li>`;
          i++;
        }
        html += `<ul>${items}</ul>`;
        continue;
      }
      if (/^\d+\.\s+/.test(trim)) {
        let items = "";
        while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
          items += `<li>${renderInline(lines[i].trim().replace(/^\d+\.\s+/, ""), baseDir)}</li>`;
          i++;
        }
        html += `<ol>${items}</ol>`;
        continue;
      }
      if (!trim) {
        i++;
        continue;
      }
      const pLines = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !lines[i].trim().startsWith("#") &&
        !lines[i].trim().startsWith("|") &&
        !lines[i].trim().startsWith(">") &&
        !lines[i].trim().startsWith("```") &&
        !lines[i].trim().startsWith("$$") &&
        !/^[-*]\s+/.test(lines[i].trim()) &&
        !/^\d+\.\s+/.test(lines[i].trim()) &&
        !/^---+$/.test(lines[i].trim())
      ) {
        pLines.push(lines[i].trim());
        i++;
      }
      html += `<p>${renderInline(pLines.join(" "), baseDir)}</p>`;
    }
    return html;
  }

  function renderChart(chart) {
    const maxVal = chart.max || Math.max(...chart.bars.map((b) => b.value), 1);
    const rows = chart.bars
      .map((b) => {
        const pct = Math.max(0, Math.min(100, (b.value / maxVal) * 100));
        return `
          <div class="bar-row">
            <div class="bar-label">${esc(b.label)}</div>
            <div class="bar-track"><div class="bar-fill tone-${esc(b.tone || "teal")}" style="width:${pct.toFixed(1)}%"></div></div>
            <div class="bar-val">${b.value}${esc(b.unit || "")}</div>
          </div>`;
      })
      .join("");
    return `
      <div class="chart-card">
        <div class="chart-title">${esc(chart.title)}</div>
        <div class="chart-sub">${esc(chart.subtitle || "")}</div>
        <div class="bar-list">${rows}</div>
      </div>`;
  }

  function renderScoreBars(scores) {
    if (!scores) return "";
    const dims = [
      ["新意切口", scores.novelty],
      ["机理合理", scores.plausibility],
      ["审稿清晰", scores.ai_review_fit],
      ["验证速度", scores.pilot_speed],
      ["上限空间", scores.ceiling],
      ["方法简洁", scores.simplicity],
    ];
    return `
      <div class="score-bars">
        ${dims
          .map(
            ([lbl, v]) => `
            <div class="score-row">
              <span>${lbl}</span>
              <div class="score-track"><div class="score-fill" style="width:${(v / 5) * 100}%"></div></div>
              <span class="score-num">${v}/5</span>
            </div>`
          )
          .join("")}
      </div>`;
  }

  // -------------------------------------------------------------------------
  // View 1: Overview (v4.0 Command Center)
  // -------------------------------------------------------------------------
  function renderOverview() {
    const s = state.snap;
    const k = s.kpis;
    const all = findAllIdeas();
    const active = all.filter((x) => !x.is_falsified);
    const starredItems = active.filter((x) => isPaperReady(x));
    const orderedActive = [
      ...starredItems,
      ...active.filter((x) => !isPaperReady(x)),
    ];
    if (state.overviewStarOnly && !starredItems.length) {
      state.overviewStarOnly = false;
    }
    const visibleActive = state.overviewStarOnly ? starredItems : orderedActive;

    const nowMs = Date.now();
    const daysTo = (iso) => Math.max(0, Math.ceil((new Date(iso).getTime() - nowMs) / 86400000));
    const icmlAbs = daysTo("2027-01-14T23:59:59+08:00");
    const icmlFull = daysTo("2027-01-22T23:59:59+08:00");
    const irosFull = daysTo("2027-03-01T23:59:59+08:00");

    const heroHtml = `
      <section class="command-hero">
        <div class="hero-main">
          <div class="hero-eyebrow">
            <span class="badge badge-rust">Auto-Research v4.0</span>
            <span class="venue-tag v-icml">ICML 2027</span>
            <span class="venue-tag v-rss">RSS 2027</span>
            <span class="venue-tag v-iros">IROS 2027</span>
          </div>
          <h2 class="hero-title">双轨多会科研管线 · 防撞车与冷水法医审核驾驶舱</h2>
          <div class="hero-sub">全仓 ${k.total_ideas} 项课题 100% 物理目录纳管 · 去 VLA/BC/流场高吞吐并行实验 · 独立初审官跨对话实时防偏</div>
          <div class="gate-strip">
            <span class="gate-chip"><span class="g-code">G14/18</span> 三路去壳查重</span>
            <span class="gate-chip"><span class="g-code">G20/24</span> 反暴涨7步排雷</span>
            <span class="gate-chip"><span class="g-code">G27/29</span> 零效应与聚类统计</span>
            <span class="gate-chip"><span class="g-code">G33/36</span> 正交基RMS与引文核验</span>
            <span class="gate-chip"><span class="g-code">G17/31</span> 双盲红队 + P-Accept盲排</span>
          </div>
        </div>
        <div class="deadline-cluster">
          <div class="deadline-box urgent">
            <div class="deadline-venue">ICML Abstract</div>
            <div class="deadline-days">${icmlAbs}d</div>
            <div class="deadline-date">2027-01-14</div>
          </div>
          <div class="deadline-box urgent">
            <div class="deadline-venue">ICML Full Paper</div>
            <div class="deadline-days">${icmlFull}d</div>
            <div class="deadline-date">2027-01-22</div>
          </div>
          <div class="deadline-box">
            <div class="deadline-venue">IROS Full Paper</div>
            <div class="deadline-days">${irosFull}d</div>
            <div class="deadline-date">2027-03-01</div>
          </div>
        </div>
      </section>`;

    const kpiHtml = `
      <section class="kpi-grid">
        <div class="kpi-card tone-rust" data-nav="master">
          <div class="kpi-label">现役主攻与在途梯队</div>
          <div class="kpi-value">${active.length}</div>
          <div class="kpi-sub">★ 即将成文 ${starredItems.length} · 在途实测 ${k.active_staged_count || 0} · 储备 ${k.active_reserve_count || 0}</div>
        </div>
        <div class="kpi-card tone-indigo" data-nav="ideas">
          <div class="kpi-label">全仓纳管总课题 (SSOT)</div>
          <div class="kpi-value">${k.total_ideas}</div>
          <div class="kpi-sub">NV 永动线 ${k.nv_total || 0} · Wave2 ${k.wave2_total || 0} · 评测/历史 ${k.total_ideas - (k.nv_total || 0) - (k.wave2_total || 0)}</div>
        </div>
        <div class="kpi-card tone-teal" data-open-doc="v4_protocol" style="cursor:pointer;">
          <div class="kpi-label">v4.0 查重审计覆盖</div>
          <div class="kpi-value">${k.novelty_audited_count || 0} <span class="small muted">/ 封版 ${k.sealed_vault_count || 0}</span></div>
          <div class="kpi-sub">已落盘三路查重日志 · 严禁同源自评虚标</div>
        </div>
        <div class="kpi-card tone-gold" data-nav="papers">
          <div class="kpi-label">去重调研文献与批次</div>
          <div class="kpi-value">${k.survey_total} <span class="small muted">(${k.survey_batches_count || 0}批)</span></div>
          <div class="kpi-sub">2026 新文 ${k.survey_2026} 篇 (${k.survey_pct_2026}%) · 本地 PDF ${k.papers_pdf} 篇</div>
        </div>
        <div class="kpi-card tone-danger" data-jump-falsified="1">
          <div class="kpi-label">累计排雷止损 / 复盘</div>
          <div class="kpi-value">${k.falsified_total} <span class="small muted">/ ${k.lessons_total}条</span></div>
          <div class="kpi-sub">0-GPU 预审与熔断 · 默认折叠零视觉干扰</div>
        </div>
      </section>`;

    const renderActiveRow = (it) => {
      const starred = isPaperReady(it);
      const cls = [
        it.stage_code === "rework" ? "is-rework" : it.stage_code === "reserve" ? "is-reserve" : "is-staged",
        starred ? "is-paper-ready" : "",
      ].filter(Boolean).join(" ");
      return `
        <article class="active-row-card ${cls}" data-open-idea="${esc(it.id)}">
          <div class="arc-top">
            <div class="arc-badges">
              <span class="idea-id">${esc(it.id)}</span>
              ${renderPaperStar(it, true)}
              ${stageBadge(it)}
              ${renderVenueTags(it)}
              ${it.primary_category ? `<span class="badge badge-muted">${esc(it.primary_category.icon)} ${esc(it.primary_category.short || it.primary_category.label)}</span>` : ""}
            </div>
            ${renderV4GatePills(it, false)}
          </div>
          <h3 class="arc-title">${esc(it.title)}</h3>
          <div class="arc-desc">${renderInline(it.highlights || it.one_liner || it.status_label || "")}</div>
          <div class="arc-foot">
            <span>${decisionBadge(it.review.decision)} <span style="margin-left:6px;">${esc(it.exp_dir || "—")}</span>${it.updated_at ? `<span class="mono muted" style="margin-left:8px;">🕒 ${esc(it.updated_at.slice(5))}</span>` : ""}</span>
            <div style="display:flex;gap:6px;">
              ${it.exp_dir ? `<button type="button" class="btn btn-ghost small" data-jump-exp="${esc(it.id)}">实验与资产 →</button>` : ""}
            </div>
          </div>
        </article>`;
    };

    const activeBoardHtml = `
      <section class="section-card">
        <div class="section-head">
          <div>
            <h2 class="section-title">🚀 现役主攻与在途梯队 (${active.length})${starredItems.length ? ` <span class="paper-star-pill" style="margin-left:6px;vertical-align:middle;">★ 即将成文 ${starredItems.length}</span>` : ""}</h2>
            <div class="section-meta">去 VLA 永动战线与具身 RSS/IROS 并行实测 · 即将成文课题自动置顶并打 ★（点击卡片 ☆ 也可手动标星）</div>
          </div>
          <div style="display:flex;gap:6px;align-items:center;">
            ${
              starredItems.length
                ? `<button type="button" class="btn ${state.overviewStarOnly ? "btn-primary" : "btn-ghost"} small" data-toggle-star-filter="1">★ 仅看即将成文 (${starredItems.length})</button>`
                : ""
            }
            <button type="button" class="btn btn-ghost small" data-nav="ideas">进入审核台</button>
          </div>
        </div>
        <div class="active-grid">
          ${visibleActive.map(renderActiveRow).join("") || `<div class="muted small">暂无在途课题</div>`}
        </div>
      </section>`;

    const recentList = s.recent_activity || [];
    const todayPrefix = (s.generated_at || "").slice(5, 10); // MM-DD
    const recentActivityHtml = recentList.length
      ? `
      <section class="section-card">
        <div class="section-head">
          <div>
            <h2 class="section-title">⚡ 最近 24h 实验与台账实时战报（近 24h 共 ${k.updated_24h_count || recentList.length} 项更新）</h2>
            <div class="section-meta">直接读取物理实验目录最新产物与四表同步时间戳（含夜间完赛止损与今早刚产出的 JSON / STOP_NOTE，不受未 git commit 影响）</div>
          </div>
          <button type="button" class="btn btn-ghost small" data-jump-recent="1">按更新时间查看全部 →</button>
        </div>
        <div class="activity-grid">
          ${recentList
            .slice(0, 12)
            .map((act) => {
              const shortTime = act.updated_at ? act.updated_at.slice(5) : "—";
              const isFresh = todayPrefix && shortTime.startsWith(todayPrefix);
              const rowCls = act.is_falsified ? "is-stopped" : act.stage_code === "rework" ? "is-rework" : "";
              return `
                <article class="activity-row ${rowCls}" data-open-idea="${esc(act.id)}">
                  <div class="act-head">
                    <div class="act-head-left">
                      <span class="act-time ${isFresh ? "is-fresh" : ""}">${esc(shortTime)}</span>
                      <span class="idea-id">${esc(act.id)}</span>
                      ${renderPaperStar(act, false)}
                      ${stageBadge(act)}
                    </div>
                    ${renderV4GatePills(act, false)}
                  </div>
                  <div class="act-title">${esc(act.title)}</div>
                  <div class="act-desc">${renderInline(act.summary || "")}</div>
                  <div class="act-foot">
                    <span class="mono">${esc(act.exp_dir || "master_idea_ledger.json")}${act.latest_file ? ` · 📄 ${esc(act.latest_file)}` : ""}</span>
                    ${act.exp_dir ? `<button type="button" class="btn btn-ghost small" style="padding:1px 7px;font-size:11px;" data-jump-exp="${esc(act.id)}">资产 →</button>` : ""}
                  </div>
                </article>`;
            })
            .join("")}
        </div>
      </section>`
      : "";

    // Live GPU cluster strip (from local :8765 if online)
    const gpuSvc = (s.services && s.services.gpu_manager) || {};
    const gpuNodes = (gpuSvc.nodes || []).filter((n) => n.id !== "local" && !/youxian/.test(n.id));
    const gpuHtml = gpuNodes.length
      ? `
      <section class="section-card">
        <div class="section-head">
          <div>
            <h2 class="section-title">🖥️ 授权远端 GPU 算力池实时态势 (联动 :8765)</h2>
            <div class="section-meta">除 l40s-1 主队列外，所有空闲可达 GPU 已解禁用于并行分流实验（同实验对比臂锁定同卡严格 FP32）</div>
          </div>
          <a class="btn btn-ghost small" href="http://127.0.0.1:8765" target="_blank" rel="noopener">打开 GPU 管理台 ↗</a>
        </div>
        <div class="gpu-grid">
          ${gpuNodes
            .map((n) => {
              const util = Number(n.util_pct || 0);
              const usedMib = Number(n.used_mib || 0);
              const vramPct = Math.round((usedMib / Math.max(1, n.total_mib || 1)) * 100);
              const isIdle = Boolean(n.is_idle) && util < 10 && usedMib < 500 && !(n.tasks && n.tasks.length);
              const taskTxt = n.tasks && n.tasks.length ? n.tasks.join(", ") : isIdle ? "🟢 空闲可分流" : "⚠️ 未登记忙（他人/未登记进程）";
              return `
                <div class="gpu-node-card ${isIdle ? "is-idle" : ""}">
                  <div class="gpu-head">
                    <span class="mono">${esc(n.id)}</span>
                    <span class="badge ${isIdle ? "badge-teal" : "badge-indigo"}">${isIdle ? "空闲" : `Util ${util}%`}</span>
                  </div>
                  <div class="gpu-sub">
                    <span>${esc(n.gpu_name)}</span>
                    <span class="mono">${Math.round((n.used_mib || 0) / 1024 * 10) / 10}/${Math.round((n.total_mib || 0) / 1024)}G · ${n.temp_c}°C</span>
                  </div>
                  <div class="gpu-bar-track">
                    <div class="gpu-bar-fill ${util > 80 ? "hot" : ""}" style="width:${Math.max(util, vramPct)}%"></div>
                  </div>
                  <div class="gpu-task" title="${esc(taskTxt)}">${esc(taskTxt)}</div>
                </div>`;
            })
            .join("")}
        </div>
      </section>`
      : "";

    const catMatrixHtml = (s.categories || []).length
      ? `
      <section class="section-card">
        <div class="section-head">
          <div>
            <h2 class="section-title">🏷️ 7 大研究方向分布矩阵（点击一键按方向过滤）</h2>
            <div class="section-meta">清晰区分现役深耕蓝海（接触控制 / 记忆 POMDP / 在线 RL / 安全屏障）与已排雷红海</div>
          </div>
          <button type="button" class="btn btn-ghost small" data-open-doc="idea_taxonomy">分类与 Veto 1–9 细则</button>
        </div>
        <div class="cat-matrix-grid">
          ${s.categories
            .map(
              (c) => `
              <button type="button" class="cat-matrix-card" data-jump-cat="${esc(c.id)}">
                <div>
                  <div class="cat-matrix-head">
                    <span class="cat-matrix-name">${esc(c.icon)} ${esc(c.label)}</span>
                    <span class="cat-matrix-count">${c.primary_count} 主 / ${c.all_count} 全</span>
                  </div>
                  <div class="cat-matrix-desc">${esc(c.desc)}</div>
                </div>
                <div class="cat-matrix-foot">
                  <span class="badge ${c.active_primary_count ? "badge-teal" : "badge-muted"}">现役 ${c.active_primary_count}</span>
                  <span class="badge badge-muted">已止损 ${c.falsified_primary_count}</span>
                </div>
              </button>`
            )
            .join("")}
        </div>
      </section>`
      : "";

    const gitRows = (s.git.commits || [])
      .slice(0, 8)
      .map(
        (c) => `
        <div class="commit-row">
          <span class="commit-hash">${esc(c.hash)}</span>
          <span class="mono small muted">${esc(c.date)}</span>
          <span>${esc(c.subject)}</span>
        </div>`
      )
      .join("");

    return `
      ${heroHtml}
      ${kpiHtml}
      ${activeBoardHtml}
      ${recentActivityHtml}
      ${gpuHtml}
      ${catMatrixHtml}
      <section class="section-card" style="margin-bottom:0;">
        <div class="section-head">
          <h2 class="section-title">近期仓库治理与实验提交 (Git Log)</h2>
          <span class="section-meta">分支 <span class="mono">${esc(s.git.branch || "main")}</span> · 最近 8 次提交</span>
        </div>
        <div class="commit-list">${gitRows || `<p class="muted">暂无提交记录</p>`}</div>
      </section>`;
  }

  // -------------------------------------------------------------------------
  // View 2: Unified Master Ledger & v4.0 Gate Matrix (Table + Cards)
  // -------------------------------------------------------------------------
  function renderMasterLedgerView() {
    const all = findAllIdeas();
    const ml = state.snap.master_ledger || {};
    const q = (state.search || "").trim().toLowerCase();

    const matchVenue = (it) => {
      if (state.masterVenue === "all") return true;
      const vs = (it.v4_gates && it.v4_gates.venues) || [];
      if (state.masterVenue === "ICML") return vs.includes("ICML") || vs.includes("Position");
      if (state.masterVenue === "ROBOTICS") return vs.some((v) => ["RSS", "IROS", "CoRL", "ICRA"].includes(v));
      return true;
    };

    const matchSearch = (it) => {
      if (!q) return true;
      return `${it.id} ${it.title} ${it.one_liner || ""} ${it.highlights || ""} ${it.target_venue || ""} ${it.exp_dir || ""}`
        .toLowerCase()
        .includes(q);
    };

    const baseList = all.filter((it) => matchVenue(it) && matchSearch(it));
    const nowSec = Date.now() / 1000;
    const recent24List = [...baseList]
      .filter((x) => (x.updated_ts || 0) >= nowSec - 86400)
      .sort((a, b) => (b.updated_ts || 0) - (a.updated_ts || 0));

    const counts = {
      active: baseList.filter((x) => !x.is_falsified).length,
      recent: recent24List.length,
      all: baseList.length,
      rework: baseList.filter((x) => !x.is_falsified && x.stage_code === "rework").length,
      staged: baseList.filter((x) => !x.is_falsified && x.stage_code === "staged").length,
      stopped: baseList.filter((x) => x.is_falsified).length,
    };

    let filtered = baseList;
    if (state.masterFilter === "active") filtered = baseList.filter((x) => !x.is_falsified);
    else if (state.masterFilter === "recent") filtered = recent24List.length ? recent24List : [...baseList].sort((a, b) => (b.updated_ts || 0) - (a.updated_ts || 0)).slice(0, 25);
    else if (state.masterFilter === "rework") filtered = baseList.filter((x) => !x.is_falsified && x.stage_code === "rework");
    else if (state.masterFilter === "staged") filtered = baseList.filter((x) => !x.is_falsified && x.stage_code === "staged");
    else if (state.masterFilter === "stopped") filtered = baseList.filter((x) => x.is_falsified);

    const activePart = filtered.filter((x) => !x.is_falsified);
    const stoppedPart = filtered.filter((x) => x.is_falsified);

    const toolbarHtml = `
      <div class="toolbar">
        <div class="tab-group">
          <button type="button" class="tab-btn ${state.masterFilter === "active" ? "active" : ""}" data-master-filter="active">🔥 现役与储备 <span class="tab-cnt">${counts.active}</span></button>
          <button type="button" class="tab-btn ${state.masterFilter === "recent" ? "active" : ""}" data-master-filter="recent">🕒 近24h更新 <span class="tab-cnt">${counts.recent}</span></button>
          <button type="button" class="tab-btn ${state.masterFilter === "all" ? "active" : ""}" data-master-filter="all">全部课题 <span class="tab-cnt">${counts.all}</span></button>
          <button type="button" class="tab-btn ${state.masterFilter === "rework" ? "active" : ""}" data-master-filter="rework">🔧 L3 重构 <span class="tab-cnt">${counts.rework}</span></button>
          <button type="button" class="tab-btn ${state.masterFilter === "staged" ? "active" : ""}" data-master-filter="staged">🚀 L1 在途 <span class="tab-cnt">${counts.staged}</span></button>
          <button type="button" class="tab-btn ${state.masterFilter === "stopped" ? "active" : ""}" data-master-filter="stopped">⛔ 已止损归档 <span class="tab-cnt">${counts.stopped}</span></button>
        </div>

        <div class="filter-pills">
          <button type="button" class="pill-btn ${state.masterVenue === "all" ? "active" : ""}" data-master-venue="all">全部顶会</button>
          <button type="button" class="pill-btn ${state.masterVenue === "ICML" ? "active" : ""}" data-master-venue="ICML">ICML 轨</button>
          <button type="button" class="pill-btn ${state.masterVenue === "ROBOTICS" ? "active" : ""}" data-master-venue="ROBOTICS">RSS / IROS 具身轨</button>
          <span style="width:1px;height:16px;background:var(--line2);margin:0 4px;"></span>
          <button type="button" class="pill-btn ${state.masterLayout === "table" ? "active" : ""}" data-master-layout="table">☰ 紧凑表格</button>
          <button type="button" class="pill-btn ${state.masterLayout === "cards" ? "active" : ""}" data-master-layout="cards">⊞ 卡片视图</button>
        </div>
      </div>`;

    const renderTable = (rows) => {
      if (!rows.length) return `<div class="loading-state">当前筛选条件下无匹配条目</div>`;
      return `
        <div class="table-wrap">
          <table class="ledger-table">
            <thead>
              <tr>
                <th style="width:94px;">编号</th>
                <th style="min-width:250px;">课题名称与核心命题</th>
                <th style="width:130px;">方向 / 赛道</th>
                <th style="width:118px;">目标出口</th>
                <th style="width:170px;">v4.0 法医门禁</th>
                <th style="min-width:220px;">状态与实测进展</th>
                <th style="width:110px;">审核 / 操作</th>
              </tr>
            </thead>
            <tbody>
              ${rows
                .map(
                  (it) => `
                <tr class="${it.is_falsified ? "row-falsified" : ""}" data-open-idea="${esc(it.id)}">
                  <td>
                    <span class="idea-id">${esc(it.id)}</span>
                    ${it.updated_at ? `<div class="mono small muted" style="font-size:10px;margin-top:3px;">${esc(it.updated_at.slice(5))}</div>` : ""}
                  </td>
                  <td>
                    <div class="tbl-title">${esc(it.title)}</div>
                    <div class="tbl-sub">${esc(it.one_liner || it.core_thesis || "")}</div>
                  </td>
                  <td>
                    <div style="display:flex;flex-direction:column;gap:4px;align-items:flex-start;">
                      ${it.primary_category ? `<span class="badge badge-muted">${esc(it.primary_category.icon)} ${esc(it.primary_category.short || it.primary_category.label)}</span>` : poolBadge(it.pool)}
                      ${it.exp_dir ? `<span class="mono small muted" style="font-size:10.5px;">${esc(it.exp_dir.split("/")[1] || it.exp_dir)}</span>` : ""}
                    </div>
                  </td>
                  <td><div style="display:flex;gap:4px;flex-wrap:wrap;">${renderVenueTags(it)}</div></td>
                  <td>${renderV4GatePills(it, false)}</td>
                  <td>
                    <div style="margin-bottom:3px;">${stageBadge(it)}</div>
                    <div class="tbl-sub">${esc(it.highlights || it.status_label || "")}</div>
                  </td>
                  <td>
                    <div style="display:flex;flex-direction:column;gap:5px;align-items:flex-start;">
                      ${decisionBadge(it.review.decision)}
                      ${it.exp_dir ? `<button type="button" class="btn btn-ghost small" data-jump-exp="${esc(it.id)}">资产 →</button>` : ""}
                    </div>
                  </td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>`;
    };

    const renderBodyList = (rows) =>
      state.masterLayout === "table"
        ? `<section class="section-card" style="padding:0;overflow:hidden;">${renderTable(rows)}</section>`
        : `<div class="idea-grid">${rows.map(renderUnifiedIdeaCard).join("")}</div>`;

    let mainContent = "";
    if (state.masterFilter === "stopped") {
      mainContent = renderBodyList(stoppedPart);
    } else if (state.masterFilter === "all" && stoppedPart.length) {
      mainContent = `
        ${renderBodyList(activePart)}
        <details class="archive-fold">
          <summary>
            <span>⛔ 已止损 / 红队撤稿 / 0-GPU 预审清退归档区（共 ${stoppedPart.length} 项 · 点击展开查阅）</span>
            <span class="mono small muted">默认折叠保持版面清爽</span>
          </summary>
          <div class="archive-fold-body">
            ${renderBodyList(stoppedPart)}
          </div>
        </details>`;
    } else {
      mainContent = renderBodyList(filtered);
    }

    // Historical audit snapshot vault (collapsible, non-intrusive)
    const snapVault = state.snap.audit_snapshot_vault || [];
    const vaultFold = snapVault.length
      ? `
      <details class="archive-fold" style="margin-top:14px;">
        <summary>
          <span>🔒 2026-12-13 红队审计前历史快照字节冻结校验 (${snapVault.length} 份 PDF · 仅存档防篡改，非封版)</span>
          <span class="badge badge-teal">SHA-256 校验 ${snapVault.every((v) => v.sha256_match) ? "全部一致" : "部分变更"}</span>
        </summary>
        <div class="archive-fold-body">
          <div class="table-wrap">
            <table class="asset-table">
              <thead><tr><th>编号</th><th>历史快照标题</th><th>PDF 路径</th><th>SHA-256 指纹校验</th><th>查看</th></tr></thead>
              <tbody>
                ${snapVault
                  .map(
                    (v) => `
                  <tr>
                    <td><span class="idea-id">${esc(v.id)}</span></td>
                    <td>${esc(v.title || "")}</td>
                    <td class="mono small muted">${esc(v.pdf_path || "")}</td>
                    <td class="mono small">${esc((v.actual_sha256 || v.sha256 || "").slice(0, 16))}… ${v.sha256_match ? `<span class="badge badge-teal">一致</span>` : `<span class="badge badge-gold">重构中/已更新</span>`}</td>
                    <td>${v.exists ? `<a class="btn btn-ghost small" href="/api/file?path=${encodeURIComponent(v.pdf_path)}" target="_blank" rel="noopener">PDF ↗</a>` : "—"}</td>
                  </tr>`
                  )
                  .join("")}
              </tbody>
            </table>
          </div>
        </div>
      </details>`
      : "";

    return `
      <section class="section-card" style="padding:14px 18px;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
          <div>
            <strong class="serif" style="font-size:15.5px;">唯一事实源：<code>docs/ideas/master_idea_ledger.json</code>（最后同步：${esc(ml.updated_at || state.snap.generated_at)}）</strong>
            <div class="small muted" style="margin-top:2px;">点击任意行或卡片即可滑出右侧审核抽屉，查看完整实验报告、查重日志并保存人工批注。</div>
          </div>
          <div style="display:flex;gap:8px;">
            <button type="button" class="btn btn-ghost small" data-open-doc="triage_0gpu">0-GPU 清盘报告</button>
            <button type="button" class="btn btn-ghost small" data-open-doc="master_idea_ledger">原始 Markdown 台账</button>
          </div>
        </div>
      </section>
      ${toolbarHtml}
      ${mainContent}
      ${vaultFold}`;
  }

  // -------------------------------------------------------------------------
  // Unified Clean Idea Card (used in Idea Pool & Card Layout)
  // -------------------------------------------------------------------------
  function renderUnifiedIdeaCard(item) {
    const prioBadge = item.review.priority ? `<span class="badge badge-rust">${esc(item.review.priority)}</span>` : "";
    const stageCls = `stage-${item.stage_code || "reserve"}`;
    const summaryText = item.one_liner || item.essence || item.tradeoff_axis || item.pain_source || "";
    const metricText = item.highlights || item.status_label || "";

    return `
      <article class="idea-card ${stageCls} decision-${item.review.decision} ${item.is_falsified ? "is-falsified" : ""}" data-open-idea="${esc(item.id)}">
        <div class="idea-top">
          <div class="idea-id-row">
            <span class="idea-id">${esc(item.id)}</span>
            ${renderPaperStar(item, true)}
            ${poolBadge(item.pool)}
            ${renderVenueTags(item)}
            ${prioBadge}
          </div>
          ${stageBadge(item)}
        </div>

        ${renderCategoryChips(item, { showKeywords: true })}
        <h3 class="idea-title">${esc(item.title)}</h3>

        ${renderV4GatePills(item, false)}

        ${summaryText ? `<div class="tldr-box clamp-3">${renderInline(summaryText)}</div>` : ""}

        ${
          item.is_falsified
            ? renderMisjudgmentBox(item)
            : metricText
            ? `<div class="idea-desc clamp-3"><strong>进展 / 指标：</strong>${renderInline(metricText)}</div>`
            : ""
        }

        ${renderPaperChips(item.papers)}

        ${
          item.review.comment
            ? `<div class="review-comment-preview"><strong>批注：</strong>${esc(item.review.comment)}</div>`
            : ""
        }

        <div class="idea-footer">
          <span>${decisionBadge(item.review.decision)}${item.updated_at ? `<span class="mono small muted" style="margin-left:7px;">🕒 ${esc(item.updated_at.slice(5))}</span>` : ""}</span>
          <div style="display:flex;gap:6px;">
            ${item.exp_dir ? `<button type="button" class="btn btn-ghost small" data-jump-exp="${esc(item.id)}">实验资产</button>` : ""}
            <button type="button" class="btn btn-teal small" data-open-idea="${esc(item.id)}">详情 / 审核</button>
          </div>
        </div>
      </article>`;
  }

  // -------------------------------------------------------------------------
  // View 3: Idea Pool & Review Workbench
  // -------------------------------------------------------------------------
  function renderIdeasView() {
    const s = state.snap;
    const all = findAllIdeas();
    const q = state.search.trim().toLowerCase();
    const falsItems = (s.falsification && s.falsification.items) || [];

    const activePool = all.filter((x) => !x.is_falsified);
    const nowSec = Date.now() / 1000;
    const recentPool = [...all]
      .filter((x) => (x.updated_ts || 0) >= nowSec - 86400)
      .sort((a, b) => (b.updated_ts || 0) - (a.updated_ts || 0));
    const nvPool = all.filter((x) => x.pool === "nv_pipeline");
    const wave2Pool = all.filter((x) => x.pool === "wave2_main");
    const benchRuaPool = all.filter((x) => x.pool === "bench_rua");
    const legacyPool = all.filter((x) => ["vla_track", "validation", "reference", "contrarian"].includes(x.pool));

    const tabs = [
      ["active", `🔥 现役与在途 (${activePool.length})`],
      ["recent", `🕒 近24h动态 (${recentPool.length})`],
      ["all", `全部 (${all.length})`],
      ["nv", `🚀 NV 去VLA永动线 (${nvPool.length})`],
      ["wave2", `⚡ Wave2 & 机理 (${wave2Pool.length})`],
      ["bench_rua", `🛡️ 评测与系统 (${benchRuaPool.length})`],
      ["legacy", `📚 早期归档池 (${legacyPool.length})`],
      ["falsified", `⛔ 证伪铁律库 (${falsItems.length})`],
    ];

    const decFilters = [
      ["all", "全部结论"],
      ["pending", "待审核"],
      ["approved", "✓ 已批准"],
      ["revision", "↻ 需修改"],
      ["hold", "⏸ 暂缓"],
      ["rejected", "✕ 否决"],
    ];

    const toolbar = `
      <div class="toolbar">
        <div class="tab-group">
          ${tabs
            .map(([k, lbl]) => `<button class="tab-btn ${state.ideaTab === k ? "active" : ""}" data-idea-tab="${k}">${lbl}</button>`)
            .join("")}
        </div>
        ${
          state.ideaTab !== "falsified"
            ? `<div class="filter-pills">
                ${decFilters
                  .map(([k, lbl]) => `<button class="pill-btn ${state.decisionFilter === k ? "active" : ""}" data-dec-filter="${k}">${lbl}</button>`)
                  .join("")}
               </div>`
            : ""
        }
      </div>`;

    if (state.ideaTab === "falsified") {
      const checklist = (s.falsification && s.falsification.checklist) || [];
      return `
        ${toolbar}
        <section class="section-card">
          <div class="section-head">
            <div>
              <h2 class="section-title">⛔ 证伪与误判核心复盘库 (共 ${falsItems.length} 条 · 最新置顶)</h2>
              <div class="section-meta">来源：docs/FALSIFICATION_LESSONS.md · 所有新立项课题的前置排雷死胡同字典</div>
            </div>
            <button class="btn btn-primary small" data-open-doc="falsification_lessons">阅读完整复盘 Markdown</button>
          </div>
          ${
            checklist.length
              ? `<div class="checklist-card">
                  <strong>🛡️ 立项与 Pilot 前置防误判硬检清单</strong>
                  <ol>${checklist.map((c) => `<li>${renderInline(c)}</li>`).join("")}</ol>
                 </div>`
              : ""
          }
          <div class="idea-grid">
            ${falsItems
              .filter((f) => !q || `${f.id} ${f.title} ${f.misjudgment_core} ${f.prevention_rule}`.toLowerCase().includes(q))
              .map(
                (f) => `
                <article class="idea-card is-falsified" style="cursor:default;">
                  <div class="falsified-banner">
                    <span>${esc(f.id)} · ${esc(f.level)}</span>
                    ${f.linked_id ? `<button type="button" class="pill-btn" style="padding:2px 8px;font-size:11px;" data-open-idea="${esc(f.linked_id)}">查看 ${esc(f.linked_id)} →</button>` : ""}
                  </div>
                  <h3 class="idea-title">${esc(f.title)}</h3>
                  <div class="idea-desc clamp-3"><strong>实测铁证：</strong>${renderInline(f.evidence)}</div>
                  <div class="misjudgment-box">
                    <div><strong>误判根源：</strong>${renderInline(f.misjudgment_core)}</div>
                    <div><strong>防重犯铁律：</strong>${renderInline(f.prevention_rule)}</div>
                  </div>
                </article>`
              )
              .join("")}
          </div>
        </section>`;
    }

    let poolList = all;
    if (state.ideaTab === "active") poolList = activePool;
    else if (state.ideaTab === "recent") poolList = recentPool;
    else if (state.ideaTab === "nv") poolList = nvPool;
    else if (state.ideaTab === "wave2") poolList = wave2Pool;
    else if (state.ideaTab === "bench_rua") poolList = benchRuaPool;
    else if (state.ideaTab === "legacy") poolList = legacyPool;

    const cats = s.categories || [];
    const catCountInPool = (cid) =>
      poolList.filter((item) =>
        state.categoryMatchMode === "primary"
          ? item.primary_category_id === cid
          : (item.category_ids || []).includes(cid)
      ).length;

    const catFilterBar = cats.length
      ? `
      <div class="cat-filter-bar">
        <div class="cat-filter-head">
          <div class="cat-filter-title">
            <span>🏷️ 7 大研究方向过滤</span>
          </div>
          <div class="cat-mode-toggle">
            <button type="button" class="cat-mode-btn ${state.categoryMatchMode === "all" ? "active" : ""}" data-cat-mode="all">含跨界副标签</button>
            <button type="button" class="cat-mode-btn ${state.categoryMatchMode === "primary" ? "active" : ""}" data-cat-mode="primary">仅主方向</button>
          </div>
        </div>
        <div class="cat-pills-row">
          <button type="button" class="cat-pill ${state.categoryFilter === "all" ? "active" : ""}" data-cat-filter="all">
            全部方向 <span class="cat-cnt">(${poolList.length})</span>
          </button>
          ${cats
            .map((c) => {
              const cnt = catCountInPool(c.id);
              return `
                <button type="button" class="cat-pill ${state.categoryFilter === c.id ? "active" : ""}" data-cat-filter="${esc(c.id)}" title="${esc(c.desc)}">
                  <span>${esc(c.icon)} ${esc(c.label)}</span>
                  <span class="cat-cnt">(${cnt})</span>
                </button>`;
            })
            .join("")}
        </div>
      </div>`
      : "";

    const filtered = poolList.filter((item) => {
      if (state.categoryFilter !== "all") {
        const hit =
          state.categoryMatchMode === "primary"
            ? item.primary_category_id === state.categoryFilter
            : (item.category_ids || []).includes(state.categoryFilter);
        if (!hit) return false;
      }
      if (state.decisionFilter !== "all" && item.review.decision !== state.decisionFilter) {
        return false;
      }
      if (!q) return true;
      const hay = [
        item.id, item.title, item.one_liner, item.highlights, item.target_venue, item.exp_dir,
        item.essence, item.pain_source, item.tradeoff_axis, item.review.comment,
        ...(item.keywords || []),
        ...(item.papers || []).map((p) => `${p.arxiv_id} ${p.title}`),
      ].join(" ").toLowerCase();
      return hay.includes(q);
    });

    const activeFiltered = filtered.filter((x) => !x.is_falsified);
    const falsifiedFiltered = filtered.filter((x) => x.is_falsified);

    if (!filtered.length) {
      return `${toolbar}${catFilterBar}<div class="section-card loading-state">当前筛选条件下暂无匹配的课题。</div>`;
    }

    if (state.ideaTab === "recent") {
      return `${toolbar}${catFilterBar}<div class="idea-grid">${filtered.map(renderUnifiedIdeaCard).join("")}</div>`;
    }

    const activeHtml = activeFiltered.length
      ? `<div class="idea-grid">${activeFiltered.map(renderUnifiedIdeaCard).join("")}</div>`
      : "";

    const stoppedHtml = falsifiedFiltered.length
      ? activeFiltered.length > 0 && !q
        ? `<details class="archive-fold">
             <summary>
               <span>⛔ 已止损 / 撤稿历史项（共 ${falsifiedFiltered.length} 项 · 点击展开）</span>
               <span class="mono small muted">自动折叠归档</span>
             </summary>
             <div class="archive-fold-body">
               <div class="idea-grid">${falsifiedFiltered.map(renderUnifiedIdeaCard).join("")}</div>
             </div>
           </details>`
        : `<div class="idea-grid" style="margin-top:${activeFiltered.length ? "14px" : "0"};">${falsifiedFiltered.map(renderUnifiedIdeaCard).join("")}</div>`
      : "";

    return `${toolbar}${catFilterBar}${activeHtml}${stoppedHtml}`;
  }

  // -------------------------------------------------------------------------
  // View 4: Experiments, Reports & Forensic Assets
  // -------------------------------------------------------------------------
  function renderExperimentsView() {
    const s = state.snap;
    const allWithDir = findAllIdeas().filter((x) => x.exp_dir || (x.reports && x.reports.length) || (x.assets && x.assets.length));
    const activeExps = allWithDir.filter((x) => !x.is_falsified);
    const stoppedExps = allWithDir.filter((x) => x.is_falsified);
    const transitItems = s.transit_reports || [];

    if (!state.expSelectedKey) {
      const first = activeExps[0] || stoppedExps[0];
      if (first) {
        state.expSelectedKey = first.id;
        state.expInnerTab = (first.reports && first.reports.length) ? "report" : ((first.figures || []).length ? "charts" : "assets");
      } else if (transitItems[0]) {
        state.expSelectedKey = `TRANSIT:${transitItems[0].name}`;
      }
    }

    const nowExpSec = Date.now() / 1000;
    const recentStoppedExps = stoppedExps.filter((x) => (x.updated_ts || 0) >= nowExpSec - 86400);
    const olderStoppedExps = stoppedExps.filter((x) => (x.updated_ts || 0) < nowExpSec - 86400);

    const renderSideItem = (it) => `
      <button class="side-item ${state.expSelectedKey === it.id ? "active" : ""}" data-select-exp="${esc(it.id)}">
        <div class="side-item-head">
          <span class="idea-id">${esc(it.id)}</span>
          ${stageBadge(it)}
        </div>
        <div class="side-item-title">${esc(it.title)}</div>
        <div class="side-item-sub">${it.updated_at ? `🕒 ${esc(it.updated_at.slice(5))} · ` : ""}${(it.reports || []).length} 报告 · ${it.json_count || 0} JSON</div>
      </button>`;

    const sideHtml = `
      <div class="side-list">
        <div class="side-group-title">🔥 现役活跃实验 (${activeExps.length})</div>
        ${activeExps.map(renderSideItem).join("") || `<div class="small muted" style="padding:6px 8px;">暂无活跃实验目录</div>`}

        ${
          recentStoppedExps.length
            ? `<div class="side-group-title" style="margin-top:8px;">🕒 近24h完赛止损实验 (${recentStoppedExps.length})</div>
               ${recentStoppedExps.map(renderSideItem).join("")}`
            : ""
        }

        ${
          transitItems.length
            ? `<div class="side-group-title" style="margin-top:8px;">📊 Report-Transit 监控页 (${transitItems.length})</div>
               ${transitItems
                 .map(
                   (tr) => `
                   <button class="side-item ${state.expSelectedKey === `TRANSIT:${tr.name}` ? "active" : ""}" data-select-exp="TRANSIT:${esc(tr.name)}">
                     <div class="side-item-head">
                       <span class="badge badge-indigo">HTML</span>
                       <span class="mono small muted">${tr.size_kb} KB</span>
                     </div>
                     <div class="side-item-title mono" style="font-size:12px;">${esc(tr.name)}</div>
                     <div class="side-item-sub">${esc(tr.updated_at)}</div>
                   </button>`
                 )
                 .join("")}`
            : ""
        }

        ${
          olderStoppedExps.length
            ? `<details style="margin-top:10px;">
                 <summary class="side-group-title" style="cursor:pointer;">⛔ 更早历史止损归档 (${olderStoppedExps.length}) ▾</summary>
                 <div style="display:flex;flex-direction:column;gap:4px;margin-top:4px;">
                   ${olderStoppedExps.map(renderSideItem).join("")}
                 </div>
               </details>`
            : ""
        }
      </div>`;

    let detailHtml = `<div class="section-card loading-state">请从左侧选择一个实验课题</div>`;

    if (state.expSelectedKey && state.expSelectedKey.startsWith("TRANSIT:")) {
      const fname = state.expSelectedKey.slice("TRANSIT:".length);
      const url = `/api/transit?name=${encodeURIComponent(fname)}`;
      detailHtml = `
        <div class="section-card">
          <div class="section-head">
            <div>
              <h2 class="section-title mono">${esc(fname)}</h2>
              <div class="section-meta">本地 Report-Transit HTML 可视化战报</div>
            </div>
            <a class="btn btn-primary small" href="${url}" target="_blank" rel="noopener">↗ 新窗口全屏打开</a>
          </div>
          <iframe class="transit-frame" src="${url}" title="${esc(fname)}"></iframe>
        </div>`;
    } else if (state.expSelectedKey) {
      const item = findIdeaById(state.expSelectedKey);
      if (item) {
        const chartsCount = (item.charts || []).length + (item.figures || []).length;
        const repsCount = (item.reports || []).length;
        const assetsCount = (item.assets || []).length;
        const innerTabs = [
          ["report", `📄 报告与文档 (${repsCount})`],
          ["assets", `🗂️ 脚本与 JSON 资产 (${assetsCount})`],
          ["charts", `📊 图表与主图 (${chartsCount})`],
          ["review", `✍️ 人工批注`],
        ];

        let tabBody = "";
        if (state.expInnerTab === "charts") {
          const figsHtml = (item.figures || []).length
            ? `<div class="fig-grid">
                ${item.figures
                  .map(
                    (f) => `
                    <div class="fig-card">
                      <div class="fig-img-wrap" data-lightbox-img="/api/file?path=${encodeURIComponent(f.path)}" data-lightbox-title="${esc(f.name)}" data-lightbox-pdf="${f.pdf_path ? `/api/file?path=${encodeURIComponent(f.pdf_path)}` : ""}">
                        <img src="/api/file?path=${encodeURIComponent(f.path)}" alt="${esc(f.name)}" loading="lazy" />
                      </div>
                      <div class="fig-cap">
                        <span class="mono">${esc(f.name)}</span>
                        ${f.pdf_path ? `<a href="/api/file?path=${encodeURIComponent(f.pdf_path)}" target="_blank" rel="noopener">PDF ↗</a>` : ""}
                      </div>
                    </div>`
                  )
                  .join("")}
               </div>`
            : "";
          const barsHtml = (item.charts || []).map(renderChart).join("");
          tabBody = figsHtml || barsHtml || `<div class="loading-state">该目录暂无 PNG/SVG 图表，请切换至「报告与文档」或「脚本与 JSON 资产」查阅。</div>`;
        } else if (state.expInnerTab === "report") {
          const reps = item.reports || [];
          const idx = Math.min(state.expReportIdx, Math.max(0, reps.length - 1));
          const cur = reps[idx];
          const switcher =
            reps.length > 1
              ? `<div class="filter-pills" style="margin-bottom:12px;">
                  ${reps.map((r, i) => `<button class="pill-btn ${i === idx ? "active" : ""}" data-exp-rep-idx="${i}">${esc(r.label)}</button>`).join("")}
                 </div>`
              : "";
          tabBody = cur
            ? `${switcher}
               <div class="small muted" style="margin-bottom:10px;">路径：<span class="mono">${esc(cur.path)}</span> · 更新于 ${esc(cur.updated_at || "—")}</div>
               <div class="md-body">${renderMarkdown(cur.content, cur.path)}</div>`
            : item.raw_md
            ? `<div class="md-body">${renderMarkdown(item.raw_md, item.exp_dir || "")}</div>`
            : `<div class="loading-state">暂无 Markdown 报告（实验可能刚建账排队，可在「脚本与 JSON 资产」查看查重日志与运行脚本）。</div>`;
        } else if (state.expInnerTab === "assets") {
          const rows = (item.assets || [])
            .map(
              (a) => `
              <tr>
                <td class="mono">${esc(a.name)}</td>
                <td class="mono small muted">${esc(a.path)}</td>
                <td class="mono">${a.size_kb} KB</td>
                <td class="mono small muted">${esc(a.updated_at)}</td>
                <td>
                  ${
                    a.ext === ".json"
                      ? `<button class="btn btn-ghost small" data-preview-json="${esc(a.path)}">JSON 预览</button>`
                      : `<button class="btn btn-ghost small" data-open-file="${esc(a.path)}">打开查看</button>`
                  }
                </td>
              </tr>`
            )
            .join("");
          tabBody = rows
            ? `<div class="table-wrap">
                 <table class="asset-table">
                   <thead><tr><th>文件名</th><th>仓库相对路径</th><th>大小</th><th>更新时间</th><th>操作</th></tr></thead>
                   <tbody>${rows}</tbody>
                 </table>
               </div>`
            : `<div class="loading-state">该课题尚未生成物理目录资产</div>`;
        } else {
          tabBody = renderInlineReviewForm(item);
        }

        const quickActions = [];
        if (item.v4_gates?.has_novelty_log && item.exp_dir) {
          quickActions.push(`<button class="btn btn-ghost small" data-preview-json="${esc(item.exp_dir + "/novelty_audit_log.json")}">🔍 查重日志 JSON</button>`);
        }
        if (item.v4_gates?.has_manifest && item.exp_dir) {
          quickActions.push(`<button class="btn btn-ghost small" data-preview-json="${esc(item.exp_dir + "/audit_manifest.json")}">⚖️ 数字对账单</button>`);
        }
        if ((item.manuscripts || []).length) {
          quickActions.push(`<a class="btn btn-primary small" href="/api/file?path=${encodeURIComponent(item.manuscripts[0].path)}" target="_blank" rel="noopener">📖 打开手稿 PDF</a>`);
        }

        detailHtml = `
          <div class="section-card">
            <div class="section-head" style="align-items:flex-start;">
              <div style="flex:1;">
                <div class="idea-id-row" style="margin-bottom:6px;">
                  <span class="idea-id">${esc(item.id)}</span>
                  ${stageBadge(item)}
                  ${renderVenueTags(item)}
                  ${decisionBadge(item.review.decision)}
                </div>
                <h2 class="section-title" style="font-size:19px;">${esc(item.title)}</h2>
                <div class="idea-desc" style="margin-top:5px;">${renderInline(item.highlights || item.one_liner || "")}</div>
                <div style="margin-top:8px;">${renderV4GatePills(item, true)}</div>
              </div>
              <div style="display:flex;gap:6px;flex-wrap:wrap;">${quickActions.join("")}</div>
            </div>

            <div class="tab-group" style="margin-bottom:16px;">
              ${innerTabs.map(([k, lbl]) => `<button class="tab-btn ${state.expInnerTab === k ? "active" : ""}" data-exp-tab="${k}">${lbl}</button>`).join("")}
            </div>
            ${tabBody}
          </div>`;
      }
    }

    return `<div class="split-layout">${sideHtml}<div>${detailHtml}</div></div>`;
  }

  // -------------------------------------------------------------------------
  // View 5: Literature Library & Survey Batches
  // -------------------------------------------------------------------------
  function renderPapersView() {
    const s = state.snap;
    const q = state.search.trim().toLowerCase();
    const ledger = s.survey_ledger || { entries: [], batches: [], search_traces: [], stats: {} };
    const st = ledger.stats || {};
    const batches = ledger.batches || [];

    const modeTabs = `
      <div class="toolbar">
        <div class="tab-group">
          <button class="tab-btn ${state.paperMode === "ledger" ? "active" : ""}" data-paper-mode="ledger">📡 全量去重文献台账 (${(ledger.entries || []).length})</button>
          <button class="tab-btn ${state.paperMode === "batches" ? "active" : ""}" data-paper-mode="batches">📚 专项调研批次报告 (${batches.length})</button>
          <button class="tab-btn ${state.paperMode === "cards" ? "active" : ""}" data-paper-mode="cards">📖 本地精读 PDF 库 (${s.papers.length})</button>
        </div>
        ${
          state.paperMode === "ledger"
            ? `<div class="filter-pills">
                ${[
                  ["all", "全部类别"],
                  ["venue_2026", `🏆 顶会中稿 (${st.venue_2026 || 0})`],
                  ["rejected_2026", `💎 OpenReview高分歧/未中 (${st.rejected_2026 || 0})`],
                  ["preprint_2026_h2", `⚡ 最新预印本 (${st.preprint_2026_h2 || 0})`],
                  ["cross_domain_2026", `🌐 跨界源头 (${st.cross_domain_2026 || 0})`],
                ]
                  .map(([k, lbl]) => `<button class="pill-btn ${state.ledgerCat === k ? "active" : ""}" data-ledger-cat="${k}">${lbl}</button>`)
                  .join("")}
               </div>`
            : ""
        }
      </div>`;

    if (state.paperMode === "batches") {
      if (!batches.length) return `${modeTabs}<div class="section-card loading-state">暂无分批次调研报告</div>`;
      const cur = batches.find((b) => b.id === state.batchSelectedId) || batches[0];
      const side = `
        <div class="side-list">
          <div class="side-group-title">分批次调研档案 (${batches.length})</div>
          ${batches
            .map(
              (b) => `
              <button class="side-item ${b.id === cur.id ? "active" : ""}" data-select-batch="${esc(b.id)}">
                <div class="side-item-title">${esc(b.title)}</div>
                <div class="side-item-sub mono">${esc(b.id)}</div>
                <div class="mono small muted">${esc(b.updated_at)} · ${(b.chars / 1000).toFixed(1)}k 字</div>
              </button>`
            )
            .join("")}
        </div>`;
      return `
        ${modeTabs}
        <div class="split-layout">
          ${side}
          <article class="section-card">
            <div class="section-head">
              <div>
                <h2 class="section-title">${esc(cur.title)}</h2>
                <div class="section-meta"><span class="mono">${esc(cur.path)}</span> · 更新于 ${esc(cur.updated_at)}</div>
              </div>
              <a class="btn btn-ghost small" href="/api/file?path=${encodeURIComponent(cur.path)}" target="_blank" rel="noopener">原始 Markdown ↗</a>
            </div>
            <div class="md-body">${renderMarkdown(cur.content, cur.path)}</div>
          </article>
        </div>`;
    }

    if (state.paperMode === "ledger") {
      const catMeta = {
        venue_2026: { label: "顶会录用", badge: "badge-teal" },
        rejected_2026: { label: "OpenReview 遗珠", badge: "badge-rust" },
        preprint_2026_h2: { label: "近期预印本", badge: "badge-gold" },
        cross_domain_2026: { label: "跨界源头", badge: "badge-indigo" },
      };
      const items = (ledger.entries || []).filter((e) => {
        if (state.ledgerCat !== "all" && e.category !== state.ledgerCat) return false;
        if (!q) return true;
        return `${e.id} ${e.title} ${e.venue} ${e.tldr} ${e.gap_or_insight} ${e.batch_source || ""}`.toLowerCase().includes(q);
      });

      const cards = items
        .map((e) => {
          const cm = catMeta[e.category] || { label: e.category || "文献", badge: "badge-muted" };
          const isArxiv = /^\d{4}\.\d{4,5}(v\d+)?$/.test(e.id || "");
          return `
            <article class="idea-card" style="cursor:default;">
              <div class="idea-top">
                <div class="idea-id-row">
                  <span class="badge ${cm.badge}">${cm.label}</span>
                  <span class="idea-id">${esc(e.id)}</span>
                  ${e.batch_source ? `<span class="badge badge-muted mono">${esc(e.batch_source)}</span>` : ""}
                </div>
                <span class="badge badge-gold">${esc(e.venue)}</span>
              </div>
              <h3 class="idea-title" style="font-size:15px;">${esc(e.title)}</h3>
              ${e.tldr ? `<div class="tldr-box clamp-3">${renderInline(e.tldr)}</div>` : ""}
              ${e.gap_or_insight ? `<div class="idea-desc clamp-3"><strong>物理失效 / 切入点：</strong>${renderInline(e.gap_or_insight)}</div>` : ""}
              ${
                isArxiv
                  ? `<div class="idea-footer">
                       <span class="small muted">${e.year || 2026}</span>
                       <a class="btn btn-ghost small" href="https://arxiv.org/abs/${esc(e.id)}" target="_blank" rel="noopener">arXiv 原页 ↗</a>
                     </div>`
                  : ""
              }
            </article>`;
        })
        .join("");

      return `${modeTabs}<div class="idea-grid">${cards || `<div class="section-card loading-state">无匹配文献</div>`}</div>`;
    }

    // Local PDF cards
    const filtered = (s.papers || []).filter((p) => {
      if (!q) return true;
      return `${p.arxiv_id} ${p.title} ${p.title_zh || ""} ${p.tldr || ""} ${p.venue}`.toLowerCase().includes(q);
    });
    const cards = filtered
      .map(
        (p) => `
        <article class="idea-card" data-open-paper="${esc(p.arxiv_id)}">
          <div class="idea-top">
            <div class="idea-id-row">
              <span class="idea-id">arXiv:${esc(p.arxiv_id)}</span>
              <span class="badge badge-gold">${esc(p.venue || p.published)}</span>
            </div>
            ${p.pdf_exists ? `<span class="badge badge-teal">PDF 就绪</span>` : `<span class="badge badge-muted">元数据</span>`}
          </div>
          <h3 class="idea-title">${esc(p.title_zh || p.title)}</h3>
          ${p.title_zh ? `<div class="small muted">${esc(p.title)}</div>` : ""}
          ${p.tldr ? `<div class="tldr-box clamp-3">${renderInline(p.tldr)}</div>` : ""}
          <div class="idea-footer">
            <a class="btn btn-ghost small" href="${esc(p.arxiv_url)}" target="_blank" rel="noopener" data-stop-card="1">arXiv ↗</a>
            ${p.pdf_exists ? `<a class="btn btn-primary small" href="/api/file?path=${encodeURIComponent(p.pdf_path)}" target="_blank" rel="noopener" data-stop-card="1">阅读 PDF</a>` : ""}
          </div>
        </article>`
      )
      .join("");
    return `${modeTabs}<div class="idea-grid">${cards || `<div class="section-card loading-state">无匹配论文</div>`}</div>`;
  }

  // -------------------------------------------------------------------------
  // View 6: v4.0 Governance Docs & Audit Reports
  // -------------------------------------------------------------------------
  function renderDocsView() {
    const docs = state.snap.public_docs || [];
    const cur = docs.find((d) => d.id === state.docSelectedId) || docs[0];
    if (!cur) return `<div class="section-card loading-state">暂无公共规范文档</div>`;

    const side = `
      <div class="side-list">
        <div class="side-group-title">v4.0 核心规范与审计档案 (${docs.length})</div>
        ${docs
          .map(
            (d) => `
            <button class="side-item ${d.id === cur.id ? "active" : ""}" data-select-doc="${esc(d.id)}">
              <div class="side-item-title">${esc(d.title)}</div>
              <div class="side-item-sub">${esc(d.subtitle)}</div>
              <div class="mono small muted">${esc(d.updated_at)} · ${(d.chars / 1000).toFixed(1)}k 字</div>
            </button>`
          )
          .join("")}
      </div>`;

    return `
      <div class="split-layout">
        ${side}
        <article class="section-card">
          <div class="section-head">
            <div>
              <h2 class="section-title">${esc(cur.title)}</h2>
              <div class="section-meta"><span class="mono">${esc(cur.path)}</span> · 更新于 ${esc(cur.updated_at)}</div>
            </div>
            <a class="btn btn-ghost small" href="/api/file?path=${encodeURIComponent(cur.path)}" target="_blank" rel="noopener">原始 Markdown ↗</a>
          </div>
          <div class="md-body">${renderMarkdown(cur.content, cur.path)}</div>
        </article>
      </div>`;
  }

  // -------------------------------------------------------------------------
  // View 7: Reviews & Agent Markdown Command Export
  // -------------------------------------------------------------------------
  function buildReviewExportMarkdown() {
    const all = findAllIdeas();
    const reviewed = all.filter((x) => x.review.decision !== "pending" || x.review.comment);
    if (!reviewed.length) {
      return "# Auto-Research 人工审核指令\n\n（尚未标记任何审核结论或批注，点击任意课题卡片即可添加批注）";
    }
    const lines = [`# Auto-Research 科研审核与推进指令（${state.snap.generated_at}）`, ""];
    for (const dec of ["approved", "revision", "hold", "rejected", "pending"]) {
      const items = reviewed.filter((x) => x.review.decision === dec);
      if (!items.length) continue;
      const meta = DECISION_META[dec];
      lines.push(`## ${meta.icon} ${meta.label} (${items.length})`);
      for (const it of items) {
        const prio = it.review.priority ? `[${it.review.priority}] ` : "";
        lines.push(`- **${it.id}** ${prio}${it.title}`);
        if (it.review.comment) lines.push(`  - 批注要求：${it.review.comment}`);
      }
      lines.push("");
    }
    return lines.join("\n");
  }

  function renderReviewsView() {
    const all = findAllIdeas();
    const reviewed = all.filter((x) => x.review.decision !== "pending" || x.review.comment);
    const pendingActive = all.filter((x) => !x.is_falsified && x.review.decision === "pending" && !x.review.comment);
    const summaryMd = buildReviewExportMarkdown();

    return `
      <div class="grid-2" style="margin-bottom:16px;">
        <section class="section-card" style="margin-bottom:0;">
          <div class="section-head">
            <h2 class="section-title">已审核与已批注课题 (${reviewed.length})</h2>
            <button class="btn btn-teal small" id="btnCopyExportInline">复制审核指令</button>
          </div>
          <div class="active-stack">
            ${
              reviewed.length
                ? reviewed
                    .map(
                      (it) => `
                      <div class="active-row-card" data-open-idea="${esc(it.id)}">
                        <div class="arc-top">
                          <div class="arc-badges">
                            <span class="idea-id">${esc(it.id)}</span>
                            ${decisionBadge(it.review.decision)}
                            ${it.review.priority ? `<span class="badge badge-rust">${esc(it.review.priority)}</span>` : ""}
                          </div>
                          <span class="mono small muted">${esc(it.review.updated_at)}</span>
                        </div>
                        <div class="arc-title">${esc(it.title)}</div>
                        ${it.review.comment ? `<div class="review-comment-preview" style="margin-top:6px;">${esc(it.review.comment)}</div>` : ""}
                      </div>`
                    )
                    .join("")
                : `<div class="loading-state">暂无人工批注记录。</div>`
            }
          </div>
        </section>

        <section class="section-card" style="margin-bottom:0;">
          <div class="section-head">
            <h2 class="section-title">待审核现役课题 (${pendingActive.length})</h2>
            <span class="section-meta">仅列未止损现役项，点击立即批注</span>
          </div>
          <div class="active-stack">
            ${
              pendingActive.length
                ? pendingActive
                    .map(
                      (it) => `
                      <div class="active-row-card" data-open-idea="${esc(it.id)}">
                        <div class="arc-top">
                          <div class="arc-badges">
                            <span class="idea-id">${esc(it.id)}</span>
                            ${stageBadge(it)}
                            ${renderVenueTags(it)}
                          </div>
                          ${renderV4GatePills(it, false)}
                        </div>
                        <div class="arc-title">${esc(it.title)}</div>
                        <div class="arc-desc">${esc(it.highlights || it.one_liner || "")}</div>
                      </div>`
                    )
                    .join("")
                : `<div class="loading-state">全部现役课题均已审核！</div>`
            }
          </div>
        </section>
      </div>

      <section class="section-card" style="margin-bottom:0;">
        <div class="section-head">
          <h2 class="section-title">可一键发给 Agent 的 Markdown 审核指令预览</h2>
          <button class="btn btn-primary small" id="btnCopyExportBottom">复制到剪贴板</button>
        </div>
        <pre style="margin:0;white-space:pre-wrap;background:#1F1E1B;color:#F4EFE6;padding:14px 16px;border-radius:8px;font-family:var(--font-mono);font-size:12.5px;">${esc(summaryMd)}</pre>
      </section>`;
  }

  // -------------------------------------------------------------------------
  // Review Form, Tag Editor & Wide Detail Drawer
  // -------------------------------------------------------------------------
  function renderInlineReviewForm(item) {
    const rv = item.review || { decision: "pending", priority: "", comment: "", updated_at: "" };
    const decBtns = Object.entries(DECISION_META)
      .map(([k, m]) => `<button type="button" class="dec-btn ${rv.decision === k ? `selected-${k}` : ""}" data-form-dec="${k}">${m.icon} ${m.label}</button>`)
      .join("");
    const prioBtns = ["", "P0", "P1", "P2"]
      .map((p) => `<button type="button" class="pill-btn ${rv.priority === p ? "active" : ""}" data-form-prio="${p}">${p || "常规"}</button>`)
      .join("");

    return `
      <div class="review-box" data-review-form="${esc(item.id)}" data-review-type="${esc(item.pool || "idea")}" data-cur-dec="${esc(rv.decision)}" data-cur-prio="${esc(rv.priority)}">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
          <strong class="serif" style="font-size:15px;">人工审核结论与监督批注</strong>
          <span class="mono small muted">${rv.updated_at ? `保存于 ${esc(rv.updated_at)}` : "未批注"}</span>
        </div>
        <div class="review-decisions">${decBtns}</div>
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <span class="small muted">优先级：</span>${prioBtns}
        </div>
        <textarea class="review-textarea" placeholder="输入质疑点、基线补测要求或止损指令（持久化至本地 reviews.db）...">${esc(rv.comment)}</textarea>
        <div class="review-actions">
          <span class="small muted">不污染仓库 Git 文件，可一键导出指令</span>
          <button type="button" class="btn btn-teal" data-save-review="${esc(item.id)}">✓ 保存审核结果</button>
        </div>
      </div>`;
  }

  function renderTagEditor(item) {
    const cats = (state.snap && state.snap.categories) || [];
    if (!cats.length) return "";
    const curPrim = item.primary_category_id || "";
    const curSecs = (item.secondary_categories || []).map((c) => c.id);
    return `
      <details class="tag-editor" data-tag-editor="${esc(item.id)}" data-cur-prim="${esc(curPrim)}" data-cur-secs="${esc(curSecs.join(","))}">
        <summary>🏷️ 调整 7 大研究方向分类标签</summary>
        <div class="tag-editor-body">
          <div>
            <div class="small muted" style="margin-bottom:4px;">主方向（单选）：</div>
            <div class="tag-opt-row">
              ${cats.map((c) => `<button type="button" class="cat-pill ${curPrim === c.id ? "active" : ""}" data-tag-prim="${esc(c.id)}">${esc(c.icon)} ${esc(c.label)}</button>`).join("")}
            </div>
          </div>
          <div>
            <div class="small muted" style="margin-bottom:4px;">跨界副标签（多选）：</div>
            <div class="tag-opt-row">
              ${cats.map((c) => `<button type="button" class="pill-btn ${curSecs.includes(c.id) ? "active" : ""}" data-tag-sec="${esc(c.id)}">${esc(c.icon)} ${esc(c.short || c.label)}</button>`).join("")}
            </div>
          </div>
          <div style="display:flex;justify-content:flex-end;">
            <button type="button" class="btn btn-primary small" data-save-tags="${esc(item.id)}">保存标签</button>
          </div>
        </div>
      </details>`;
  }

  function openDrawer(headHtml, bodyHtml) {
    $("drawerHeadInfo").innerHTML = headHtml;
    $("drawerBody").innerHTML = bodyHtml;
    $("drawerBackdrop").classList.remove("hidden");
    $("detailDrawer").classList.remove("hidden");
    $("detailDrawer").setAttribute("aria-hidden", "false");
  }

  function closeDrawer() {
    $("drawerBackdrop").classList.add("hidden");
    $("detailDrawer").classList.add("hidden");
    $("detailDrawer").setAttribute("aria-hidden", "true");
  }

  async function openIdeaDrawer(ideaId) {
    const item = findIdeaById(ideaId);
    if (!item) return;

    const head = `
      <div class="idea-id-row" style="margin-bottom:6px;">
        <span class="idea-id">${esc(item.id)}</span>
        ${poolBadge(item.pool)}
        ${stageBadge(item)}
        ${renderVenueTags(item)}
        ${decisionBadge(item.review.decision)}
      </div>
      ${renderCategoryChips(item, { showKeywords: true })}
      <div class="serif" style="font-size:18px;font-weight:700;line-height:1.35;">${esc(item.title)}</div>`;

    let body = "";
    if (item.is_falsified) {
      body += renderMisjudgmentBox(item);
    }

    // Quick forensic buttons bar
    const quickBtns = [];
    if (item.exp_dir) {
      quickBtns.push(`<button type="button" class="btn btn-primary small" data-jump-exp="${esc(item.id)}">📊 打开实验报告与资产页 →</button>`);
      if (item.v4_gates?.has_novelty_log) {
        quickBtns.push(`<button type="button" class="btn btn-ghost small" data-preview-json="${esc(item.exp_dir + "/novelty_audit_log.json")}">🔍 查看三路查重 JSON</button>`);
      }
      if (item.v4_gates?.has_manifest) {
        quickBtns.push(`<button type="button" class="btn btn-ghost small" data-preview-json="${esc(item.exp_dir + "/audit_manifest.json")}">⚖️ 查看对账单 JSON</button>`);
      }
    }
    if ((item.manuscripts || []).length) {
      quickBtns.push(`<a class="btn btn-ghost small" href="/api/file?path=${encodeURIComponent(item.manuscripts[0].path)}" target="_blank" rel="noopener">📖 阅读手稿 PDF</a>`);
    }
    if (quickBtns.length) {
      body += `<div style="display:flex;gap:6px;flex-wrap:wrap;">${quickBtns.join("")}</div>`;
    }

    body += renderInlineReviewForm(item);
    body += renderTagEditor(item);

    // Core metadata & SAC audit flags
    const flags = Array.isArray(item.sac_flags) ? item.sac_flags : (item.sac_flags ? [item.sac_flags] : []);
    body += `
      <div class="section-card" style="margin-bottom:0;">
        <h3 class="serif" style="margin:0 0 8px;font-size:15.5px;">核心命题、门禁与实测摘要</h3>
        <div class="idea-kv">
          ${item.target_venue ? `<div class="idea-kv-row"><strong>目标会议定位：</strong>${esc(item.target_venue)}</div>` : ""}
          ${item.exp_dir ? `<div class="idea-kv-row"><strong>物理目录：</strong><span class="mono">${esc(item.exp_dir)}</span></div>` : ""}
          ${item.one_liner || item.core_thesis ? `<div class="idea-kv-row"><strong>核心命题：</strong>${renderInline(item.one_liner || item.core_thesis)}</div>` : ""}
          ${item.highlights ? `<div class="idea-kv-row"><strong>核实进展 / 指标：</strong>${renderInline(item.highlights)}</div>` : ""}
          ${item.minimal_fix ? `<div class="idea-kv-row"><strong>下一步整改 / 要求：</strong>${renderInline(item.minimal_fix)}</div>` : ""}
        </div>
        ${
          flags.length
            ? `<div class="checklist-card" style="margin-top:10px;margin-bottom:0;">
                 <strong>🔍 法医 / SAC 审计要点：</strong>
                 <ul style="margin:5px 0 0;padding-left:18px;">${flags.map((f) => `<li>${esc(f)}</li>`).join("")}</ul>
               </div>`
            : ""
        }
        ${item.scores ? `<div style="margin-top:10px;"><strong>历史 6 维评分 (${item.scores.total}/30)</strong>${renderScoreBars(item.scores)}</div>` : ""}
      </div>`;

    if (item.raw_md) {
      body += `
        <div class="section-card" style="margin-bottom:0;">
          <h3 class="serif" style="margin:0 0 8px;font-size:15.5px;">课题文档 / 脚本摘要预览</h3>
          <div class="md-body">${renderMarkdown(item.raw_md.slice(0, 18000), item.exp_dir || item.source_file || "")}</div>
        </div>`;
    }

    body += `
      <div class="section-card" style="margin-bottom:0;">
        <h3 class="serif" style="margin:0 0 6px;font-size:14.5px;">人工审核历史</h3>
        <div id="drawerReviewLogs" class="small muted">加载中...</div>
      </div>`;

    openDrawer(head, body);

    try {
      const resp = await fetch(`/api/review-logs?item_id=${encodeURIComponent(item.id)}&limit=10`);
      const data = await resp.json();
      const box = $("drawerReviewLogs");
      if (!box) return;
      if (!data.logs || !data.logs.length) {
        box.innerHTML = `<span class="muted">暂无历史审核记录</span>`;
      } else {
        box.innerHTML = data.logs
          .map(
            (lg) => `
            <div style="padding:6px 0;border-bottom:1px dashed var(--line);">
              ${decisionBadge(lg.decision)}
              ${lg.priority ? `<span class="badge badge-rust">${esc(lg.priority)}</span>` : ""}
              <span class="mono small muted" style="margin-left:6px;">${esc(lg.created_at)}</span>
              ${lg.comment ? `<div style="margin-top:3px;color:var(--ink2);">${esc(lg.comment)}</div>` : ""}
            </div>`
          )
          .join("");
      }
    } catch (_) {}
  }

  function openPaperDrawer(arxivId) {
    const p = findPaperById(arxivId);
    if (!p) return;
    const head = `
      <div class="idea-id-row" style="margin-bottom:6px;">
        <span class="idea-id">arXiv:${esc(p.arxiv_id)}</span>
        <span class="badge badge-gold">${esc(p.venue || p.published)}</span>
      </div>
      <div class="serif" style="font-size:17.5px;font-weight:700;line-height:1.35;">${esc(p.title_zh || p.title)}</div>
      ${p.title_zh ? `<div class="small muted" style="margin-top:3px;">${esc(p.title)}</div>` : ""}`;
    const body = `
      <div class="section-card" style="margin-bottom:0;display:flex;flex-direction:column;gap:10px;">
        <div class="small muted">作者：${esc((p.authors || []).join(", "))} · 发布：${esc(p.published)}</div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          ${p.pdf_exists ? `<a class="btn btn-primary small" href="/api/file?path=${encodeURIComponent(p.pdf_path)}" target="_blank" rel="noopener">📖 浏览器直读 PDF</a>` : ""}
          <a class="btn btn-ghost small" href="${esc(p.arxiv_url)}" target="_blank" rel="noopener">↗ arXiv 官方页</a>
        </div>
        ${p.tldr ? `<div class="tldr-box"><strong>一句话核心：</strong>${renderInline(p.tldr)}</div>` : ""}
        ${p.pain_point ? `<div class="idea-desc"><strong>痛点与关联：</strong>${renderInline(p.pain_point)}</div>` : ""}
        <p class="small" style="line-height:1.65;color:var(--ink2);margin:4px 0 0;">${esc(p.abstract || "")}</p>
      </div>`;
    openDrawer(head, body);
  }

  async function openJsonPreviewDrawer(relPath) {
    openDrawer(
      `<div class="mono" style="font-weight:700;">${esc(relPath)}</div><div class="small muted">JSON 结构化摘要预览</div>`,
      `<div class="loading-state">正在读取 JSON...</div>`
    );
    try {
      const resp = await fetch(`/api/json-preview?path=${encodeURIComponent(relPath)}`);
      const data = await resp.json();
      if (!data.ok) throw new Error(data.error || "读取失败");
      $("drawerBody").innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <span class="small muted">大小：${data.size_kb} KB（超长数组已自动折叠）</span>
          <a class="btn btn-ghost small" href="/api/file?path=${encodeURIComponent(relPath)}" target="_blank" rel="noopener">打开完整原始 JSON ↗</a>
        </div>
        <pre style="margin:0;white-space:pre-wrap;background:#1F1E1B;color:#F4EFE6;padding:14px;border-radius:8px;font-family:var(--font-mono);font-size:12px;">${esc(JSON.stringify(data.summary, null, 2))}</pre>`;
    } catch (e) {
      $("drawerBody").innerHTML = `<div class="section-card">读取失败：${esc(e.message)}</div>`;
    }
  }

  async function openFileDrawer(relPath) {
    const ext = relPath.split(".").pop().toLowerCase();
    if (["pdf", "png", "jpg", "jpeg", "svg"].includes(ext)) {
      window.open(`/api/file?path=${encodeURIComponent(relPath)}`, "_blank", "noopener");
      return;
    }
    openDrawer(
      `<div class="mono" style="font-weight:700;">${esc(relPath)}</div><div class="small muted">仓库文件只读预览</div>`,
      `<div class="loading-state">正在加载文件...</div>`
    );
    try {
      const resp = await fetch(`/api/file?path=${encodeURIComponent(relPath)}`);
      if (!resp.ok) throw new Error("文件不存在或不允许读取");
      const text = await resp.text();
      if (ext === "md") {
        $("drawerBody").innerHTML = `<div class="section-card md-body" style="margin-bottom:0;">${renderMarkdown(text, relPath)}</div>`;
      } else {
        $("drawerBody").innerHTML = `<pre style="margin:0;white-space:pre-wrap;background:#1F1E1B;color:#F4EFE6;padding:14px;border-radius:8px;font-family:var(--font-mono);font-size:12px;">${esc(text.slice(0, 60000))}</pre>`;
      }
    } catch (e) {
      $("drawerBody").innerHTML = `<div class="section-card">加载失败：${esc(e.message)}</div>`;
    }
  }

  // -------------------------------------------------------------------------
  // Persistence APIs (Reviews & Tags)
  // -------------------------------------------------------------------------
  async function saveTagsFromEditor(editorEl) {
    const itemId = editorEl.dataset.tagEditor;
    const primary = editorEl.dataset.curPrim || "";
    const secondary = (editorEl.dataset.curSecs || "").split(",").filter(Boolean);
    try {
      const resp = await fetch("/api/tags", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ item_id: itemId, primary, secondary }),
      });
      const data = await resp.json();
      if (!data.ok) throw new Error(data.error || "保存标签失败");
      showToast(`已更新 ${itemId} 的分类标签`);
      await loadSnapshot(false);
      if (!$("detailDrawer").classList.contains("hidden")) openIdeaDrawer(itemId);
    } catch (e) {
      showToast(`保存失败：${e.message}`);
    }
  }

  async function saveReviewFromBox(boxEl) {
    const itemId = boxEl.dataset.reviewForm;
    const itemType = boxEl.dataset.reviewType || "idea";
    const decision = boxEl.dataset.curDec || "pending";
    const priority = boxEl.dataset.curPrio || "";
    const comment = boxEl.querySelector(".review-textarea")?.value || "";
    try {
      const resp = await fetch("/api/review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ item_id: itemId, item_type: itemType, decision, priority, comment }),
      });
      const data = await resp.json();
      if (!data.ok) throw new Error(data.error || "保存失败");
      showToast(`已保存 ${itemId} 审核结论（${DECISION_META[decision].label}）`);
      await loadSnapshot(false);
      if (!$("detailDrawer").classList.contains("hidden")) openIdeaDrawer(itemId);
    } catch (e) {
      showToast(`保存失败：${e.message}`);
    }
  }

  function openLightbox(src, title, pdfUrl) {
    $("lightboxImg").src = src;
    $("lightboxTitle").textContent = title || "图表预览";
    const pdfEl = $("lightboxPdfLink");
    if (pdfUrl) {
      pdfEl.href = pdfUrl;
      pdfEl.style.display = "inline-flex";
    } else {
      pdfEl.style.display = "none";
    }
    $("lightbox").classList.remove("hidden");
  }

  function closeLightbox() {
    $("lightbox").classList.add("hidden");
    $("lightboxImg").src = "";
  }

  // -------------------------------------------------------------------------
  // Main Render & Event Delegation
  // -------------------------------------------------------------------------
  function render() {
    if (!state.snap) return;
    const vm = VIEW_META[state.view] || VIEW_META.overview;
    $("pageHeading").textContent = vm.title;
    $("pageSub").textContent = vm.sub;

    const k = state.snap.kpis;
    if ($("badgeActive")) $("badgeActive").textContent = k.active_total ?? 0;
    if ($("badgeMaster")) $("badgeMaster").textContent = k.total_ideas || k.master_total || 0;
    if ($("badgePending")) $("badgePending").textContent = k.pending_review ?? 0;
    if ($("badgeExp")) $("badgeExp").textContent = k.exp_total || 0;
    if ($("badgePapers")) $("badgePapers").textContent = k.survey_total || k.papers_total || 0;
    if ($("badgeApproved")) $("badgeApproved").textContent = k.approved_review ?? 0;

    $("gitBranch").textContent = state.snap.git.branch || "main";
    $("lastSyncTime").textContent = (state.snap.generated_at || "").slice(11);

    $("dotGpu").classList.toggle("online", !!state.snap.services?.gpu_manager?.online);
    $("dotPr").classList.toggle("online", !!state.snap.services?.pr_tracker?.online);
    $("dotTransit").classList.toggle("online", !!state.snap.services?.report_transit?.online);

    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === state.view);
    });

    const area = $("contentArea");
    if (state.view === "overview") area.innerHTML = `<div class="ir-home-shell" id="ideaOverviewHome"></div>`;
    else if (state.view === "cockpit") area.innerHTML = renderOverview();
    else if (state.view === "master") area.innerHTML = renderMasterLedgerView();
    else if (state.view === "ideas") area.innerHTML = renderIdeasView();
    else if (state.view === "experiments") area.innerHTML = renderExperimentsView();
    else if (state.view === "good_papers") {
      area.innerHTML = `<div id="goodPapersRoot"></div>`;
      window.mountGoodPapers?.(area.querySelector("#goodPapersRoot"), state.search);
      return;
    }
    else if (state.view === "papers") area.innerHTML = renderPapersView();
    else if (state.view === "docs") area.innerHTML = renderDocsView();
    else if (state.view === "reviews") area.innerHTML = renderReviewsView();
    window.mountIdeaReports?.(area, state.view, state.search, state.snap);
  }

  async function loadSnapshot(notify = false) {
    try {
      const resp = await fetch("/api/snapshot");
      const data = await resp.json();
      if (data.ok === false) throw new Error(data.error || "API error");
      state.snap = data;
      render();
      if (notify) showToast("已同步仓库最新数据");
    } catch (e) {
      $("contentArea").innerHTML = `<div class="section-card">加载仓库数据失败：${esc(e.message)}</div>`;
    }
  }

  async function copyReviewExport() {
    const md = buildReviewExportMarkdown();
    try {
      await navigator.clipboard.writeText(md);
      showToast("已复制审核指令到剪贴板");
    } catch (_) {
      state.view = "reviews";
      render();
      showToast("请在此页下方代码块复制审核指令");
    }
  }

  document.addEventListener("click", (ev) => {
    const t = ev.target;

    if (t.closest("[data-jump-recent]")) {
      closeDrawer();
      state.view = "master";
      state.masterFilter = "recent";
      render();
      window.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }

    if (t.closest("[data-jump-falsified]")) {
      closeDrawer();
      state.view = "ideas";
      state.ideaTab = "falsified";
      render();
      window.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }

    const openDocBtn = t.closest("[data-open-doc]");
    if (openDocBtn) {
      ev.stopPropagation();
      closeDrawer();
      state.view = "docs";
      state.docSelectedId = openDocBtn.dataset.openDoc;
      render();
      window.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }

    const jumpCat = t.closest("[data-jump-cat]");
    if (jumpCat) {
      ev.stopPropagation();
      closeDrawer();
      state.view = "ideas";
      state.ideaTab = "all";
      state.categoryFilter = jumpCat.dataset.jumpCat;
      render();
      window.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }

    const tagPrim = t.closest("[data-tag-prim]");
    if (tagPrim) {
      const ed = tagPrim.closest("[data-tag-editor]");
      if (ed) {
        const val = tagPrim.dataset.tagPrim;
        ed.dataset.curPrim = val;
        ed.querySelectorAll("[data-tag-prim]").forEach((b) => b.classList.toggle("active", b.dataset.tagPrim === val));
        const secs = (ed.dataset.curSecs || "").split(",").filter((s) => s && s !== val);
        ed.dataset.curSecs = secs.join(",");
        ed.querySelectorAll("[data-tag-sec]").forEach((b) => b.classList.toggle("active", secs.includes(b.dataset.tagSec)));
      }
      return;
    }

    const tagSec = t.closest("[data-tag-sec]");
    if (tagSec) {
      const ed = tagSec.closest("[data-tag-editor]");
      if (ed) {
        const val = tagSec.dataset.tagSec;
        if (val === ed.dataset.curPrim) return;
        const secs = new Set((ed.dataset.curSecs || "").split(",").filter(Boolean));
        if (secs.has(val)) secs.delete(val);
        else secs.add(val);
        ed.dataset.curSecs = Array.from(secs).join(",");
        ed.querySelectorAll("[data-tag-sec]").forEach((b) => b.classList.toggle("active", secs.has(b.dataset.tagSec)));
      }
      return;
    }

    const saveTagsBtn = t.closest("[data-save-tags]");
    if (saveTagsBtn) {
      const ed = saveTagsBtn.closest("[data-tag-editor]");
      if (ed) saveTagsFromEditor(ed);
      return;
    }

    const jsonBtn = t.closest("[data-preview-json]");
    if (jsonBtn) {
      ev.preventDefault();
      ev.stopPropagation();
      openJsonPreviewDrawer(jsonBtn.dataset.previewJson);
      return;
    }

    const fileBtn = t.closest("[data-open-file]");
    if (fileBtn) {
      ev.preventDefault();
      ev.stopPropagation();
      openFileDrawer(fileBtn.dataset.openFile);
      return;
    }

    const jumpExp = t.closest("[data-jump-exp]");
    if (jumpExp) {
      ev.stopPropagation();
      closeDrawer();
      const targetId = jumpExp.dataset.jumpExp;
      const targetObj = findIdeaById(targetId);
      state.view = "experiments";
      state.expSelectedKey = targetId;
      state.expInnerTab = targetObj && (targetObj.reports || []).length ? "report" : "assets";
      state.expReportIdx = 0;
      render();
      window.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }

    const toggleStarBtn = t.closest("[data-toggle-star]");
    if (toggleStarBtn) {
      ev.stopPropagation();
      const id = toggleStarBtn.dataset.toggleStar;
      const item = findIdeaById(id);
      if (item && isAutoPaperReady(item)) {
        showToast(`${id} 已达即将成文/主力阶段（系统自动标星）`);
        return;
      }
      if (manualStars.has(id)) {
        manualStars.delete(id);
        showToast(`已取消 ${id} 的即将成文星标`);
      } else {
        manualStars.add(id);
        showToast(`已为 ${id} 打上 ★ 即将成文星标`);
      }
      saveManualStars(manualStars);
      render();
      return;
    }

    const starFilterBtn = t.closest("[data-toggle-star-filter]");
    if (starFilterBtn) {
      state.overviewStarOnly = !state.overviewStarOnly;
      render();
      return;
    }

    if (t.closest("[data-stop-card]")) return;

    const paperBtn = t.closest("[data-open-paper]");
    if (paperBtn) {
      ev.stopPropagation();
      openPaperDrawer(paperBtn.dataset.openPaper);
      return;
    }

    const decBtn = t.closest("[data-form-dec]");
    if (decBtn) {
      const box = decBtn.closest("[data-review-form]");
      if (box) {
        const val = decBtn.dataset.formDec;
        box.dataset.curDec = val;
        box.querySelectorAll("[data-form-dec]").forEach((b) => {
          b.className = "dec-btn" + (b.dataset.formDec === val ? ` selected-${val}` : "");
        });
      }
      return;
    }

    const prioBtn = t.closest("[data-form-prio]");
    if (prioBtn) {
      const box = prioBtn.closest("[data-review-form]");
      if (box) {
        const val = prioBtn.dataset.formPrio;
        box.dataset.curPrio = val;
        box.querySelectorAll("[data-form-prio]").forEach((b) => b.classList.toggle("active", b.dataset.formPrio === val));
      }
      return;
    }

    const saveBtn = t.closest("[data-save-review]");
    if (saveBtn) {
      const box = saveBtn.closest("[data-review-form]");
      if (box) saveReviewFromBox(box);
      return;
    }

    const lbBtn = t.closest("[data-lightbox-img]");
    if (lbBtn) {
      openLightbox(lbBtn.dataset.lightboxImg, lbBtn.dataset.lightboxTitle, lbBtn.dataset.lightboxPdf);
      return;
    }

    const navBtn = t.closest("[data-view], [data-nav]");
    if (navBtn) {
      state.view = navBtn.dataset.view || navBtn.dataset.nav;
      $("sidebar").classList.remove("open");
      render();
      window.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }

    const masterF = t.closest("[data-master-filter]");
    if (masterF) {
      state.masterFilter = masterF.dataset.masterFilter;
      render();
      return;
    }
    const masterV = t.closest("[data-master-venue]");
    if (masterV) {
      state.masterVenue = masterV.dataset.masterVenue;
      render();
      return;
    }
    const masterL = t.closest("[data-master-layout]");
    if (masterL) {
      state.masterLayout = masterL.dataset.masterLayout;
      render();
      return;
    }

    const ideaTab = t.closest("[data-idea-tab]");
    if (ideaTab) {
      state.ideaTab = ideaTab.dataset.ideaTab;
      render();
      return;
    }
    const catFilter = t.closest("[data-cat-filter]");
    if (catFilter) {
      state.categoryFilter = catFilter.dataset.catFilter;
      render();
      return;
    }
    const catMode = t.closest("[data-cat-mode]");
    if (catMode) {
      state.categoryMatchMode = catMode.dataset.catMode;
      render();
      return;
    }
    const decFilter = t.closest("[data-dec-filter]");
    if (decFilter) {
      state.decisionFilter = decFilter.dataset.decFilter;
      render();
      return;
    }

    const selExp = t.closest("[data-select-exp]");
    if (selExp) {
      const key = selExp.dataset.selectExp;
      state.expSelectedKey = key;
      state.expReportIdx = 0;
      if (!key.startsWith("TRANSIT:")) {
        const obj = findIdeaById(key);
        if (obj && state.expInnerTab === "charts" && !(obj.figures || []).length && !(obj.charts || []).length) {
          state.expInnerTab = (obj.reports || []).length ? "report" : "assets";
        }
      }
      render();
      return;
    }
    const expTab = t.closest("[data-exp-tab]");
    if (expTab) {
      state.expInnerTab = expTab.dataset.expTab;
      render();
      return;
    }
    const expRepIdx = t.closest("[data-exp-rep-idx]");
    if (expRepIdx) {
      state.expReportIdx = Number(expRepIdx.dataset.expRepIdx);
      render();
      return;
    }

    const paperMode = t.closest("[data-paper-mode]");
    if (paperMode) {
      state.paperMode = paperMode.dataset.paperMode;
      render();
      return;
    }
    const ledgerCat = t.closest("[data-ledger-cat]");
    if (ledgerCat) {
      state.ledgerCat = ledgerCat.dataset.ledgerCat;
      render();
      return;
    }
    const selBatch = t.closest("[data-select-batch]");
    if (selBatch) {
      state.batchSelectedId = selBatch.dataset.selectBatch;
      render();
      return;
    }

    const selDoc = t.closest("[data-select-doc]");
    if (selDoc) {
      state.docSelectedId = selDoc.dataset.selectDoc;
      render();
      return;
    }

    if (t.id === "btnCopyExportInline" || t.id === "btnCopyExportBottom") {
      copyReviewExport();
      return;
    }

    const ideaCard = t.closest("[data-open-idea]");
    if (ideaCard) {
      openIdeaDrawer(ideaCard.dataset.openIdea);
      return;
    }
  });

  $("btnRefresh").addEventListener("click", () => loadSnapshot(true));
  $("btnExportReviews").addEventListener("click", copyReviewExport);
  $("btnCloseDrawer").addEventListener("click", closeDrawer);
  $("drawerBackdrop").addEventListener("click", closeDrawer);
  $("btnCloseLightbox").addEventListener("click", closeLightbox);
  $("lightbox").addEventListener("click", (e) => {
    if (e.target === $("lightbox") || e.target.classList.contains("lightbox-stage")) closeLightbox();
  });
  $("btnToggleMenu").addEventListener("click", () => $("sidebar").classList.toggle("open"));

  $("globalSearch").addEventListener("input", (e) => {
    state.search = e.target.value;
    if (state.view === "cockpit" && state.search.trim()) {
      state.view = "master";
      state.masterFilter = "all";
    }
    render();
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeLightbox();
      closeDrawer();
    } else if (e.key === "/" && !["INPUT", "TEXTAREA"].includes(document.activeElement?.tagName)) {
      e.preventDefault();
      $("globalSearch")?.focus();
    }
  });

  loadSnapshot(false);
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible" && $("detailDrawer").classList.contains("hidden")) {
      loadSnapshot(false);
    }
  });
  setInterval(() => {
    if (document.visibilityState === "visible" && $("detailDrawer").classList.contains("hidden")) {
      loadSnapshot(false);
    }
  }, 30000);
})();
