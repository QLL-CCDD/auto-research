/* Auto-Research Visual Supervision & Idea Review SPA */
(() => {
  "use strict";

  const DECISION_META = {
    pending:  { label: "待审核",   icon: "◌", badge: "badge-indigo" },
    approved: { label: "批准推进", icon: "✓", badge: "badge-teal" },
    revision: { label: "需补充/改", icon: "↻", badge: "badge-gold" },
    hold:     { label: "暂缓观察", icon: "⏸", badge: "badge-muted" },
    rejected: { label: "否决/止损", icon: "✕", badge: "badge-danger" },
  };

  const VIEW_META = {
    overview:    { title: "总览驾驶舱",     sub: "2027 顶会接力路线 · 双问题池门禁与 VLA 五线全景 · Git 实时动态" },
    master:      { title: "35 题统一总台账 · SAC 法医终审", sub: "全 8 条具身调研对话零遗漏汇流 · ICML 2027 最终决选 · SAC 红灯与最小修复清单" },
    ideas:       { title: "Idea 池与审核台", sub: "查看全部 Idea 来源文献、核心痛点、机理切口与 6 维评分，一站式审核批注" },
    experiments: { title: "实验报告与图表", sub: "实时聚合机理实验 (VAL) 与 VLA 实战线报告、300-DPI 论文主图、JSON 指标与监控 HTML" },
    papers:      { title: "论文文献库",     sub: "arXiv 官方 API 校验论文库 · 关联 Idea 反查 · 浏览器直读本地 PDF 原文" },
    docs:        { title: "公共规范与交接", sub: "实战经验手册 (Playbook) · 顶会痛点综述 · 阶段交接文档与五线总控规范" },
    reviews:     { title: "审核汇总与指令", sub: "集中查看所有审核结论与批注，一键导出 Markdown 指令给代理执行" },
  };

  const state = {
    snap: null,
    view: "overview",
    search: "",
    ideaTab: "all",           // all | wild | bench_rua | ref | val | vla | falsified | eliminated
    categoryFilter: "all",    // all | noise_flow | perf_sys | vision | contact_ctrl | eval_safety | memory | rua_agent
    categoryMatchMode: "all", // all (主类+跨界) | primary (仅主类)
    decisionFilter: "all",    // all | pending | approved | revision | hold | rejected
    expSelectedKey: null,     // "VAL-01" | "VLA-02" | "BENCH-01" | "TRANSIT:name.html"
    expInnerTab: "charts",    // charts | report | assets | review
    expReportIdx: 0,
    paperMode: "ledger",      // ledger | cards | survey
    paperVenue: "all",
    ledgerCat: "all",         // all | venue_2026 | rejected_2026 | preprint_2026_h2 | cross_domain_2026
    masterFilter: "all",      // all | green | yellow | pending | red
    docSelectedId: "master_idea_ledger",
    drawerItem: null,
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
    el._timer = setTimeout(() => el.classList.add("hidden"), 2600);
  }

  function decisionBadge(dec) {
    const m = DECISION_META[dec] || DECISION_META.pending;
    return `<span class="badge ${m.badge}">${m.icon} ${m.label}</span>`;
  }

  function stageBadge(item) {
    const code = item.stage_code;
    const lbl = item.status_label || code;
    if (code === "sealed" || code === "scaling" || code === "promoted") {
      return `<span class="badge badge-teal">${esc(lbl)}</span>`;
    }
    if (code === "pilot" || code === "high_potential" || code === "running") {
      return `<span class="badge badge-rust">${esc(lbl)}</span>`;
    }
    if (code === "stopped") {
      return `<span class="badge badge-muted">${esc(lbl)}</span>`;
    }
    return `<span class="badge badge-gold">${esc(lbl)}</span>`;
  }

  function poolBadge(pool) {
    if (pool === "validation") return `<span class="badge badge-teal">验证池</span>`;
    if (pool === "vla_track") return `<span class="badge badge-rust">VLA 实战线</span>`;
    if (pool === "contrarian") return `<span class="badge badge-gold">🗡️ 剑走偏锋</span>`;
    if (pool === "bench_rua") return `<span class="badge badge-indigo">🆕 新立项/RUA</span>`;
    return `<span class="badge badge-muted">参考问题池</span>`;
  }

  function renderCategoryChips(item, opts = {}) {
    const prim = item.primary_category;
    const secs = item.secondary_categories || [];
    const kws = opts.showKeywords ? (item.keywords || []) : [];
    if (!prim && !secs.length) return "";
    const parts = [];
    if (prim) {
      parts.push(
        `<button type="button" class="cat-chip tone-${esc(prim.tone || "indigo")}" data-jump-cat="${esc(prim.id)}" data-stop-card="1" title="主方向：${esc(prim.label)}（点击按此大类筛选）">${esc(prim.icon)} ${esc(prim.label)}</button>`
      );
    }
    if (!opts.primaryOnly) {
      for (const sc of secs) {
        parts.push(
          `<button type="button" class="cat-chip secondary tone-${esc(sc.tone || "slate")}" data-jump-cat="${esc(sc.id)}" data-stop-card="1" title="跨界副标签：${esc(sc.label)}（点击按此大类筛选）">+ ${esc(sc.short || sc.label)}</button>`
        );
      }
    }
    for (const kw of kws.slice(0, 3)) {
      parts.push(`<span class="kw-chip">#${esc(kw)}</span>`);
    }
    return `<div class="cat-tags-row">${parts.join("")}</div>`;
  }

  function findAllIdeas() {
    if (!state.snap) return [];
    const merged = [
      ...state.snap.validation_pool,
      ...state.snap.vla_tracks,
      ...(state.snap.contrarian_pool || []),
      ...(state.snap.bench_rua_pool || []),
      ...state.snap.reference_pool,
    ];
    // Always push falsified / rejected items to the bottom
    return [
      ...merged.filter((x) => !x.is_falsified),
      ...merged.filter((x) => x.is_falsified),
    ];
  }

  function renderFalsifiedBanner(item) {
    if (!item.is_falsified) return "";
    const tag =
      item.falsified_source === "review"
        ? "✕ 审核否决 / 已证伪（已自动置底）"
        : "⛔ 已证伪 / 科学止损（已自动置底）";
    const hasDoc = item.falsification_lessons && item.falsification_lessons.length > 0;
    return `
      <div class="falsified-banner">
        <span>${tag}</span>
        ${
          hasDoc
            ? `<button type="button" class="pill-btn" style="padding:2px 8px;font-size:11px;border-color:#DFACAC;color:#931F1F;" data-open-doc="falsification_lessons" data-stop-card="1">已沉淀误判档案 ↗</button>`
            : `<span class="small" style="font-weight:500;">待沉淀误判核心</span>`
        }
      </div>`;
  }

  function renderMisjudgmentBox(item) {
    const lessons = item.falsification_lessons || [];
    if (!lessons.length) {
      if (item.is_falsified && item.review?.comment) {
        return `
          <div class="misjudgment-box">
            <div><strong>⚠️ 止损 / 误判说明：</strong>${esc(item.review.comment)}</div>
          </div>`;
      }
      return "";
    }
    const primary = lessons[0];
    return `
      <div class="misjudgment-box">
        <div><strong>⚠️ 误判核心（${esc(primary.id)}）：</strong>${renderInline(primary.misjudgment_core)}</div>
        <div><strong>🛡️ 防重犯铁律：</strong>${renderInline(primary.prevention_rule)}</div>
      </div>`;
  }

  function findIdeaById(id) {
    return findAllIdeas().find((x) => x.id === id) || null;
  }

  function findPaperById(arxivId) {
    if (!state.snap) return null;
    return state.snap.papers.find((p) => p.arxiv_id === arxivId) || null;
  }

  // -------------------------------------------------------------------------
  // Markdown Renderer (supports tables, code blocks, math spans, headings)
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
      .replace(/\\theta/g, "θ")
      .replace(/\\gamma/g, "γ")
      .replace(/\\lambda/g, "λ")
      .replace(/\\phi/g, "φ")
      .replace(/\\times/g, "×")
      .replace(/\\cdot/g, "·")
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
      .replace(/\\\|/g, "‖")
      .replace(/\\big/g, "")
      .replace(/\\Big/g, "");
  }

  function renderInline(text, baseDir = "") {
    let s = esc(text);
    // Code spans first (protect from further formatting)
    const codeSlots = [];
    s = s.replace(/`([^`]+)`/g, (_, inner) => {
      codeSlots.push(`<code>${inner}</code>`);
      return `@@CODE${codeSlots.length - 1}@@`;
    });
    // Inline math $...$
    const mathSlots = [];
    s = s.replace(/\$([^$\n]+)\$/g, (_, inner) => {
      mathSlots.push(`<span class="math-inline">${prettifyLatex(inner)}</span>`);
      return `@@MATH${mathSlots.length - 1}@@`;
    });
    // Links [text](url)
    s = s.replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, url) => {
      const cleanUrl = url.replace(/&amp;/g, "&");
      if (/^https?:\/\//i.test(cleanUrl)) {
        return `<a href="${cleanUrl}" target="_blank" rel="noopener">${label}</a>`;
      }
      if (/^file:\/\//i.test(cleanUrl)) {
        const mRepo = cleanUrl.match(/auto-research\/(.+)$/i);
        if (mRepo) {
          return `<a href="#" data-open-file="${esc(mRepo[1])}">${label}</a>`;
        }
        return `<span class="mono small">${label}</span>`;
      }
      // Relative repo file link
      const resolved = resolveRelPath(baseDir, cleanUrl);
      if (resolved.endsWith(".json")) {
        return `<a href="#" data-preview-json="${esc(resolved)}">${label}</a>`;
      }
      return `<a href="#" data-open-file="${esc(resolved)}">${label}</a>`;
    });
    // Bold, italic, strikethrough, <br>
    s = s.replace(/&lt;br\s*\/?&gt;/gi, "<br>");
    s = s.replace(/~~([^~]+)~~/g, "<del>$1</del>");
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");

    s = s.replace(/@@MATH(\d+)@@/g, (_, i) => mathSlots[Number(i)]);
    s = s.replace(/@@CODE(\d+)@@/g, (_, i) => codeSlots[Number(i)]);
    return s;
  }

  function resolveRelPath(baseDir, rel) {
    if (!baseDir || rel.startsWith("docs/") || rel.startsWith("ideas/") || rel.startsWith("experiments/") || rel.startsWith("papers/")) {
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

  function renderMarkdown(md, sourcePath = "") {
    if (!md) return `<p class="muted">暂无正文内容</p>`;
    const baseDir = sourcePath.includes("/") ? sourcePath.slice(0, sourcePath.lastIndexOf("/")) : "";
    const lines = md.replace(/\r\n/g, "\n").split("\n");
    let html = "";
    let i = 0;
    let headingIdx = 0;

    while (i < lines.length) {
      const ln = lines[i];
      const trim = ln.trim();

      // Fenced code block
      if (trim.startsWith("```")) {
        const lang = trim.slice(3).trim();
        let buf = [];
        i++;
        while (i < lines.length && !lines[i].trim().startsWith("```")) {
          buf.push(lines[i]);
          i++;
        }
        i++;
        html += `<pre><code class="lang-${esc(lang)}">${esc(buf.join("\n"))}</code></pre>`;
        continue;
      }

      // Block math $$ ... $$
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

      // Horizontal rule
      if (/^---+$/.test(trim)) {
        html += "<hr />";
        i++;
        continue;
      }

      // Heading
      const hm = trim.match(/^(#{1,4})\s+(.+)$/);
      if (hm) {
        const lvl = hm[1].length;
        const hid = `md-h-${headingIdx++}`;
        html += `<h${lvl} id="${hid}">${renderInline(hm[2], baseDir)}</h${lvl}>`;
        i++;
        continue;
      }

      // Blockquote
      if (trim.startsWith(">")) {
        const qLines = [];
        while (i < lines.length && lines[i].trim().startsWith(">")) {
          qLines.push(lines[i].trim().replace(/^>\s?/, ""));
          i++;
        }
        html += `<blockquote>${qLines.map((q) => renderInline(q, baseDir)).join("<br>")}</blockquote>`;
        continue;
      }

      // Table
      if (trim.startsWith("|") && i + 1 < lines.length && /^\|[\s:-]+\|/.test(lines[i + 1].trim())) {
        const tLines = [];
        while (i < lines.length && lines[i].trim().startsWith("|")) {
          tLines.push(lines[i].trim());
          i++;
        }
        const headers = tLines[0].replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
        let th = headers.map((h) => `<th>${renderInline(h, baseDir)}</th>`).join("");
        let tb = "";
        for (let r = 2; r < tLines.length; r++) {
          const cells = tLines[r].replace(/^\|/, "").replace(/\|$/, "").split("|").map((c) => c.trim());
          tb += `<tr>${headers.map((_, ci) => `<td>${renderInline(cells[ci] || "", baseDir)}</td>`).join("")}</tr>`;
        }
        html += `<div class="table-wrap"><table><thead><tr>${th}</tr></thead><tbody>${tb}</tbody></table></div>`;
        continue;
      }

      // Unordered list
      if (/^[-*]\s+/.test(trim)) {
        let items = "";
        while (i < lines.length && /^[-*]\s+/.test(lines[i].trim())) {
          items += `<li>${renderInline(lines[i].trim().replace(/^[-*]\s+/, ""), baseDir)}</li>`;
          i++;
        }
        html += `<ul>${items}</ul>`;
        continue;
      }

      // Ordered list
      if (/^\d+\.\s+/.test(trim)) {
        let items = "";
        while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
          items += `<li>${renderInline(lines[i].trim().replace(/^\d+\.\s+/, ""), baseDir)}</li>`;
          i++;
        }
        html += `<ol>${items}</ol>`;
        continue;
      }

      // Blank line
      if (!trim) {
        i++;
        continue;
      }

      // Paragraph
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

  // -------------------------------------------------------------------------
  // Chart & Component Helpers
  // -------------------------------------------------------------------------
  function renderChart(chart) {
    const maxVal = chart.max || Math.max(...chart.bars.map((b) => b.value), 1);
    const rows = chart.bars
      .map((b) => {
        const pct = Math.max(0, Math.min(100, (b.value / maxVal) * 100));
        return `
          <div class="bar-row" title="${esc(b.label)}: ${b.value}${b.unit || ""}">
            <div class="bar-label">${esc(b.label)}</div>
            <div class="bar-track">
              <div class="bar-fill tone-${esc(b.tone || "teal")}" style="width:${pct.toFixed(1)}%"></div>
            </div>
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
      ["陌生感/新意", scores.novelty],
      ["问题合理性", scores.plausibility],
      ["AI审稿友好", scores.ai_review_fit],
      ["Pilot 速度", scores.pilot_speed],
      ["上限潜力", scores.ceiling],
      ["方法简洁度", scores.simplicity],
    ];
    return `
      <div class="score-bars">
        ${dims
          .map(
            ([lbl, v]) => `
            <div class="score-row">
              <span class="score-row-label">${lbl}</span>
              <div class="score-track"><div class="score-fill" style="width:${(v / 5) * 100}%"></div></div>
              <span class="score-num">${v}/5</span>
            </div>`
          )
          .join("")}
      </div>`;
  }

  function renderPaperChips(papers) {
    if (!papers || !papers.length) return "";
    return `
      <div class="paper-chips">
        ${papers
          .map((p) => {
            const label = p.short_zh || p.title_zh || p.short_title || p.title;
            const cut = label.length > 24 ? label.slice(0, 24) + "…" : label;
            const tip = p.title_zh ? `${p.title_zh}\n${p.title}` : p.title;
            return `
            <button type="button" class="paper-chip" data-open-paper="${esc(p.arxiv_id)}" title="${esc(tip)}">
              <span>📄</span>
              <span class="mono">${esc(p.arxiv_id)}</span>
              <span>${esc(cut)}</span>
            </button>`;
          })
          .join("")}
      </div>`;
  }

  function renderPaperZhDigest(p, openByDefault = false) {
    if (!p.zh_summary) return "";
    const z = p.zh_summary;
    const rows = [
      ["解决什么问题", z.problem],
      ["核心做法", z.method],
      ["关键结论", z.findings],
      ["遗留空白 / 本库切入", z.limitation],
    ].filter(([, v]) => v);
    if (!rows.length) return "";
    return `
      <details class="zh-digest" ${openByDefault ? "open" : ""}>
        <summary>展开中文精要概括（问题 / 做法 / 结论 / 遗留空白）</summary>
        <div class="zh-digest-grid">
          ${rows
            .map(([k, v]) => `<div class="zh-digest-item"><strong>${k}：</strong>${renderInline(v)}</div>`)
            .join("")}
        </div>
      </details>`;
  }

  const PLAIN_VLA_GUIDE = {
    "VLA-01": {
      plain: "测试时给机器人做“反事实语言引导”（改写指令对比动作差），纠正策略看错目标物体的问题；已实测发现强基座存在跨模态泄漏与零支撑天花板，果断止损保留机理分析。",
      why: "VLA 经常只凭桌面习惯乱抓，不听语言指令换目标。",
      how: "免重训推理期做双前缀引导 + Tweedie 一步洁净预测。",
    },
    "VLA-02": {
      plain: "解决大模型 VLA 异步执行中的壁钟延迟悬崖问题；L40S FP32 公平 Online-d PI-RTC 等权 n=240 (starv=0) 实测：20Hz 72.1% 胜 Fair PI-RTC (+41.3 pp) 与 Vanilla (+10.0 pp)，10Hz 79.2% 胜 PI-RTC (+18.8 pp) 与 Vanilla (+7.1 pp)，已获 ICML 2027 Main Track SAC 终审绿灯封版 (commit 77d7f31)。",
      why: "原版 PI-RTC 每步去噪做 10 次 VJP 反传，在真实 20Hz 壁钟下把延迟推过悬崖导致闭环成功率塌缩。",
      how: "采用 0-VJP 自适应平滑与 1-VJP 异步流拼接（去羽化），在严格零饥饿下消除延迟雪崩并压降边界抖动。",
    },
    "VLA-03": {
      plain: "⛔ L0 终局证伪止损（P82 v2, 490 局 π0.5 FP32，FALS-20）：留出物理扰动集 TV-SCP 60.0% 对比不折腾 Vanilla 58.0% 仅 +2.0 pp (5W/4L, p=1.000)，干净集 94.0% < Vanilla 98.0% (-4.0 pp)，3.3B π0.5 原生闭环已自愈 72% 滑脱，触犯 Veto 2 & Veto 4 正式止损。",
      why: "原目标是在失败前 0ms 预警并主动自救，但严格对照公平 Vanilla 后并无统计显著净增益。",
      how: "已归档 p82_tvscp_disturb_pi05.json 与 FALS-20，全仓 L3 悬案归零，严禁再耗 GPU。",
    },
    "VLA-04": {
      plain: "尝试用纯 2D 几何单应性拉正偏移相机画面来零遗忘适应视角变化；1,850 次实测证伪其对高耸 3D 物体和强基座必然反跌（双边界失效定理），及时止损省下大量算力。",
      why: "相机稍微偏个角度，弱基座 VLA 成功率就暴跌，但在线微调权重又会导致灾难性遗忘。",
      how: "通过严格配对实验摸清 2D 单应性的物理与表征边界，留存 3D 深度重投影升级路线。",
    },
    "VLA-05": {
      plain: "探索部署时“机械臂自身位置读数出错但视觉画面完全正常”的架构分化：600 次实测实锤 SmolVLA 本体劫持暴跌归零而 π0.5 双套件免疫，并定位到 64-Token 冻结视觉信息瓶颈，已科学止损结题。",
      why: "真机部署中传感器标定偏几厘米或夹爪读数卡死非常常见，视觉明明看得见但小基座策略会被本体读数劫持。",
      how: "完成双基座 8 种物理偏置对照、9 通道白盒灵敏度与 LoRA-PIT 压测，定位物理瓶颈后止损结题。",
    },
    "VLA-06": {
      plain: "反直觉发现流匹配 VLA 推理不需要跑 10 步去噪：720 对 3-Seed FP32 实测 K2_zero 86.94% 显著高于默认 K10 80.56% (+6.39 pp, p=1.64e-5) 并提速 1.47×–3.42×，已获 ICML 2027 Main Track SAC 终审绿灯封版 (commit 5dcf711)。",
      why: "现有流匹配 VLA 照搬图像生成的 10 步 ODE 积分，却忽视了机器人高维薄壳 OOD 下的数值漂移与延迟开销。",
      how: "理论与白盒双证 Tweedie 少步期望与高维壳层几何，配零训练 t=0.5 多模态门控。",
    },
  };

  function renderIdeaQuickDigest(item) {
    const g = PLAIN_VLA_GUIDE[item.id];
    if (g) {
      return `
        <details class="zh-digest" data-stop-card="1">
          <summary>点开看大白话概括（干嘛的 / 为什么做 / 怎么做）</summary>
          <div class="zh-digest-grid">
            <div class="zh-digest-item"><strong>一句话看懂：</strong>${esc(g.plain)}</div>
            <div class="zh-digest-item"><strong>背景痛点：</strong>${esc(g.why)}</div>
            <div class="zh-digest-item"><strong>核心思路：</strong>${esc(g.how)}</div>
          </div>
        </details>`;
    }
    if (item.one_liner || item.essence || item.paper_anchor) {
      return `
        <details class="zh-digest" data-stop-card="1">
          <summary>点开看通俗概括与核心切入点</summary>
          <div class="zh-digest-grid">
            ${item.one_liner ? `<div class="zh-digest-item"><strong>一句话切口：</strong>${renderInline(item.one_liner)}</div>` : ""}
            ${item.pain_source ? `<div class="zh-digest-item"><strong>问题从哪来：</strong>${renderInline(item.pain_source)}</div>` : ""}
            ${item.essence ? `<div class="zh-digest-item"><strong>为什么现有方法不行：</strong>${renderInline(item.essence)}</div>` : ""}
            ${item.entry_point ? `<div class="zh-digest-item"><strong>打算怎么破局：</strong>${renderInline(item.entry_point)}</div>` : ""}
            ${item.paper_anchor ? `<div class="zh-digest-item"><strong>顶会原文锚点：</strong>${renderInline(item.paper_anchor)}</div>` : ""}
            ${item.target_venue ? `<div class="zh-digest-item"><strong>目标会议定位：</strong>${renderInline(item.target_venue)}</div>` : ""}
          </div>
        </details>`;
    }
    return "";
  }

  function renderGates(gates) {
    if (!gates) return "";
    const steps = [
      ["G0", "G0 查新排雷"],
      ["G1", "G1 现象复现"],
      ["G2", "G2 干预打穿"],
      ["G3", "G3 3D基准/成稿"],
    ];
    return `
      <div class="gates-row">
        ${steps
          .map(([k, lbl], idx) => {
            const done = !!gates[k];
            const prevDone = idx === 0 || !!gates[steps[idx - 1][0]];
            const cls = done ? "done" : prevDone ? "current" : "";
            return `<div class="gate-step ${cls}">${done ? "✓ " : ""}${lbl}</div>`;
          })
          .join("")}
      </div>`;
  }

  // -------------------------------------------------------------------------
  // View 1: Overview
  // -------------------------------------------------------------------------
  function renderOverview() {
    const s = state.snap;
    const k = s.kpis;
    const totalIdeas = k.total_ideas || (k.ref_total + k.val_total + k.vla_total + (k.wild_total || 0) + (k.bench_rua_total || 0));

    const nowMs = Date.now();
    const absDays = Math.max(0, Math.ceil((new Date("2027-01-14T23:59:59+08:00").getTime() - nowMs) / 86400000));
    const fullDays = Math.max(0, Math.ceil((new Date("2027-01-22T23:59:59+08:00").getTime() - nowMs) / 86400000));

    const icmlBanner = `
      <section class="icml-banner">
        <div>
          <div class="icml-banner-title">🎯 全局统一投稿目标：ICML 2027（全线对齐机器学习顶会高分标准）</div>
          <div class="icml-banner-sub">聚焦普适 ML 理论命题 / 清晰相变与误差界 / 极简算法 / 开源 3D 基准严密消融（已按 7 大方向打标签 · 全量 ${totalIdeas} 条 Idea 可一站筛选审核）</div>
        </div>
        <div class="icml-countdowns">
          <div class="icml-pill">
            <div class="icml-pill-num">${absDays} 天</div>
            <div class="icml-pill-lbl">摘要截稿 2027-01-14</div>
          </div>
          <div class="icml-pill">
            <div class="icml-pill-num">${fullDays} 天</div>
            <div class="icml-pill-lbl">全文截稿 2027-01-22</div>
          </div>
        </div>
      </section>`;

    const kpiHtml = `
      ${icmlBanner}
      ${_renderSealedVaultCard()}
      <section class="kpi-grid">
        <div class="kpi-card tone-indigo" style="cursor:pointer;" data-nav="ideas">
          <div class="kpi-label">总 Idea 池规模 (7 大方向)</div>
          <div class="kpi-value">${totalIdeas}</div>
          <div class="kpi-sub">VLA ${k.vla_total} · 验证 ${k.val_total} · 剑走 ${k.wild_total || 0} · 新立项/RUA ${k.bench_rua_total || 0} · 参考 ${k.ref_total}</div>
        </div>
        <div class="kpi-card tone-gold" style="cursor:pointer;" data-nav="ideas">
          <div class="kpi-label">待审核 / 已批准</div>
          <div class="kpi-value">${k.pending_review} <span style="font-size:15px;color:var(--p2);">/ ${k.approved_review}</span></div>
          <div class="kpi-sub">点击「Idea 池」按大类批量筛选审核</div>
        </div>
        <div class="kpi-card tone-teal" style="cursor:pointer;" data-nav="master">
          <div class="kpi-label">🔒 SAC 绿灯封版 / L4 主攻</div>
          <div class="kpi-value">${k.sealed_vault_count ?? k.vla_sealed} + ${k.val_scaling}</div>
          <div class="kpi-sub">唯一 ${k.sealed_vault_count ?? 3} 篇 ICML 绿灯封版（只读保护）· ${k.val_scaling} 项 L4 高优</div>
        </div>
        <div class="kpi-card tone-rust" style="cursor:pointer;" data-nav="papers" title="查看全部 2026 调研论文台账与本地 PDF">
          <div class="kpi-label">已建账调研论文量</div>
          <div class="kpi-value">${k.survey_total || k.papers_total} <span style="font-size:15px;color:var(--p2);">(2026占 ${k.survey_pct_2026 || 0}%)</span></div>
          <div class="kpi-sub">2026新文 ${k.survey_2026 || 0} 篇 · 本地精读PDF ${k.papers_pdf} 篇</div>
        </div>
        <div class="kpi-card" style="cursor:pointer;" data-jump-falsified="1" title="点击查看已证伪课题与误判核心复盘库">
          <div class="kpi-label">⛔ 已证伪止损 / 误判复盘</div>
          <div class="kpi-value" style="color:var(--danger);">${k.falsified_total || 0} <span style="font-size:15px;color:var(--muted);">/ ${k.lessons_total || 0} 档案</span></div>
          <div class="kpi-sub">全部自动置底 · 点此查看 5 条防误判硬检 →</div>
        </div>
      </section>`;

    const catMatrixHtml = (s.categories || []).length
      ? `
      <section class="section-card">
        <div class="section-head">
          <div>
            <h2 class="section-title">🏷️ 按研究方向大类速览（点击卡片一键筛选审核）</h2>
            <div class="section-meta">全仓库 ${totalIdeas} 条 Idea 已完成 7 大方向主类 + 跨界副标签分类 · 支持在详情抽屉随时微调</div>
          </div>
          <button type="button" class="btn btn-ghost small" data-open-doc="idea_taxonomy">📖 查看完整分类总览</button>
        </div>
        <div class="cat-matrix-grid">
          ${s.categories
            .map(
              (c) => `
              <button type="button" class="cat-matrix-card tone-${esc(c.tone || "indigo")}" data-jump-cat="${esc(c.id)}">
                <div class="cat-matrix-head">
                  <span class="cat-matrix-name">${esc(c.icon)} ${esc(c.label)}</span>
                  <span class="cat-matrix-count">${c.primary_count} 主 / ${c.all_count} 全</span>
                </div>
                <div class="cat-matrix-desc">${esc(c.desc)}</div>
                <div class="cat-matrix-foot">
                  <span class="badge badge-teal">活 ${c.active_primary_count}</span>
                  ${c.sealed_primary_count ? `<span class="badge badge-indigo">主力/封箱 ${c.sealed_primary_count}</span>` : ""}
                  ${c.falsified_primary_count ? `<span class="badge badge-danger">止损 ${c.falsified_primary_count}</span>` : ""}
                </div>
              </button>`
            )
            .join("")}
        </div>
      </section>`
      : "";

    const roadmapHtml = s.roadmap.length
      ? `
      <section class="section-card">
        <div class="section-head">
          <h2 class="section-title">2027 顶会投稿接力路线图</h2>
          <span class="section-meta">来源：docs/FOUR_TRACKS_DASHBOARD.md</span>
        </div>
        <div class="grid-3">
          ${s.roadmap
            .map(
              (r, idx) => `
              <div class="roadmap-card wave-${idx + 1}">
                <div class="roadmap-top">
                  <span class="badge ${idx === 0 ? "badge-teal" : idx === 1 ? "badge-indigo" : "badge-rust"}">${esc(r.wave)}</span>
                  <span class="roadmap-deadline">${esc(r.deadline)}</span>
                </div>
                <div class="roadmap-venue">${esc(r.venue)}</div>
                <div class="idea-desc" style="margin-top:8px;">${renderInline(r.status_md)}</div>
              </div>`
            )
            .join("")}
        </div>
      </section>`
      : "";

    const valCards = s.validation_pool
      .map(
        (v) => `
        <div class="idea-card decision-${v.review.decision}" data-open-idea="${esc(v.id)}">
          <div class="idea-top">
            <div class="idea-id-row">
              <span class="idea-id">${esc(v.id)}</span>
              <span class="badge badge-muted">源自 ${esc(v.source_ref)}</span>
              ${decisionBadge(v.review.decision)}
            </div>
            ${stageBadge(v)}
          </div>
          ${renderCategoryChips(v)}
          <h3 class="idea-title">${esc(v.title)}</h3>
          ${renderGates(v.gates)}
          <div class="idea-desc">${renderInline(v.highlights)}</div>
          ${renderPaperChips(v.papers)}
          <div class="idea-footer">
            <span class="small muted">${esc(v.priority_note.slice(0, 36))}</span>
            <button type="button" class="btn btn-ghost small" data-jump-exp="${esc(v.id)}">查看实验报告 →</button>
          </div>
        </div>`
      )
      .join("");

    const vlaActive = s.vla_tracks.filter((t) => !t.is_falsified);
    const vlaFalsified = s.vla_tracks.filter((t) => t.is_falsified);
    const renderVlaMini = (t) => `
        <div class="idea-card decision-${t.review.decision} ${t.is_falsified ? "is-falsified" : ""}" data-open-idea="${esc(t.id)}">
          ${renderFalsifiedBanner(t)}
          <div class="idea-top">
            <div class="idea-id-row">
              <span class="idea-id">${esc(t.id)}</span>
              <span class="mono small muted">${t.json_count} JSONs</span>
              ${t.manuscripts.length ? `<span class="badge badge-indigo">LaTeX 手稿就绪</span>` : ""}
              ${decisionBadge(t.review.decision)}
            </div>
            ${stageBadge(t)}
          </div>
          ${renderCategoryChips(t)}
          <h3 class="idea-title">${esc(t.title)}</h3>
          <div class="idea-desc">${renderInline(t.highlights)}</div>
          ${t.is_falsified ? renderMisjudgmentBox(t) : ""}
          <div class="idea-footer">
            <span class="small muted">${esc(t.cost || `更新于 ${t.updated_at}`)}</span>
            <button type="button" class="btn btn-ghost small" data-jump-exp="${esc(t.id)}">报告与图表 →</button>
          </div>
        </div>`;

    const vlaCards =
      vlaActive.map(renderVlaMini).join("") +
      (vlaFalsified.length
        ? `<div class="falsified-divider" style="margin:6px 0;">⛔ 已证伪 / 科学止损（自动置底）</div>` +
          vlaFalsified.map(renderVlaMini).join("")
        : "");

    const gitRows = (s.git.commits || [])
      .slice(0, 10)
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
      ${kpiHtml}
      ${catMatrixHtml}
      ${roadmapHtml}
      <div class="grid-2" style="margin-bottom:20px;">
        <section class="section-card" style="margin-bottom:0;">
          <div class="section-head">
            <h2 class="section-title">机理深度验证池 (Stage 2 → Stage 3)</h2>
            <button class="btn btn-ghost small" data-nav="ideas">全部 Idea 池</button>
          </div>
          <div style="display:flex;flex-direction:column;gap:14px;">${valCards}</div>
        </section>
        <section class="section-card" style="margin-bottom:0;">
          <div class="section-head">
            <h2 class="section-title">VLA AutoResearch 五线战绩</h2>
            <button class="btn btn-ghost small" data-nav="experiments">进入实验看板</button>
          </div>
          <div style="display:flex;flex-direction:column;gap:14px;">${vlaCards}</div>
        </section>
      </div>
      <section class="section-card">
        <div class="section-head">
          <h2 class="section-title">仓库近期提交动态 (Git Activity)</h2>
          <span class="section-meta">分支 <span class="mono">${esc(s.git.branch || "main")}</span> · 最近 10 次提交</span>
        </div>
        <div class="commit-list">${gitRows || `<p class="muted">暂无提交记录</p>`}</div>
      </section>`;
  }

  // -------------------------------------------------------------------------
  // View 2: Idea Pool & Review
  // -------------------------------------------------------------------------
  function renderIdeasView() {
    const s = state.snap;
    const q = state.search.trim().toLowerCase();

    const falsItems = (s.falsification && s.falsification.items) || [];
    const wildItems = s.contrarian_pool || [];
    const benchRuaItems = s.bench_rua_pool || [];
    const allCount = s.reference_pool.length + s.validation_pool.length + s.vla_tracks.length + wildItems.length + benchRuaItems.length;
    const tabs = [
      ["all", `全部 Idea (${allCount})`],
      ["wild", `🗡️ 剑走偏锋 (${wildItems.length})`],
      ["bench_rua", `🆕 新立项/RUA (${benchRuaItems.length})`],
      ["vla", `VLA 实战线 (${s.vla_tracks.length})`],
      ["val", `验证晋级池 (${s.validation_pool.length})`],
      ["ref", `参考问题池 (${s.reference_pool.length})`],
      ["falsified", `⛔ 证伪复盘 (${falsItems.length})`],
      ["eliminated", `已排雷红海 (${s.eliminated_directions.length})`],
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
            .map(
              ([k, lbl]) =>
                `<button class="tab-btn ${state.ideaTab === k ? "active" : ""}" data-idea-tab="${k}">${lbl}</button>`
            )
            .join("")}
        </div>
        ${
          state.ideaTab !== "eliminated" && state.ideaTab !== "falsified"
            ? `<div class="filter-pills">
                ${decFilters
                  .map(
                    ([k, lbl]) =>
                      `<button class="pill-btn ${state.decisionFilter === k ? "active" : ""}" data-dec-filter="${k}">${lbl}</button>`
                  )
                  .join("")}
               </div>`
            : ""
        }
      </div>`;

    if (state.ideaTab === "falsified") {
      const checklist = (s.falsification && s.falsification.checklist) || [];
      const rejectedIdeas = findAllIdeas().filter((x) => x.is_falsified);
      return `
        ${toolbar}
        <section class="section-card">
          <div class="section-head">
            <div>
              <h2 class="section-title">⛔ 已证伪课题与误判核心复盘库</h2>
              <div class="section-meta">来源：docs/FALSIFICATION_LESSONS.md · 更新于 ${esc(s.falsification?.updated_at || "—")}</div>
            </div>
            <button class="btn btn-primary small" data-open-doc="falsification_lessons">📖 阅读完整复盘文档</button>
          </div>
          ${
            checklist.length
              ? `<div class="checklist-card">
                  <strong style="font-size:14.5px;color:#7D5510;">🛡️ Auto-Research 立项与 Pilot 前置 5 条防误判硬检清单（每轮必查）</strong>
                  <ol>${checklist.map((c) => `<li>${renderInline(c)}</li>`).join("")}</ol>
                 </div>`
              : ""
          }
          <div class="idea-grid">
            ${falsItems
              .map(
                (f) => `
                <article class="idea-card is-falsified" style="cursor:default;">
                  <div class="falsified-banner">
                    <span>${esc(f.id)} · ${esc(f.level)}</span>
                    ${f.linked_id ? `<button type="button" class="pill-btn" style="padding:2px 8px;font-size:11px;" data-open-idea="${esc(f.linked_id)}">关联 ${esc(f.linked_id)} →</button>` : ""}
                  </div>
                  <h3 class="idea-title" style="text-decoration:none;color:#6B2323;">${esc(f.title)}</h3>
                  <div class="idea-kv">
                    <div class="idea-kv-row"><strong>实测证伪铁证：</strong>${renderInline(f.evidence)}</div>
                  </div>
                  <div class="misjudgment-box">
                    <div><strong>⚠️ 误判核心：</strong>${renderInline(f.misjudgment_core)}</div>
                    <div><strong>🛡️ 未来防重犯铁律：</strong>${renderInline(f.prevention_rule)}</div>
                  </div>
                </article>`
              )
              .join("")}
          </div>
          ${
            rejectedIdeas.length
              ? `<div class="falsified-divider" style="margin-top:22px;">当前全部已证伪 / 止损课题列表（共 ${rejectedIdeas.length} 项）</div>
                 <div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:10px;">
                   ${rejectedIdeas
                     .map((it) => `<button type="button" class="btn btn-ghost small" style="border-color:#DFACAC;color:#931F1F;" data-open-idea="${esc(it.id)}">⛔ ${esc(it.id)} · ${esc(it.title.slice(0, 28))}</button>`)
                     .join("")}
                 </div>`
              : ""
          }
        </section>`;
    }

    if (state.ideaTab === "eliminated") {
      return `
        ${toolbar}
        <section class="section-card">
          <div class="section-head">
            <h2 class="section-title">已排雷淘汰的红海方向（严禁重复踩坑）</h2>
            <span class="section-meta">来源：docs/pools/reference_problem_pool.md</span>
          </div>
          <div style="display:flex;flex-direction:column;gap:10px;">
            ${s.eliminated_directions
              .map(
                (item) => `
                <div style="padding:12px 14px;border:1px solid #ECCACA;background:#FDF5F5;border-left:4px solid var(--danger);border-radius:8px;font-size:14px;">
                  ${esc(item)}
                </div>`
              )
              .join("")}
          </div>
        </section>`;
    }

    let poolList = [];
    if (state.ideaTab === "all") poolList = findAllIdeas();
    else if (state.ideaTab === "wild") poolList = wildItems;
    else if (state.ideaTab === "bench_rua") poolList = benchRuaItems;
    else if (state.ideaTab === "ref") poolList = s.reference_pool;
    else if (state.ideaTab === "val") poolList = s.validation_pool;
    else if (state.ideaTab === "vla") poolList = s.vla_tracks;

    // Build category filter bar based on current poolList (before category filtering)
    const cats = s.categories || [];
    const catCountInPool = (cid) =>
      poolList.filter((item) =>
        state.categoryMatchMode === "primary"
          ? item.primary_category_id === cid
          : (item.category_ids || []).includes(cid)
      ).length;

    const activeCatObj = cats.find((c) => c.id === state.categoryFilter);
    const catFilterBar = cats.length
      ? `
      <div class="cat-filter-bar">
        <div class="cat-filter-head">
          <div class="cat-filter-title">
            <span>🏷️ 按研究方向大类筛选</span>
            ${activeCatObj ? `<span class="small muted" style="font-weight:500;">— ${esc(activeCatObj.desc)}</span>` : `<span class="small muted" style="font-weight:500;">（噪声 / 性能 / 视觉 / 接触 / 评测 / 记忆 / RUA）</span>`}
          </div>
          <div class="cat-mode-toggle" title="切换按主方向匹配还是包含跨界副标签">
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
                <button type="button" class="cat-pill tone-${esc(c.tone || "indigo")} ${state.categoryFilter === c.id ? "active" : ""}" data-cat-filter="${esc(c.id)}" title="${esc(c.desc)}">
                  <span>${esc(c.icon)}</span>
                  <span>${esc(c.label)}</span>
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
        item.id,
        item.title,
        item.primary_category ? `${item.primary_category.label} ${item.primary_category.short}` : "",
        ...(item.secondary_categories || []).map((c) => `${c.label} ${c.short}`),
        ...(item.keywords || []),
        item.source_raw,
        item.novelty_angle,
        item.pain_source,
        item.essence,
        item.entry_point,
        item.highlights,
        item.tradeoff_axis,
        item.one_liner,
        item.provenance,
        item.plain_idea,
        item.review.comment,
        ...(item.papers || []).map((p) => `${p.arxiv_id} ${p.title}`),
      ]
        .join(" ")
        .toLowerCase();
      return hay.includes(q);
    });

    // Ensure falsified / rejected items always sink to the bottom
    const activeFiltered = filtered.filter((x) => !x.is_falsified);
    const falsifiedFiltered = filtered.filter((x) => x.is_falsified);

    const renderIdeaCard = (item) => {
      const scoreHtml = item.scores
        ? `<span class="score-pill" title="6维综合打分">${item.scores.total}/30 分</span>`
        : "";
      const prioBadge = item.review.priority
        ? `<span class="badge badge-rust">${esc(item.review.priority)}</span>`
        : "";

      let bodyHtml = "";
      if (item.pool === "contrarian") {
        bodyHtml = `
          <div class="tldr-box"><strong>反常识权衡轴：</strong>${renderInline(item.tradeoff_axis)}</div>
          <div class="idea-kv">
            <div class="idea-kv-row"><strong>一句话切口：</strong>${renderInline(item.one_liner)}</div>
            <div class="idea-kv-row"><strong>🧭 发散参考路径：</strong>${renderInline(item.provenance)}</div>
            <div class="idea-kv-row"><strong>撞车查新风险：</strong>${renderInline(item.novelty_risk)}</div>
          </div>`;
      } else if (item.pool === "bench_rua") {
        bodyHtml = `
          <div class="tldr-box"><strong>一句话核心：</strong>${renderInline(item.one_liner)}</div>
          <div class="idea-kv">
            <div class="idea-kv-row"><strong>当前进展与门禁：</strong>${renderInline(item.highlights)}</div>
            <div class="idea-kv-row"><strong>实验路径：</strong><span class="mono small">${esc(item.exp_dir || item.source_file)}</span></div>
          </div>`;
      } else if (item.pool === "reference") {
        bodyHtml = `
          <div class="idea-kv">
            <div class="idea-kv-row"><strong>来源触发：</strong>${renderInline(item.source_raw || item.pain_source)}</div>
            <div class="idea-kv-row"><strong>核心想法 / 未解本质：</strong>${renderInline(item.essence || item.novelty_angle)}</div>
            ${item.entry_point ? `<div class="idea-kv-row"><strong>突破切入点：</strong>${renderInline(item.entry_point)}</div>` : ""}
          </div>`;
      } else if (item.pool === "validation") {
        bodyHtml = `
          ${renderGates(item.gates)}
          <div class="idea-kv">
            <div class="idea-kv-row"><strong>原文锚点：</strong>${renderInline(item.paper_anchor || item.source_ref)}</div>
            <div class="idea-kv-row"><strong>Stage 2 硬实证：</strong>${renderInline(item.highlights)}</div>
          </div>`;
      } else {
        bodyHtml = `
          <div class="idea-kv">
            <div class="idea-kv-row"><strong>最新实测战绩：</strong>${renderInline(item.highlights)}</div>
            ${item.cost ? `<div class="idea-kv-row"><strong>算力与成本：</strong>${renderInline(item.cost)}</div>` : ""}
          </div>`;
      }

      const hasExp = item.pool === "validation" || item.pool === "vla_track" || item.pool === "bench_rua";
      return `
        <article class="idea-card decision-${item.review.decision} ${item.is_falsified ? "is-falsified" : ""}" data-open-idea="${esc(item.id)}">
          ${renderFalsifiedBanner(item)}
          <div class="idea-top">
            <div class="idea-id-row">
              <span class="idea-id">${esc(item.id)}</span>
              ${poolBadge(item.pool)}
              ${scoreHtml}
              ${prioBadge}
              ${decisionBadge(item.review.decision)}
            </div>
            ${stageBadge(item)}
          </div>
          ${renderCategoryChips(item, { showKeywords: true })}
          <h3 class="idea-title">${esc(item.title)}</h3>
          ${item.is_falsified ? renderMisjudgmentBox(item) : ""}
          ${bodyHtml}
          ${renderIdeaQuickDigest(item)}
          ${renderPaperChips(item.papers)}
          ${
            item.review.comment
              ? `<div class="review-comment-preview"><strong>我的审核意见：</strong>${esc(item.review.comment)}</div>`
              : ""
          }
          <div class="idea-footer">
            <span class="small muted">${item.linked_val && item.linked_val.startsWith("VAL-") ? `已晋级 → ${esc(item.linked_val)}` : `更新：${esc(item.updated_at || "—")}`}</span>
            <div style="display:flex;gap:6px;">
              ${hasExp ? `<button type="button" class="btn btn-ghost small" data-jump-exp="${esc(item.id)}">实验报告</button>` : ""}
              <button type="button" class="btn btn-teal small" data-open-idea="${esc(item.id)}">详情 / 审核</button>
            </div>
          </div>
        </article>`;
    };

    const dividerHtml =
      falsifiedFiltered.length > 0
        ? `<div class="falsified-divider">⛔ 以下为已证伪 / 科学止损归档项（共 ${falsifiedFiltered.length} 项 · 自动置底 · 误判核心已沉淀至文档）</div>`
        : "";
    const cards =
      activeFiltered.map(renderIdeaCard).join("") +
      dividerHtml +
      falsifiedFiltered.map(renderIdeaCard).join("");

    const rejudgHtml =
      state.ideaTab === "wild" && (s.rejudgments || []).length
        ? `<div class="checklist-card" style="border-left-color:var(--p3);background:#F5F6FB;border-color:#CFD6EE;">
            <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
              <strong style="font-size:14.5px;color:var(--p3);">📡 2025–2026 顶会二次查新改判与 90%-10% 波动预警（${s.rejudgments.length} 项）</strong>
              <button type="button" class="btn btn-ghost small" data-open-doc="contrarian_pool">📖 阅读完整发散文档</button>
            </div>
            <details style="margin-top:8px;">
              <summary style="cursor:pointer;font-weight:600;font-size:13px;color:var(--ink2);">点开查看对现有 REF / VLA 池子的查新改判与参考路径</summary>
              <div style="display:flex;flex-direction:column;gap:8px;margin-top:10px;">
                ${s.rejudgments
                  .map(
                    (rj) => `
                    <div style="background:#FFFFFF;border:1px solid var(--line);border-radius:8px;padding:9px 12px;font-size:13px;">
                      <div><strong>${esc(rj.target)}</strong> · <span class="badge badge-gold">${esc(rj.verdict)}</span></div>
                      <div class="small muted" style="margin-top:3px;">最新近似文献：${esc(rj.recent_papers)}</div>
                      <div style="margin-top:4px;color:var(--ink2);">${renderInline(rj.rationale)}</div>
                    </div>`
                  )
                  .join("")}
              </div>
            </details>
           </div>`
        : "";

    return `
      ${toolbar}
      ${catFilterBar}
      ${rejudgHtml}
      ${
        filtered.length
          ? `<div class="idea-grid">${cards}</div>`
          : `<div class="section-card loading-state">当前筛选条件下暂无匹配的 Idea。可点击上方「全部方向」或切换来源池查看。</div>`
      }`;
  }

  // -------------------------------------------------------------------------
  // View 3: Experiments & Reports
  // -------------------------------------------------------------------------
  function renderExperimentsView() {
    const s = state.snap;
    const valItems = s.validation_pool;
    const vlaItems = s.vla_tracks;
    const benchRuaItems = s.bench_rua_pool || [];
    const transitItems = s.transit_reports;

    if (!state.expSelectedKey) {
      state.expSelectedKey = valItems[0]?.id || vlaItems[0]?.id || benchRuaItems[0]?.id || (transitItems[0] ? `TRANSIT:${transitItems[0].name}` : null);
    }

    const vlaActive = vlaItems.filter((t) => !t.is_falsified);
    const vlaStopped = vlaItems.filter((t) => t.is_falsified);

    const sideHtml = `
      <div class="side-list">
        <div class="side-group-title">机理验证实验 (Stage 1 / 2 / 3)</div>
        ${valItems
          .map(
            (v) => `
            <button class="side-item ${v.is_falsified ? "is-falsified" : ""} ${state.expSelectedKey === v.id ? "active" : ""}" data-select-exp="${esc(v.id)}">
              <div class="side-item-head">
                <span class="idea-id">${esc(v.id)}</span>
                ${v.is_falsified ? `<span class="badge badge-danger">⛔ 已证伪</span>` : decisionBadge(v.review.decision)}
              </div>
              <div class="side-item-title">${esc(v.title.split("：")[0])}</div>
              <div class="side-item-sub">${v.reports.length} 份报告 · ${v.charts.length} 张图表</div>
            </button>`
          )
          .join("")}

        <div class="side-group-title" style="margin-top:10px;">VLA 活跃 / 封箱推进线</div>
        ${vlaActive
          .map(
            (t) => `
            <button class="side-item ${state.expSelectedKey === t.id ? "active" : ""}" data-select-exp="${esc(t.id)}">
              <div class="side-item-head">
                <span class="idea-id">${esc(t.id)}</span>
                ${stageBadge(t)}
              </div>
              <div class="side-item-title">${esc(t.title)}</div>
              <div class="side-item-sub">${t.json_count} JSONs · ${t.figures.length} 论文主图 · ${t.charts.length} 实测图</div>
            </button>`
          )
          .join("")}

        ${
          benchRuaItems.length
            ? `
          <div class="side-group-title" style="margin-top:10px;">🆕 新立项与 RUA 队列线 (BENCH / RUA)</div>
          ${benchRuaItems
            .map(
              (b) => `
              <button class="side-item ${state.expSelectedKey === b.id ? "active" : ""}" data-select-exp="${esc(b.id)}">
                <div class="side-item-head">
                  <span class="idea-id">${esc(b.id)}</span>
                  ${b.primary_category ? `<span class="badge badge-indigo">${esc(b.primary_category.icon)} ${esc(b.primary_category.short)}</span>` : ""}
                </div>
                <div class="side-item-title">${esc(b.title.split("：")[0])}</div>
                <div class="side-item-sub">${b.reports.length} 份报告 · ${b.assets.length} 个脚本/资产</div>
              </button>`
            )
            .join("")}`
            : ""
        }

        ${
          transitItems.length
            ? `
          <div class="side-group-title" style="margin-top:10px;">Report-Transit 监控 HTML</div>
          ${transitItems
            .map(
              (tr) => `
              <button class="side-item ${state.expSelectedKey === `TRANSIT:${tr.name}` ? "active" : ""}" data-select-exp="TRANSIT:${esc(tr.name)}">
                <div class="side-item-head">
                  <span class="badge badge-indigo">HTML 报告</span>
                  <span class="mono small muted">${tr.size_kb} KB</span>
                </div>
                <div class="side-item-title mono" style="font-size:12px;">${esc(tr.name)}</div>
                <div class="side-item-sub">更新：${esc(tr.updated_at)}</div>
              </button>`
            )
            .join("")}`
            : ""
        }

        ${
          vlaStopped.length
            ? `
          <div class="side-group-title" style="margin-top:14px;color:var(--danger);">⛔ 已证伪 / 科学止损（置底）</div>
          ${vlaStopped
            .map(
              (t) => `
              <button class="side-item is-falsified ${state.expSelectedKey === t.id ? "active" : ""}" data-select-exp="${esc(t.id)}">
                <div class="side-item-head">
                  <span class="idea-id" style="color:var(--danger);">${esc(t.id)}</span>
                  <span class="badge badge-danger">⛔ 已证伪止损</span>
                </div>
                <div class="side-item-title">${esc(t.title)}</div>
                <div class="side-item-sub">${t.json_count} JSONs · 误判核心已入档</div>
              </button>`
            )
            .join("")}`
            : ""
        }
      </div>`;

    let detailHtml = `<div class="section-card loading-state">请选择左侧实验项目</div>`;

    if (state.expSelectedKey && state.expSelectedKey.startsWith("TRANSIT:")) {
      const fname = state.expSelectedKey.slice("TRANSIT:".length);
      const url = `/api/transit?name=${encodeURIComponent(fname)}`;
      detailHtml = `
        <div class="section-card">
          <div class="section-head">
            <div>
              <h2 class="section-title">${esc(fname)}</h2>
              <div class="section-meta">来自本地 C:\\Users\\33539\\Desktop\\Report-Transit\\${esc(fname)}</div>
            </div>
            <a class="btn btn-primary small" href="${url}" target="_blank" rel="noopener">↗ 新标签页全屏打开</a>
          </div>
          <iframe class="transit-frame" src="${url}" title="${esc(fname)}"></iframe>
        </div>`;
    } else if (state.expSelectedKey) {
      const item = findIdeaById(state.expSelectedKey);
      if (item) {
        const chartsCount = (item.charts || []).length + (item.figures || []).length;
        const innerTabs = [
          ["charts", `📊 实测图表与主图 (${chartsCount})`],
          ["report", `📄 实验报告正文 (${(item.reports || []).length})`],
          ["assets", `🗂️ 原始数据与脚本 (${(item.assets || []).length})`],
          ["review", `✍️ 进度监督与批注`],
        ];

        let tabBody = "";
        if (state.expInnerTab === "charts") {
          const figsHtml = (item.figures || []).length
            ? `
              <h3 style="font-family:var(--font-serif);margin:0 0 12px;">出版级 300-DPI 论文主图（点击放大）</h3>
              <div class="fig-grid">
                ${item.figures
                  .map(
                    (f) => `
                    <div class="fig-card">
                      <div class="fig-img-wrap" data-lightbox-img="/api/file?path=${encodeURIComponent(f.path)}" data-lightbox-title="${esc(f.name)}" data-lightbox-pdf="${f.pdf_path ? `/api/file?path=${encodeURIComponent(f.pdf_path)}` : ""}">
                        <img src="/api/file?path=${encodeURIComponent(f.path)}" alt="${esc(f.name)}" loading="lazy" />
                      </div>
                      <div class="fig-cap">
                        <span class="mono">${esc(f.name)}</span>
                        ${f.pdf_path ? `<a href="/api/file?path=${encodeURIComponent(f.pdf_path)}" target="_blank" rel="noopener">矢量 PDF ↗</a>` : ""}
                      </div>
                    </div>`
                  )
                  .join("")}
              </div>`
            : "";

          const barsHtml = (item.charts || []).map(renderChart).join("");
          tabBody =
            figsHtml || barsHtml
              ? `${figsHtml}${barsHtml}`
              : `<div class="loading-state">该课题暂无内置图表，可切换至「实验报告正文」或打开对应的 Report-Transit 监控 HTML 查看完整曲线。</div>`;
        } else if (state.expInnerTab === "report") {
          const reps = item.reports || [];
          const idx = Math.min(state.expReportIdx, Math.max(0, reps.length - 1));
          const cur = reps[idx];
          const switcher =
            reps.length > 1
              ? `<div class="filter-pills" style="margin-bottom:14px;">
                  ${reps
                    .map(
                      (r, i) =>
                        `<button class="pill-btn ${i === idx ? "active" : ""}" data-exp-rep-idx="${i}">${esc(r.label)}</button>`
                    )
                    .join("")}
                 </div>`
              : "";
          tabBody = cur
            ? `${switcher}
               <div class="small muted" style="margin-bottom:12px;">源文件：<span class="mono">${esc(cur.path)}</span> · 更新于 ${esc(cur.updated_at || "—")}</div>
               <div class="md-body">${renderMarkdown(cur.content, cur.path)}</div>`
            : `<p class="muted">暂无 Markdown 实验报告</p>`;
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
                      ? `<button class="btn btn-ghost small" data-preview-json="${esc(a.path)}">摘要预览</button>`
                      : `<button class="btn btn-ghost small" data-open-file="${esc(a.path)}">只读查看</button>`
                  }
                </td>
              </tr>`
            )
            .join("");
          tabBody = `
            <div class="table-wrap">
              <table class="asset-table">
                <thead><tr><th>文件名</th><th>路径</th><th>大小</th><th>更新时间</th><th>操作</th></tr></thead>
                <tbody>${rows}</tbody>
              </table>
            </div>`;
        } else {
          tabBody = renderInlineReviewForm(item);
        }

        const transitBtn = item.transit_html
          ? `<button class="btn btn-ghost small" data-select-exp="TRANSIT:${esc(item.transit_html_name)}">打开监控 HTML ↗</button>`
          : "";

        detailHtml = `
          <div class="section-card">
            ${item.is_falsified ? `<div style="margin-bottom:12px;display:flex;flex-direction:column;gap:8px;">${renderFalsifiedBanner(item)}${renderMisjudgmentBox(item)}</div>` : ""}
            <div class="section-head" style="align-items:flex-start;">
              <div>
                <div class="idea-id-row" style="margin-bottom:6px;">
                  <span class="idea-id">${esc(item.id)}</span>
                  ${stageBadge(item)}
                  ${decisionBadge(item.review.decision)}
                </div>
                <h2 class="section-title" style="font-size:20px;">${esc(item.title)}</h2>
                <div class="idea-desc" style="margin-top:6px;">${esc(item.highlights || "")}</div>
                ${item.gates ? renderGates(item.gates) : ""}
              </div>
              <div style="display:flex;gap:8px;flex-shrink:0;">
                ${transitBtn}
              </div>
            </div>

            <div class="tab-group" style="margin-bottom:18px;">
              ${innerTabs
                .map(
                  ([k, lbl]) =>
                    `<button class="tab-btn ${state.expInnerTab === k ? "active" : ""}" data-exp-tab="${k}">${lbl}</button>`
                )
                .join("")}
            </div>
            ${tabBody}
          </div>`;
      }
    }

    return `<div class="split-layout">${sideHtml}<div>${detailHtml}</div></div>`;
  }

  // -------------------------------------------------------------------------
  // View 4: Papers Library
  // -------------------------------------------------------------------------
  function renderPapersView() {
    const s = state.snap;
    const q = state.search.trim().toLowerCase();
    const ledger = s.survey_ledger || { entries: [], search_traces: [], next_unexplored_gaps: [], stats: {} };
    const st = ledger.stats || {};

    const modeTabs = `
      <div class="toolbar">
        <div class="tab-group">
          <button class="tab-btn ${state.paperMode === "ledger" ? "active" : ""}" data-paper-mode="ledger">📡 2026 全量调研台账 (${(ledger.entries || []).length})</button>
          <button class="tab-btn ${state.paperMode === "cards" ? "active" : ""}" data-paper-mode="cards">📖 本地精读 PDF 库 (${s.papers.length})</button>
          <button class="tab-btn ${state.paperMode === "survey" ? "active" : ""}" data-paper-mode="survey">🗺️ 2025–2026 痛点全景图</button>
        </div>
        ${
          state.paperMode === "cards"
            ? `<div class="filter-pills">
                ${["all", "RSS", "CoRL", "NeurIPS", "2026"]
                  .map(
                    (v) =>
                      `<button class="pill-btn ${state.paperVenue === v ? "active" : ""}" data-paper-venue="${v}">${v === "all" ? "全部会议/年份" : v}</button>`
                  )
                  .join("")}
               </div>`
            : state.paperMode === "ledger"
            ? `<div class="filter-pills">
                ${[
                  ["all", `全部 (${(ledger.entries || []).length})`],
                  ["venue_2026", `🏆 2026顶会中稿 (${st.venue_2026 || 0})`],
                  ["rejected_2026", `💎 OpenReview未中宝藏 (${st.rejected_2026 || 0})`],
                  ["preprint_2026_h2", `⚡ 2607-2612预印本 (${st.preprint_2026_h2 || 0})`],
                  ["cross_domain_2026", `🌐 2026跨界源头 (${st.cross_domain_2026 || 0})`],
                ]
                  .map(
                    ([k, lbl]) =>
                      `<button class="pill-btn ${state.ledgerCat === k ? "active" : ""}" data-ledger-cat="${k}">${lbl}</button>`
                  )
                  .join("")}
               </div>`
            : ""
        }
      </div>`;

    if (state.paperMode === "ledger") {
      const catMeta = {
        venue_2026: { label: "2026 顶会中稿", badge: "badge-teal" },
        rejected_2026: { label: "OpenReview 未中/撤稿宝藏", badge: "badge-rust" },
        preprint_2026_h2: { label: "2026 下半年预印本", badge: "badge-gold" },
        cross_domain_2026: { label: "2026 跨界降维源头", badge: "badge-indigo" },
      };
      const items = (ledger.entries || []).filter((e) => {
        if (state.ledgerCat !== "all" && e.category !== state.ledgerCat) return false;
        if (!q) return true;
        return `${e.id} ${e.title} ${e.venue} ${e.tldr} ${e.gap_or_insight}`.toLowerCase().includes(q);
      });

      const statsStrip = `
        <div class="checklist-card" style="border-left-color:var(--p2);background:#F4F9F8;border-color:#C5E0DC;">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">
            <div>
              <strong style="font-size:15px;color:var(--p2);">📊 当前全库去重调研论文总量：${st.total_unique || s.papers.length} 篇（其中 2026 年占 ${st.total_2026 || 0} 篇 / ${st.pct_2026 || 0}%）</strong>
              <div class="small muted" style="margin-top:3px;">本地校验 PDF ${st.local_pdf_total || s.papers.length} 篇 + 2026 新增深挖 ${st.ledger_entries || 0} 篇（中稿 ${st.venue_2026 || 0} · OpenReview 未中宝藏 ${st.rejected_2026 || 0} · 2607–2612 预印本 ${st.preprint_2026_h2 || 0} · 跨界源头 ${st.cross_domain_2026 || 0}）</div>
            </div>
            <button type="button" class="btn btn-ghost small" data-open-doc="survey_ledger">📄 打开足迹台账文档</button>
          </div>
        </div>`;

      const ledgerCards = items
        .map((e) => {
          const cm = catMeta[e.category] || { label: e.category, badge: "badge-muted" };
          const isArxiv = /^\d{4}\.\d{4,5}$/.test(e.id || "");
          return `
            <article class="idea-card" style="cursor:default;">
              <div class="idea-top">
                <div class="idea-id-row">
                  <span class="badge ${cm.badge}">${cm.label}</span>
                  <span class="badge badge-muted mono">${esc(e.id)}</span>
                </div>
                <span class="badge badge-gold">${esc(e.venue)}</span>
              </div>
              <h3 class="idea-title" style="font-size:15.5px;">${esc(e.title)}</h3>
              <div class="tldr-box"><strong>一句话看懂：</strong>${renderInline(e.tldr)}</div>
              <div class="idea-kv">
                <div class="idea-kv-row"><strong>盲区 / 拒稿启发 / 发散切入：</strong>${renderInline(e.gap_or_insight)}</div>
              </div>
              ${
                isArxiv
                  ? `<div class="idea-footer">
                      <span class="small muted">年份：${e.year}</span>
                      <a class="btn btn-ghost small" href="https://arxiv.org/abs/${esc(e.id)}" target="_blank" rel="noopener">↗ arXiv 原页</a>
                    </div>`
                  : ""
              }
            </article>`;
        })
        .join("");

      const tracesHtml = (ledger.search_traces || []).length
        ? `
        <section class="section-card" style="margin-top:20px;">
          <div class="section-head">
            <h2 class="section-title">🧭 调研查询足迹日志（方便接续拓展，避免重复搜索）</h2>
            <span class="section-meta">最后更新：${esc(ledger.updated_at || "—")}</span>
          </div>
          <div style="display:flex;flex-direction:column;gap:10px;">
            ${ledger.search_traces
              .map(
                (tr) => `
                <div style="padding:11px 14px;border:1px solid var(--line);border-radius:8px;background:#FAF8F4;">
                  <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
                    <div><span class="idea-id">${esc(tr.id)}</span> · <strong>${esc(tr.scope)}</strong></div>
                    <span class="mono small muted">${esc(tr.date)} · 命中 ${tr.hit_count} 篇</span>
                  </div>
                  <div class="small muted" style="margin-top:4px;">检索词：<span class="mono">${esc((tr.queries || []).join(" | "))}</span></div>
                  <div class="small" style="margin-top:4px;color:var(--ink2);">结论：${esc(tr.conclusion)}</div>
                </div>`
              )
              .join("")}
          </div>
          ${
            (ledger.next_unexplored_gaps || []).length
              ? `<div class="checklist-card" style="margin-top:16px;margin-bottom:0;">
                  <strong style="font-size:14px;color:#7D5510;">📌 下次接续拓展待扫空白区（尚未覆盖）</strong>
                  <ol>${ledger.next_unexplored_gaps.map((g) => `<li>${esc(g)}</li>`).join("")}</ol>
                 </div>`
              : ""
          }
        </section>`
        : "";

      return `${modeTabs}${statsStrip}<div class="idea-grid">${ledgerCards || `<div class="section-card loading-state">无匹配条目</div>`}</div>${tracesHtml}`;
    }

    if (state.paperMode === "survey") {
      const surveyDoc = s.public_docs.find((d) => d.id === "survey");
      return `
        ${modeTabs}
        <section class="section-card">
          <div class="md-body">${renderMarkdown(surveyDoc ? surveyDoc.content : "", "docs/literature/2025_2026_rss_corl_survey.md")}</div>
        </section>`;
    }

    const filtered = s.papers.filter((p) => {
      if (state.paperVenue !== "all" && !`${p.venue} ${p.published}`.toLowerCase().includes(state.paperVenue.toLowerCase())) {
        return false;
      }
      if (!q) return true;
      const zhText = p.zh_summary ? Object.values(p.zh_summary).join(" ") : "";
      return `${p.arxiv_id} ${p.title} ${p.title_zh || ""} ${p.tldr || ""} ${zhText} ${p.venue} ${p.pain_point} ${(p.authors || []).join(" ")} ${p.abstract}`
        .toLowerCase()
        .includes(q);
    });

    const cards = filtered
      .map(
        (p) => `
        <article class="idea-card" style="cursor:default;">
          <div class="idea-top">
            <div class="idea-id-row">
              <span class="badge badge-indigo mono">arXiv:${esc(p.arxiv_id)}</span>
              <span class="badge badge-gold">${esc(p.venue || p.published)}</span>
              ${p.pdf_exists ? `<span class="badge badge-teal">本地 PDF 已就绪</span>` : `<span class="badge badge-muted">未下载 PDF</span>`}
            </div>
            <span class="mono small muted">${esc(p.published)}</span>
          </div>
          <h3 class="idea-title">${esc(p.title_zh || p.title)}</h3>
          ${p.title_zh ? `<div class="paper-en-sub">${esc(p.title)}</div>` : ""}
          <div class="small muted">${esc((p.authors || []).join(", "))}</div>
          ${p.tldr ? `<div class="tldr-box"><strong>一句话看懂：</strong>${renderInline(p.tldr)}</div>` : ""}
          ${
            p.pain_point
              ? `<div class="idea-kv"><div class="idea-kv-row"><strong>核心痛点与本库关联：</strong>${renderInline(p.pain_point)}</div></div>`
              : ""
          }
          ${renderPaperZhDigest(p, false)}
          ${
            p.linked_ids && p.linked_ids.length
              ? `<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
                  <span class="small muted">触发/关联：</span>
                  ${p.linked_ids
                    .map((lid) => `<button type="button" class="pill-btn" data-open-idea="${esc(lid)}">${esc(lid)} →</button>`)
                    .join("")}
                 </div>`
              : ""
          }
          ${
            p.abstract
              ? `<details style="font-size:12.5px;color:var(--muted);">
                  <summary style="cursor:pointer;font-weight:600;color:var(--p3);">展开英文原文摘要 (Abstract)</summary>
                  <p style="margin-top:8px;line-height:1.65;color:var(--ink2);">${esc(p.abstract)}</p>
                 </details>`
              : ""
          }
          <div class="idea-footer">
            <a class="btn btn-ghost small" href="${esc(p.arxiv_url)}" target="_blank" rel="noopener">↗ arXiv 原页</a>
            ${
              p.pdf_exists
                ? `<a class="btn btn-primary small" href="/api/file?path=${encodeURIComponent(p.pdf_path)}" target="_blank" rel="noopener">📖 浏览器直读 PDF</a>`
                : `<span class="small muted">运行 papers/download_papers.py 下载</span>`
            }
          </div>
        </article>`
      )
      .join("");

    return `${modeTabs}<div class="idea-grid">${cards || `<div class="section-card loading-state">没有匹配的论文</div>`}</div>`;
  }

  // -------------------------------------------------------------------------
  // View 5: Public Docs & Playbook
  // -------------------------------------------------------------------------
  function renderDocsView() {
    const docs = state.snap.public_docs || [];
    const cur = docs.find((d) => d.id === state.docSelectedId) || docs[0];
    if (!cur) return `<div class="section-card loading-state">暂无公共文档</div>`;

    const side = `
      <div class="side-list">
        <div class="side-group-title">公共文档与交接中心</div>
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
              <div class="section-meta"><span class="mono">${esc(cur.path)}</span> · 最后更新 ${esc(cur.updated_at)}</div>
            </div>
            <a class="btn btn-ghost small" href="/api/file?path=${encodeURIComponent(cur.path)}" target="_blank" rel="noopener">查看原始 Markdown</a>
          </div>
          <div class="md-body">${renderMarkdown(cur.content, cur.path)}</div>
        </article>
      </div>`;
  }

  // -------------------------------------------------------------------------
  // View 6: Review Queue & Export
  // -------------------------------------------------------------------------
  function renderReviewsView() {
    const all = findAllIdeas();
    const reviewed = all.filter((x) => x.review.decision !== "pending" || x.review.comment);
    const pending = all.filter((x) => x.review.decision === "pending" && !x.review.comment);

    const grouped = ["approved", "revision", "hold", "rejected", "pending"].map((dec) => ({
      dec,
      items: reviewed.filter((x) => x.review.decision === dec),
    }));

    const summaryMd = buildReviewExportMarkdown();

    return `
      <div class="grid-2" style="margin-bottom:20px;">
        <section class="section-card" style="margin-bottom:0;">
          <div class="section-head">
            <h2 class="section-title">已审核与已批注清单 (${reviewed.length})</h2>
            <button class="btn btn-teal small" id="btnCopyExportInline">📋 复制审核指令</button>
          </div>
          ${
            reviewed.length
              ? grouped
                  .filter((g) => g.items.length)
                  .map(
                    (g) => `
                    <div style="margin-bottom:14px;">
                      <div style="margin-bottom:8px;">${decisionBadge(g.dec)} <span class="small muted">(${g.items.length} 项)</span></div>
                      <div style="display:flex;flex-direction:column;gap:8px;">
                        ${g.items
                          .map(
                            (it) => `
                            <div class="idea-card decision-${it.review.decision}" style="padding:12px 14px;" data-open-idea="${esc(it.id)}">
                              <div class="idea-top">
                                <div class="idea-id-row">
                                  <span class="idea-id">${esc(it.id)}</span>
                                  ${it.review.priority ? `<span class="badge badge-rust">${esc(it.review.priority)}</span>` : ""}
                                  <strong style="font-size:14px;">${esc(it.title)}</strong>
                                </div>
                                <span class="mono small muted">${esc(it.review.updated_at)}</span>
                              </div>
                              ${it.review.comment ? `<div class="review-comment-preview">${esc(it.review.comment)}</div>` : ""}
                            </div>`
                          )
                          .join("")}
                      </div>
                    </div>`
                  )
                  .join("")
              : `<div class="loading-state">尚未对任何 Idea 提交审核意见。点击任意 Idea 卡片即可快速批准、要求补充或否决止损。</div>`
          }
        </section>

        <section class="section-card" style="margin-bottom:0;">
          <div class="section-head">
            <h2 class="section-title">待审核队列 (${pending.length})</h2>
            <span class="section-meta">点击条目立即打开审核抽屉</span>
          </div>
          <div style="display:flex;flex-direction:column;gap:8px;max-height:520px;overflow-y:auto;">
            ${pending
              .map(
                (it) => `
                <div class="side-item" style="border:1px solid var(--line);" data-open-idea="${esc(it.id)}">
                  <div class="side-item-head">
                    <span class="idea-id">${esc(it.id)}</span>
                    ${poolBadge(it.pool)}
                  </div>
                  <div class="side-item-title">${esc(it.title)}</div>
                  <div class="side-item-sub">${esc((it.source_raw || it.highlights || "").slice(0, 80))}</div>
                </div>`
              )
              .join("")}
          </div>
        </section>
      </div>

      <section class="section-card">
        <div class="section-head">
          <h2 class="section-title">可粘贴给 Agent 的 Markdown 审核指令预览</h2>
          <button class="btn btn-primary small" id="btnCopyExportBottom">📋 一键复制到剪贴板</button>
        </div>
        <pre style="margin:0;white-space:pre-wrap;background:#23211E;color:#F4EFE6;padding:16px;border-radius:8px;font-family:var(--font-mono);font-size:12.5px;">${esc(summaryMd)}</pre>
      </section>`;
  }

  function buildReviewExportMarkdown() {
    const all = findAllIdeas();
    const reviewed = all.filter((x) => x.review.decision !== "pending" || x.review.comment);
    if (!reviewed.length) {
      return "# Auto-Research 审核指令\n\n（当前尚未在前端标记任何审核结论或批注）";
    }
    const lines = [
      `# Auto-Research 科研审核与推进指令（${state.snap.generated_at}）`,
      "",
    ];
    for (const dec of ["approved", "revision", "hold", "rejected", "pending"]) {
      const items = reviewed.filter((x) => x.review.decision === dec);
      if (!items.length) continue;
      const meta = DECISION_META[dec];
      lines.push(`## ${meta.icon} ${meta.label} (${items.length})`);
      for (const it of items) {
        const prio = it.review.priority ? `[${it.review.priority}] ` : "";
        const catTag = it.primary_category ? `[${it.primary_category.icon} ${it.primary_category.label}] ` : "";
        lines.push(`- **${it.id}** ${catTag}${prio}${it.title}`);
        if (it.review.comment) lines.push(`  - 审核意见：${it.review.comment}`);
      }
      lines.push("");
    }
    return lines.join("\n");
  }

  // -------------------------------------------------------------------------
  // Inline Review Form (used in Drawer & Experiment Review Tab)
  // -------------------------------------------------------------------------
  function renderInlineReviewForm(item) {
    const rv = item.review || { decision: "pending", priority: "", comment: "", updated_at: "" };
    const decBtns = Object.entries(DECISION_META)
      .map(
        ([k, m]) => `
        <button type="button" class="dec-btn ${rv.decision === k ? `selected-${k}` : ""}" data-form-dec="${k}">
          ${m.icon} ${m.label}
        </button>`
      )
      .join("");
    const prioBtns = ["", "P0", "P1", "P2"]
      .map(
        (p) => `
        <button type="button" class="pill-btn ${rv.priority === p ? "active" : ""}" data-form-prio="${p}">
          ${p || "无优先级"}
        </button>`
      )
      .join("");

    return `
      <div class="review-box" data-review-form="${esc(item.id)}" data-review-type="${esc(item.pool || "idea")}" data-cur-dec="${esc(rv.decision)}" data-cur-prio="${esc(rv.priority)}">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
          <strong style="font-family:var(--font-serif);font-size:15.5px;">审核结论与监督批注</strong>
          <span class="mono small muted">${rv.updated_at ? `上次保存：${esc(rv.updated_at)}` : "尚未审核"}</span>
        </div>
        <div class="review-decisions">${decBtns}</div>
        <div style="display:flex;align-items:center;gap:8px;margin-bottom:10px;flex-wrap:wrap;">
          <span class="small muted">优先级：</span>
          ${prioBtns}
        </div>
        <textarea class="review-textarea" placeholder="写下你的审核意见、质疑点、下一步实验要求或止损理由（会自动持久化到本地 SQLite）...">${esc(rv.comment)}</textarea>
        <div class="review-actions">
          <span class="small muted">保存后不改写原仓库 Markdown，可随时导出指令</span>
          <button type="button" class="btn btn-teal" data-save-review="${esc(item.id)}">✓ 保存审核结果</button>
        </div>
      </div>`;
  }

  // -------------------------------------------------------------------------
  // Drawer: Idea Detail / Paper Detail / JSON & File Preview
  // -------------------------------------------------------------------------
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

  function renderTagEditor(item) {
    const cats = (state.snap && state.snap.categories) || [];
    if (!cats.length) return "";
    const curPrim = item.primary_category_id || "";
    const curSecs = (item.secondary_categories || []).map((c) => c.id);
    return `
      <details class="tag-editor" data-tag-editor="${esc(item.id)}" data-cur-prim="${esc(curPrim)}" data-cur-secs="${esc(curSecs.join(","))}">
        <summary>🏷️ 调整该 Idea 的大类方向标签（点击展开，即时保存到本地配置）</summary>
        <div class="tag-editor-body">
          <div>
            <div class="small muted" style="margin-bottom:5px;">主方向大类（单选）：</div>
            <div class="tag-opt-row">
              ${cats
                .map(
                  (c) => `
                  <button type="button" class="cat-pill tone-${esc(c.tone || "indigo")} ${curPrim === c.id ? "active" : ""}" data-tag-prim="${esc(c.id)}">
                    ${esc(c.icon)} ${esc(c.label)}
                  </button>`
                )
                .join("")}
            </div>
          </div>
          <div>
            <div class="small muted" style="margin-bottom:5px;">跨界副标签（可多选）：</div>
            <div class="tag-opt-row">
              ${cats
                .map(
                  (c) => `
                  <button type="button" class="pill-btn ${curSecs.includes(c.id) ? "active" : ""}" data-tag-sec="${esc(c.id)}">
                    ${esc(c.icon)} ${esc(c.short || c.label)}
                  </button>`
                )
                .join("")}
            </div>
          </div>
          <div style="display:flex;justify-content:flex-end;">
            <button type="button" class="btn btn-primary small" data-save-tags="${esc(item.id)}">保存大类标签</button>
          </div>
        </div>
      </details>`;
  }

  async function openIdeaDrawer(ideaId) {
    const item = findIdeaById(ideaId);
    if (!item) return;

    const head = `
      <div class="idea-id-row" style="margin-bottom:6px;">
        <span class="idea-id">${esc(item.id)}</span>
        ${poolBadge(item.pool)}
        ${stageBadge(item)}
        ${decisionBadge(item.review.decision)}
      </div>
      <div style="margin-bottom:6px;">${renderCategoryChips(item, { showKeywords: true })}</div>
      <div style="font-family:var(--font-serif);font-size:19px;font-weight:700;line-height:1.35;">${esc(item.title)}</div>`;

    let detailSections = "";

    // Highlight falsification banner & misjudgment core right at top
    if (item.is_falsified) {
      detailSections += renderFalsifiedBanner(item);
      detailSections += renderMisjudgmentBox(item);
    }

    // Review box right at the top for fast auditing
    detailSections += renderInlineReviewForm(item);
    detailSections += renderTagEditor(item);

    // Quick jump to experiment report if available
    if (item.pool === "validation" || item.pool === "vla_track" || item.pool === "bench_rua") {
      detailSections += `
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button type="button" class="btn btn-primary small" data-jump-exp="${esc(item.id)}">📊 打开完整实验报告与脚本 →</button>
          ${
            item.transit_html
              ? `<a class="btn btn-ghost small" href="/api/transit?name=${encodeURIComponent(item.transit_html_name)}" target="_blank" rel="noopener">↗ 打开 Report-Transit 监控页</a>`
              : ""
          }
        </div>`;
    }

    // Core Problem / Mechanism summary
    if (item.pool === "contrarian") {
      detailSections += `
        <div class="section-card" style="margin-bottom:0;">
          <h3 style="margin:0 0 10px;">🗡️ 剑走偏锋档案（含发散参考路径与防假象验法）</h3>
          <div class="tldr-box" style="margin-bottom:10px;"><strong>打破的新权衡轴：</strong>${renderInline(item.tradeoff_axis)}</div>
          <div class="md-body">${renderMarkdown(item.raw_md, "docs/IDEATION_DIVERGENCE_AND_CONTRARIAN_POOL.md")}</div>
        </div>`;
    } else if (item.pool === "bench_rua") {
      detailSections += `
        <div class="section-card" style="margin-bottom:0;">
          <h3 style="font-family:var(--font-serif);margin:0 0 10px;">🆕 新立项 / RUA 队列课题档案</h3>
          <div class="tldr-box" style="margin-bottom:10px;"><strong>一句话核心：</strong>${renderInline(item.one_liner)}</div>
          <div class="idea-kv" style="margin-bottom:12px;">
            <div class="idea-kv-row"><strong>当前进展与门禁：</strong>${renderInline(item.highlights)}</div>
            <div class="idea-kv-row"><strong>实验目录：</strong><span class="mono small">${esc(item.exp_dir || item.source_file)}</span></div>
          </div>
          ${item.raw_md ? `<div class="md-body">${renderMarkdown(item.raw_md, item.source_file || "")}</div>` : ""}
        </div>`;
    } else if (item.pool === "reference") {
      detailSections += `
        <div class="section-card" style="margin-bottom:0;">
          <h3 style="font-family:var(--font-serif);margin:0 0 10px;">核心想法与机理拆解</h3>
          ${item.one_liner ? `<blockquote>${renderInline(item.one_liner)}</blockquote>` : ""}
          <div class="idea-kv">
            <div class="idea-kv-row"><strong>来源痛点：</strong>${renderInline(item.pain_source || item.source_raw)}</div>
            <div class="idea-kv-row"><strong>未解本质：</strong>${renderInline(item.essence || item.novelty_angle)}</div>
            <div class="idea-kv-row"><strong>突破切入点：</strong>${renderInline(item.entry_point || "—")}</div>
          </div>
          ${
            item.scores
              ? `<div style="margin-top:14px;">
                  <div style="display:flex;justify-content:space-between;align-items:center;">
                    <strong>候选选题 6 维评分</strong>
                    <span class="score-pill">${item.scores.total} / 30 分 · ${esc(item.scores.priority)}</span>
                  </div>
                  ${renderScoreBars(item.scores)}
                </div>`
              : ""
          }
          ${
            item.hypotheses && item.hypotheses.length
              ? `<div style="margin-top:14px;">
                  <strong>可证伪先导假设（Pilot 门禁）</strong>
                  <ul style="padding-left:18px;margin:6px 0 0;font-size:13.5px;">
                    ${item.hypotheses.map((h) => `<li><strong>${esc(h.id)}</strong>：${esc(h.text)}</li>`).join("")}
                  </ul>
                </div>`
              : ""
          }
        </div>`;
    } else if (item.pool === "validation") {
      detailSections += `
        <div class="section-card" style="margin-bottom:0;">
          <h3 style="font-family:var(--font-serif);margin:0 0 10px;">门禁进展与推进卡片</h3>
          ${renderGates(item.gates)}
          <div class="md-body">${renderMarkdown(item.card_md, "docs/pools/validation_problem_pool.md")}</div>
        </div>`;
    } else {
      detailSections += `
        <div class="section-card" style="margin-bottom:0;">
          <h3 style="font-family:var(--font-serif);margin:0 0 10px;">VLA 实战线摘要</h3>
          <div class="idea-kv">
            <div class="idea-kv-row"><strong>最新硬实测：</strong>${esc(item.highlights)}</div>
            <div class="idea-kv-row"><strong>算力与费用：</strong>${esc(item.cost || "—")}</div>
            <div class="idea-kv-row"><strong>归档资产：</strong>${item.json_count} 份结果 JSON · ${item.figures.length} 张 300-DPI 论文图 · ${item.manuscripts.length} 套 LaTeX 初稿</div>
          </div>
        </div>`;
    }

    // Source Papers section
    if (item.papers && item.papers.length) {
      detailSections += `
        <div class="section-card" style="margin-bottom:0;">
          <h3 style="font-family:var(--font-serif);margin:0 0 10px;">出处与关联论文 (${item.papers.length} 篇)</h3>
          <div style="display:flex;flex-direction:column;gap:8px;">
            ${item.papers
              .map((p) => {
                const full = findPaperById(p.arxiv_id) || p;
                return `
                  <div style="padding:10px 12px;border:1px solid var(--line);border-radius:8px;background:#FAF8F4;">
                    <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;">
                      <span class="badge badge-indigo mono">arXiv:${esc(full.arxiv_id)}</span>
                      <span class="small muted">${esc(full.venue || "")}</span>
                    </div>
                    <div style="font-weight:700;margin:4px 0;font-size:14px;">${esc(full.title_zh || full.title)}</div>
                    ${full.title_zh ? `<div class="small muted" style="margin-bottom:4px;">${esc(full.title)}</div>` : ""}
                    ${full.tldr ? `<div class="small" style="color:var(--ink);margin-bottom:6px;"><strong>一句话看懂：</strong>${renderInline(full.tldr)}</div>` : ""}
                    ${full.pain_point ? `<div class="small" style="color:var(--ink2);margin-bottom:6px;">${renderInline(full.pain_point)}</div>` : ""}
                    <div style="display:flex;gap:8px;">
                      <button type="button" class="btn btn-ghost small" data-open-paper="${esc(full.arxiv_id)}">查看中文精要 & 摘要</button>
                      ${
                        full.pdf_exists
                          ? `<a class="btn btn-primary small" href="/api/file?path=${encodeURIComponent(full.pdf_path)}" target="_blank" rel="noopener">📖 本地 PDF</a>`
                          : ""
                      }
                    </div>
                  </div>`;
              })
              .join("")}
          </div>
        </div>`;
    }

    // Review history placeholder (async fill)
    detailSections += `
      <div class="section-card" style="margin-bottom:0;">
        <h3 style="font-family:var(--font-serif);margin:0 0 8px;">审核历史记录</h3>
        <div id="drawerReviewLogs" class="small muted">加载中...</div>
      </div>`;

    openDrawer(head, detailSections);

    try {
      const resp = await fetch(`/api/review-logs?item_id=${encodeURIComponent(item.id)}&limit=12`);
      const data = await resp.json();
      const box = $("drawerReviewLogs");
      if (!box) return;
      if (!data.logs || !data.logs.length) {
        box.innerHTML = `<span class="muted">暂无历史审核记录</span>`;
      } else {
        box.innerHTML = data.logs
          .map(
            (lg) => `
            <div style="padding:7px 0;border-bottom:1px dashed var(--line);">
              ${decisionBadge(lg.decision)}
              ${lg.priority ? `<span class="badge badge-rust">${esc(lg.priority)}</span>` : ""}
              <span class="mono small muted" style="margin-left:6px;">${esc(lg.created_at)}</span>
              ${lg.comment ? `<div style="margin-top:4px;color:var(--ink2);">${esc(lg.comment)}</div>` : ""}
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
        <span class="badge badge-indigo mono">arXiv:${esc(p.arxiv_id)}</span>
        <span class="badge badge-gold">${esc(p.venue || p.published)}</span>
      </div>
      <div style="font-size:18px;font-weight:700;line-height:1.35;">${esc(p.title_zh || p.title)}</div>
      ${p.title_zh ? `<div class="small muted" style="margin-top:3px;">${esc(p.title)}</div>` : ""}`;
    const body = `
      <div class="section-card" style="margin-bottom:0;display:flex;flex-direction:column;gap:12px;">
        <div class="small muted">作者：${esc((p.authors || []).join(", "))} · 发布：${esc(p.published)}</div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          ${
            p.pdf_exists
              ? `<a class="btn btn-primary small" href="/api/file?path=${encodeURIComponent(p.pdf_path)}" target="_blank" rel="noopener">📖 浏览器直接阅读本地 PDF</a>`
              : ""
          }
          <a class="btn btn-ghost small" href="${esc(p.arxiv_url)}" target="_blank" rel="noopener">↗ 打开 arXiv 官方页面</a>
        </div>
        ${p.tldr ? `<div class="tldr-box"><strong>一句话看懂：</strong>${renderInline(p.tldr)}</div>` : ""}
        ${renderPaperZhDigest(p, true)}
        ${
          p.pain_point
            ? `<div class="idea-kv">
                <div class="idea-kv-row"><strong>核心痛点与本库关联：</strong>${renderInline(p.pain_point)}</div>
               </div>`
            : ""
        }
        ${
          p.linked_ids && p.linked_ids.length
            ? `<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
                <span class="small muted">关联 Idea：</span>
                ${p.linked_ids.map((id) => `<button type="button" class="pill-btn" data-open-idea="${esc(id)}">${esc(id)} →</button>`).join("")}
               </div>`
            : ""
        }
        <details style="font-size:13px;color:var(--muted);">
          <summary style="cursor:pointer;font-weight:600;color:var(--p3);">展开英文原文摘要 (arXiv Abstract)</summary>
          <p style="font-size:13.5px;line-height:1.7;color:var(--ink2);margin:8px 0 0;">${esc(p.abstract || "暂无摘要")}</p>
        </details>
      </div>`;
    openDrawer(head, body);
  }

  async function openJsonPreviewDrawer(relPath) {
    openDrawer(
      `<div class="mono" style="font-weight:700;">${esc(relPath)}</div><div class="small muted">结构化 JSON 摘要预览</div>`,
      `<div class="loading-state">正在读取 JSON...</div>`
    );
    try {
      const resp = await fetch(`/api/json-preview?path=${encodeURIComponent(relPath)}`);
      const data = await resp.json();
      if (!data.ok) throw new Error(data.error || "读取失败");
      $("drawerBody").innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <span class="small muted">文件大小：${data.size_kb} KB（长数组已自动摘要折叠）</span>
          <a class="btn btn-ghost small" href="/api/file?path=${encodeURIComponent(relPath)}" target="_blank" rel="noopener">打开完整原始 JSON ↗</a>
        </div>
        <pre style="margin:0;white-space:pre-wrap;background:#23211E;color:#F4EFE6;padding:14px;border-radius:8px;font-family:var(--font-mono);font-size:12px;">${esc(JSON.stringify(data.summary, null, 2))}</pre>`;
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
      `<div class="loading-state">正在加载文件内容...</div>`
    );
    try {
      const resp = await fetch(`/api/file?path=${encodeURIComponent(relPath)}`);
      if (!resp.ok) throw new Error("文件不存在或不允许读取");
      const text = await resp.text();
      if (ext === "md") {
        $("drawerBody").innerHTML = `<div class="section-card md-body">${renderMarkdown(text, relPath)}</div>`;
      } else {
        $("drawerBody").innerHTML = `<pre style="margin:0;white-space:pre-wrap;background:#23211E;color:#F4EFE6;padding:14px;border-radius:8px;font-family:var(--font-mono);font-size:12px;">${esc(text.slice(0, 60000))}</pre>`;
      }
    } catch (e) {
      $("drawerBody").innerHTML = `<div class="section-card">加载失败：${esc(e.message)}</div>`;
    }
  }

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
      showToast(`已更新 ${itemId} 的大类标签`);
      await loadSnapshot(false);
      if (!$("detailDrawer").classList.contains("hidden") && $("drawerBody").querySelector(`[data-tag-editor="${itemId}"]`)) {
        openIdeaDrawer(itemId);
      }
    } catch (e) {
      showToast(`保存标签失败：${e.message}`);
    }
  }

  // -------------------------------------------------------------------------
  // Save Review API
  // -------------------------------------------------------------------------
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
      showToast(`已保存 ${itemId} 的审核结果（${DECISION_META[decision].label}）`);
      await loadSnapshot(false);
      // If drawer is currently open for this item, refresh it
      if (!$("detailDrawer").classList.contains("hidden") && $("drawerBody").querySelector(`[data-review-form="${itemId}"]`)) {
        openIdeaDrawer(itemId);
      }
    } catch (e) {
      showToast(`保存失败：${e.message}`);
    }
  }

  // -------------------------------------------------------------------------
  // Lightbox
  // -------------------------------------------------------------------------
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
  // Unified 35-Idea Master Ledger & SAC Forensic Audit View
  // -------------------------------------------------------------------------
  function _renderSealedVaultCard() {
    const vault = state.snap.sealed_vault || [];
    if (!vault.length) return "";
    const rows = vault.map((v) => {
      const ok = !!v.sha256_match;
      const sha = v.actual_sha256 || v.sha256 || "MISSING";
      return `
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;padding:10px 12px;border-radius:10px;background:#f8fafc;border:1px solid ${ok ? "#99f6e4" : "#fecdd3"};margin-top:8px;flex-wrap:wrap;">
          <div style="flex:1;min-width:260px;">
            <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
              <span class="mono id-pill">${esc(v.id)}</span>
              <span class="badge badge-teal">🔒 只读封版</span>
              <span class="badge badge-muted">${esc(v.track || "")}</span>
              <span class="mono small muted">commit ${esc(v.commit || "")}</span>
            </div>
            <div style="font-weight:600;margin-top:4px;color:#0f172a;">${esc(v.title || "")}</div>
            <div style="font-size:12.5px;color:#475569;margin-top:2px;">${esc(v.summary || "")}</div>
            <div class="mono small" style="margin-top:4px;color:#334155;word-break:break-all;">PDF: ${esc(v.pdf_path || "")} ${v.size_kb ? `(${v.size_kb} KB)` : ""}</div>
            <div class="mono small" style="margin-top:2px;color:${ok ? "#0f766e" : "#be123c"};word-break:break-all;">SHA-256: ${esc(sha)} ${ok ? "✓ 校验一致" : "✗ 校验异常"}</div>
          </div>
          <div>
            ${v.exists ? `<a class="btn btn-ghost small" href="/api/file?path=${encodeURIComponent(v.pdf_path)}" target="_blank" rel="noopener">打开封版 PDF</a>` : `<span class="badge badge-danger">PDF 缺失</span>`}
          </div>
        </div>`;
    }).join("");
    return `
      <section class="section-card" style="margin-bottom:16px;border-left:4px solid #0f766e;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
          <div>
            <h2 class="section-title" style="margin:0;">🔒 ICML 2027 只读封版保护区（唯一 ${vault.length} 篇 SAC 终审绿灯）</h2>
            <div class="muted small" style="margin-top:3px;">严禁修改以下 3 篇封版目录与 PDF；其余未获 SAC 终审绿灯项目严禁使用 Ready / 王牌 / 大满贯等夸大标签。</div>
          </div>
          <button type="button" class="btn btn-ghost small" data-open-doc="playbook">📜 查看 PLAYBOOK §11 五道硬门禁</button>
        </div>
        ${rows}
      </section>`;
  }

  function _masterBucket(item) {
    const lv = String(item.evidence_level || "");
    if (lv === "L5" || item.status === "SAC_GREEN_LIT_SEALED") return "green";
    if (lv === "L4") return "yellow";
    if (lv === "L3" || item.status === "L3_REWORK_REQUIRED_FROZEN_GPU") return "yellow";
    if (lv === "L0_FALSIFIED" || item.status === "FALSIFIED_STOPPED") return "red";
    const v = String(item.sac_verdict || "") + " " + String(item.live_status || "");
    if (/止损|无效实验|出局|证伪|淘汰|红灯/.test(v)) return "red";
    if (/主推|必保|绿灯封版|高优主攻/.test(v)) return "green";
    if (/待返工|熔断|备选|条件|修复/.test(v)) return "yellow";
    return "pending";
  }

  function renderMasterLedgerView() {
    const ml = state.snap.master_ledger || {};
    const rawIdeas = ml.ideas || [];
    const convs = ml.conversations || [];
    if (!rawIdeas.length) {
      return `<div class="section-card">尚未检测到 <code>docs/ideas/master_idea_ledger.json</code>，请等待总控同步后点击「刷新仓库」。</div>`;
    }

    const q = (state.search || "").trim().toLowerCase();
    const counts = { all: rawIdeas.length, green: 0, yellow: 0, pending: 0, red: 0 };
    const enriched = rawIdeas.map((it) => {
      const b = _masterBucket(it);
      counts[b]++;
      return { ...it, _bucket: b };
    });

    const filtered = enriched.filter((it) => {
      if (state.masterFilter !== "all" && it._bucket !== state.masterFilter) return false;
      if (!q) return true;
      const hay = [it.id, it.name, it.pool, it.category, it.source_conv, it.evidence_level, it.live_status, it.sac_verdict, it.core_thesis, it.latest_metrics, it.key_metrics, (Array.isArray(it.sac_flags) ? it.sac_flags.join(" ") : it.sac_flags || ""), it.minimal_fix].join(" ").toLowerCase();
      return hay.includes(q);
    });

    const lvRank = { L5: 0, L4: 1, L3: 2, L2: 3, L1: 4, L1_RESERVE: 5, L0_FALSIFIED: 6 };
    const rankOrd = { green: 0, yellow: 1, pending: 2, red: 3 };
    filtered.sort((a, b) => {
      const ra = lvRank[a.evidence_level] ?? (rankOrd[a._bucket] * 2);
      const rb = lvRank[b.evidence_level] ?? (rankOrd[b._bucket] * 2);
      return ra - rb || String(a.id).localeCompare(String(b.id));
    });

    const pill = (key, label, cnt, tone = "") =>
      `<button type="button" class="tab-btn ${state.masterFilter === key ? "active" : ""} ${tone}" data-master-filter="${key}">${label} <span class="tab-cnt">${cnt}</span></button>`;

    const convChips = convs.map((c) =>
      `<span class="badge badge-muted" title="${esc(c.status)}">💬 ${esc(String(c.id || "").slice(0, 8))} · ${esc(c.role)}</span>`
    ).join(" ");

    const cards = filtered.map((it) => {
      const isRed = it._bucket === "red";
      const isL5 = it.evidence_level === "L5";
      const isL3 = it.evidence_level === "L3";
      const badgeCls = isL5 ? "badge-teal" : (isRed ? "badge-danger" : (it._bucket === "yellow" ? "badge-gold" : "badge-indigo"));
      const flags = Array.isArray(it.sac_flags) ? it.sac_flags : (it.sac_flags ? [it.sac_flags] : []);
      const flagsHtml = flags.length
        ? `<div style="margin-top:8px;padding:8px 10px;border-radius:8px;background:#fff1f2;border:1px solid #fecdd3;color:#9f1239;font-size:13px;"><strong>🚨 SAC 审计核查要点：</strong><ul style="margin:4px 0 0 18px;padding:0;">${flags.map((f) => `<li>${esc(f)}</li>`).join("")}</ul></div>`
        : "";
      const fixHtml = it.minimal_fix
        ? `<div style="margin-top:6px;padding:8px 10px;border-radius:8px;background:#f0fdfa;border:1px solid #99f6e4;color:#115e59;font-size:13px;"><strong>🔧 处置 / 整改要求：</strong>${esc(it.minimal_fix)}</div>`
        : "";
      const metricText = it.latest_metrics || it.key_metrics || "";
      return `
        <article class="idea-card ${isRed ? "falsified-card" : ""}" style="${isRed ? "border-left:4px solid #dc2626;background:#fff8f8;" : (isL5 ? "border-left:4px solid #0f766e;" : (isL3 ? "border-left:4px solid #d97706;background:#fffbeb;" : ""))}">
          <div class="card-top">
            <div class="card-id-row">
              <span class="mono id-pill">${esc(it.id)}</span>
              ${it.evidence_level ? `<span class="badge ${badgeCls}">${esc(it.evidence_level)}</span>` : ""}
              <span class="badge badge-muted">${esc(it.pool || "")}</span>
              <span class="badge badge-indigo">${esc(it.category || "")}</span>
              <span class="badge ${badgeCls}">${esc(it.sac_verdict || it.live_status || "待审")}</span>
            </div>
            <div class="mono small muted">${esc(it.target_venue || "")} · 源:${esc(String(it.source_conv || "").slice(0, 8))}</div>
          </div>
          <h3 class="card-title">${esc(it.name)}</h3>
          <p class="card-desc">${esc(it.core_thesis || "")}</p>
          ${metricText ? `<div class="card-meta-line" style="font-size:13px;color:#334155;margin-top:6px;"><strong>📊 核实指标：</strong>${esc(metricText)}</div>` : ""}
          <details class="digest-box" style="margin-top:8px;" ${isRed ? "" : "open"}>
            <summary>展开 SAC 审校细则、处置清单与预算 (${esc(it.live_status || "—")})</summary>
            <div class="digest-body" style="padding-top:6px;">
              <div style="font-size:13px;color:#475569;"><strong>ICML 适配：</strong>${esc(it.icml_fit || "—")} &nbsp;|&nbsp; <strong>5 周可行：</strong>${esc(it.icml_5wk || "—")} &nbsp;|&nbsp; <strong>预算：</strong>${esc(it.budget_cny ?? "—")}</div>
              ${flagsHtml}
              ${fixHtml}
            </div>
          </details>
        </article>
      `;
    }).join("");

    return `
      ${_renderSealedVaultCard()}
      <section class="section-card" style="margin-bottom:16px;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
          <div>
            <h2 class="section-title" style="margin:0;">🏛️ 全对话 35 条具身 Idea 统一总台账（唯一事实源 · SAC 终审同步）</h2>
            <div class="muted small" style="margin-top:4px;">截止：${esc(ml.deadline || "ICML 2027")} · 更新：${esc(ml.updated_at || "—")} · 总控：<code>${esc(String(ml.coordinator_conv_id || "").slice(0, 8))}</code> · SAC 审计：<code>${esc(String(ml.auditor_conv_id || "").slice(0, 8))}</code></div>
          </div>
          <button type="button" class="btn btn-ghost small" data-open-doc="master_idea_ledger">📄 阅读完整 Markdown 总台账</button>
        </div>
        ${ml.summary_note ? `<div style="margin-top:10px;padding:10px 12px;border-radius:8px;background:#f1f5f9;color:#0f172a;font-size:13px;">${esc(ml.summary_note)}</div>` : ""}
        <div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:10px;">${convChips}</div>
      </section>

      <div class="filter-bar" style="margin-bottom:14px;">
        <div class="tabs-row">
          ${pill("all", "全部 35 题", counts.all)}
          ${pill("green", "🔒 L5 绿灯封版", counts.green)}
          ${pill("yellow", "🔥 L4主攻 / ⚠️ L3返工", counts.yellow)}
          ${pill("pending", "🟠 L2/L1 熔断与储备", counts.pending)}
          ${pill("red", "⛔ L0 止损/无效冻结（置底）", counts.red)}
        </div>
      </div>

      <div class="card-grid">${cards || '<div class="section-card">当前筛选下无匹配条目。</div>'}</div>
    `;
  }

  // -------------------------------------------------------------------------
  // Main Render & Data Fetch
  // -------------------------------------------------------------------------
  function render() {
    if (!state.snap) return;
    const vm = VIEW_META[state.view] || VIEW_META.overview;
    $("pageHeading").textContent = vm.title;
    $("pageSub").textContent = vm.sub;

    // Sidebar badges & meta
    const k = state.snap.kpis;
    if ($("badgeMaster")) $("badgeMaster").textContent = k.master_total || 35;
    $("badgePending").textContent = k.pending_review;
    $("badgeExp").textContent = k.val_total + k.vla_total + (k.bench_rua_total || 0);
    $("badgePapers").textContent = k.survey_total || k.papers_total;
    $("badgeApproved").textContent = k.approved_review;
    $("gitBranch").textContent = state.snap.git.branch || "main";
    $("lastSyncTime").textContent = state.snap.generated_at.slice(11);

    $("dotGpu").classList.toggle("online", !!state.snap.services?.gpu_manager?.online);
    $("dotPr").classList.toggle("online", !!state.snap.services?.pr_tracker?.online);
    $("dotTransit").classList.toggle("online", !!state.snap.services?.report_transit?.online);

    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === state.view);
    });

    const area = $("contentArea");
    if (state.view === "overview") area.innerHTML = renderOverview();
    else if (state.view === "master") area.innerHTML = renderMasterLedgerView();
    else if (state.view === "ideas") area.innerHTML = renderIdeasView();
    else if (state.view === "experiments") area.innerHTML = renderExperimentsView();
    else if (state.view === "papers") area.innerHTML = renderPapersView();
    else if (state.view === "docs") area.innerHTML = renderDocsView();
    else if (state.view === "reviews") area.innerHTML = renderReviewsView();
  }

  async function loadSnapshot(notify = false) {
    try {
      const resp = await fetch("/api/snapshot");
      const data = await resp.json();
      if (data.ok === false) throw new Error(data.error || "API error");
      state.snap = data;
      render();
      if (notify) showToast("已重新扫描仓库最新数据");
    } catch (e) {
      $("contentArea").innerHTML = `<div class="section-card">加载仓库数据失败：${esc(e.message)}</div>`;
    }
  }

  async function copyReviewExport() {
    const md = buildReviewExportMarkdown();
    try {
      await navigator.clipboard.writeText(md);
      showToast("已复制 Markdown 审核指令到剪贴板");
    } catch (_) {
      showToast("剪贴板不可用，请在「审核汇总与指令」页手动复制");
      state.view = "reviews";
      render();
    }
  }

  // -------------------------------------------------------------------------
  // Event Delegation
  // -------------------------------------------------------------------------
  document.addEventListener("click", (ev) => {
    const t = ev.target;

    // 0) Direct jumps to falsified tab or specific public doc
    const jumpFals = t.closest("[data-jump-falsified]");
    if (jumpFals) {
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

    // 0b) Jump directly to a domain category filter (from overview matrix or card chip)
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

    // 0c) Tag editor inside drawer
    const tagPrim = t.closest("[data-tag-prim]");
    if (tagPrim) {
      const ed = tagPrim.closest("[data-tag-editor]");
      if (ed) {
        const val = tagPrim.dataset.tagPrim;
        ed.dataset.curPrim = val;
        ed.querySelectorAll("[data-tag-prim]").forEach((b) => b.classList.toggle("active", b.dataset.tagPrim === val));
        // Remove from secondary if it became primary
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
        if (val === ed.dataset.curPrim) {
          showToast("该项已设为主方向，无需重复设为副标签");
          return;
        }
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

    // 1) Paper chip click or collapsible digest click (stop card bubbling!)
    if (t.closest("[data-stop-card]")) {
      return;
    }
    const paperBtn = t.closest("[data-open-paper]");
    if (paperBtn) {
      ev.stopPropagation();
      openPaperDrawer(paperBtn.dataset.openPaper);
      return;
    }

    // 2) Jump directly to experiment report
    const jumpExp = t.closest("[data-jump-exp]");
    if (jumpExp) {
      ev.stopPropagation();
      closeDrawer();
      state.view = "experiments";
      state.expSelectedKey = jumpExp.dataset.jumpExp;
      state.expInnerTab = "charts";
      state.expReportIdx = 0;
      render();
      window.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }

    // 3) Review form controls (decision / priority / save)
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
        box.querySelectorAll("[data-form-prio]").forEach((b) => {
          b.classList.toggle("active", b.dataset.formPrio === val);
        });
      }
      return;
    }

    const saveBtn = t.closest("[data-save-review]");
    if (saveBtn) {
      const box = saveBtn.closest("[data-review-form]");
      if (box) saveReviewFromBox(box);
      return;
    }

    // 4) JSON / File preview
    const jsonBtn = t.closest("[data-preview-json]");
    if (jsonBtn) {
      ev.preventDefault();
      openJsonPreviewDrawer(jsonBtn.dataset.previewJson);
      return;
    }

    const fileBtn = t.closest("[data-open-file]");
    if (fileBtn) {
      ev.preventDefault();
      openFileDrawer(fileBtn.dataset.openFile);
      return;
    }

    // 5) Lightbox trigger
    const lbBtn = t.closest("[data-lightbox-img]");
    if (lbBtn) {
      openLightbox(lbBtn.dataset.lightboxImg, lbBtn.dataset.lightboxTitle, lbBtn.dataset.lightboxPdf);
      return;
    }

    // 6) Sidebar & inline nav
    const navBtn = t.closest("[data-view], [data-nav]");
    if (navBtn) {
      state.view = navBtn.dataset.view || navBtn.dataset.nav;
      $("sidebar").classList.remove("open");
      render();
      window.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }

    // 7) Idea filters & tabs
    const masterF = t.closest("[data-master-filter]");
    if (masterF) {
      state.masterFilter = masterF.dataset.masterFilter;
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

    // 8) Experiment view selectors
    const selExp = t.closest("[data-select-exp]");
    if (selExp) {
      state.expSelectedKey = selExp.dataset.selectExp;
      state.expReportIdx = 0;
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

    // 9) Paper view selectors
    const paperMode = t.closest("[data-paper-mode]");
    if (paperMode) {
      state.paperMode = paperMode.dataset.paperMode;
      render();
      return;
    }
    const paperVenue = t.closest("[data-paper-venue]");
    if (paperVenue) {
      state.paperVenue = paperVenue.dataset.paperVenue;
      render();
      return;
    }
    const ledgerCat = t.closest("[data-ledger-cat]");
    if (ledgerCat) {
      state.ledgerCat = ledgerCat.dataset.ledgerCat;
      render();
      return;
    }

    // 10) Docs selector
    const selDoc = t.closest("[data-select-doc]");
    if (selDoc) {
      state.docSelectedId = selDoc.dataset.selectDoc;
      render();
      return;
    }

    // 11) Copy export buttons
    if (t.id === "btnCopyExportInline" || t.id === "btnCopyExportBottom") {
      copyReviewExport();
      return;
    }

    // 12) Open Idea drawer
    const ideaCard = t.closest("[data-open-idea]");
    if (ideaCard) {
      openIdeaDrawer(ideaCard.dataset.openIdea);
      return;
    }
  });

  // Topbar controls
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
    if (state.view === "overview" && state.search.trim()) {
      state.view = "ideas";
    }
    render();
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeLightbox();
      closeDrawer();
    }
  });

  // Initial load + gentle 60s background refresh
  loadSnapshot(false);
  setInterval(() => {
    if (document.visibilityState === "visible" && $("detailDrawer").classList.contains("hidden")) {
      loadSnapshot(false);
    }
  }, 60000);
})();
