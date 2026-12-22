(() => {
  'use strict';
  const base = '/api/file?path=_scratch/idea-overview/';
  const storeKey = 'auto.research.reportPins.v1';
  const catalogEl = document.getElementById('idea-report-catalog');

  const ALIAS_TO_LEDGER = {
    CPL: 'NV10-01',
    PRE: 'NV10-02',
    DAM: 'NV10-03',
    DIS: 'NV10-04',
    BUD: 'NV10-05',
    SILENT: 'NV301-01',
    PROBE: 'NV302-01',
  };

  let root = null;
  let view = '';
  let entries = [];
  let detailsByKey = {};
  let search = '';
  let snapRef = null;
  let requested = 0;
  let memoryPins = null;
  let readerState = null; // { key, hash, title }

  function node(tag, cls, text) {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (text !== undefined && text !== null) el.textContent = String(text);
    return el;
  }

  function reportUrl(key, hash = '') {
    return base + key + '.html' + (hash ? '#' + encodeURIComponent(hash) : '');
  }

  function link(key, cls, text, hash = '') {
    const a = node('a', cls, text);
    a.href = reportUrl(key, hash);
    if (!catalogEl) {
      a.target = '_blank';
      a.rel = 'noopener';
    }
    return a;
  }

  function pinned() {
    try {
      const saved = JSON.parse(localStorage.getItem(storeKey));
      if (Array.isArray(saved)) return saved;
    } catch {}
    return memoryPins || entries.filter(([, row]) => row.pinned).map(([k]) => k);
  }

  function togglePin(key, pins) {
    const on = pins.includes(key);
    const next = pins.filter((k) => k !== key);
    if (!on) next.unshift(key);
    memoryPins = next;
    try { localStorage.setItem(storeKey, JSON.stringify(next)); } catch {}
    display();
  }

  function pinButton(key, row, pins) {
    const on = pins.includes(key);
    const b = node('button', 'ir-pin', on ? '取消置顶' : '置顶');
    b.type = 'button';
    b.setAttribute('aria-pressed', String(on));
    b.title = b.textContent + ' · ' + row.title;
    b.onclick = (e) => {
      e.stopPropagation();
      togglePin(key, pins);
    };
    return b;
  }

  function buildLedgerMap(snap) {
    const map = new Map();
    if (!snap) return map;
    const all = Array.isArray(snap.all_ideas) ? snap.all_ideas : [];
    for (const item of all) {
      if (item && item.id) map.set(String(item.id).toUpperCase(), item);
    }
    return map;
  }

  function isLedgerStopped(ledgerItem) {
    if (!ledgerItem) return false;
    if (ledgerItem.is_falsified) return true;
    const blob = `${ledgerItem.status || ''} ${ledgerItem.master_status || ''} ${ledgerItem.evidence_level || ''} ${ledgerItem.sac_status || ''}`.toUpperCase();
    return /L0_FALSIFIED|L0_STOPPED|FALSIFIED_STOPPED|RED_TEAM_KILLED|MERGED_INTO_/.test(blob);
  }

  function isTopicStopped(reportKey, idea, ledgerItem) {
    if (/falsified/i.test(reportKey)) return true;
    if (ledgerItem && isLedgerStopped(ledgerItem)) return true;
    const scope = (idea?.paper?.scope || '').toLowerCase();
    const verdict = (idea?.verdict || '').toLowerCase();
    if (/l0_falsified|l0_stopped|已止损结案|已证伪止损|原机制 l0|已淘汰|沉底归档/.test(scope + ' ' + verdict)) return true;
    return false;
  }

  function stageInfo(idea, stopped) {
    const p = idea?.paper;
    if (stopped) return { cls: 'stopped', text: '已止损 · L0' };
    if (!p || p.stage === null || p.stage === undefined) return { cls: 'p0', text: '待判断' };
    const n = Number(p.stage);
    const labels = ['P0 问题待验', 'P1 现象可靠', 'P2 机制初见效', 'P3 局部强对照', 'P4 论文雏形', 'P5 可建议写作'];
    return { cls: 'p' + Math.max(0, Math.min(5, n)), text: labels[n] || ('P' + n) };
  }

  function firstSentence(text, maxLen = 115) {
    if (!text) return '';
    const clean = String(text).replace(/\s+/g, ' ').trim();
    const idx = clean.indexOf('。');
    const s = idx > 10 && idx < maxLen + 25 ? clean.slice(0, idx + 1) : clean;
    return s.length > maxLen ? s.slice(0, maxLen) + '…' : s;
  }

  function openReader(key, hash, title) {
    readerState = { key, hash: hash || '', title: title || key };
    display();
    window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  function closeReader() {
    readerState = null;
    display();
  }

  function renderReader() {
    const wrap = node('section', 'ir-reader');
    const bar = node('div', 'ir-reader-bar');
    const left = node('div', 'ir-reader-left');
    const back = node('button', 'ir-btn primary', '← 返回 Idea 概览主页');
    back.type = 'button';
    back.onclick = closeReader;
    left.append(back, node('span', 'ir-reader-title', readerState.title));
    const right = node('div', 'ir-hero-actions');
    const ext = link(readerState.key, 'ir-btn ghost', '新标签页打开 ↗', readerState.hash);
    right.append(ext);
    bar.append(left, right);

    const frame = document.createElement('iframe');
    frame.className = 'ir-reader-frame';
    frame.src = reportUrl(readerState.key, readerState.hash);
    frame.title = readerState.title;
    wrap.append(bar, frame);
    root.replaceChildren(wrap);
  }

  function renderTopicCard(item) {
    const { reportKey, reportRow, idea, ledgerItem, stopped, isProposal } = item;
    const card = node('article', 'ir-topic-card' + (stopped ? ' is-stopped' : isProposal ? ' is-proposal' : ''));
    const top = node('div', 'ir-topic-top');
    const ledgerId = ALIAS_TO_LEDGER[idea.id] || idea.id;
    const codeText = ledgerId !== idea.id ? `${ledgerId} · ${idea.id}` : idea.id;
    top.append(node('span', 'ir-code-badge', codeText));

    const st = stageInfo(idea, stopped);
    top.append(node('span', 'ir-stage-pill ' + st.cls, st.text));
    if (stopped && idea?.paper?.stage >= 1) {
      top.append(node('span', 'ir-stage-pill p1', `保留现象 P${idea.paper.stage}`));
    }
    if (ledgerItem && !stopped) {
      const ev = ledgerItem.evidence_level || ledgerItem.status || '';
      if (ev) top.append(node('small', '', ev));
    }

    const title = node('h3', 'ir-topic-name', idea.name || idea.short || idea.id);
    const core = node('p', 'ir-topic-core', firstSentence(idea.question || idea.summary || idea.hook, 130));

    const meta = node('div', 'ir-topic-meta');
    const p1 = node('div');
    const b1 = node('b', '', stopped ? '止损/现状：' : '实测进展：');
    const statusText = (stopped && ledgerItem?.latest_metrics)
      ? firstSentence(ledgerItem.latest_metrics, 115)
      : firstSentence(idea.verdict || idea.summary || '待实测', 115);
    p1.append(b1, document.createTextNode(statusText));
    meta.append(p1);

    if (idea?.paper?.test) {
      const p2 = node('div');
      p2.append(node('b', '', '下一实验：'), document.createTextNode(firstSentence(idea.paper.test.replace(/^下一实验[：:]\s*/, ''), 110)));
      meta.append(p2);
    }

    const actions = node('div', 'ir-topic-actions');
    const btns = node('div', 'ir-hero-actions');
    const readBtn = node('button', stopped ? 'ir-btn ghost' : 'ir-btn', '页内阅读图解与证据');
    readBtn.type = 'button';
    readBtn.onclick = () => openReader(reportKey, idea.id, `${codeText} · ${idea.short || idea.name}`);
    const ext = link(reportKey, 'ir-btn ghost', '独立页 ↗', idea.id);
    btns.append(readBtn, ext);
    if (ledgerItem) {
      const revBtn = node('button', 'ir-btn ghost', '台账/批注');
      revBtn.type = 'button';
      revBtn.dataset.openIdea = ledgerItem.id;
      btns.append(revBtn);
    }
    actions.append(btns, node('span', 'ir-topic-source', `${reportRow.title.split('·')[0].trim()} · ${reportRow.date.split(' ')[0]}`));

    card.append(top, title, core, meta, actions);
    return card;
  }

  function renderPinnedCollectionCard(key, row, detail, pins, ledgerMap) {
    const card = node('article', 'ir-card ir-pinned ir-collection');
    card.dataset.reportKey = key;
    const head = node('div', 'ir-head');
    head.append(node('b', 'ir-label', '置顶专题'));
    head.append(node('small', '', `${row.topics.length} 条研究线 · ${row.date.replace(' 北京时间', '')}`));
    head.append(pinButton(key, row, pins));

    const title = node('div', 'ir-card-title', row.title);
    title.onclick = () => openReader(key, '', row.title);
    const summary = node('p', 'ir-summary', row.headline);

    const grid = node('div', 'ir-a2r-rows');
    const ideas = detail?.ideas || [];
    for (const [id, shortName] of row.topics) {
      const idea = ideas.find((x) => x.id === id);
      const ledgerId = ALIAS_TO_LEDGER[id] || id;
      const lItem = ledgerMap.get(ledgerId.toUpperCase());
      const stopped = isTopicStopped(key, idea, lItem);
      const st = stageInfo(idea, stopped);
      const mini = node('div', 'ir-a2r-mini');
      const mh = node('div', 'ir-a2r-mini-head');
      mh.append(node('strong', '', `${id} · ${shortName}`), node('span', 'ir-stage-pill ' + st.cls, st.text));
      mini.append(mh, node('p', '', firstSentence(idea?.hook || idea?.summary || idea?.question || '', 68)));
      const child = entries.find(([, r]) => r.parent === key && r.topics[0]?.[0] === id);
      mini.onclick = () => openReader(child ? child[0] : key, child ? '' : id, `${id} · ${idea?.name || shortName}`);
      grid.append(mini);
    }

    const actions = node('div', 'ir-topic-actions');
    const btns = node('div', 'ir-hero-actions');
    const openAll = node('button', 'ir-btn primary', '页内打开完整五线合集');
    openAll.type = 'button';
    openAll.onclick = () => openReader(key, '', row.title);
    btns.append(openAll, link(key, 'ir-btn ghost', '独立页 ↗'));
    actions.append(btns, node('span', 'ir-topic-source', detail?.paperNote ? firstSentence(detail.paperNote, 72) : ''));

    card.append(head, title, summary, grid, actions);
    return card;
  }

  function renderHomeOverview() {
    if (readerState) {
      renderReader();
      return;
    }

    const pins = pinned();
    const ledgerMap = buildLedgerMap(snapRef);
    const topLevelEntries = entries.filter(([, row]) => !row.parent);

    // Flatten all unique topics from top-level reports
    const pinnedCollections = [];
    const activeTopics = [];
    const proposalTopics = [];
    const stoppedTopics = [];
    const coveredLedgerIds = new Set();

    const q = search;
    const matchesSearch = (...parts) => !q || parts.filter(Boolean).join(' ').toLowerCase().includes(q);

    for (const [key, row] of topLevelEntries) {
      const detail = detailsByKey[key];
      const ideas = detail?.ideas || [];
      const isPinned = pins.includes(key) && row.topics.length > 1 && !/falsified/i.test(key);

      for (const [tid] of row.topics) {
        coveredLedgerIds.add(tid.toUpperCase());
        if (ALIAS_TO_LEDGER[tid]) coveredLedgerIds.add(ALIAS_TO_LEDGER[tid].toUpperCase());
      }

      if (isPinned) {
        const hay = [key, row.title, row.headline, ...row.topics.flat(), ...ideas.map((x) => `${x.name} ${x.question} ${x.verdict}`)];
        if (matchesSearch(...hay)) {
          pinnedCollections.push({ key, row, detail });
        }
        continue;
      }

      if (ideas.length) {
        for (const idea of ideas) {
          const ledgerId = (ALIAS_TO_LEDGER[idea.id] || idea.id).toUpperCase();
          const ledgerItem = ledgerMap.get(ledgerId);
          const stopped = isTopicStopped(key, idea, ledgerItem);
          const isProposal = row.kind === 'proposal' && !stopped;
          if (!matchesSearch(key, row.title, idea.id, ledgerId, idea.name, idea.short, idea.question, idea.summary, idea.verdict, idea?.paper?.scope)) {
            continue;
          }
          const rec = { reportKey: key, reportRow: row, idea, ledgerItem, stopped, isProposal };
          if (stopped) stoppedTopics.push(rec);
          else if (isProposal) proposalTopics.push(rec);
          else activeTopics.push(rec);
        }
      } else {
        // Fallback while JSON detail is loading
        const stopped = /falsified/i.test(key);
        if (!matchesSearch(key, row.title, row.headline, ...row.topics.flat())) continue;
        const fakeIdea = { id: row.topics[0]?.[0] || key, name: row.title, question: row.headline, verdict: row.date, paper: { stage: null } };
        const rec = { reportKey: key, reportRow: row, idea: fakeIdea, ledgerItem: null, stopped, isProposal: row.kind === 'proposal' && !stopped };
        if (stopped) stoppedTopics.push(rec);
        else if (rec.isProposal) proposalTopics.push(rec);
        else activeTopics.push(rec);
      }
    }

    // Sort active topics: higher stage first (P5->P0->null)
    const stageScore = (x) => (x.idea?.paper?.stage === null || x.idea?.paper?.stage === undefined ? -1 : Number(x.idea.paper.stage));
    activeTopics.sort((a, b) => stageScore(b) - stageScore(a));

    // Also find brand-new active ledger topics not yet in any overview JSON
    const uncoveredNewActive = [];
    if (snapRef && Array.isArray(snapRef.all_ideas)) {
      for (const item of snapRef.all_ideas) {
        const up = String(item.id || '').toUpperCase();
        if (!up || isLedgerStopped(item) || coveredLedgerIds.has(up)) continue;
        if (!matchesSearch(up, item.name, item.title, item.core_thesis, item.latest_metrics)) continue;
        uncoveredNewActive.push(item);
      }
    }

    const pinnedTopicCount = pinnedCollections.reduce((acc, x) => acc + x.row.topics.length, 0);
    const activeTotal = pinnedTopicCount + activeTopics.length + uncoveredNewActive.length;

    const frag = document.createDocumentFragment();

    // Top summary bar
    const hero = node('div', 'ir-hero-strip');
    const stats = node('div', 'ir-hero-stats');
    const mkStat = (val, label, cls = '') => {
      const s = node('div', 'ir-stat' + (cls ? ' ' + cls : ''));
      s.append(node('b', '', val), node('span', '', label));
      return s;
    };
    stats.append(
      mkStat(activeTotal, '在研与进展中'),
      mkStat(proposalTopics.length, '储备提案'),
      mkStat(stoppedTopics.length, '已止损归档（沉底）', 'muted'),
    );
    if (uncoveredNewActive.length) {
      stats.append(mkStat(uncoveredNewActive.length, '新开线待补概览', 'warn'));
    }
    const acts = node('div', 'ir-hero-actions');
    acts.append(link('index', 'ir-btn ghost', '独立静态目录 ↗'));
    hero.append(stats, acts);
    frag.append(hero);

    // Section 1: Pinned collections + Active progress topics
    const sec1 = node('div', 'ir-sec-head');
    const h1 = node('h2');
    h1.append(document.createTextNode('在研与核心进展'), node('span', 'ir-count-pill', String(activeTotal)));
    sec1.append(h1, node('small', '', '置顶专题 + 仍在推进的活跃课题（按实测阶段 P3 → P0 排序，点击直接页内阅读）'));
    frag.append(sec1);

    for (const pc of pinnedCollections) {
      frag.append(renderPinnedCollectionCard(pc.key, pc.row, pc.detail, pins, ledgerMap));
    }

    if (activeTopics.length) {
      const g1 = node('div', 'ir-topic-grid');
      g1.style.marginTop = pinnedCollections.length ? '13px' : '0';
      for (const item of activeTopics) g1.append(renderTopicCard(item));
      frag.append(g1);
    }

    // Newly opened active lanes from live ledger (not yet authored into overview JSON)
    if (uncoveredNewActive.length) {
      const subHead = node('div', 'ir-sec-head');
      const hNew = node('h2');
      hNew.append(document.createTextNode('最新立项活跃线（台账实时同步）'), node('span', 'ir-count-pill', String(uncoveredNewActive.length)));
      subHead.append(hNew, node('small', '', '过去数小时新切入的在研题，待出首轮概览；点击可查看台账卡片'));
      frag.append(subHead);

      const gNew = node('div', 'ir-topic-grid');
      for (const item of uncoveredNewActive) {
        const card = node('article', 'ir-topic-card is-new-lane');
        const top = node('div', 'ir-topic-top');
        top.append(
          node('span', 'ir-code-badge', item.id),
          node('span', 'ir-stage-pill p0', item.evidence_level || 'L1_STAGED'),
          node('small', '', item.pool || ''),
        );
        card.append(
          top,
          node('h3', 'ir-topic-name', item.name || item.title || item.id),
          node('p', 'ir-topic-core', firstSentence(item.core_thesis || item.live_status || '新立项在研，正在执行查重或 Stage-0 探针。', 130)),
        );
        if (item.latest_metrics || item.live_status) {
          const meta = node('div', 'ir-topic-meta');
          meta.append(node('b', '', '实时状态：'), document.createTextNode(firstSentence(item.latest_metrics || item.live_status, 115)));
          card.append(meta);
        }
        const actions = node('div', 'ir-topic-actions');
        const detailBtn = node('button', 'ir-btn ghost', '查看台账详情');
        detailBtn.type = 'button';
        detailBtn.dataset.openIdea = item.id;
        actions.append(detailBtn, node('span', 'ir-topic-source', '待增量补入概览'));
        card.append(actions);
        gNew.append(card);
      }
      frag.append(gNew);
    }

    if (!pinnedCollections.length && !activeTopics.length && !uncoveredNewActive.length) {
      frag.append(node('p', 'ir-summary', q ? '当前搜索条件下无匹配的在研课题。' : '暂无活跃课题。'));
    }

    // Section 2: Proposals
    if (proposalTopics.length) {
      const sec2 = node('div', 'ir-sec-head');
      const h2 = node('h2');
      h2.append(document.createTextNode('储备提案池（未立项 / 待验）'), node('span', 'ir-count-pill proposal', String(proposalTopics.length)));
      sec2.append(h2, node('small', '', '已完成构想梳理与最小判别实验设计，尚未耗卡实测'));
      frag.append(sec2);

      const g2 = node('div', 'ir-topic-grid');
      for (const item of proposalTopics) g2.append(renderTopicCard(item));
      frag.append(g2);
    }

    // Section 3: Stopped / Falsified archive sunk to the bottom
    if (stoppedTopics.length) {
      const details = document.createElement('details');
      details.className = 'ir-stopped-archive';
      if (q) details.open = true; // Auto-expand when user explicitly searches a stopped topic
      const sum = document.createElement('summary');
      const left = node('span');
      left.append(
        document.createTextNode('已止损归档（死题复盘 · 自动沉底） '),
        node('span', 'ir-count-pill stopped', String(stoppedTopics.length) + ' 题'),
      );
      sum.append(left, node('span', 'ir-stopped-hint', '点击展开 / 收起所有 L0 止损与证伪记录'));
      details.append(sum);

      const g3 = node('div', 'ir-topic-grid');
      for (const item of stoppedTopics) g3.append(renderTopicCard(item));
      details.append(g3);
      frag.append(details);
    }

    root.replaceChildren(frag);
  }

  // Standalone catalog page (_scratch/idea-overview/index.html) or secondary tab strip
  function renderCatalogOrStrip() {
    const pins = pinned();
    const rank = (key) => (pins.includes(key) ? pins.indexOf(key) : Infinity);
    const isStoppedKey = (k) => /falsified/i.test(k);
    const rows = entries
      .filter(([k, r]) => [k, r.title, r.headline, ...r.topics.flat()].join(' ').toLowerCase().includes(search))
      .sort(([a, x], [b, y]) => {
        const sa = isStoppedKey(a) ? 1 : 0;
        const sb = isStoppedKey(b) ? 1 : 0;
        if (sa !== sb) return sa - sb;
        return rank(a) - rank(b) || y.date.localeCompare(x.date);
      });

    if (search && !rows.length) {
      root.replaceChildren();
      root.hidden = true;
      return;
    }
    root.hidden = false;

    const liveRows = rows.filter(([k]) => !isStoppedKey(k));
    const stoppedRows = rows.filter(([k]) => isStoppedKey(k));

    const bar = node('div', 'ir-bar');
    bar.append(node('strong', '', catalogEl ? '本地报告 · ' + rows.length : 'Idea 概览与进展'));
    if (!catalogEl) bar.append(link('index', 'ir-more', '全部报告 (' + entries.length + ') ↗'));
    else bar.append(node('small', '', '置顶设置保存在当前浏览器 · 已止损复盘自动沉底'));

    const buildCards = (subset) => {
      const list = node('div', 'ir-grid');
      for (const [key, row] of subset) {
        const on = pins.includes(key);
        const multi = row.topics.length > 1;
        const card = node('article', 'ir-card' + (on ? ' ir-pinned' : '') + (multi ? ' ir-collection' : ''));
        card.dataset.reportKey = key;
        const head = node('div', 'ir-head');
        if (on) head.append(node('b', 'ir-label', '已置顶'));
        head.append(node('small', '', (multi ? '合并版' : row.kind === 'proposal' ? '提案' : '单题') + ' · ' + row.date.replace(' 北京时间', '')));
        head.append(pinButton(key, row, pins));
        card.append(head, link(key, 'ir-title', row.title + ' ↗'));
        if (catalogEl || multi) card.append(node('p', 'ir-summary', row.headline));
        if (multi) {
          const group = node('div', 'ir-topics');
          for (const [id, title] of row.topics) {
            const child = entries.find(([, r]) => r.parent === key && r.topics[0]?.[0] === id);
            const a = link(child ? child[0] : key, 'ir-topic', id + ' · ' + title, child ? '' : id);
            group.append(a);
          }
          card.append(group);
        }
        list.append(card);
      }
      return list;
    };

    const frag = document.createDocumentFragment();
    frag.append(bar, buildCards(catalogEl ? liveRows : liveRows.slice(0, Math.max(6, pins.length))));
    if (catalogEl && stoppedRows.length) {
      const det = document.createElement('details');
      det.className = 'ir-stopped-archive';
      const sum = document.createElement('summary');
      sum.append(node('span', '', `已止损复盘归档（沉底 · ${stoppedRows.length} 册）`), node('span', 'ir-stopped-hint', '点击展开'));
      det.append(sum, buildCards(stoppedRows));
      frag.append(det);
    }
    root.replaceChildren(frag);
  }

  function display() {
    if (!root || !root.isConnected) return;
    if (!catalogEl && view === 'overview') renderHomeOverview();
    else renderCatalogOrStrip();
  }

  async function loadDetails(ticket) {
    const topKeys = entries.filter(([, r]) => !r.parent).map(([k]) => k);
    await Promise.all(topKeys.map(async (k) => {
      try {
        const res = await fetch(base + k + '.json', { cache: 'no-store' });
        if (!res.ok) return;
        const data = await res.json();
        if (ticket === requested) detailsByKey[k] = data;
      } catch {}
    }));
    if (ticket === requested) display();
  }

  async function mount(area, current, query = '', snap = null) {
    if (!catalogEl && !['overview', 'experiments', 'docs'].includes(current)) return;
    const ticket = ++requested;
    if (view !== current) readerState = null;
    view = current;
    search = (query || '').trim().toLowerCase();
    snapRef = snap || snapRef;

    if (catalogEl) {
      root = catalogEl;
    } else if (current === 'overview') {
      root = area.querySelector('#ideaOverviewHome') || node('section', 'ir-library');
      root.classList.add('ir-library');
      if (!root.isConnected) area.append(root);
    } else {
      root = node('section', 'ir-library');
      area.prepend(root);
    }

    if (entries.length) display();
    try {
      const response = await fetch(base + 'catalog.json', { cache: 'no-store' });
      if (!response.ok) throw Error(response.status);
      const data = await response.json();
      if (ticket !== requested) return;
      entries = Object.entries(data).filter(([k, r]) => /^[a-z0-9][a-z0-9-]{0,60}$/.test(k) && Array.isArray(r.topics) && (catalogEl || !k.startsWith('good-papers-')));
      display();
      if (!catalogEl && current === 'overview') {
        await loadDetails(ticket);
      }
    } catch {
      if (!catalogEl && current !== 'overview' && !entries.length) root.remove();
    }
  }

  window.addEventListener('storage', (ev) => {
    if (ev.key === storeKey) display();
  });

  if (catalogEl) mount(catalogEl, 'experiments');
  else window.mountIdeaReports = mount;
})();
