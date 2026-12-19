'use strict';
(() => {
  const el = id => document.getElementById(id);
  const prefix = '/api/module-one/evaluations';
  const linked = new URLSearchParams(location.search);
  let initialSelection = linked.has('batch') ? {batch:linked.get('batch'),run:linked.get('run')} : null;
  let renderedReportKey = '';
  let batches = [], selectedItem = '', current = null, saving = false, dirty = false, requestSequence = 0;
  const states = {pending:'未开始', running:'生成中', generated:'有文案', needs_review:'文案待核对', blocked_source:'输入拦截', generation_failed:'生成失败'};
  async function call(suffix = '', value) {
    const response = await fetch(prefix + suffix, value === undefined ? {} : {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(value)});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || '评测服务不可用');
    return result;
  }
  const ids = () => ({batch:el('evalBatch').value, run:el('evalRun').value});
  const query = () => new URLSearchParams(ids());
  function error(message = '') { el('evalError').textContent = message; el('evalError').hidden = !message; }
  function status(message) { el('evalStatus').textContent = message; }
  function options(select, values, previous) {
    select.replaceChildren();
    for (const [value, text] of values) { const option = document.createElement('option'); option.value = value; option.textContent = text; select.append(option); }
    if (values.some(([value]) => value === previous)) select.value = previous;
  }
  async function refreshCatalog() {
    const previous = initialSelection || ids(); initialSelection = null;
    batches = (await call()).batches;
    options(el('evalBatch'), batches.map(b => [b.id, (b.scope === 'synthetic_controlled_diagnostics' ? '合成受控诊断' : '原始商品开发批次') + ' · ' + b.count + ' 件 · ' + b.id.slice(-6)]), previous.batch);
    fillRuns(previous.run);
    await refreshReport();
  }
  function fillRuns(previous) {
    const batch = batches.find(b => b.id === ids().batch);
    const runs = batch?.runs || [];
    options(el('evalRun'), runs.map((r, i) => [r.id, '运行 ' + (i + 1) + ' · ' + r.id.slice(-6)]), previous || runs.at(-1)?.id);
  }
  async function refreshReport() {
    if (!ids().run) { el('evalSummary').textContent = '尚无运行，请先建立新运行。'; el('evalCases').replaceChildren(); el('reviewPanel').hidden = true; return; }
    const wanted = JSON.stringify(ids());
    const report = await call('/report?' + query());
    if (wanted !== JSON.stringify(ids())) return;
    const reportKey = JSON.stringify([ids(), selectedItem, report]);
    if (reportKey === renderedReportKey) return;
    renderedReportKey = reportKey;
    const s = report.summary;
    if (report.scheduling?.state === 'error') error('批次已停止：' + report.scheduling.error);
    el('evalSummary').replaceChildren();
    const rate = value => value === null ? '待评分' : (value * 100).toFixed(1) + '%';
    for (const [label, text] of [['固定条目',s.selected],['生成覆盖率',rate(s.generation_coverage)],['已提交评审',s.submitted_reviews + ' / ' + s.selected],['已评输出相关度',rate(s.reviewed_output_rates.relevance_pass)],['已评输出通顺度',rate(s.reviewed_output_rates.fluency_pass)],['全部预选相关度通过率',s.score_coverage.relevance_pass ? rate(s.all_selected_pass_rates.relevance_pass) : '待评分'],['修复次数',s.repair_count],['耗时 P50',s.generation_seconds.p50 === null ? '无生成' : s.generation_seconds.p50.toFixed(1) + ' 秒']]) {
      const card = document.createElement('div'), small = document.createElement('small'), b = document.createElement('b'); small.textContent = label; b.textContent = text; card.append(small,b); el('evalSummary').append(card);
    }
    el('evalCases').replaceChildren();
    for (const item of report.items) {
      const button = document.createElement('button'); button.type = 'button'; button.className = 'eval-case' + (item.id === selectedItem ? ' selected' : '');
      const name = document.createElement('b'), detail = document.createElement('small'); name.textContent = item.id + ' · ' + item.category;
      const noCopy = ['blocked_source','generation_failed','pending','running'].includes(item.state);
      detail.textContent = states[item.state] + ' · ' + (noCopy ? '暂无文案，不可评分' : ({empty:'待评',draft:'评分草稿',submitted:'已提交'}[item.review_status] || '待评')); button.append(name, detail);
      button.onclick = () => safe(async () => { if (dirty) { status('当前评分尚未保存，请先保存草稿再切换条目。'); return; } selectedItem = item.id; await showItem(); await refreshReport(); });
      el('evalCases').append(button);
    }
    if (selectedItem && !dirty && current && report.items.find(item => item.id === selectedItem)?.state !== current.state.state) await showItem();
    if (!selectedItem && report.items.length) { selectedItem = report.items[0].id; await showItem(); }
  }
  async function showItem() {
    const sequence = ++requestSequence;
    const item = await call('/item?' + query() + '&item=' + encodeURIComponent(selectedItem));
    if (sequence !== requestSequence) return;
    current = item; dirty = false;
    el('reviewPanel').hidden = false;
    el('reviewHeading').textContent = selectedItem + ' · ' + item.case.category;
    el('reviewStatus').textContent = states[item.state.state] + ' · 评分修订 ' + item.review.revision;
    el('reviewTitle').textContent = item.case.input.title;
    el('reviewAttributes').textContent = item.case.input.pv.replaceAll('#;#', '\n').replaceAll('#:#', '：');
    el('reviewInputNote').textContent = '来源：' + item.case.source_id + (item.resolved_category && item.resolved_category !== item.case.category ? '；生成类别：' + item.resolved_category + '（原评测分组保留）' : '') + '；请求长度：' + (item.case.input.length === 'long' ? '详细' : '标准') + '。';
    el('reviewOutput').replaceChildren();
    if (item.result) {
      for (const [heading, text] of [['商品标题',item.result.title],['详情',item.result.description],['卖点',item.result.selling_points.join('\n')]]) {
        const h = document.createElement('h4'), p = document.createElement('p'); h.textContent = heading; p.textContent = text; el('reviewOutput').append(h,p);
      }
    }
    el('reviewCopyHeading').textContent = item.result ? '实际文案' : '生成状态 · 暂无文案';
    el('reviewNoOutput').textContent = item.result ? '' : '尚未生成可评审文案，当前无需人工评分。需要先修复生成问题，再建立新运行；此条目保留在生成覆盖率统计中。\n原因：' + (item.error || item.source_issues.join('；') || states[item.state.state]);
    el('reviewFacts').textContent = JSON.stringify({'已采用的公共属性':item.facts, '可选规格（未确认组合）':item.attribute_audit?.optional_attributes || {}, '未采用字段（保留原文）':item.attribute_audit?.not_used_attributes || [], '服饰标签':item.fashion_tags}, null, 2);
    el('qualityFields').hidden = !item.result;
    el('fashionScores').hidden = !item.result || item.case.category !== '服饰穿搭';
    const review = item.review;
    for (const [id,key] of [['reviewer','reviewer'],['reviewNote','note'],['tagsCorrect','fashion_tags_correct'],['tagsTotal','fashion_tags_total'],['sellingScore','selling_points_score'],['relevanceScore','relevance_pass'],['fluencyScore','fluency_pass'],['factualScore','factual_error']]) el(id).value = review[key] === undefined || review[key] === null ? '' : String(review[key]);
    el('reviewDiagnostics').hidden = !item.diagnostics;
    el('reviewDiagnosticsText').textContent = item.diagnostics ? JSON.stringify(item.diagnostics, null, 2) : '';
    el('humanReviewForm').hidden = !item.result;
    el('reviewDiagnostics').hidden = !item.result || !item.diagnostics;
  }
  async function save(reviewStatus) {
    if (!current || !current.result || saving) return;
    saving = true; error();
    try {
      const bool = id => el(id).value === '' ? null : el(id).value === 'true';
      const number = id => el(id).value === '' ? null : Number(el(id).value);
      const review = {revision:current.review.revision, status:reviewStatus, evidence_sha256:current.state.evidence_sha256, run_sha256:current.run_sha256, reviewer:el('reviewer').value.trim(), note:el('reviewNote').value.trim(), relevance_pass:current.result ? bool('relevanceScore') : null, fluency_pass:current.result ? bool('fluencyScore') : null, factual_error:current.result ? bool('factualScore') : null, fashion_tags_correct:number('tagsCorrect'), fashion_tags_total:number('tagsTotal'), selling_points_score:number('sellingScore')};
      await call('/review', {...ids(), item:selectedItem, review});
      dirty = false; status(reviewStatus === 'submitted' ? '人工评分已提交，历史修订已保留。' : '草稿已保存，尚未计入人工成绩。');
      await showItem(); await refreshReport();
    } finally { saving = false; }
  }
  async function safe(fn) { try { error(); await fn(); } catch (e) { error(e.message); } }
  function tab(review) {
    el('generatorView').hidden = review; el('evaluationView').hidden = !review;
    for (const [id, active] of [['generatorTab',!review],['evaluationTab',review]]) { el(id).classList.toggle('selected',active); el(id).setAttribute('aria-pressed',String(active)); }
    if (review) safe(refreshCatalog);
  }
  el('generatorTab').onclick = () => tab(false); el('evaluationTab').onclick = () => tab(true);
  el('refreshEvaluations').onclick = () => safe(refreshCatalog);
  el('evalBatch').onchange = () => safe(async () => { if (dirty) { status('请先保存当前草稿。'); el('evalBatch').value = current.case.batch_id || currentBatch; return; } status(''); selectedItem = ''; fillRuns(); await refreshReport(); });
  let currentBatch = '';
  el('evalBatch').addEventListener('focus', () => { currentBatch = ids().batch; });
  let currentRun = '';
  el('evalRun').addEventListener('focus', () => { currentRun = ids().run; });
  el('evalRun').onchange = () => safe(async () => { if (dirty) { el('evalRun').value = currentRun; status('请先保存当前草稿。'); return; } status(''); selectedItem = ''; await refreshReport(); });
  el('saveReviewDraft').onclick = () => safe(() => save('draft'));
  el('humanReviewForm').onsubmit = event => { event.preventDefault(); safe(() => save('submitted')); };
  el('humanReviewForm').oninput = () => { dirty = true; };
  el('freezeEvaluation').onclick = () => safe(async () => {
    if (dirty) throw new Error('请先保存当前评分草稿。');
    const result = await call('/freeze', {batch:ids().batch, label:'网页新运行 ' + new Date().toISOString()});
    selectedItem = ''; await refreshCatalog(); el('evalRun').value = result.run; selectedItem = ''; await refreshReport(); status('已冻结当前代码与模型；点击继续开始运行。');
  });
  el('startEvaluation').onclick = () => safe(async () => { await call('/start', ids()); status('已进入共用队列，每次处理一件商品；已有结果不会自动重跑。'); });
  el('exportEvaluation').onclick = () => safe(async () => {
    const value = await call('/report?' + query()), url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], {type:'application/json'}));
    const link = document.createElement('a'); link.href = url; link.download = 'module-one-development-' + ids().run + '.json'; link.click(); setTimeout(() => URL.revokeObjectURL(url),1000);
  });
  setInterval(() => { if (!el('evaluationView').hidden && !saving) safe(refreshReport); }, 5000);
  if (location.hash === '#evaluation') tab(true);
})();
