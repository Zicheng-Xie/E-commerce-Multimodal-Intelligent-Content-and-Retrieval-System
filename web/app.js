'use strict';
const $ = id => document.getElementById(id);
let productId = '', lastResult = null, busy = false, toastTimer;
const examples = {
  tech: {title:'示例品牌 A1 黑色无线蓝牙耳机', label:'蓝牙耳机', pv:'品牌：示例品牌\n型号：A1\n连接方式：蓝牙\n颜色：黑色'},
  fashion: {title:'示例品牌直筒休闲长裤', label:'休闲裤', pv:'品牌：示例品牌\n服装版型：直筒\n裤长：长裤\n材质成分：聚酯纤维65% 棉35%'},
  home: {title:'示例品牌透明塑料收纳盒', label:'收纳盒', pv:'品牌：示例品牌\n材质：塑料\n颜色：透明\n尺寸：20cm×15cm×10cm'}
};
async function api(path, value) {
  const response = await fetch(path, value === undefined ? {} : {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(value)});
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || '服务暂时不可用');
  return result;
}
function error(message = '') { $('error').textContent = message; $('error').hidden = !message; }
function toast(message) { clearTimeout(toastTimer); $('toast').textContent = message; $('toast').hidden = false; toastTimer = setTimeout(() => { $('toast').hidden = true; }, 2500); }
function input() { return {title:$('title').value.trim(), label:$('label').value.trim(), pv:$('attributes').value.trim(), style:$('style').value, length:$('length').value, product_id:productId}; }
function setInput(value) {
  $('title').value = value.title || ''; $('label').value = value.label || ''; $('attributes').value = value.pv || '';
  $('style').value = value.style || ''; $('length').value = value.length || 'medium'; productId = value.product_id || '';
}
function saveDraft() { try { sessionStorage.setItem('moduleOneDraft', JSON.stringify(input())); } catch (_) { /* Storage may be disabled. */ } }
function setBusy(value) {
  busy = value;
  document.querySelectorAll('#copyForm input, #copyForm textarea, #copyForm select, #copyForm button, #clearForm').forEach(element => { element.disabled = value; });
}
function pairs(element, value) {
  element.replaceChildren();
  for (const [key, item] of Object.entries(value)) {
    const dt = document.createElement('dt'), dd = document.createElement('dd'); dt.textContent = key;
    dd.textContent = typeof item === 'string' ? item : JSON.stringify(item); element.append(dt, dd);
  }
}
function showFacts(prepared) {
  $('factPanel').hidden = false; $('factHeading').textContent = prepared.category + ' · 本次使用的事实'; pairs($('facts'), prepared.facts);
  $('inputIssues').replaceChildren();
  const issues = [...prepared.source_issues, ...prepared.attribute_issues.map(item => (item.field || '属性') + '：' + (item.reason || item.status || '待核验'))];
  if (prepared.blocked) issues.unshift('属性存在未识别、冲突或待核验项，请修正后再生成。');
  if (Object.keys(prepared.facts).length < 2) issues.push('当前只解析出商品类型。补充已确认的品牌、型号或材质等属性，文案会更具体。');
  for (const issue of [...new Set(issues)]) { const p = document.createElement('p'); p.textContent = issue; $('inputIssues').append(p); }
  $('factNote').textContent = prepared.note;
  const audit = prepared.attribute_audit;
  $('sourceAudit').hidden = !audit;
  if (audit) {
    const labels = {accepted:'已采用', option:'候选规格', blocked:'待确认', unresolved:'未可靠映射', unsupported:'未识别', unknown:'未知值', not_used:'未采用'};
    pairs($('sourceAttributes'), Object.fromEntries(audit.attributes.map(item => [item.source_field, item.values.join('、') + ' · ' + labels[item.status] + ' · ' + item.reason])));
    $('factNote').textContent += ' ' + audit.source_note;
    $('factNote').textContent += ' 可选规格不推断组合；未采用字段保留来源，但不进入文案。';
  }
}
async function check() {
  if (busy) return;
  error(); setBusy(true);
  try { showFacts(await api('/api/module-one/prepare', input())); }
  catch (e) { error(e.message); }
  finally { setBusy(false); }
}
function showResult(value) {
  lastResult = value; $('empty').hidden = true; $('output').hidden = false;
  $('outTitle').textContent = value.result.title; $('outDescription').textContent = value.result.description;
  $('outPoints').replaceChildren(); for (const point of value.result.selling_points) { const li = document.createElement('li'); li.textContent = point; $('outPoints').append(li); }
  const passed = value.validation.quality_gate_pass;
  $('outputBadge').textContent = passed ? '草稿已生成' : '草稿待核对';
  $('validation').classList.toggle('review', !passed);
  $('validationTitle').textContent = passed ? '✓ 当前规则检查通过' : '△ 检查发现待核对项';
  $('validationNote').textContent = '已完成 ' + value.attempts.length + ' 次模型生成 / 修复。' + value.note;
  $('validationIssues').replaceChildren();
  const checks = value.validation;
  $('coveragePanel').hidden = !checks.attribute_coverage;
  if (checks.attribute_coverage) pairs($('attributeCoverage'), Object.fromEntries(checks.attribute_coverage.map(item => [item.field, item.value + ' · ' + (item.covered ? '已覆盖' : '缺失，待补充')])));
  const issues = [...(checks.errors || []), ...(checks.fact_risks || []), ...(checks.copywriting_issues || []), ...value.source_issues];
  for (const issue of [...new Set(issues)]) { const li = document.createElement('li'); li.textContent = issue; $('validationIssues').append(li); }
  $('tags').hidden = value.category !== '服饰穿搭'; pairs($('fashionTags'), value.fashion_tags || {});
  const modelNames = [...new Set(value.attempts.map(attempt => attempt.model && attempt.model.model).filter(Boolean))];
  const modelLabel = modelNames.map(name => name.includes(':27b-') ? '27B' : name.includes(':9b-') ? '9B' : name).join(' → ');
  $('resultTiming').textContent = value.processing_seconds.toFixed(1) + ' 秒 · ' + (modelLabel || '历史生成记录');
  try { sessionStorage.setItem('moduleOneResult', JSON.stringify(value)); } catch (_) { /* Result stays visible without storage. */ }
}
async function poll(jobId, started) {
  let finished = false;
  const timer = setInterval(() => { $('elapsed').textContent = Math.floor((Date.now() - started) / 1000) + ' 秒 · 首次生成可能需要稍候'; }, 1000);
  try {
    for (let attempt = 0; attempt < 900; attempt++) {
      const job = await api('/api/jobs/' + jobId);
      if (job.state === 'error') { finished = true; throw new Error(job.error); }
      if (job.state === 'done') { finished = true; showResult(job.result); return; }
      $('progressText').textContent = job.message;
      await new Promise(resolve => setTimeout(resolve, 1000));
    }
    throw new Error('生成时间较长。保留此窗口，刷新后可继续查看同一任务。');
  } finally {
    clearInterval(timer);
    if (finished) sessionStorage.removeItem('moduleOneJob');
  }
}
async function generate(event) {
  event.preventDefault(); if (busy) return;
  error(); saveDraft(); setBusy(true);
  try {
    const value = input(), prepared = await api('/api/module-one/prepare', value); showFacts(prepared);
    if (prepared.blocked) throw new Error('请先修正左侧标出的未识别、冲突或待核验属性。');
    $('progress').hidden = false; $('empty').hidden = true; $('outputBadge').textContent = '生成中'; $('progressText').textContent = '正在排队…'; $('elapsed').textContent = '0 秒';
    const submitted = await api('/api/module-one/generate', value), started = Date.now();
    sessionStorage.setItem('moduleOneJob', JSON.stringify({id:submitted.job_id, started}));
    await poll(submitted.job_id, started);
  } catch (e) { error(e.message); $('outputBadge').textContent = lastResult ? '上次草稿' : '等待生成'; $('empty').hidden = !!lastResult; }
  finally { $('progress').hidden = true; setBusy(false); }
}
async function copyText(text) {
  try { await navigator.clipboard.writeText(text); toast('已复制到剪贴板'); }
  catch (_) { toast('复制失败，请选择文案后手动复制'); }
}
function allText() { const r = lastResult.result; return r.title + '\n\n' + r.description + '\n\n' + r.selling_points.map((point, index) => (index + 1) + '. ' + point).join('\n'); }
$('checkFacts').onclick = check; $('copyForm').onsubmit = generate;
$('copyForm').oninput = () => { saveDraft(); $('factPanel').hidden = true; if (lastResult) $('outputBadge').textContent = '上次草稿 · 输入已改'; };
$('clearForm').onclick = () => {
  setInput({}); lastResult = null; $('linkedProduct').hidden = true; $('factPanel').hidden = true; $('output').hidden = true; $('empty').hidden = false; $('outputBadge').textContent = '等待生成'; error(); saveDraft(); sessionStorage.removeItem('moduleOneResult');
};
document.querySelectorAll('[data-example]').forEach(button => { button.onclick = () => {
  setInput(examples[button.dataset.example]); $('linkedProduct').hidden = true; $('factPanel').hidden = true; error(); saveDraft(); if (lastResult) $('outputBadge').textContent = '上次草稿 · 输入已改';
}; });
document.querySelectorAll('[data-copy]').forEach(button => { button.onclick = () => {
  if (!lastResult) return; const value = lastResult.result[button.dataset.copy]; copyText(Array.isArray(value) ? value.join('\n') : value);
}; });
$('copyAll').onclick = () => { if (lastResult) copyText(allText()); };
$('exportJson').onclick = () => {
  if (!lastResult) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(lastResult, null, 2)], {type:'application/json'}));
  const link = document.createElement('a'); link.href = url; link.download = 'module-one-copywriting-' + Date.now() + '.json'; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
};
(async () => {
  try {
    const [data, catalog] = await Promise.all([api('/api/module-one/options'), api('/api/catalog?size=1')]);
    $('navCount').textContent = catalog.total;
    for (const [category, types] of Object.entries(data.categories)) for (const type of types) { const option = document.createElement('option'); option.value = type; option.label = category; $('productTypes').append(option); }
    const linked = new URLSearchParams(location.search).get('product_id');
    const pending = sessionStorage.getItem('moduleOneJob');
    if (pending) {
      const draft = sessionStorage.getItem('moduleOneDraft'); if (draft) setInput(JSON.parse(draft));
      setBusy(true); $('progress').hidden = false; $('empty').hidden = true; $('outputBadge').textContent = '恢复任务中';
      const job = JSON.parse(pending);
      try { await poll(job.id, job.started); } catch (e) { sessionStorage.removeItem('moduleOneJob'); error(e.message); $('empty').hidden = false; $('outputBadge').textContent = '等待生成'; }
      finally { setBusy(false); $('progress').hidden = true; }
    } else if (linked) {
      const product = await api('/api/module-one/product?id=' + encodeURIComponent(linked));
      setInput({title:product.title, product_id:product.id}); saveDraft();
      $('linkedProduct').hidden = false; $('productImage').src = product.image_url; $('productTitle').textContent = product.title;
    } else {
      const draft = sessionStorage.getItem('moduleOneDraft'); if (draft) setInput(JSON.parse(draft));
      const saved = sessionStorage.getItem('moduleOneResult'); if (saved) { showResult(JSON.parse(saved)); $('outputBadge').textContent = '上次草稿'; }
    }
  } catch (e) { error('初始化失败：' + e.message); }
})();
