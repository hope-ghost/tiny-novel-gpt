'use strict';

const $ = id => document.getElementById(id);
const all = selector => document.querySelectorAll(selector);
const fmt = number => number?.toLocaleString('zh-CN') ?? '—';
const loss = number => Number.isFinite(number) ? number.toFixed(4) : '—';

const paths = {
  grid: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  library: 'M3 4h4v16H3zM10 4v16M14 5l4-1 4 15-4 1z',
  pen: 'M3 21l4-9L16 3q5-2 5 3l-8 10-10 5zm0 0 10-11M15 5l4 4M13 21h8',
  plus: 'M5 12h14M12 5v14',
  moon: 'M20.5 14.5A9 9 0 0 1 9.5 3.5a9 9 0 1 0 11 11Z',
  sun: 'M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5',
  down: 'M6 9l6 6 6-6', left: 'M15 6l-6 6 6 6', right: 'M9 6l6 6-6 6',
  box: 'M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5M12 12v10M7.5 4.5l9 5',
  layers: 'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
  database: 'M3 6a9 3.5 0 1 0 18 0 9 3.5 0 1 0-18 0v12a9 3.5 0 0 0 18 0V6M3 12a9 3.5 0 0 0 18 0',
  play: 'M5 4q0-2 2-1l14 8q1.5 1 0 2L7 21q-2 1-2-1z',
  stop: 'M5 5h14v14H5z',
  sliders: 'M3 7h4m4 0h10M3 17h10m4 0h4M11 7a2 2 0 1 0-4 0 2 2 0 1 0 4 0M17 17a2 2 0 1 0-4 0 2 2 0 1 0 4 0',
  target: 'M3 20V4M3 20h18M8 15V9M13 15V4M18 15v-3',
  trend: 'M2 6l7 7 4-4 8 9m-7 0h7v-7',
  check: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M8 12l3 3 5-6',
  bolt: 'M14 2 4 14h7l-1 8 10-12h-7z',
  expand: 'M4 10V4h6m4 0h6v6m0 4v6h-6m-4 0H4v-6',
  copy: 'M9 9h12v12H9zM5 15H3V3h12v2',
  spark: 'M10 4q1 8 8 9-7 1-8 9-1-8-8-9 7-1 8-9ZM19 2v6m-3-3h6',
  close: 'M5 5l14 14M5 19 19 5',
  download: 'M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5',
  upload: 'M12 16V3m-5 5 5-5 5 5M4 16v5h16v-5'
};

function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('class', 'icon');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('aria-hidden', 'true');
  svg.innerHTML = `<path d="${paths[name]}" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>`;
  return svg;
}
all('[data-icon]').forEach(node => node.prepend(icon(node.dataset.icon)));

let projects = [];
let project;
let metrics;
let view;
let page = 0;
let busy = false;
let online = false;
let refreshId = 0;
let timer;
let toastTimer;
let generating = false;
const pendingFiles = $('file-input');
const editorDrafts = new Map();

function setTheme(dark) {
  document.documentElement.classList.toggle('dark', dark);
  $('theme').replaceChildren(icon(dark ? 'sun' : 'moon'));
  $('theme').ariaLabel = dark ? '切换浅色模式' : '切换深色模式';
}
setTheme(localStorage.theme === 'dark');
$('theme').onclick = () => {
  const dark = !document.documentElement.classList.contains('dark');
  localStorage.theme = dark ? 'dark' : 'light';
  setTheme(dark);
  drawCharts();
};

function toast(message) {
  clearTimeout(toastTimer);
  $('toast').textContent = message;
  $('toast').hidden = false;
  toastTimer = setTimeout(() => $('toast').hidden = true, 3800);
}

async function request(url, body) {
  const options = {cache: 'no-store'};
  if (body !== undefined) {
    options.method = 'POST';
    if (body instanceof FormData) options.body = body;
    else {
      options.headers = {'Content-Type': 'application/json'};
      options.body = JSON.stringify(body);
    }
  }
  const response = await fetch(url, options);
  if (response.status === 413) throw new Error('单次上传最多 500 MB，请分批上传。');
  const result = await response.json();
  if (!response.ok || result.ok === false) throw new Error(result.msg || '请求失败，请重试。');
  return result;
}

function showView() {
  const hash = location.hash.slice(1);
  view = ['data', 'write'].includes(hash) ? hash : 'overview';
  for (const name of ['overview', 'data', 'write']) {
    $(name).hidden = name !== view;
    const actions = $(name + '-actions');
    if (actions) actions.hidden = name !== view;
  }
  all('nav a').forEach(link => {
    if (link.hash === '#' + view) link.setAttribute('aria-current', 'page');
    else link.removeAttribute('aria-current');
  });
  showProjects(false);
  window.scrollTo(0, 0);
  if (project) {
    render();
    if (view === 'data') refresh();
  }
}
window.addEventListener('hashchange', showView);
all('[data-go]').forEach(node => node.onclick = () => location.hash = node.dataset.go);
all('[data-close]').forEach(node => node.onclick = () => node.closest('dialog').close());

function showProjects(open) {
  $('project-list').hidden = !open;
  $('project-menu').setAttribute('aria-expanded', String(open));
  if (!open) return;
  $('project-list').replaceChildren(...projects.map(item => {
    const button = document.createElement('button');
    const name = document.createElement('span');
    const info = document.createElement('small');
    name.textContent = projectTitle(item);
    info.textContent = item.training ? '训练中' : item.preparing ? '处理中' :
      (item.preset || 'LoRA') + ' · ' + item.data_mb + ' MB';
    button.append(name, info);
    if (item.name === project.name) button.setAttribute('aria-current', 'true');
    button.onclick = () => {
      showProjects(false);
      if (item.name !== project.name) selectProject(item);
      $('project-menu').focus();
    };
    return button;
  }));
}
$('project-menu').onclick = () => showProjects($('project-list').hidden);
document.addEventListener('click', e => {
  if (!e.target.closest('#project-list,#project-menu')) showProjects(false);
});
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && !$('project-list').hidden) {
    showProjects(false);
    $('project-menu').focus();
  }
});

function projectTitle(item) {
  return /^\d+$/.test(item.name) ? '项目 ' + item.name : item.name;
}

function resetProject(item) {
  if (project) editorDrafts.set(project.name, {
    prompt: $('gen-prompt').value, text: $('gen-out').textContent, info: $('gen-info').textContent
  });
  project = item;
  metrics = null;
  page = 0;
  selectedStep = null;
  $('prep-log').textContent = '';
  $('logs').open = false;
  $('logs').hidden = true;
  $('range').value = '0';
  $('train-line').ariaPressed = $('val-line').ariaPressed = 'true';
  pendingFiles.value = '';
  const draft = editorDrafts.get(item.name);
  $('gen-prompt').value = draft?.prompt || '';
  $('gen-out').textContent = draft?.text || '';
  $('gen-info').textContent = draft?.info || '';
  $('copy-result').disabled = !draft?.text;
  localStorage.lastProject = item.name;
  $('configuration').replaceChildren();
  if (item.base_model) {
    $('configuration').textContent = item.base_model + ' · LoRA';
  } else {
    $('configuration').append($('preset-template').content.cloneNode(true));
    $('proj-preset').onchange = e => savePreset(e.target.value);
  }
  document.title = projectTitle(item) + ' · Tiny Novel GPT';
}

function selectProject(item) {
  resetProject(item);
  render();
  refresh();
}

function connection(ok) {
  online = ok;
  $('connection').className = 'quiet ' + (ok ? 'online' : 'offline');
  $('connection').querySelector('span').textContent = ok ? '本地已连接' : '已断开';
  $('network-error').hidden = ok;
  $('network-error').textContent = ok ? '' : '无法同步本地面板，请检查服务是否运行。正在自动重试…';
}

async function refresh(force = false) {
  clearTimeout(timer);
  const id = ++refreshId;
  try {
    const data = await request('/api/projects');
    if (id !== refreshId) return;
    projects = data.projects;
    $('loading').hidden = true;
    $('workspace').hidden = !projects.length;
    document.querySelector('nav').hidden = !projects.length;
    $('welcome').hidden = !!projects.length;
    if (!projects.length) {
      project = null;
      connection(true);
      return;
    }
    const wasOnline = online;
    const old = project;
    const current = projects.find(item => item.name === old?.name);
    if (!current) {
      const initial = projects.find(p => p.training || p.preparing)
        || projects.find(p => p.name === localStorage.lastProject)
        || projects.reduce((a,b) => a.last_training >= b.last_training ? a : b);
      resetProject(initial);
    } else project = current;
    connection(true);
    const changed = !metrics || !current || force || old.training || current.training ||
      old.last_training !== current.last_training || old.has_ckpt !== current.has_ckpt;
    const needLog = project.preparing || old?.preparing || (view === 'data' && !$('prep-log').textContent);
    if (wasOnline && !changed && !needLog && JSON.stringify(old) === JSON.stringify(project)) return;
    if (!metrics) render();
    const [latest, log] = await Promise.all([
      changed ? request('/api/metrics?project=' + encodeURIComponent(project.name)) : metrics,
      needLog ? request(projectUrl('prepare_log')) : null
    ]);
    if (id !== refreshId) return;
    metrics = latest;
    if (log) {
      const box = $('prep-log');
      const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 30;
      box.textContent = log.log;
      $('logs').hidden = !log.log && !project.preparing;
      if (old?.name === project.name && old.preparing && !project.preparing && !project.prepare_failed && project.prepared) {
        toast('语料处理完成');
      }
      if (project.preparing || project.prepare_failed || old?.preparing) $('logs').open = true;
      if (nearBottom) box.scrollTop = box.scrollHeight;
    }
    render();
  } catch (error) {
    if (id !== refreshId) return;
    console.error(error);
    connection(false);
    if (project) updateControls();
  } finally {
    if (id === refreshId) {
      const active = project?.training || project?.preparing || !online;
      timer = setTimeout(refresh, document.hidden ? 15000 : active ? 2000 : 6000);
    }
  }
}
$('connection').onclick = () => refresh(true);
document.addEventListener('visibilitychange', () => { if (!document.hidden) refresh(true); });

function projectUrl(action) {
  return '/api/projects/' + encodeURIComponent(project.name) + '/' + action;
}

function status() {
  if (project.preparing) return ['处理中','good'];
  if (project.training) return ['训练中','good'];
  if (project.prepare_failed) return ['处理失败','bad'];
  if (project.needs_reprocess || project.needs_tokenizer_reprocess) return ['待重新处理','warn'];
  if (metrics?.error) return ['训练失败','bad'];
  if (metrics?.early_stop) return ['已早停','warn'];
  if (metrics?.done) return ['已完成','good'];
  if (project.has_ckpt) return ['可继续训练',''];
  if (project.prepared) return ['可训练','good'];
  return [project.data_files.length ? '待处理' : '待上传',''];
}

function needsData() {
  return !project.prepared || project.needs_tokenizer_reprocess || project.needs_reprocess || project.prepare_failed;
}

function showNotice(message, danger = false, link = '') {
  const note = $('notice');
  note.hidden = !message;
  note.classList.toggle('danger', danger);
  note.textContent = message;
  if (link && view !== 'data') {
    const a = document.createElement('a');
    a.href = '#data';
    a.textContent = link;
    note.append(a);
  }
}

function renderNotice() {
  if (view === 'write') return showNotice('');
  if (project.preparing) return showNotice('正在处理小说语料…', false, '查看日志');
  if (project.prepare_failed) return showNotice('语料处理失败，请查看处理日志。', true, '查看日志');
  if (project.needs_reprocess || project.needs_tokenizer_reprocess)
    return showNotice('语料或词表已更新，请重新处理后再训练。', false, '前往处理');
  if (view === 'data' || project.training) return showNotice('');
  if (metrics?.error) return showNotice('训练失败 · ' + metrics.error, true);
  if (metrics?.checkpoint?.hybrid === false)
    return showNotice('此项目使用旧架构。开始训练后，系统会归档旧检查点和日志，从第 0 步训练混合模型。');
  showNotice('');
}

function render() {
  if (!project) return;
  const [label, style] = status();
  $('status-badge').className = 'badge ' + style;
  $('status-badge').textContent = label;
  $('status-badge').title = metrics?.early_stop ? '验证 Loss 连续多次未改善，已提前结束训练' : '';
  $('project-name').textContent = projectTitle(project);
  $('model-name').querySelector('span').textContent = project.base_model?.split('/').at(-1) || project.preset;
  $('mode-name').querySelector('span').textContent = project.base_model ? '继续预训练 · LoRA' : '从头训练';
  const size = project.data_files.length && !project.data_mb ? '< 0.1' : fmt(project.data_mb);
  const count = project.data_files.length + ' 个文件 · ' + size + ' MB';
  $('corpus').querySelector('span').textContent = count;
  $('file-count').textContent = count;
  renderNotice();
  updateControls();
  if (view === 'data') renderData();
  if (view === 'overview') {
    renderMetrics();
    renderCheckpoint();
    drawCharts();
    renderHistory();
  }
}

function updateControls() {
  const locked = busy || project.training || project.preparing || !online;
  const legacy = metrics?.checkpoint?.hybrid === false;
  const resume = project.has_ckpt && !legacy;
  $('project-menu').disabled = busy;
  $('new-project').disabled = busy;
  $('btn-start').hidden = project.training;
  $('btn-start').disabled = locked || !metrics;
  $('btn-start').querySelector('span').textContent = project.preparing ? '处理中…' :
    needsData() ? '前往语料管理' : resume ? '继续训练' : '开始训练';
  $('btn-stop').hidden = !project.training;
  $('btn-stop').disabled = busy || !online;
  $('settings').disabled = locked;
  $('choose-files').disabled = $('drop').disabled = locked;
  $('btn-prep').disabled = locked || !project.data_files.length;
  $('btn-prep').querySelector('span').textContent = project.preparing ? '处理中…' :
    project.prepared ? '重新处理' : '开始处理';
  $('ready').hidden = needsData() || project.preparing;
  if ($('proj-preset')) $('proj-preset').disabled = locked;
  $('btn-gen-base').hidden = !project.base_model;
  $('btn-gen-base').disabled = generating || !online;
  $('btn-gen').disabled = generating || !online || !resume || !metrics;
  $('try-model').disabled = !resume && !project.base_model;
  $('gen-hint').textContent = generating ? '正在生成，首次加载模型可能需要一些时间…' :
    legacy ? '请先训练混合模型。' :
    !resume ? '首次评估保存检查点后即可用训练模型生成。' :
    project.training ? '训练中将使用最近保存的模型续写。' : '温度越高，生成内容越随机。';
}

function renderMetrics() {
  const train = metrics?.train.at(-1);
  const evaluation = metrics?.eval.at(-1);
  const step = metrics?.final_step ?? Math.max(train?.iter ?? 0, evaluation?.iter ?? 0);
  const total = metrics?.meta.total_iters;
  const percent = total ? Math.min(100, step / total * 100) : 0;
  $('s-iter').textContent = fmt(step);
  $('s-total').textContent = total ? '/ ' + fmt(total) : '';
  $('percent').textContent = Number(percent.toFixed(1)) + '%';
  document.querySelector('.progress').hidden = !total;
  document.querySelector('progress').value = percent;
  $('s-tloss').textContent = loss(train?.loss ?? evaluation?.train_loss);
  $('s-tloss').title = train ? '第 ' + fmt(train.iter) + ' 步' : '';
  $('s-vloss').textContent = loss(evaluation?.val_loss);
  $('s-speed').textContent = fmt(train?.ms_per_it);
}

function renderCheckpoint() {
  const saved = metrics?.checkpoint;
  const visible = saved && !saved.unavailable;
  $('saved-model-stats').hidden = !visible;
  $('saved-model-status').hidden = !!visible;
  $('copy-path').hidden = $('ckpt-path').hidden = !saved;
  $('ckpt-path').textContent = saved?.path || '';
  $('copy-path').title = '复制检查点路径';
  $('saved-model-status').textContent = !metrics ? '读取检查点…' : saved ? '暂时无法读取检查点' : '首次评估后会在这里显示保存的模型';
  if (!visible) return;
  $('ckpt-model').textContent = saved.base_model?.split('/').at(-1) || saved.preset || '自定义模型';
  const arch = saved.base_model ? 'LoRA' : saved.hybrid ? '混合架构' : '旧全注意力';
  $('ckpt-arch').textContent = arch + ' · ' + saved.layers + ' 层';
  $('ckpt-vocab').textContent = fmt(saved.vocab_size);
  $('ckpt-iter').textContent = fmt(saved.iter);
  $('ckpt-loss').textContent = loss(saved.val_loss);
}

function renderData() {
  if ($('proj-preset')) {
    if (!busy) $('proj-preset').value = project.preset;
    $('reco-hint').textContent = project.data_files.length ?
      '按当前语料量推荐 ' + project.recommended_preset : '上传后将按语料量自动推荐。';
  }
  $('file-list').replaceChildren(...project.data_files.map(file => {
    const row = document.createElement('div');
    row.className = 'row file';
    const type = document.createElement('b');
    type.textContent = file.name.split('.').at(-1).toUpperCase();
    const name = document.createElement('span');
    name.textContent = file.name;
    const size = document.createElement('span');
    size.className = 'file-size';
    size.textContent = file.size >= 1e6 ? (file.size/1e6).toFixed(2) + ' MB' : fmt(file.size/1000) + ' KB';
    row.append(type, name, size);
    return row;
  }));
}

async function mutate(url, body, success) {
  if (busy) return;
  busy = true;
  updateControls();
  try {
    const result = await request(url, body);
    success(result);
  } catch (error) {
    toast(error.message);
  } finally {
    await refresh(true);
    busy = false;
    if (project) render();
  }
}

function describeMode() {
  $('mode-description').textContent = $('new-proj-mode').value === 'scratch' ?
    '使用自己的小说训练分词器和小型 GPT，上传后自动推荐模型大小。' :
    '使用 Qwen3.5-0.8B-Base 底座进行 LoRA 训练。首次使用会下载分词器和模型权重。';
}
$('new-proj-mode').onchange = describeMode;
$('new-project').onclick = $('first-project').onclick = () => {
  $('create').reset();
  describeMode();
  $('create').querySelector('.error').textContent = '';
  $('new-dialog').showModal();
};
$('create').onsubmit = async e => {
  e.preventDefault();
  const button = e.submitter;
  button.disabled = true;
  try {
    const result = await request('/api/projects', {name: $('new-proj-name').value.trim(), mode: $('new-proj-mode').value});
    const data = await request('/api/projects');
    projects = data.projects;
    $('new-dialog').close();
    $('workspace').hidden = false;
    $('welcome').hidden = true;
    location.hash = 'data';
    selectProject(projects.find(item => item.name === result.name));
  } catch (error) {
    $('create').querySelector('.error').textContent = error.message;
  } finally {
    button.disabled = false;
  }
};

$('choose-files').onclick = $('drop').onclick = () => pendingFiles.click();
pendingFiles.onchange = () => upload([...pendingFiles.files]);
$('drop').ondragover = e => {
  e.preventDefault();
  $('drop').classList.add('hover');
};
$('drop').ondragleave = () => $('drop').classList.remove('hover');
$('drop').ondrop = e => {
  e.preventDefault();
  $('drop').classList.remove('hover');
  if (!$('drop').disabled) upload([...e.dataTransfer.files]);
};

async function upload(files) {
  pendingFiles.value = '';
  if (!files.length) return;
  if (files.some(file => !/\.(txt|epub)$/i.test(file.name))) return toast('请选择 TXT 或 EPUB 小说。');
  const names = new Set(project.data_files.map(file => file.name.toLowerCase()));
  const duplicate = files.find(file => names.has(file.name.toLowerCase()));
  if (duplicate && !confirm('项目中已有 ' + duplicate.name + '，继续上传会覆盖同名文件。确认上传？')) return;
  const body = new FormData();
  files.forEach(file => body.append('files', file));
  const title = $('drop').querySelector('strong');
  const label = title.textContent;
  title.textContent = '上传中…';
  await mutate(projectUrl('upload'), body, result => toast('已上传 ' + result.saved.length + ' 个文件'));
  title.textContent = label;
}

function savePreset(preset) {
  return mutate(projectUrl('preset'), {preset}, () => toast('已保存模型预设'));
}
$('btn-prep').onclick = () => mutate(projectUrl('prepare'), {}, () => {
  $('logs').open = true;
  $('prep-log').textContent = '';
  toast('已开始处理语料');
});

function settings(start) {
  const fields = $('settings-fields');
  const pretrained = !!project.base_model;
  fields.replaceChildren($(pretrained ? 'steps-template' : 'preset-template').content.cloneNode(true));
  const note = $('resume-note');
  if (pretrained) {
    $('train-steps').value = localStorage.getItem('steps:' + project.name) ?? '';
    note.textContent = metrics?.done ? '上一轮在第 ' + fmt(metrics.final_step) +
      ' 步结束，原目标为 ' + fmt(metrics.meta.total_iters) + ' 步。继续同一批语料时，请提高总步数。' :
      '留空时默认训练约一轮语料。相同语料会从最近保存的进度继续。';
  } else {
    fields.querySelector('select').removeAttribute('id');
    fields.querySelector('p').removeAttribute('id');
    fields.querySelector('select').value = project.preset;
    fields.querySelector('p').textContent = '按语料量推荐 ' + project.recommended_preset;
    note.textContent = project.has_ckpt ? '已有模型续训需要相同的预设。使用其他架构请新建项目。' :
      '验证 Loss 连续多次未改善时自动早停，保留验证效果最好的检查点。';
  }
  $('confirm-settings').textContent = start ? '确认训练' : '保存设置';
  $('train-settings').onsubmit = e => {
    e.preventDefault();
    const preset = fields.querySelector('select')?.value;
    if (pretrained) localStorage.setItem('steps:' + project.name, $('train-steps').value);
    $('settings-dialog').close();
    if (start) startTraining();
    else if (preset && preset !== project.preset) savePreset(preset);
    else toast('已保存设置');
  };
  $('settings-dialog').showModal();
}
$('settings-dialog').onclose = () => $('settings-fields').replaceChildren();
$('settings').onclick = () => settings(false);
$('btn-start').onclick = () => {
  if (needsData()) location.hash = 'data';
  else if (project.base_model) settings(true);
  else startTraining();
};
function startTraining() {
  const body = {project: project.name};
  const steps = project.base_model && localStorage.getItem('steps:' + project.name);
  if (steps) body.steps = Number(steps);
  mutate('/api/train/start', body, () => toast('训练已启动'));
}
$('btn-stop').onclick = () => {
  $('stop-note').textContent = projectTitle(project) + (project.has_ckpt ?
    ' 将保留最近的检查点，本次尚未保存的步数会丢失。' : ' 还没有检查点，停止后需从头训练。');
  $('stop-dialog').returnValue = '';
  $('stop-dialog').showModal();
};
$('stop-dialog').onclose = () => {
  if ($('stop-dialog').returnValue === 'stop') {
    mutate('/api/train/stop', {project: project.name}, () => toast('已发送停止信号'));
  }
};

function showParameters() {
  $('tokens').value = $('sl-tokens').value + ' tokens';
  $('temp').value = ($('sl-temp').value / 10).toFixed(1);
}
$('sl-tokens').oninput = $('sl-temp').oninput = showParameters;
showParameters();
$('btn-gen').onclick = () => generate(false);
$('btn-gen-base').onclick = () => generate(true);
async function generate(baseOnly) {
  if (generating) return;
  generating = true;
  updateControls();
  const name = project.name;
  const prompt = $('gen-prompt').value;
  $('gen-info').textContent = '';
  try {
    const result = await request('/api/generate', {
      project: name, prompt, tokens: Number($('sl-tokens').value),
      temp: $('sl-temp').value / 10, base_only: baseOnly
    });
    const source = baseOnly ? '原始底座' : '第 ' + fmt(result.step) + ' 步的 LoRA 检查点';
    const info = result.device ? source + ' · ' + result.device.toUpperCase() : '';
    if (name === project.name) {
      $('gen-out').textContent = result.text;
      $('gen-info').textContent = info;
      $('copy-result').disabled = false;
      if (view === 'write' && window.innerWidth <= 800) {
        document.querySelector('.result').scrollIntoView({block: 'nearest'});
      }
    } else {
      editorDrafts.set(name, {prompt, text: result.text, info});
      toast(name + ' 的续写已完成');
    }
  } catch (error) {
    const message = name + ' 续写失败 · ' + error.message;
    if (project?.name === name) $('gen-info').textContent = message;
    toast(message);
  } finally {
    generating = false;
    updateControls();
  }
}
async function copy(id) {
  try {
    await navigator.clipboard.writeText($(id).textContent);
    toast('已复制到剪贴板');
  } catch {
    window.getSelection().selectAllChildren($(id));
    toast('已选中文字，请手动复制');
  }
}
$('copy-path').onclick = () => copy('ckpt-path');
$('copy-result').onclick = () => copy('gen-out');

const pageSize = 8;
function renderHistory() {
  const records = metrics?.eval || [];
  const count = records.length;
  page = Math.min(page, Math.max(0, Math.ceil(count/pageSize) - 1));
  const start = page * pageSize;
  const rows = [];
  const best = records.reduce((min, item) => Math.min(min, item.val_loss), Infinity);
  for (let i = count - start - 1; i >= Math.max(0, count - start - pageSize); i--) {
    const item = records[i];
    const row = document.createElement('tr');
    const step = row.insertCell();
    step.textContent = fmt(item.iter);
    if (item.val_loss === best) {
      const tag = document.createElement('span');
      tag.textContent = '最佳';
      step.append(tag);
    }
    row.insertCell().textContent = loss(item.train_loss);
    row.insertCell().textContent = loss(item.val_loss);
    const delta = row.insertCell();
    const diff = item.val_loss - records[i-1]?.val_loss;
    delta.textContent = i ? (diff > 0 ? '+' : '') + loss(diff) : '—';
    if (diff) delta.className = diff < 0 ? 'lower' : 'higher';
    rows.push(row);
  }
  $('records').replaceChildren(...rows);
  $('no-records').hidden = count > 0;
  $('export').disabled = !count;
  $('record-count').textContent = (start + 1) + '–' + Math.min(count, start + pageSize) + ' / ' + count;
  document.querySelector('.pagination').hidden = count <= pageSize;
  $('prev').disabled = !page;
  $('next').disabled = start + pageSize >= count;
}
$('prev').onclick = () => { page--; renderHistory(); };
$('next').onclick = () => { page++; renderHistory(); };
$('export').onclick = () => {
  const csv = ['iter,train_loss,val_loss', ...metrics.eval.map(r => [r.iter, r.train_loss, r.val_loss].join(','))];
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([csv.join('\r\n')], {type:'text/csv'}));
  a.download = project.name + '-eval.csv';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};

const canvas = $('curve');
let points = [];
let selectedStep = null;
function prepareCanvas(node) {
  const ratio = window.devicePixelRatio || 1;
  const w = node.clientWidth, h = node.clientHeight;
  node.width = Math.round(w * ratio);
  node.height = Math.round(h * ratio);
  const ctx = node.getContext('2d');
  ctx.scale(ratio, ratio);
  ctx.lineJoin = ctx.lineCap = 'round';
  return {ctx, w, h};
}

function line(ctx, data, color, bottom, spark) {
  if (!data.length) return;
  const first = data[0], last = data.at(-1);
  ctx.beginPath();
  ctx.moveTo(first.x, first.y);
  for (const point of data) ctx.lineTo(point.x, point.y);
  ctx.strokeStyle = color;
  ctx.lineWidth = spark ? 1.6 : 2.2;
  ctx.stroke();
  ctx.lineTo(last.x, bottom);
  ctx.lineTo(first.x, bottom);
  const gradient = ctx.createLinearGradient(0, 0, 0, bottom);
  gradient.addColorStop(0, color + (spark ? '38' : '20'));
  gradient.addColorStop(1, color + '02');
  ctx.fillStyle = gradient;
  ctx.fill();
  if (!spark) circle(ctx, last, color);
}

function circle(ctx, point, color) {
  ctx.beginPath();
  ctx.arc(point.x, point.y, 4, 0, 2 * Math.PI);
  ctx.fillStyle = color;
  ctx.fill();
  ctx.strokeStyle = getComputedStyle(canvas).getPropertyValue('--paper');
  ctx.lineWidth = 1.5;
  ctx.stroke();
}

function sparkline(id, data, key, color) {
  const {ctx,w,h} = prepareCanvas($(id));
  const values = data.slice(-42).map(p => p[key]).filter(Number.isFinite);
  if (values.length < 2 || !w) return;
  const min = Math.min(...values);
  const span = Math.max(...values) - min || 1;
  line(ctx, values.map((v,i) => ({
    x: 1 + i*(w-2)/(values.length-1), y: h-5-(v-min)/span*(h-9)
  })), color, h, true);
}

function drawCharts() {
  if (!project || view !== 'overview') return;
  const style = getComputedStyle(canvas);
  const color = key => style.getPropertyValue('--' + key).trim();
  const train = metrics?.train || [];
  const evaluations = metrics?.eval || [];
  sparkline('train-spark', train, 'loss', color('train'));
  sparkline('val-spark', evaluations, 'val_loss', color('val'));
  sparkline('time-spark', train, 'ms_per_it', color('time'));
  const {ctx,w,h} = prepareCanvas(canvas);
  prepareCanvas($('cursor'));
  $('tooltip').hidden = true;
  const limit = Number($('range').value);
  const end = Math.max(train.at(-1)?.iter || 0, evaluations.at(-1)?.iter || 0);
  const start = limit ? Math.max(0, end - limit) : 0;
  const series = [
    {key:'train', label:'训练 Loss', data:train, field:'loss'},
    {key:'val', label:'验证 Loss', data:evaluations, field:'val_loss'}
  ].filter(s => $(s.key + '-line').ariaPressed === 'true');
  const byStep = new Map();
  let min = Infinity, max = -Infinity;
  for (const s of series) {
    // 断点续训可能重复记录同一步，以最后一次记录为准。
    const values = new Map();
    for (const entry of s.data) {
      const v = entry[s.field];
      if (entry.iter >= start && entry.iter <= end && Number.isFinite(v)) values.set(entry.iter, v);
    }
    s.points = [];
    for (const [step, value] of values) {
      if (!byStep.has(step)) byStep.set(step, {step, readings: []});
      const point = {step, value, color:color(s.key), label:s.label};
      byStep.get(step).readings.push(point);
      s.points.push(point);
      min = Math.min(min, value);
      max = Math.max(max, value);
    }
    s.points.sort((a,b) => a.step - b.step);
  }
  points = [...byStep.values()].sort((a,b) => a.step - b.step);
  $('empty-curve').hidden = points.length > 0;
  $('empty-curve').textContent = metrics && (train.length || evaluations.length) ?
    '此范围内暂无所选指标' : '训练开始后，这里会显示损失曲线';
  if (!points.length || !w || !h) return;
  const left = 40, right = w - 15, bottom = h - 29, top = 12;
  const precision = max-min < .1 ? 3 : max-min < 1 ? 2 : 1;
  const unit = 10 ** (-precision);
  const low = Math.max(0, Math.floor((min - (max-min)*.08)/unit)*unit);
  const high = Math.max(low + 5*unit, Math.ceil((max+(max-min)*.06)/unit)*unit);
  const x = step => left + (step - start) / (end - start || 1) * (right-left);
  const y = value => bottom - (value-low)/(high-low) * (bottom-top);
  ctx.fillStyle = color('muted');
  ctx.font = '12px "Segoe UI", sans-serif';
  ctx.textAlign = 'right';
  ctx.setLineDash([4,4]);
  ctx.strokeStyle = color('line');
  for (let i = 0; i <= 5; i++) {
    const tick = low + (high-low)*i/5;
    ctx.fillText(tick.toFixed(precision), left-10, y(tick)+4);
    ctx.beginPath();
    ctx.moveTo(left, y(tick));
    ctx.lineTo(right, y(tick));
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.textAlign = 'center';
  const maxTicks = Math.max(2, Math.floor((right-left)/80));
  // 优先选能整除当前步数范围的刻度。
  let intervals = Math.min(end-start, maxTicks);
  while (intervals > Math.max(2, maxTicks/2) && (end-start) % intervals) intervals--;
  if (intervals && (end-start) % intervals) intervals = maxTicks;
  for (let i = 0; i <= intervals; i++) {
    const step = Math.round(start+(end-start)*i/(intervals || 1));
    ctx.fillText(fmt(step), Math.min(x(step), w-19), h-4);
  }
  for (const s of series) {
    for (const point of s.points) {
      point.x = x(point.step);
      point.y = y(point.value);
    }
    line(ctx, s.points, color(s.key), bottom, false);
  }
  drawCursor();
}

function drawCursor() {
  const layer = $('cursor');
  const ctx = layer.getContext('2d');
  const w = layer.clientWidth;
  ctx.clearRect(0, 0, w, layer.clientHeight);
  $('tooltip').hidden = true;
  const selected = points.find(p => p.step === selectedStep);
  if (!selected) return;
  const cursor = selected.readings[0].x;
  ctx.setLineDash([3,4]);
  ctx.strokeStyle = getComputedStyle(layer).getPropertyValue('--light');
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(cursor, 12);
  ctx.lineTo(cursor, layer.clientHeight - 29);
  ctx.stroke();
  ctx.setLineDash([]);
  selected.readings.forEach(p => circle(ctx,p,p.color));
  const tip = $('tooltip');
  tip.textContent = ['第 ' + fmt(selected.step) + ' 步',
    ...selected.readings.map(p => p.label + '   ' + loss(p.value))].join('\n');
  tip.hidden = false;
  tip.style.left = Math.max(0, cursor + tip.offsetWidth + 14 > w ? cursor-tip.offsetWidth-12 : cursor+12) + 'px';
  tip.style.top = '8px';
}
function choosePoint(step) {
  if (step === selectedStep) return;
  selectedStep = step;
  drawCursor();
}
canvas.onpointermove = canvas.onpointerdown = e => {
  if (!points.length) return;
  const distance = point => Math.abs(point.readings[0].x - e.offsetX);
  choosePoint(points.reduce((a,b) => distance(a) < distance(b) ? a : b).step);
};
canvas.onpointerleave = canvas.onblur = () => choosePoint(null);
canvas.onkeydown = e => {
  if (!points.length || !['ArrowLeft','ArrowRight'].includes(e.key)) return;
  e.preventDefault();
  const index = points.findIndex(p => p.step === selectedStep);
  const next = e.key === 'ArrowLeft' ? index-1 : index+1;
  choosePoint(points[Math.max(0, Math.min(next, points.length-1))].step);
};
$('range').onchange = drawCharts;
for (const button of all('.legend button')) {
  button.onclick = () => {
    if (button.ariaPressed === 'true' && all('.legend [aria-pressed=true]').length === 1) return;
    button.ariaPressed = String(button.ariaPressed !== 'true');
    drawCharts();
  };
}
$('expand').onclick = () => {
  if ($('chart-dialog').open) return $('chart-dialog').close();
  $('chart-dialog').append($('chart-panel'));
  $('chart-dialog').showModal();
  $('expand').replaceChildren(icon('close'));
  $('expand').title = $('expand').ariaLabel = '关闭大图';
};
$('chart-dialog').onclose = () => {
  document.querySelector('.overview-grid').prepend($('chart-panel'));
  $('expand').replaceChildren(icon('expand'));
  $('expand').title = $('expand').ariaLabel = '放大曲线';
  $('expand').focus();
};
new ResizeObserver(drawCharts).observe(canvas);
showView();
refresh();
