(() => {
  const $ = (s) => document.querySelector(s);

  // ---- Command palette ----
  const dlg = $('#cmd'), q = $('#cmd-q'), list = $('#cmd-list'), msg = $('#cmd-msg');
  const items = [...list.children];
  let active = 0;
  const shown = () => items.filter((li) => !li.hidden);
  function mark(i) {
    const v = shown();
    active = v.length ? (i + v.length) % v.length : 0;
    items.forEach((li) => li.setAttribute('aria-selected', li === v[active]));
    q.setAttribute('aria-activedescendant', v[active] ? v[active].id : '');
    v[active]?.scrollIntoView({ block: 'nearest' });
    msg.textContent = v.length ? '' : 'No matches';
  }
  function filter() {
    const t = q.value.trim().toLowerCase();
    items.forEach((li) => { li.hidden = !li.textContent.toLowerCase().includes(t); });
    mark(0);
  }
  function open() {
    if (dlg.open) return;
    q.value = '';
    dlg.showModal();
    filter();
  }
  const store = (fn) => { try { return fn(localStorage); } catch (e) { return null; } };
  function setContrast(on) {
    document.documentElement.classList.toggle('hc', on);
    store((s) => s.setItem('hc', on ? '1' : ''));
  }
  async function run(li) {
    if (!li) return;
    const { href, copy, act, home } = li.dataset;
    if (copy) {
      try { await navigator.clipboard.writeText(copy); msg.textContent = 'Copied ' + copy; }
      catch (e) { msg.textContent = 'Copy failed: ' + copy; }
      return;
    }
    dlg.close();
    if (href) location.href = href;
    else if (act === 'contrast') setContrast(!document.documentElement.classList.contains('hc'));
    else if ($('#resample')) $('#resample').click();
    else location.href = home;
  }
  setContrast(store((s) => s.getItem('hc')) === '1');
  $('#cmd-open').hidden = false;
  $('#cmd-open').addEventListener('click', open);
  q.addEventListener('input', filter);
  q.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') mark(active + (e.key === 'ArrowDown' ? 1 : -1));
    else if (e.key === 'Enter') run(shown()[active]);
    else return;
    e.preventDefault();
  });
  list.addEventListener('click', (e) => run(e.target.closest('li')));
  dlg.addEventListener('click', (e) => { if (e.target === dlg) dlg.close(); });
  document.addEventListener('keydown', (e) => {
    const typing = e.target.closest('input:not([type=range]), textarea, select, [contenteditable]');
    const k = (e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k';
    if (k || (e.key === '/' && !typing && !e.metaKey && !e.ctrlKey && !e.altKey)) {
      e.preventDefault();
      open();
    }
  });

  // ---- Logprob sampler (hand-written, illustrative logprobs) ----
  const tagline = $('#tagline');
  if (!tagline) return;
  // One row per slot, matching SLOTS
  const LP = [
    [-0.43, -1.89, -2.30, -2.70, -3.48],
    [-0.80, -1.19, -2.07, -2.58, -3.17],
    [-0.30, -2.17, -2.67, -3.10, -3.45],
    [-0.69, -1.30, -2.14, -2.73, -3.16],
    [-0.55, -1.68, -1.97, -2.91, -3.15],
    [-0.65, -1.47, -2.06, -2.57, -3.16],
    [-0.85, -1.14, -2.00, -2.59, -3.17],
    [-0.75, -1.41, -1.93, -2.46, -2.93],
  ];
  const SLOTS = [
    ['I', 'We', 'You', 'GPUs', 'They'],
    ['got', 'have', 'log', 'ship', 'need'],
    ['99', '98', '100', '64', 'NaN'],
    ['logprobs', 'logits', 'tokens', 'evals', 'OOMs'],
    ['but', 'and', 'yet', 'so', 'cuz'],
    ['top', 'loss', 'NaN', 'eos', 'grad'],
    ["ain't", "isn't", 'was', 'is', 'got'],
    ['one...', 'one.', 'it...', 'found.', '<eos>'],
  ];
  const picked = SLOTS.map(() => 0);
  const temp = $('#temp'), dist = $('#dist');
  let cur = 5;

  function probs() {
    const w = LP[cur].map((l) => Math.exp(l / Number(temp.value)));
    const z = w.reduce((a, b) => a + b, 0);
    return w.map((x) => x / z);
  }
  const rows = LP[0].map(() => {
    const li = document.createElement('li');
    li.className = 'row';
    li.innerHTML = '<span></span><span></span><span></span><span class="track"><i></i></span>';
    dist.append(li);
    return li;
  });
  tagline.textContent = '';
  const pills = SLOTS.map((c, i) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'tok';
    ['click', 'mousemove', 'focus'].forEach((ev) => b.addEventListener(ev, () => { if (cur !== i) { cur = i; render(); } }));
    tagline.append(b, ' ');
    return b;
  });
  function render() {
    const p = probs();
    pills.forEach((b, i) => {
      b.textContent = SLOTS[i][picked[i]];
      b.setAttribute('aria-pressed', i === cur);
      b.classList.toggle('mutated', picked[i] !== 0);
    });
    rows.forEach((li, j) => {
      li.children[0].textContent = SLOTS[cur][j];
      li.children[1].textContent = LP[cur][j].toFixed(2);
      li.children[2].textContent = (p[j] * 100).toFixed(1) + '%';
      li.children[3].firstChild.style.transform = `scaleX(${p[j]})`;
      li.classList.toggle('on', j === picked[cur]);
    });
    $('#temp-out').textContent = Number(temp.value).toFixed(2);
  }
  temp.addEventListener('input', render);
  $('#resample').addEventListener('click', () => {
    let r = Math.random();
    const j = probs().findIndex((x) => (r -= x) < 0);
    picked[cur] = j < 0 ? 0 : j;
    render();
  });
  $('#reset').addEventListener('click', () => {
    picked.fill(0);
    temp.value = 0.85;
    cur = 5;
    render();
  });
  document.querySelectorAll('.sampler [hidden]').forEach((el) => { el.hidden = false; });
  render();
})();
