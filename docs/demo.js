const $ = (s) => document.querySelector(s),
  panel = $('#controls'),
  out = $('#out')
const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) => '&#' + c.charCodeAt(0) + ';')
function field(key, label, value, options) {
  let elem = Array.isArray(options)
    ? '<select>' +
      options
        .map(
          (x) =>
            '<option ' +
            (value === x ? 'selected' : '') +
            '>' +
            esc(x) +
            '</option>',
        )
        .join('') +
      '</select>'
    : options === 'area'
      ? '<textarea maxlength="12000">' + esc(value) + '</textarea>'
      : '<input ' +
        (options
          ? 'type="range" min="' +
            options.min +
            '" max="' +
            options.max +
            '" step="' +
            (options.step || 1) +
            '"'
          : 'maxlength="90"') +
        ' value="' +
        esc(value) +
        '">'
  const el = document.createElement('label')
  el.innerHTML =
    label + (options?.min != null ? '<output></output>' : '') + elem
  panel.append(el)
  const input = el.lastElementChild
  input.id = key
  input.oninput = () => {
    if (el.querySelector('output'))
      el.querySelector('output').value = input.value
    render()
  }
  if (el.querySelector('output')) el.querySelector('output').value = input.value
}
const slider = (key, label, v, min, max, step = 1) =>
  field(key, label, v, { min, max, step })
const val = (k) => $('#' + k).value,
  num = (k) => +val(k)
const hero = (t, v) =>
  '<small>' + esc(t) + '</small><strong>' + esc(v) + '</strong>'
const bar = (label, x, max = 100, display = x) =>
  '<div class="line"><span>' +
  esc(label) +
  '</span><span>' +
  esc(display) +
  '</span></div><i><b style="width:' +
  Math.min(100, Math.max(0, (100 * x) / (max || 1))) +
  '%"></b></i>'
const button = (label, fn, host = panel) => {
  let b = document.createElement('button')
  b.textContent = label
  b.onclick = fn
  host.append(b)
  return b
}
const sum = (a) => a.reduce((x, y) => x + y, 0)
function rng(seed) {
  return () =>
    (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296
}
function graph(arrays) {
  const lo = Math.min(...arrays.flat()),
    hi = Math.max(...arrays.flat())
  return (
    '<svg viewBox="0 0 500 170" role="img" aria-label="Series from first to last observation">' +
    [20, 85, 150]
      .map((y) => '<path stroke="#39505e" d="M0 ' + y + 'h500"/>')
      .join('') +
    arrays
      .map(
        (a, i) =>
          '<polyline fill="none" stroke="' +
          ['#96efd1', '#ffb684', '#9db5ff'][i] +
          '" stroke-width="3" points="' +
          a
            .map((x, j) =>
              [
                5 + (490 * j) / Math.max(1, a.length - 1),
                150 - (130 * (x - lo)) / (hi - lo || 1),
              ].join(','),
            )
            .join(' ') +
          '"/>',
      )
      .join('') +
    '</svg>'
  )
}
$('#reset').onclick = () => location.reload()

slider('ns', 'North–south arrivals per minute', 32, 0, 60)
slider('ew', 'East–west arrivals per minute', 18, 0, 60)
slider('rounds', 'Training episodes', 80, 0, 200, 10)
slider('seed', 'Evaluation seed', 42, 1, 999)
function render() {
  const q = new Map()
  function run(seed, learn, fixed = false) {
    const random = rng(seed),
      queue = [0, 0],
      trace = [0]
    let phase = 0,
      wait = 0,
      passed = 0
    function values() {
      let k = [
        phase,
        ...queue.map((n) => Math.min(8, Math.floor(n / 2))),
      ].join()
      if (!q.has(k)) q.set(k, [0, 0])
      return q.get(k)
    }
    for (let t = 0; t < 60; t++) {
      const v = values(),
        action = fixed
          ? Math.floor(t / 3) % 2
          : learn && random() < 0.18
            ? Number(random() < 0.5)
            : v[0] === v[1]
              ? phase
              : Number(v[1] > v[0])
      let penalty = 0
      for (let k = 0; k < 10; k++) {
        queue[0] += Number(random() < num('ns') / 60)
        queue[1] += Number(random() < num('ew') / 60)
        if ((phase === action || k) && queue[action]) {
          queue[action]--
          passed++
        }
        penalty += sum(queue)
      }
      phase = action
      wait += penalty
      trace.push(sum(queue))
      if (learn)
        v[action] += 0.2 * (-penalty + 0.9 * Math.max(...values()) - v[action])
    }
    return { trace, wait, passed }
  }
  for (let i = 0; i < num('rounds'); i++) run(7000 + i, true)
  const a = run(num('seed'), false),
    b = run(num('seed'), false, true)
  out.innerHTML =
    hero(
      'Queue time saved versus fixed · 10 minutes',
      b.wait ? (100 * (1 - a.wait / b.wait)).toFixed(1) + '%' : 'No waiting',
    ) +
    graph([a.trace, b.trace]) +
    '<small>Queued vehicles · mint learned / orange fixed</small>' +
    [a, b]
      .map((x, i) =>
        bar(
          i ? 'Fixed 30 s' : 'Q policy',
          x.wait,
          Math.max(a.wait, b.wait),
          x.wait + ' vehicle-seconds',
        ),
      )
      .join('') +
    '<p>' +
    a.passed +
    ' served by the learned policy · ' +
    b.passed +
    ' by the timer</p>'
  const gaps = Array.from({ length: 20 }, (_, i) => {
    const seed = num('seed') + i
    return run(seed, false, true).wait - run(seed, false).wait
  })
  out.innerHTML +=
    '<p>20 paired traffic streams · ' +
    gaps.filter((x) => x > 0).length +
    ' wins · ' +
    gaps.filter((x) => x === 0).length +
    ' ties</p>Mean queue time saved · ' +
    (sum(gaps) / 20).toFixed(1) +
    ' vehicle-seconds · range ' +
    Math.min(...gaps) +
    ' to ' +
    Math.max(...gaps)
}

render()
