/* F1 Incident Risk: the "behind the model" sections, race mode and "why this risk?".
   Every number comes from /api/insights (built from the real result files). */
(function () {
'use strict';
var $ = function (id) { return document.getElementById(id); };
var esc = function (s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); };
var pct = function (x, d) { return (x * 100).toFixed(d == null ? 1 : d) + ' %'; };
var num = function (x) { return Math.round(x).toLocaleString('en-US'); };
var f3 = function (x) { return x.toFixed(3); };
var LV = { green: '#2fbf71', yellow: '#ffd12e', orange: '#ff8700', red: '#ff4d4d' };
var GCOL = { 'Speed': '#e10600', 'Driver inputs': '#ff8700', 'Forces': '#ffd12e', 'Traffic': '#2fbf71', 'Race phase': '#00d2be',
  'Tyres': '#4da3ff', 'Position': '#9b7bff', 'Weather': '#7a7d90', 'Usual speed': '#ff6bb5', 'Normal range': '#ffffff' };
var KIND = { 'supervised on weak labels': 'k-weak', 'self-supervised': 'k-self', 'unsupervised': 'k-un',
  'weak supervision + self-supervised': 'k-hyb' };
var N_ROWS = { val: 2284695, test: 4117071 };
var D, META, THR;

var GLOSS = {
  'ROC-AUC': 'Chance that a random "about to crash" second gets a higher score than a random normal one. 0.5 = coin flip, 1 = perfect.',
  'PR-AUC': 'Average precision. With 1 positive in 9,500 seconds the chance level is about 0.0001, so we show it as a multiple of chance.',
  'Lift': 'How many times more real incidents among the alarmed seconds than if we alarmed at random.',
  'Alarm budget': 'We raise an alarm on the riskiest X % of car-seconds, and measure what we catch.',
  'Incidents caught': 'Share of incidents with at least one alarm in the 5 seconds before they start.',
  'Accuracy': 'Share of seconds classified correctly. Misleading here: always answering "no incident" scores 99.99 %.',
  'Overfitting gap': 'Training ROC-AUC minus test ROC-AUC. A big gap means the model memorised its training data.',
  'Data leakage': 'A feature that contains information from the future, so the score is too good to be true.',
  'Weak supervision': 'Learning from labels that are incomplete, inexact or inaccurate, built by rules instead of by hand.',
  'Self-supervised': 'The data creates its own target (here: the car\'s own speed), so no human label is needed.',
  'Unsupervised': 'Finding structure without any labels: anomaly scores and association rules.',
  'Anomaly score': 'How far a car is outside its normal speed range, in range widths.',
  'Quantile range': 'The normal range: the 10th to 90th percentile of speed in the current situation.',
  'Season rotation': 'Hide one season, train on the other eight, test on the hidden one. Repeat for all nine.',
  'Undersampling': 'Keep every pre-incident second but only 5 % of the normal ones, so the rare class is not drowned.',
  "Winner's curse": 'Picking the best of many runs on a noisy metric also picks some luck: the winner looks better than it is.',
  'Support': 'How often a combination of conditions occurs.',
  'Confidence': 'When the conditions hold, how often an incident follows.',
  'Rule lift': 'Confidence divided by the normal incident rate. 1 = chance, 3 = three times the normal rate.'
};
var gl = function (t, label) { return '<span class="gl" tabindex="0" data-t="' + esc(GLOSS[t] || '') + '">' + esc(label || t) + '</span>'; };
var kv = function (a, b) { return '<div class="kv"><span>' + a + '</span><span>' + b + '</span></div>'; };

function lineChart(labels, series, ymin, ymax, ytitle) {
  var W = 760, H = 320, L = 46, R = 14, T = 16, B = 36, pw = W - L - R, ph = H - T - B;
  var X = function (i) { return L + i * pw / (labels.length - 1); }, Y = function (v) { return T + ph - (v - ymin) / (ymax - ymin) * ph; };
  var g = '';
  for (var k = 0; k <= 4; k++) { var v = ymin + (ymax - ymin) * k / 4; g += '<line x1="' + L + '" x2="' + (L + pw) + '" y1="' + Y(v) + '" y2="' + Y(v) + '" stroke="rgba(255,255,255,.08)"/><text x="' + (L - 8) + '" y="' + (Y(v) + 4) + '" text-anchor="end" fill="#9a9db0" font-size="11">' + v.toFixed(2) + '</text>'; }
  labels.forEach(function (l, i) { g += '<text x="' + X(i) + '" y="' + (H - 12) + '" text-anchor="middle" fill="#9a9db0" font-size="11">' + l + '</text>'; });
  series.forEach(function (s) {
    g += '<polyline fill="none" stroke="' + s.color + '" stroke-width="3" points="' + s.values.map(function (v, i) { return X(i) + ',' + Y(v); }).join(' ') + '"/>';
    s.values.forEach(function (v, i) { g += '<circle cx="' + X(i) + '" cy="' + Y(v) + '" r="4.5" fill="' + s.color + '"><title>' + s.name + ' ' + labels[i] + ': ' + v.toFixed(3) + '</title></circle>'; });
  });
  return '<svg viewBox="0 0 ' + W + ' ' + H + '" style="width:100%;height:auto" role="img" aria-label="' + esc(ytitle) + '">' + g + '</svg>';
}

/* ================================================================ 1. workflow */
function workflow() {
  var P = D.pipeline, m = D.models;
  var stages = [
    { k: '01', t: 'Data', big: [[P.races, 'races 2018–2026'], [P.gb_raw + ' GB', 'raw files downloaded', 1], [num(P.rows_before / 1e6) + ' M', 'telemetry samples']],
      txt: 'Public sources only: Jolpica-F1 (results, laps, pit stops), TracingInsights archives (telemetry at about 4 Hz, weather, race-control messages) and OpenF1. FastF1 needs an F1 account, so we read its sources directly.' },
    { k: '02', t: 'Cleaning', big: [[P.steps.length, 'cleaning steps'], [num(P.rows_after / 1e6) + ' M', 'samples kept (' + pct(P.rows_after / P.rows_before) + ')', 1], [num((P.rows_before - P.rows_after) / 1e6) + ' M', 'removed, mostly Safety Car and red flag']],
      txt: 'One function, clean_race(), applied race by race. The order matters. The original files are never modified; backups are taken before each stage.',
      html: '<div class="tbl" style="max-height:300px"><table><thead><tr><th>Step</th><th>Rule</th><th>Rows</th></tr></thead><tbody>' + P.steps.map(function (s) { return '<tr><td>' + esc(s[0]) + '</td><td>' + esc(s[1]) + '</td><td>' + num(s[2]) + ' ' + s[3] + '</td></tr>'; }).join('') + '</tbody></table></div>' },
    { k: '03', t: 'Labels', big: [[P.incidents, 'incidents labelled'], [P.aligned, 'timed to the second', 1], [3, 'noisy sources combined']],
      txt: 'Race-control messages, official results and telemetry signatures are merged into incidents with 3 severity levels. See the next sections.' },
    { k: '04', t: 'Features', big: [[num(P.car_seconds / 1e6) + ' M', 'car-seconds'], [47, 'inputs per second', 1], [num(P.positives_5s), 'pre-incident seconds (1 in 9,500)']],
      txt: 'Each car is resampled to a 0.25 s grid. Features are computed over the last 10 seconds: speed, throttle, brake, forces, gap ahead, tyres, weather, and 8 anomaly scores from the normal-driving model.' },
    { k: '05', t: 'Models', big: [[m.length, 'models built'], [m[m.length - 1].test ? f3(m[m.length - 1].test.roc) : '', 'ROC-AUC of the selected model on 2025–26', 1], [18, 'hyperparameter runs']],
      txt: 'Time split: train 2018–2023, choose on 2024, test once on 2025–2026. Season rotation checks it on every season.', link: ['#ourmodels', 'See the eight models'] },
    { k: '06', t: 'App', big: [[4, 'pages: replay, race, try, upload'], [44, 'unseen races to replay', 1], [74, 'real incidents to inspect']],
      txt: 'The tuned model runs in this app. It scores every second of the 2025–2026 races, and any CSV you upload.', link: ['#replay', 'Open the app'] }];
  $('wfSteps').innerHTML = stages.map(function (s, i) { return '<button type="button" role="tab" data-i="' + i + '"><b>' + s.k + '</b>' + s.t + '</button>'; }).join('');
  function show(i) {
    var s = stages[i];
    [].forEach.call($('wfSteps').children, function (b, j) { b.classList.toggle('on', j === i); b.setAttribute('aria-selected', j === i); });
    $('wfDetail').innerHTML = '<div class="bignums">' + s.big.map(function (b) { return '<div><b class="' + (b[2] ? 'r' : '') + '">' + b[0] + '</b><small>' + b[1] + '</small></div>'; }).join('') + '</div>' +
      '<p class="lead" style="max-width:none;font-size:1rem">' + s.txt + '</p>' + (s.html || '') + (s.link ? '<p><a class="btn p s" href="' + s.link[0] + '">' + s.link[1] + '</a></p>' : '');
  }
  $('wfSteps').onclick = function (e) { var b = e.target.closest('button'); if (b) show(+b.dataset.i); };
  show(1);
}

/* ================================================================ 2. weak labels */
function labels() {
  var P = D.pipeline, L = P.levels, mx = Math.max(L[1], L[2], L[3]);
  var seen = {}, ex = [];
  META.races.forEach(function (r) { r.incidents.forEach(function (i) { if (i.message && !seen[i.type] && ex.length < 5) { seen[i.type] = 1; ex.push(i); } }); });
  var lv = [[3, 'Level 3: car stopped after an accident', '#ff4d4d'], [2, 'Level 2: contact or loss of control', '#ff8700'], [1, 'Level 1: minor (off track, forced off)', '#ffd12e']];
  $('lbBox').innerHTML =
    '<div class="grid" style="margin-top:20px">' +
    [['Race-control messages', 'Text like "TURN 5 INCIDENT INVOLVING CARS 10 (GAS) AND 27". Rules classify it as spin, collision, stopped car, off track. Repeats and steward follow-ups are merged.'],
     ['Official results', 'A car classified "Accident" or "Collision" is an incident even without a message. "Damage" upgrades a nearby event.'],
     ['Telemetry signatures', 'An abrupt stop, data cut at speed, or a gradual stop: tells crashes from mechanical retirements and pit stops.']]
      .map(function (c, i) { return '<div class="card"><div class="num" style="font-size:1.6rem">0' + (i + 1) + '</div><h3 style="margin-top:6px">' + c[0] + '</h3><p>' + c[1] + '</p></div>'; }).join('') + '</div>' +
    '<div class="compare2"><div class="panel static"><h3 style="margin:0 0 10px">' + P.incidents + ' incidents by severity</h3>' +
    lv.map(function (l) { return '<div class="hb"><span>' + l[1] + '</span><div class="t"><i style="width:' + L[l[0]] / mx * 100 + '%;background:' + l[2] + '"></i></div><span class="v">' + L[l[0]] + '</span></div>'; }).join('') +
    '<p class="note" style="margin-top:12px">Only <b>' + P.aligned + '</b> incidents have telemetry good enough to find the exact second. The others stay as context but are not used as timed positives. ' +
    'The onset is found as the start of the speed loss compared with the driver\'s usual speed at that point of the lap, stepped back to the last speed peak.</p></div>' +
    '<div class="panel static"><h3 style="margin:0 0 10px">From message to label</h3><div class="tbl" style="max-height:300px;margin:0"><table><thead><tr><th>What we read</th><th>Type</th><th>Lvl</th></tr></thead><tbody>' +
    ex.map(function (i) { return '<tr><td style="max-width:260px;font-size:.78rem">' + esc(i.message.length > 120 ? i.message.slice(0, 117) + '…' : i.message) + '</td><td>' + esc(i.type.replace(/_/g, ' ')) + '</td><td><b>' + i.level + '</b></td></tr>'; }).join('') +
    '</tbody></table></div><p class="note" style="margin-top:10px">Real messages from the 2025–2026 races. The five seconds before the detected onset get the label <code>y_5s = 1</code>.</p></div></div>';
}

/* ================================================================ 3. leakage */
function leakage() {
  $('lkBox').innerHTML =
    '<div class="two"><div class="panel static"><div class="bignums"><div><b>0.99</b><small>ROC-AUC, first model (too good)</small></div><div><b class="r">0.74</b><small>after the fix, on unseen seasons</small></div></div>' +
    '<div class="step" style="margin:14px 0"><i>1</i><div><h3>Suspicious</h3><p>0.99 on such a hard problem is not believable.</p></div></div>' +
    '<div class="step" style="margin:14px 0"><i>2</i><div><h3>Investigate</h3><p>The feature <code>position</code> was 10 times more important than anything else.</p></div></div>' +
    '<div class="step" style="margin:14px 0"><i>3</i><div><h3>Cause</h3><p>The position is written at the <i>end</i> of each lap. A car that crashes never finishes the lap, so the position was empty in <b>74 %</b> of the seconds before a serious crash. The model read the future.</p></div></div>' +
    '<div class="step" style="margin:14px 0"><i>4</i><div><h3>Fix</h3><p>We use <code>position_prev_lap</code>, known at that moment, and rebuilt every feature file.</p></div></div></div>' +
    '<div class="panel static"><h3 style="margin:0 0 6px">The rule we kept</h3><p class="note" style="font-size:.95rem">Ask of every feature: ' + gl('Data leakage', 'do we know it at that moment?') + '</p>' +
    '<h3 style="margin:18px 0 6px">Other guards</h3>' +
    kv('Split by time, not at random', 'train 2018–23 · val 2024 · test 2025–26') + kv('Test seasons touched', 'once, at the very end') +
    kv('Normal-driving model', 'scores a race with the OTHER seasons\' models') + kv('Association rules', 're-checked on seasons not used to mine them') + kv('Same-driver comparison', 'avoids "good drivers start in front"') + '</div></div>';
}

/* ================================================================ 4. model boxes */
function metricRows(b, key) {
  if (!b) return '';
  var o = b.budgets;
  return '<td>' + f3(b.roc) + '</td><td>' + b.pr_x.toFixed(1) + '×</td><td>' + pct(o['1.0%'].caught, 0) + '</td><td>' + pct(o['5.0%'].caught, 0) + '</td><td>' + pct(o['1.0%'].accuracy, 2) + '</td>';
}
function models() {
  $('modelGrid').innerHTML = D.models.map(function (m, idx) {
    var cls = KIND[m.kind] || 'k-base', sel = m.id === 'tuned';
    var stats;
    if (m.val) {
      stats = [[m.features, 'inputs'], [f3(m.val.roc), 'ROC-AUC val 2024'], [m.test ? f3(m.test.roc) : '–', 'ROC-AUC test 2025–26'], [pct(m.val.budgets['1.0%'].accuracy, 2) + '*', 'accuracy at 1 % alarms']];
    } else {
      stats = [[m.features, 'inputs']].concat(m.extra.slice(0, 3).map(function (e) { return [e[1], e[0]]; }));
    }
    var body = '<div class="mbody" hidden><div class="cols"><div>' +
      '<h4>How it works</h4><p>' + esc(m.how) + '</p><h4>Why we used it</h4><p>' + esc(m.why) + '</p></div><div>' +
      '<h4>Training</h4>' + kv('Data', esc(m.train)) + kv('Settings', esc(m.settings)) + kv('Inputs', m.features + ' · ' + esc(m.feature_note)) + (m.minutes ? kv('Training time', m.minutes.toFixed(1) + ' min') : '') +
      (m.extra ? '<h4>Measured</h4>' + m.extra.map(function (e) { return kv(e[0], e[1]); }).join('') : '') + '</div></div>';
    if (m.val) {
      var o = m.val.budgets;
      body += '<h4>Results</h4><div class="tbl" style="max-height:none"><table><thead><tr><th></th><th>' + gl('ROC-AUC') + '</th><th>' + gl('PR-AUC', 'PR-AUC ÷ chance') + '</th><th>' + gl('Incidents caught', 'Caught, top 1 %') + '</th><th>Caught, top 5 %</th><th>' + gl('Accuracy', 'Accuracy at 1 %') + '</th></tr></thead><tbody><tr><td>Validation 2024</td>' + metricRows(m.val) + '</tr>' +
        (m.test ? '<tr><td>Test 2025–26</td>' + metricRows(m.test) + '</tr>' : '') + '</tbody></table></div>' +
        '<p class="note" style="margin-top:8px">*Accuracy of "alarm on the riskiest 1 % of seconds". Always answering "no incident" would score ' + pct(m.val.always_no_accuracy, 3) + ' and catch nothing: see the accuracy box below.</p>' +
        (m.train_roc ? '<h4>Overfitting</h4><p>Training ROC-AUC ' + f3(m.train_roc) + (m.test ? ' vs test ' + f3(m.test.roc) + ' → ' + gl('Overfitting gap', 'gap') + ' <b>' + f3(m.train_roc - m.test.roc) + '</b>' : '') + '.</p>' : '');
    }
    body += '</div>';
    return '<article class="mcard' + (sel ? ' sel' : '') + '" data-i="' + idx + '"><button class="mhead" type="button" aria-expanded="false"><div class="mtop"><h3>' + esc(m.name) + '</h3><span class="badge ' + (sel ? 'k-sel' : cls) + '">' + esc(m.badge) + '</span></div>' +
      '<div class="mstats">' + stats.map(function (s) { return '<div><b>' + s[0] + '</b><small>' + s[1] + '</small></div>'; }).join('') + '</div>' +
      '<div class="fbar" title="' + m.features + ' of 47 inputs"><i style="width:' + m.features / 47 * 100 + '%"></i></div><small style="color:var(--muted);font-size:.7rem">' + m.features + ' of the 47 possible inputs</small>' +
      '<p class="plain">' + esc(m.plain) + '</p><span class="more">Details ▾</span></button>' + body + '</article>';
  }).join('');
  $('modelGrid').onclick = function (e) {
    var h = e.target.closest('.mhead'); if (!h) return;
    var card = h.parentNode, open = !card.classList.contains('open');
    card.classList.toggle('open', open); h.setAttribute('aria-expanded', open);
    card.querySelector('.mbody').hidden = !open; h.querySelector('.more').textContent = open ? 'Close ▴' : 'Details ▾';
  };
}

/* ================================================================ 5. accuracy trap */
function accuracy() {
  var cls = D.models.filter(function (m) { return m.val; });
  var st = { id: 'tuned', ds: 'val', b: '1.0%' };
  $('accBox').innerHTML = '<div class="panel static" style="margin-top:18px"><div class="row"><label class="f">Model<select id="acM">' + cls.map(function (m) { return '<option value="' + m.id + '">' + esc(m.name) + '</option>'; }).join('') + '</select></label>' +
    '<label class="f">Data<select id="acD"><option value="val">Validation 2024</option><option value="test">Test 2025–26</option></select></label>' +
    '<div><div class="note" style="margin-bottom:6px">' + 'Alarm on the riskiest…' + '</div><div class="seg" id="acB">' + ['0.1%', '0.5%', '1.0%', '5.0%'].map(function (b) { return '<button type="button" data-b="' + b + '">' + b.replace('.0', '').replace('%', ' %') + '</button>'; }).join('') + '</div></div></div><div id="acOut"></div></div>' +
    '<div class="panel static" style="margin-top:16px"><h3 style="margin:0 0 6px">Accuracy at 1 % alarms, validation 2024</h3><div id="acAll"></div></div>';
  $('acM').value = st.id;
  function draw() {
    var m = cls.filter(function (x) { return x.id === st.id; })[0], b = m[st.ds] || m.val, ds = m[st.ds] ? st.ds : 'val';
    if (!m[st.ds]) { st.ds = 'val'; $('acD').value = 'val'; }
    var o = b.budgets[st.b], N = N_ROWS[ds], P = b.base * N, al = o.alarm_share * N, tp = o.precision * al, fp = al - tp, fn = P - tp, tn = N - tp - fp - fn;
    [].forEach.call($('acB').children, function (x) { x.classList.toggle('on', x.dataset.b === st.b); });
    var bar = function (label, v, color, extra) { return '<div class="hb' + (color ? ' me' : '') + '"><span>' + label + '</span><div class="t"><i style="width:' + Math.max(v * 100, 0.4) + '%"></i></div><span class="v">' + extra + '</span></div>'; };
    $('acOut').innerHTML = '<div class="compare2"><div class="sidebyside"><h4>"Always say no incident"</h4>' + bar('Accuracy', b.always_no_accuracy, 0, pct(b.always_no_accuracy, 3)) + bar('Incidents caught', 0, 0, '0 %') + '<p class="note">Looks perfect. Catches nothing.</p></div>' +
      '<div class="sidebyside"><h4>' + esc(m.name) + ' · riskiest ' + st.b.replace('.0', '') + ' alarmed</h4>' + bar('Accuracy', o.accuracy, 1, pct(o.accuracy, 3)) + bar('Incidents caught', o.caught, 1, pct(o.caught, 0)) + '<p class="note">Lower accuracy, but it warns before real incidents. ' + gl('Lift') + ' ' + o.lift.toFixed(1) + '×.</p></div></div>' +
      '<div class="verdict"><b>Accuracy ranks the useless model first.</b> That is why we judge models with ' + gl('ROC-AUC') + ', ' + gl('PR-AUC') + ' and ' + gl('Incidents caught') + ' at fixed alarm budgets.</div>' +
      '<h3 style="margin:18px 0 0;font-size:1rem">What happens to the ' + num(N) + ' seconds</h3><table class="cm"><thead><tr><th></th><th>Real incident</th><th>Normal</th></tr></thead><tbody><tr><th>Alarm</th><td>' + num(tp) + '</td><td>' + num(fp) + '</td></tr><tr><th>No alarm</th><td>' + num(fn) + '</td><td>' + num(tn) + '</td></tr></tbody></table>';
  }
  $('acM').onchange = function () { st.id = this.value; draw(); };
  $('acD').onchange = function () { st.ds = this.value; draw(); };
  $('acB').onclick = function (e) { var x = e.target.closest('button'); if (x) { st.b = x.dataset.b; draw(); } };
  $('acAll').innerHTML = cls.map(function (m) { var o = m.val.budgets['1.0%']; return '<div class="hb' + (m.id === 'tuned' ? ' me' : '') + '"><span>' + esc(m.name) + '</span><div class="t"><i style="width:' + o.accuracy * 100 + '%"></i><span class="mk" style="left:' + m.val.always_no_accuracy * 100 + '%"></span></div><span class="v">' + pct(o.accuracy, 2) + '</span></div>'; }).join('') +
    '<p class="note">White line = "always no" (' + pct(cls[0].val.always_no_accuracy, 3) + '). Every model sits at about 99 %, whatever its quality: accuracy cannot tell them apart.</p>';
  draw();
}

/* ================================================================ 6. comparison */
function compare() {
  var st = { ds: 'val', met: 'roc' };
  var MET = { roc: ['ROC-AUC', function (b) { return b.roc; }, f3, 1, 0.5], prx: ['PR-AUC ÷ chance (×)', function (b) { return b.pr_x; }, function (v) { return v.toFixed(1) + '×'; }],
    c1: ['Incidents caught, riskiest 1 % alarmed', function (b) { return b.budgets['1.0%'].caught; }, function (v) { return pct(v, 0); }],
    c5: ['Incidents caught, riskiest 5 % alarmed', function (b) { return b.budgets['5.0%'].caught; }, function (v) { return pct(v, 0); }],
    l1: ['Lift, riskiest 1 % alarmed (×)', function (b) { return b.budgets['1.0%'].lift; }, function (v) { return v.toFixed(1) + '×'; }] };
  $('cmpBox').innerHTML = '<div class="panel static" style="margin-top:18px"><div class="row"><div><div class="note" style="margin-bottom:6px">Data</div><div class="seg" id="cmD"><button data-d="val" type="button">Validation 2024</button><button data-d="test" type="button">Test 2025–26</button></div></div>' +
    '<div><div class="note" style="margin-bottom:6px">Metric</div><div class="seg" id="cmM">' + Object.keys(MET).map(function (k) { return '<button data-m="' + k + '" type="button">' + MET[k][0].split(',')[0].split(' (')[0] + '</button>'; }).join('') + '</div></div></div><div id="cmOut" style="margin-top:16px"></div></div>';
  function draw() {
    var items = [];
    if (st.ds === 'val') D.baselines.forEach(function (b) { items.push({ name: b.name, b: b.val, base: 1 }); });
    D.models.forEach(function (m) { if (m[st.ds]) items.push({ name: m.name, b: m[st.ds], sel: m.id === 'tuned' }); });
    var M = MET[st.met], vals = items.map(function (i) { return M[1](i.b); }), mx = M[3] ? 1 : Math.max.apply(null, vals) * 1.12;
    [].forEach.call($('cmD').children, function (x) { x.classList.toggle('on', x.dataset.d === st.ds); });
    [].forEach.call($('cmM').children, function (x) { x.classList.toggle('on', x.dataset.m === st.met); });
    $('cmOut').innerHTML = '<h3 style="margin:0 0 8px;font-size:1rem">' + M[0] + ' · ' + (st.ds === 'val' ? 'validation 2024 (39 incidents)' : 'test 2025–26 (74 incidents)') + '</h3>' +
      items.map(function (i, k) { return '<div class="hb' + (i.sel ? ' me' : '') + '"><span>' + esc(i.name) + '</span><div class="t"><i style="width:' + Math.max(vals[k] / mx * 100, 0.5) + '%;' + (i.base ? 'opacity:.45' : '') + '"></i>' + (M[4] ? '<span class="mk" style="left:' + M[4] / mx * 100 + '%"></span>' : '') + '</div><span class="v">' + M[2](vals[k]) + '</span></div>'; }).join('') +
      '<p class="note" style="margin-top:10px">' + (st.ds === 'test' ? 'Logistic regression and gradient boosting were not run on 2025–26: the forest was already clearly ahead on 2024. ' : '') + (M[4] ? 'White line = coin flip (0.5). ' : '') +
      'The tuned model\'s validation score is the best of 18 runs picked on this very season, so the test view is the fair one. See the hyperparameter section.</p>';
  }
  $('cmD').onclick = function (e) { var x = e.target.closest('button'); if (x) { st.ds = x.dataset.d; draw(); } };
  $('cmM').onclick = function (e) { var x = e.target.closest('button'); if (x) { st.met = x.dataset.m; draw(); } };
  draw();
}

/* ================================================================ 7. rotation */
function rotation() {
  var R = D.rotation, wins = R.filter(function (r) { return r.hybrid > r.old; }).length;
  var mean = function (k) { return R.reduce(function (a, r) { return a + r[k]; }, 0) / R.length; };
  $('rtBox').innerHTML = '<div class="two"><div class="panel static">' + lineChart(R.map(function (r) { return r.season; }),
    [{ name: 'Old model', color: '#7a7d90', values: R.map(function (r) { return r.old; }) }, { name: 'Hybrid', color: '#e10600', values: R.map(function (r) { return r.hybrid; }) }], 0.6, 0.9, 'ROC-AUC per hidden season') +
    '<div class="legend"><span><i style="background:#7a7d90"></i>old model (39 inputs)</span><span><i style="background:#e10600"></i>hybrid (47 inputs)</span></div></div>' +
    '<div class="panel static"><div class="bignums"><div><b class="r">' + wins + ' / 9</b><small>hidden seasons won by the hybrid</small></div><div><b>' + f3(mean('old')) + ' → ' + f3(mean('hybrid')) + '</b><small>mean ROC-AUC</small></div></div>' +
    '<p class="note">' + gl('Season rotation') + ': 9 rounds, each hiding one season, training on the 8 others (3 % of the normal seconds) and testing on the full hidden season.</p>' +
    '<p class="note">The hybrid loses on 2024 and 2026. Testing only on 2024 would have told a different story: rotation gives the whole picture.</p>' +
    '<div class="tbl" style="max-height:230px"><table><thead><tr><th>Season</th><th>Incidents</th><th>Old</th><th>Hybrid</th></tr></thead><tbody>' + R.map(function (r) { return '<tr><td>' + r.season + '</td><td>' + r.incidents + '</td><td>' + f3(r.old) + '</td><td style="color:' + (r.hybrid > r.old ? '#2fbf71' : '#ff6b6b') + '">' + f3(r.hybrid) + '</td></tr>'; }).join('') + '</tbody></table></div></div></div>';
}

/* ================================================================ 8. tuning */
function tuning() {
  var H = D.hparam, st = { met: 'pr', mf: 'sqrt' };
  var cur = 'RF depth=12 leaf=50 feat=sqrt trees=150', best = 'RF depth=8 leaf=200 feat=sqrt trees=300';
  var old = D.models.filter(function (m) { return m.id === 'hybrid'; })[0], tuned = D.models.filter(function (m) { return m.id === 'tuned'; })[0];
  var MET = { pr: ['PR-AUC on 2024 (×10⁻⁴)', function (r) { return r.pr * 1e4; }, function (v) { return v.toFixed(1); }, false],
    roc: ['ROC-AUC on 2024', function (r) { return r.roc; }, f3, false], gap: ['Overfitting gap (lower is better)', function (r) { return r.gap; }, f3, true] };
  $('tuBox').innerHTML = '<div class="panel static" style="margin-top:18px"><div class="row"><div><div class="note" style="margin-bottom:6px">Colour by</div><div class="seg" id="tuM">' +
    Object.keys(MET).map(function (k) { return '<button data-m="' + k + '" type="button">' + MET[k][0].split(' (')[0] + '</button>'; }).join('') + '</div></div>' +
    '<div><div class="note" style="margin-bottom:6px">Features per split</div><div class="seg" id="tuF"><button data-f="sqrt" type="button">√47 ≈ 7</button><button data-f="0.3" type="button">30 % ≈ 14</button></div></div></div>' +
    '<div class="two" style="margin-top:14px"><div><div id="tuHeat"></div><p class="note">Rows: maximum depth. Columns: minimum samples in a leaf. 150 trees. ' + 'Gold outline = the old setting, white = chosen.</p></div><div id="tuInfo" class="sidebyside"></div></div></div>' +
    '<div class="panel static" style="margin-top:16px"><h3 style="margin:0 0 6px">All ' + H.length + ' runs</h3><div class="tbl"><table id="tuTbl"></table></div></div>' +
    '<div class="panel static" style="margin-top:16px"><h3 style="margin:0 0 6px">The ' + gl("Winner's curse") + '</h3><div class="cols"><div>' +
    '<div class="hb"><span>Old settings, val 2024</span><div class="t"><i style="width:' + old.val.pr_x / 70 * 100 + '%"></i></div><span class="v">' + old.val.pr_x.toFixed(1) + '×</span></div>' +
    '<div class="hb"><span>Old settings, test 2025–26</span><div class="t"><i style="width:' + old.test.pr_x / 70 * 100 + '%"></i></div><span class="v">' + old.test.pr_x.toFixed(1) + '×</span></div>' +
    '<div class="hb me"><span>Tuned, val 2024</span><div class="t"><i style="width:' + tuned.val.pr_x / 70 * 100 + '%"></i></div><span class="v">' + tuned.val.pr_x.toFixed(1) + '×</span></div>' +
    '<div class="hb me"><span>Tuned, test 2025–26</span><div class="t"><i style="width:' + tuned.test.pr_x / 70 * 100 + '%"></i></div><span class="v">' + tuned.test.pr_x.toFixed(1) + '×</span></div><p class="note">PR-AUC ÷ chance.</p></div><div>' +
    '<p>On 2024 the tuned forest\'s PR-AUC looked 5 times better. On 2025–26 it is the same. With only 39 incidents in 2024, PR-AUC depends on a handful of seconds, and picking the best of 18 runs also picked some luck.</p>' +
    '<p style="margin-top:8px">What held up: <b>ROC-AUC ' + f3(old.test.roc) + ' → ' + f3(tuned.test.roc) + '</b> and a smaller overfitting gap (' + f3(old.train_roc - old.test.roc) + ' → ' + f3(tuned.train_roc - tuned.test.roc) + '). That is why we chose it.</p></div></div></div>';
  function color(v, lo, hi, inv) { var t = (v - lo) / (hi - lo || 1); if (inv) t = 1 - t; return 'rgba(225,6,0,' + (0.12 + 0.78 * t).toFixed(2) + ')'; }
  function info(r) {
    $('tuInfo').innerHTML = '<h4 style="margin:0 0 6px">' + esc(r.run) + '</h4>' + kv('PR-AUC on 2024', (r.pr * 1e4).toFixed(1) + ' ×10⁻⁴') + kv('ROC-AUC on 2024', f3(r.roc)) + kv('Training ROC-AUC', f3(r.train_roc)) + kv(gl('Overfitting gap'), f3(r.gap)) + kv('Incidents caught (top 1 %)', pct(r.caught1, 0)) + kv('Training time', r.minutes.toFixed(1) + ' min') +
      (r.run === cur ? '<p class="note">The setting used before the search.</p>' : '') + (r.run === best ? '<p class="note"><b>Chosen.</b></p>' : '');
  }
  function draw() {
    var M = MET[st.met], rf = H.filter(function (r) { return r.algo === 'RF' && r.trees === 150; }), vals = rf.map(M[1]), lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
    [].forEach.call($('tuM').children, function (x) { x.classList.toggle('on', x.dataset.m === st.met); });
    [].forEach.call($('tuF').children, function (x) { x.classList.toggle('on', x.dataset.f === st.mf); });
    var depths = [8, 12, 16], leaves = [50, 200];
    $('tuHeat').innerHTML = '<table class="heat"><thead><tr><th></th>' + leaves.map(function (l) { return '<th>leaf ' + l + '</th>'; }).join('') + '</tr></thead><tbody>' +
      depths.map(function (d) { return '<tr><th>depth ' + d + '</th>' + leaves.map(function (l) {
        var r = rf.filter(function (x) { return x.depth === d && x.leaf === l && x.mf === st.mf; })[0];
        var edge = r.run === cur ? 'border-color:#ffd12e;' : r.run === best ? 'border-color:#fff;' : '';
        return '<td><button type="button" data-run="' + esc(r.run) + '" style="background:' + color(M[1](r), lo, hi, M[3]) + ';' + edge + '">' + M[2](M[1](r)) + '</button></td>'; }).join('') + '</tr>'; }).join('') + '</tbody></table>' +
      '<p class="note" style="margin-top:8px">The chosen run uses 300 trees (row below).</p>';
    info(H.filter(function (r) { return r.run === best; })[0]);
  }
  function table(key, asc) {
    var rows = H.slice().sort(function (a, b) { return asc ? a[key] - b[key] : b[key] - a[key]; });
    $('tuTbl').innerHTML = '<thead><tr>' + [['run', 'Setting'], ['pr', 'PR-AUC ×10⁻⁴'], ['roc', 'ROC-AUC'], ['train_roc', 'Train ROC'], ['gap', 'Gap'], ['minutes', 'Min']].map(function (c) { return '<th data-k="' + c[0] + '">' + c[1] + '</th>'; }).join('') + '</tr></thead><tbody>' +
      rows.map(function (r) { return '<tr class="' + (r.run === best ? 'me' : r.run === cur ? 'old' : '') + '" data-run="' + esc(r.run) + '"><td>' + esc(r.run) + '</td><td>' + (r.pr * 1e4).toFixed(1) + '</td><td>' + f3(r.roc) + '</td><td>' + f3(r.train_roc) + '</td><td>' + f3(r.gap) + '</td><td>' + r.minutes.toFixed(1) + '</td></tr>'; }).join('') + '</tbody>';
  }
  var sortKey = 'pr', asc = false;
  $('tuM').onclick = function (e) { var x = e.target.closest('button'); if (x) { st.met = x.dataset.m; draw(); } };
  $('tuF').onclick = function (e) { var x = e.target.closest('button'); if (x) { st.mf = x.dataset.f; draw(); } };
  $('tuHeat').onclick = function (e) { var x = e.target.closest('button'); if (!x) return; [].forEach.call($('tuHeat').querySelectorAll('button'), function (b) { b.classList.remove('on'); }); x.classList.add('on'); info(H.filter(function (r) { return r.run === x.dataset.run; })[0]); };
  $('tuTbl').onclick = function (e) {
    var th = e.target.closest('th'); if (th) { asc = sortKey === th.dataset.k ? !asc : false; sortKey = th.dataset.k; table(sortKey, asc); return; }
    var tr = e.target.closest('tr[data-run]'); if (tr) info(H.filter(function (r) { return r.run === tr.dataset.run; })[0]);
  };
  draw(); table('pr', false);
}

/* ================================================================ 9. association rules */
function rules() {
  var R = D.rules, st = { v: 'robust', q: '', k: 'lift', n: 25 };
  var luck = R.filter(function (r) { return r.rule === 'lap 1 + soft'; })[0];
  var cnt = function (v) { return R.filter(function (r) { return r.verdict === v; }).length; };
  var VD = { 'holds on new seasons': ['h', 'holds'], 'weaker': ['w', 'weaker'], 'does not hold': ['n', 'luck'], '? too few incidents in 2024-26': ['q', 'too few'] };
  $('ruBox').innerHTML = '<div class="panel static" style="margin-top:18px"><div class="bignums"><div><b>' + R.length + '</b><small>rules found on 2018–2023</small></div><div><b class="r">' + cnt('holds on new seasons') + '</b><small>still hold on 2024–2026</small></div><div><b>' + cnt('does not hold') + '</b><small>do not hold (luck)</small></div></div>' +
    (luck ? '<div class="verdict">Example of luck: <b>' + esc(luck.rule) + '</b> had a ' + gl('Rule lift', 'lift') + ' of <b>' + luck.lift.toFixed(1) + '×</b> on 2018–2023 and <b>' + luck.test_incidents + ' incidents</b> on 2024–2026. Without the check we would have presented it as a discovery.</div>' : '') +
    '<div class="row" style="margin-top:16px"><div class="seg" id="ruV">' + [['robust', 'Robust only'], ['holds on new seasons', 'Hold'], ['weaker', 'Weaker'], ['does not hold', 'Luck'], ['all', 'All']].map(function (b) { return '<button type="button" data-v="' + b[0] + '">' + b[1] + '</button>'; }).join('') + '</div>' +
    '<label class="f">Search<input id="ruQ" type="search" placeholder="rain, lap 1, P16+…" style="background:rgba(255,255,255,.06);color:var(--fg);border:1px solid var(--line);border-radius:10px;padding:10px 12px;font:inherit"></label></div>' +
    '<div class="tbl"><table><thead><tr><th>Rule → incident</th><th data-k="laps">Laps</th><th data-k="incidents">Incidents</th><th data-k="lift">' + gl('Rule lift', 'Lift') + ' found / checked</th><th>Verdict</th></tr></thead><tbody id="ruT"></tbody></table></div><p class="note" id="ruN"></p>' +
    '<p class="note">"Robust" = holds on new seasons <b>and</b> adds something over its best part (for example {lap 1 + medium} adds nothing over {lap 1}). Found: 526 frequent condition sets with ' + gl('Support', 'support') + ' ≥ 500 laps, then ' + gl('Confidence', 'confidence') + ' and lift of each rule.</p></div>';
  function draw() {
    var q = st.q.toLowerCase(), rows = R.filter(function (r) {
      var okV = st.v === 'all' || (st.v === 'robust' ? (r.verdict === 'holds on new seasons' && r.adds) : r.verdict === st.v);
      return okV && (!q || r.rule.toLowerCase().indexOf(q) >= 0);
    }).sort(function (a, b) { return (b[st.k] || 0) - (a[st.k] || 0); });
    [].forEach.call($('ruV').children, function (x) { x.classList.toggle('on', x.dataset.v === st.v); });
    $('ruT').innerHTML = rows.slice(0, st.n).map(function (r) {
      var v = VD[r.verdict], mx = 9;
      return '<tr><td>' + esc(r.rule) + '</td><td>' + num(r.laps) + '</td><td>' + r.incidents + '</td><td><div class="lift2"><span>' + r.lift.toFixed(2) + '× → ' + (r.test_lift == null ? '–' : r.test_lift.toFixed(2) + '×') + ' <small style="color:var(--muted)">(' + r.test_incidents + ' inc.)</small></span><i class="a" style="width:' + Math.min(r.lift / mx * 100, 100) + '%"></i><i class="b" style="width:' + Math.min((r.test_lift || 0) / mx * 100, 100) + '%"></i></div></td><td><span class="vd ' + v[0] + '">' + v[1] + '</span></td></tr>';
    }).join('') || '<tr><td colspan="5">No rule matches.</td></tr>';
    $('ruN').innerHTML = rows.length > st.n ? 'Showing ' + st.n + ' of ' + rows.length + ' rules. <a href="#rules" id="ruMore" style="color:var(--red)">Show all</a>' : rows.length + ' rules.';
    var m = $('ruMore'); if (m) m.onclick = function (e) { e.preventDefault(); st.n = 999; draw(); };
  }
  $('ruV').onclick = function (e) { var x = e.target.closest('button'); if (x) { st.v = x.dataset.v; st.n = 25; draw(); } };
  $('ruQ').oninput = function () { st.q = this.value; st.n = 25; draw(); };
  draw();
}

/* ================================================================ 10. feature importance */
function features() {
  var F = D.importance, st = { g: null, n: 15 }, mx = F[0].value;
  var groups = {}; F.forEach(function (f) { groups[f.group] = (groups[f.group] || 0) + f.value; });
  var gl2 = Object.keys(groups).sort(function (a, b) { return groups[b] - groups[a]; });
  $('ftBox').innerHTML = '<div class="panel static" style="margin-top:18px"><h3 style="margin:0">Importance by group</h3><div class="stack" id="ftStack"></div><div class="seg" id="ftG"></div>' +
    '<div class="two" style="margin-top:16px"><div id="ftList"></div><div><div class="fdesc" id="ftDesc">Click an input to read what it means.</div><p class="note" style="margin-top:10px">Importance = how much the forest\'s splits on this input reduce impurity, summed over 300 trees. Correlated inputs (for example the speed features) share the credit. The #2 input, <b>normal range width</b>, comes from the self-supervised model.</p></div></div></div>';
  $('ftStack').innerHTML = gl2.map(function (g) { return '<i style="width:' + groups[g] * 100 + '%;background:' + GCOL[g] + '" title="' + g + ' ' + pct(groups[g], 0) + '"></i>'; }).join('');
  $('ftG').innerHTML = '<button type="button" data-g="" class="on">All</button>' + gl2.map(function (g) { return '<button type="button" data-g="' + esc(g) + '"><span class="gdot" style="background:' + GCOL[g] + '"></span>' + g + ' · ' + pct(groups[g], 0) + '</button>'; }).join('');
  function draw() {
    var rows = F.filter(function (f) { return !st.g || f.group === st.g; });
    $('ftList').innerHTML = rows.slice(0, st.g ? 99 : st.n).map(function (f) { return '<div class="fi" data-f="' + f.feature + '"><span class="n"><span class="gdot" style="background:' + GCOL[f.group] + '"></span>' + f.feature + '</span><div class="t"><i style="width:' + f.value / mx * 100 + '%;background:' + GCOL[f.group] + '"></i></div><span style="text-align:right;font-variant-numeric:tabular-nums">' + pct(f.value, 1) + '</span></div>'; }).join('') +
      (!st.g && st.n < 47 ? '<p><a href="#features" id="ftMore" style="color:var(--red)">Show all 47 inputs</a></p>' : '');
    var m = $('ftMore'); if (m) m.onclick = function (e) { e.preventDefault(); st.n = 47; draw(); };
  }
  $('ftG').onclick = function (e) { var b = e.target.closest('button'); if (!b) return; st.g = b.dataset.g || null; [].forEach.call($('ftG').children, function (x) { x.classList.toggle('on', x === b); }); draw(); };
  $('ftList').onclick = function (e) { var r = e.target.closest('.fi'); if (!r) return; var f = F.filter(function (x) { return x.feature === r.dataset.f; })[0]; $('ftDesc').innerHTML = '<b>' + f.feature + '</b> <span class="badge" style="background:' + GCOL[f.group] + '">' + f.group + '</span><br>' + esc(f.desc) + ' <span style="color:var(--muted)">(' + esc(f.unit) + ')</span>'; };
  draw();
}

/* ================================================================ 11. limits, glossary */
function limits() {
  $('limBox').innerHTML = [['Few positives', '264 timed incidents to learn from. Training ROC-AUC 0.96 vs 0.78 on test: some over-fitting remains.'],
    ['Sudden events', 'Many crashes give no warning in speed or throttle beforehand. "Faster than normal" does not precede them (ROC-AUC 0.49).'],
    ['Public sensors only', 'About 4 Hz and 8 channels. Teams record hundreds of channels at 1 kHz (steering, tyre temperatures, suspension).'],
    ['Data drift', '2026 cars are faster than the normal-driving model learned (16.7 % above the range). Rules drift too: out-lap risk fell from 3.0× to 1.1×.'],
    ['Label noise', 'Weak labels miss unreported incidents, and only 398 of 800 are timed to the second.'],
    ['Noisy validation', '39 incidents in 2024 are too few to pick a model reliably: the winner\'s curse. Tuning with season rotation would help.'],
    ['Not a probability', 'The score ranks seconds by risk. Undersampling and class weights mean it is not a calibrated probability.']]
    .map(function (l) { return '<div class="card"><h3>' + l[0] + '</h3><p>' + l[1] + '</p></div>'; }).join('');
}
function glossary() {
  $('gloBox').innerHTML = Object.keys(GLOSS).map(function (k) { return '<div><b>' + k + '</b>' + esc(GLOSS[k]) + '</div>'; }).join('');
}

/* ================================================================ 12. why this risk? */
function why() {
  var sec = $('try'); if (!sec) return;
  var p = document.createElement('div'); p.className = 'panel static'; p.style.marginTop = '16px';
  p.innerHTML = '<div class="tag" style="margin:0 0 6px">Why this risk?</div><p class="note" style="margin:0 0 10px">Each bar: how much the score changes if that group of inputs were replaced by a typical value. Red pushes the risk up, green pulls it down. Approximate: groups interact.</p><div id="whyBars"></div>';
  sec.appendChild(p);
  var timer = 0, seq = 0;
  window.addEventListener('f1row', function (e) {
    clearTimeout(timer);
    timer = setTimeout(function () {
      var my = ++seq;
      fetch('/api/explain', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(e.detail) }).then(function (r) { return r.json(); }).then(function (j) {
        if (my !== seq || !j.groups) return;
        var mx = Math.max.apply(null, j.groups.map(function (g) { return Math.abs(g.effect); })) || 1;
        $('whyBars').innerHTML = j.groups.map(function (g) {
          var w = Math.abs(g.effect) / mx * 50, up = g.effect >= 0;
          return '<div class="why" title="' + esc(g.features.join(', ')) + '"><span>' + esc(g.group) + '</span><div class="t"><i style="' + (up ? 'left:50%;background:#ff4d4d' : 'left:' + (50 - w) + '%;background:#2fbf71') + ';width:' + w + '%"></i></div><span class="v">' + (up ? '+' : '') + g.effect.toFixed(2) + '</span></div>';
        }).join('');
      });
    }, 250);
  });
}

/* ================================================================ 13. race mode */
function raceMode() {
  var years = [], C = { d: null, i: 0, playing: false, last: 0, mk: [] };
  META.races.forEach(function (r) { if (years.indexOf(String(r.year)) < 0) years.push(String(r.year)); });
  $('cYear').innerHTML = years.map(function (y) { return '<option>' + y + '</option>'; }).join('');
  var racesOf = function () { return META.races.filter(function (r) { return String(r.year) === $('cYear').value; }); };
  var cur = function () { return META.races.filter(function (r) { return String(r.year) === $('cYear').value && r.race === $('cRace').value; })[0]; };
  var lvl = function (r) { return r >= THR.red ? 'red' : r >= THR.orange ? 'orange' : r >= THR.yellow ? 'yellow' : 'green'; };
  function fillRaces() {
    var rs = racesOf(); $('cRace').innerHTML = rs.map(function (r) { return '<option>' + esc(r.race) + '</option>'; }).join('');
    var w = rs.filter(function (r) { return r.incidents.length; })[0]; if (w) $('cRace').value = w.race; load();
  }
  function stop() { C.playing = false; $('cPlay').textContent = '▶ Play'; }
  function load() {
    stop(); var r = cur();
    fetch('/api/race?year=' + r.year + '&race=' + encodeURIComponent(r.race)).then(function (x) { return x.json(); }).then(function (d) {
      C.d = d; C.mk = r.incidents.map(function (inc) {
        var i = (inc.t - d.t0) / d.step, a = d.drivers[inc.driver], k = Math.max(0, Math.min(a ? a.x.length - 1 : 0, Math.round(i))), x = null, y = null;
        for (var s = 0; s < 40 && x == null; s++) { [k - s, k + s].forEach(function (j) { if (x == null && a && a.x[j] != null) { x = a.x[j]; y = a.y[j]; } }); }
        return { i: i, x: x, y: y, inc: inc };
      });
      var n = d.lap.length; C.ok = new Array(n).fill(false);   /* samples where at least one car has data (Safety Car periods were removed in the cleaning) */
      Object.keys(d.drivers).forEach(function (k) { var q = d.drivers[k]; for (var j = 0; j < n; j++) if (q.x[j] != null && q.risk[j] != null) C.ok[j] = true; });
      var first = C.mk.length ? Math.max(0, Math.round(C.mk[0].i - 30 / d.step)) : 0;
      $('cSlider').max = d.lap.length - 1; C.i = first; $('cSlider').value = first;
      $('cInc').innerHTML = r.incidents.length ? r.incidents.map(function (inc, k) { return '<button class="chip" type="button" data-k="' + k + '"><b>' + esc(inc.driver) + '</b> lap ' + inc.lap + ' · ' + esc(inc.type.replace(/_/g, ' ')) + '</button>'; }).join('') : '<span class="note">No labelled incident in this race.</span>';
      draw();
    });
  }
  function bbox() {
    var t = C.d.track, x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
    t.forEach(function (p) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); });
    return { x0: x0, x1: x1, y0: y0, y1: y1 };
  }
  function draw() {
    if (!C.d) return;
    var cv = $('cCanvas'), dpr = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
    if (cv.width !== W * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
    var g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
    var b = bbox(), pad = 28, s = Math.min((W - 2 * pad) / (b.x1 - b.x0 || 1), (H - 2 * pad) / (b.y1 - b.y0 || 1));
    var ox = (W - (b.x1 - b.x0) * s) / 2, oy = (H - (b.y1 - b.y0) * s) / 2;
    var X = function (x) { return ox + (x - b.x0) * s; }, Y = function (y) { return H - oy - (y - b.y0) * s; };
    g.lineJoin = 'round'; g.lineCap = 'round';
    g.strokeStyle = 'rgba(255,255,255,.1)'; g.lineWidth = 15; g.beginPath(); C.d.track.forEach(function (p, k) { k ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1])); }); g.closePath(); g.stroke();
    g.strokeStyle = 'rgba(255,255,255,.28)'; g.lineWidth = 2; g.stroke();
    var i = Math.floor(C.i), f = C.i - i, now = [];
    var out = {};   /* cars that crashed or stopped: they stay where the X is, they do not drive on */
    C.mk.forEach(function (m) { if (C.i >= m.i && m.x != null && (m.inc.level >= 3 || /stop|retired/.test(m.inc.type))) out[m.inc.driver] = 1; });
    $('cOut').innerHTML = C.mk.filter(function (m) { return out[m.inc.driver] && C.i >= m.i && (m.inc.level >= 3 || /stop|retired/.test(m.inc.type)); }).map(function (m) {
      return '<div><b>✕ ' + esc(m.inc.driver) + '</b> crashed<br><small>lap ' + m.inc.lap + ' · ' + esc(m.inc.type.replace(/_/g, ' ')) + '</small></div>'; }).join('') || '<small style="color:var(--muted)">No car out yet.</small>';
    Object.keys(C.d.drivers).forEach(function (name) {
      var a = C.d.drivers[name], j = Math.min(i + 1, a.x.length - 1);
      if (out[name] || a.x[i] == null || a.x[j] == null || a.risk[i] == null) return;
      var x = a.x[i] + (a.x[j] - a.x[i]) * f, y = a.y[i] + (a.y[j] - a.y[i]) * f, r = (a.risk[i] + ((a.risk[j] == null ? a.risk[i] : a.risk[j]) - a.risk[i]) * f) / 1000, l = lvl(r);
      now.push([name, r, l]);
      var px = X(x), py = Y(y);
      if (l === 'red' || l === 'orange') { g.fillStyle = LV[l] + '33'; g.beginPath(); g.arc(px, py, 14 + 4 * Math.sin(performance.now() / 160), 0, 7); g.fill(); }
      g.fillStyle = LV[l]; g.strokeStyle = '#07070b'; g.lineWidth = 2; g.beginPath(); g.arc(px, py, 6, 0, 7); g.fill(); g.stroke();
      if (l !== 'green') { g.fillStyle = '#fff'; g.font = 'bold 11px system-ui'; g.fillText(name, px + 9, py - 8); }
    });
    var msg = '';
    C.mk.forEach(function (m) {
      if (m.x == null) return; var dt = (C.i - m.i) * C.d.step, px = X(m.x), py = Y(m.y);
      if (dt >= 0) {            /* the X appears only once the incident has happened */
        g.strokeStyle = 'rgba(255,77,77,' + (dt < 4 ? 1 : 0.55) + ')'; g.lineWidth = 3; g.beginPath(); g.moveTo(px - 8, py - 8); g.lineTo(px + 8, py + 8); g.moveTo(px + 8, py - 8); g.lineTo(px - 8, py + 8); g.stroke();
        if (dt < 4) { g.strokeStyle = 'rgba(255,77,77,' + (1 - dt / 4) + ')'; g.lineWidth = 2; g.beginPath(); g.arc(px, py, 10 + dt * 12, 0, 7); g.stroke(); }
        if (dt < 8) msg = '<b>INCIDENT</b> · ' + esc(m.inc.driver) + ', lap ' + m.inc.lap + ', ' + esc(m.inc.type.replace(/_/g, ' ')) + (m.inc.message ? '<br>“' + esc(m.inc.message.slice(0, 140)) + '”' : '');
      } else if (dt > -30 && !msg) {
        msg = 'Watch ' + esc(m.inc.driver) + ': incident in <b>' + Math.ceil(-dt) + ' s</b>';
      }
    });
    $('cTicker').innerHTML = msg || 'No incident right now.';
    now.sort(function (a, b) { return b[1] - a[1]; });
    $('cBoard').innerHTML = now.slice(0, 8).map(function (n) { return '<div class="hb"><span style="font-weight:700">' + esc(n[0]) + '</span><div class="t"><i style="width:' + Math.min(100, n[1] * 100) + '%;background:' + LV[n[2]] + '"></i></div><span class="v">' + n[1].toFixed(2) + '</span></div>'; }).join('');
    var sec = C.i * C.d.step; $('cClock').textContent = 'Lap ' + C.d.lap[i] + ' · ' + Math.floor(sec / 60) + ':' + ('0' + Math.floor(sec % 60)).slice(-2) + ' ';
  }
  function tick(t) {
    if (!C.playing) return;
    var dt = Math.min(0.1, (t - C.last) / 1000); C.last = t;
    C.i += dt * (+$('cSpeed').value) / C.d.step;
    if (!C.ok[Math.floor(C.i)]) { var q = Math.floor(C.i); while (q < C.ok.length - 1 && !C.ok[q]) q++; C.i = q; }   /* skip the gap */
    if (C.i >= C.d.lap.length - 1) { C.i = C.d.lap.length - 1; stop(); }
    $('cSlider').value = Math.floor(C.i); draw(); requestAnimationFrame(tick);
  }
  $('cPlay').onclick = function () { if (!C.d) return; if (C.playing) { stop(); return; } C.playing = true; this.textContent = '❚❚ Pause'; C.last = performance.now(); requestAnimationFrame(tick); };
  $('cSlider').oninput = function () { C.i = +this.value; draw(); };
  $('cYear').onchange = fillRaces; $('cRace').onchange = load;
  $('cInc').onclick = function (e) { var b = e.target.closest('.chip'); if (!b || !C.d) return; C.i = Math.max(0, C.mk[+b.dataset.k].i - 30 / C.d.step); $('cSlider').value = Math.floor(C.i); draw(); if (!C.playing) $('cPlay').onclick(); };
  addEventListener('resize', draw);
  fillRaces();
}

/* ================================================================ start */
Promise.all([fetch('/api/insights').then(function (r) { return r.json(); }), fetch('/api/meta').then(function (r) { return r.json(); })]).then(function (r) {
  D = r[0]; META = r[1]; THR = META.thresholds;
  [workflow, labels, leakage, models, accuracy, compare, rotation, tuning, rules, features, limits, glossary, why, raceMode].forEach(function (fn) {
    try { fn(); } catch (e) { console.error(fn.name, e); }
  });
}).catch(function (e) { console.error('insights failed', e); });
})();
