import { MODELS, PITCHES, parseRounds } from './data.js';

const game = document.querySelector('#game');
const dateFormat = new Intl.DateTimeFormat('en-US', {
  month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC',
});
const modelKeys = Object.keys(MODELS);
const svgNS = 'http://www.w3.org/2000/svg';
const icons = {
  arrow: '<path d="M3 8h10m-4-4 4 4-4 4"/>',
  play: '<path d="m6 3 7 5-7 5z"/>',
  replay: '<path d="M2.5 5.5V2.8m0 2.7h2.8m-2.7 0a5.7 5.7 0 1 1-.2 4.8"/>',
  external: '<path d="M8 3h5v5m0-5L7 9m5 1v3H3V4h3"/>',
};

let rounds = [];
let roundIndex = 0;
let phase = 'pick';
let pick = '';
let activeModel = modelKeys[0];
let showVideo = false;
let guesses = [];

function el(tag, className = '', content = '') {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== '') node.textContent = content;
  return node;
}

function icon(name) {
  const svg = document.createElementNS(svgNS, 'svg');
  svg.setAttribute('viewBox', '0 0 16 16');
  svg.setAttribute('aria-hidden', 'true');
  svg.innerHTML = icons[name];
  return svg;
}

function button(label, action, { className = 'button', symbol } = {}) {
  const control = el('button', className, label);
  control.type = 'button';
  if (symbol) control.append(icon(symbol));
  control.addEventListener('click', action);
  return control;
}

function title(tag, text, className = '') {
  const heading = el(tag, className, text);
  heading.tabIndex = -1;
  return heading;
}

function progress(final = false) {
  const bar = el('div', 'round-line');
  bar.tabIndex = -1;
  const label = el('span', 'round-label', final ? 'Game complete' : `Round ${roundIndex + 1} of ${rounds.length}`);
  const meter = el('div', 'progress');
  meter.setAttribute('aria-hidden', 'true');
  for (let i = 0; i < rounds.length; i += 1) {
    const state = final || i < roundIndex ? ' complete' : i === roundIndex ? ' current' : '';
    meter.append(el('span', `progress-part${state}`));
  }
  bar.append(label, meter);
  return bar;
}

function ordinal(value) {
  const lastTwo = value % 100;
  const suffixes = { 1: 'st', 2: 'nd', 3: 'rd' };
  return `${value}${lastTwo >= 11 && lastTwo <= 13 ? 'th' : suffixes[value % 10] ?? 'th'}`;
}

function matchup(round) {
  const context = el('div', 'matchup');
  const names = el('div', 'players');
  const pitcher = el('div', 'player');
  const batter = el('div', 'player');
  pitcher.append(el('span', 'tag', 'Pitcher'), el('span', 'player-name', round.pitcher));
  batter.append(el('span', 'tag', 'Batter'), el('span', 'player-name', round.batter));
  names.append(pitcher, el('span', 'versus', 'vs'), batter);
  const details = el('div', 'match-details');
  const count = el('div', 'count');
  const countNumber = el('span', 'count-number', `${round.balls}–${round.strikes}`);
  countNumber.setAttribute('aria-hidden', 'true');
  count.append(el('span', 'tag', 'Count'), countNumber,
    el('span', 'sr-only', `${round.balls} balls, ${round.strikes} strikes`));
  const inning = el('div', 'inning');
  inning.append(el('span', 'tag', 'Inning'), el('span', 'inning-number', `${round.half} ${ordinal(round.inning)}`));
  const date = el('div', 'game-date');
  const dateText = el('time', 'date-text', dateFormat.format(round.date));
  dateText.dateTime = round.date.toISOString().slice(0, 10);
  date.append(el('span', 'teams', `${round.away} at ${round.home}`), dateText);
  details.append(count, inning, date);
  context.append(names, details);
  return context;
}

function svgElement(tag, attributes, content = '') {
  const node = document.createElementNS(svgNS, tag);
  Object.entries(attributes).forEach(([name, value]) => node.setAttribute(name, value));
  if (content) node.textContent = content;
  return node;
}

function plot(round, reveal) {
  const points = round.previousPitches;
  const width = 460;
  const height = 310;
  const halfPlate = 17 / 24;
  const xLimit = Math.max(2.1, ...points.map(({ x }) => Math.abs(x) + 0.27));
  const bottom = Math.min(0, ...points.map(({ z }) => z - 0.23));
  const top = Math.max(round.top + 0.75, ...points.map(({ z }) => z + 0.25));
  const scale = Math.min((width - 96) / (2 * xLimit), (height - 41) / (top - bottom));
  const xCoordinate = x => width / 2 + x * scale;
  const yCoordinate = z => 10 + ((height - 41) - (top - bottom) * scale) / 2 + (top - z) * scale;
  const zoneLeft = xCoordinate(-halfPlate);
  const zoneRight = xCoordinate(halfPlate);
  const zoneTop = yCoordinate(round.top);
  const zoneBottom = yCoordinate(round.bottom);
  const zoneWidth = zoneRight - zoneLeft;
  const zoneHeight = zoneBottom - zoneTop;
  const svg = svgElement('svg', { viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-labelledby': 'zone-title zone-description' });
  svg.append(
    svgElement('title', { id: 'zone-title' }, 'Strike zone from the catcher’s view'),
    svgElement('desc', { id: 'zone-description' },
      'Locations in feet from the center of home plate and above the ground. '
      + points.map(({ n, type, x, z }) => `Pitch ${n}, ${PITCHES[type]}, horizontal ${x}, height ${z}.`).join(' ')
      + (reveal ? ` Next pitch: ${PITCHES[round.actual]}, horizontal ${round.x}, height ${round.z}.` : '')),
  );
  const measurementY = yCoordinate(Math.max(0, bottom));
  svg.append(
    svgElement('path', { d: `M42 ${measurementY}H418 M230 10V${measurementY}`, class: 'plot-guide' }),
    svgElement('rect', { x: zoneLeft, y: zoneTop, width: zoneWidth, height: zoneHeight, class: 'zone-rect' }),
  );

  for (let i = 1; i < 3; i += 1) {
    const col = zoneLeft + (zoneWidth / 3) * i;
    const row = zoneTop + (zoneHeight / 3) * i;
    svg.append(svgElement('path', { d: `M${col} ${zoneTop}V${zoneBottom} M${zoneLeft} ${row}H${zoneRight}`, class: 'zone-grid' }));
  }

  [1, 2, 3, 4].filter(mark => mark >= bottom && mark <= top).forEach(mark => {
    const y = yCoordinate(mark);
    svg.append(
      svgElement('path', { d: `M42 ${y}h7`, class: 'plot-tick' }),
      svgElement('text', { x: 33, y, class: 'plot-axis', 'text-anchor': 'end', 'dominant-baseline': 'central' }, `${mark} ft`),
    );
  });
  const plateCenter = width / 2;
  const plateY = Math.min(measurementY + 7, height - 19);
  svg.append(svgElement('path', {
    d: `M${plateCenter - 21} ${plateY}h42v7l-21 9-21-9z`,
    class: 'home-plate',
  }));

  points.forEach(point => {
    const x = xCoordinate(point.x);
    const y = yCoordinate(point.z);
    const marker = svgElement('g', { class: 'past-marker' });
    marker.append(
      svgElement('title', {}, `Pitch ${point.n} · ${PITCHES[point.type]}`),
      svgElement('circle', { cx: x, cy: y, r: 13 }),
      svgElement('text', { x, y, 'text-anchor': 'middle', 'dominant-baseline': 'central' }, point.n),
    );
    svg.append(marker);
  });

  if (reveal) {
    const trueX = xCoordinate(round.x);
    const trueY = yCoordinate(round.z);
    const x = Math.max(53, Math.min(width - 53, trueX));
    const y = Math.max(21, Math.min(height - 38, trueY));
    const outside = x !== trueX || y !== trueY;
    const marker = svgElement('g', { class: 'actual-marker', transform: `translate(${x} ${y})` });
    marker.append(
      svgElement('title', {}, `Pitch ${round.pitch} · ${PITCHES[round.actual]}${outside ? ' · beyond the plot scale' : ''}`),
      svgElement('circle', { r: 21, class: 'actual-ring' }),
      svgElement('circle', { r: 14, class: 'actual-dot' }),
      svgElement('text', { 'text-anchor': 'middle', 'dominant-baseline': 'central' }, round.pitch),
    );
    if (outside) {
      const angle = Math.atan2(trueY - y, trueX - x) * 180 / Math.PI;
      marker.append(svgElement('path', { d: 'M23 -4l5 4-5 4z', transform: `rotate(${angle})`, class: 'outside-arrow' }));
    }
    svg.append(marker);
  }
  return svg;
}

function chart(round, reveal) {
  const frame = el('figure', 'zone-frame');
  const header = el('div', 'zone-header');
  header.append(el('h2', '', 'Strike zone'), el('span', '', 'Catcher’s view'));
  frame.append(header, plot(round, reveal));

  const legend = el('figcaption', 'zone-legend');
  if (round.previousPitches.length) {
    const history = el('ol', 'pitch-history');
    history.setAttribute('aria-label', 'Earlier pitches in this at-bat');
    round.previousPitches.forEach(({ n, type }) => {
      const item = el('li');
      item.append(el('span', 'legend-number', String(n)), el('span', '', PITCHES[type]));
      history.append(item);
    });
    legend.append(history);
  } else {
    legend.append(el('p', 'empty-history', 'First pitch of the at-bat.'));
  }

  if (reveal) {
    const actual = el('span', 'chart-actual');
    actual.append(el('span', 'legend-number actual-number', String(round.pitch)), el('span', '', 'Actual pitch'));
    legend.append(actual);
  }
  frame.append(legend);
  return frame;
}

function clip(round) {
  const frame = el('section', 'zone-frame clip-frame');
  frame.setAttribute('aria-label', 'Official pitch footage');
  frame.tabIndex = -1;
  const header = el('div', 'zone-header');
  header.append(el('h2', '', 'Pitch footage'), el('span', '', 'MLB'));
  const player = el('div', 'player-frame');
  const footer = el('div', 'clip-footer');
  const external = el('a', 'clip-link', 'Watch on MLB');
  external.href = round.footage.mlb;
  external.target = '_blank';
  external.rel = 'noopener noreferrer';
  external.append(icon('external'));
  footer.append(external);

  function embed() {
    const iframe = el('iframe', 'clip-media');
    iframe.title = 'MLB pitch footage';
    iframe.allow = 'autoplay; encrypted-media; picture-in-picture; fullscreen';
    iframe.allowFullscreen = true;
    iframe.src = round.footage.embed;
    player.replaceChildren(iframe);
  }

  if (round.footage.mp4) {
    const video = el('video', 'clip-media');
    video.controls = true;
    video.playsInline = true;
    video.preload = 'metadata';
    video.setAttribute('aria-label', 'MLB pitch footage');
    video.addEventListener('ended', () => {
      if (video.isConnected && phase === 'watch') reveal();
    });
    video.addEventListener('error', () => {
      if (round.footage.embed) {
        embed();
      } else {
        player.replaceChildren(el('p', 'clip-error', 'The inline player couldn’t load. Watch the clip on MLB.'));
      }
    });
    video.src = round.footage.mp4;
    player.append(video);
  } else {
    embed();
  }

  frame.append(header, player, footer);
  return frame;
}

function playClip() {
  // The player is attached while the lock or replay gesture is still active.
  game.querySelector('video')?.play().catch(() => {
    // Native controls are available if the browser requires a second gesture.
  });
}

function choicePanel(round) {
  const panel = el('section', 'call-panel');
  const heading = title('h2', 'Call the pitch');
  const help = el('p', 'panel-help', 'Use the count and earlier pitches to make your pick.');
  const fieldset = el('fieldset', 'choices');
  const legend = el('legend', 'sr-only', 'Your next pitch prediction');
  fieldset.append(legend);
  const lock = button('Lock in & watch', () => {
    if (!pick || phase !== 'pick') return;
    guesses[roundIndex] = pick;
    phase = 'watch';
    showVideo = true;
    render();
    playClip();
    focusStage('.clip-frame');
  }, { symbol: 'play' });
  lock.disabled = !pick;
  round.choices.forEach(code => {
    const label = el('label', 'choice');
    const input = el('input');
    input.type = 'radio';
    input.name = 'pitch-choice';
    input.value = code;
    input.checked = pick === code;
    input.addEventListener('change', () => {
      pick = code;
      lock.disabled = false;
    });
    const choice = el('span', 'choice-label');
    choice.append(el('span', 'radio-mark'), el('span', '', PITCHES[code]));
    label.append(input, choice);
    fieldset.append(label);
  });
  const actions = el('div', 'actions');
  actions.append(lock);
  panel.append(heading, help, fieldset, actions);
  return panel;
}

function reveal() {
  if (phase !== 'watch') return;
  phase = 'result';
  showVideo = false;
  render();
  focusStage();
}

function watchPanel() {
  const panel = el('section', 'call-panel watch-panel');
  panel.append(
    title('h2', 'Watch the pitch'),
    el('p', 'panel-help', 'Watch the clip, then see how your call compares with the models.'),
    pickSummary(pick),
    button('Show result', reveal, { symbol: 'arrow' }),
  );
  return panel;
}

function pickSummary(code) {
  const summary = el('div', 'pick-summary');
  summary.append(el('span', 'tag', 'Your call'), el('strong', '', PITCHES[code]));
  return summary;
}

function percent(probability) {
  if (probability > 0 && probability < 0.001) return '<0.1%';
  return `${(probability * 100).toFixed(1).replace(/\.0$/, '')}%`;
}

function observation(round, modelKey, entries) {
  const [topCode, confidence] = entries[0];
  const rank = entries.findIndex(([code]) => code === round.actual);
  const actualProbability = entries[rank]?.[1];
  if (modelKey === 'transformer' && round.category === 'close' && entries[1]) {
    const [secondCode, secondProbability] = entries[1];
    const gap = ((confidence - secondProbability) * 100).toFixed(1).replace(/\.0$/, '');
    const actual = rank >= 0 && rank > 1 ? ` The actual pitch ranked ${ordinal(rank + 1)} at ${percent(actualProbability)}.` : '';
    return `${PITCHES[topCode]} edged ${PITCHES[secondCode].toLowerCase()} by ${gap} percentage points.${actual}`;
  }
  if (topCode === round.actual) {
    return `${MODELS[modelKey]} gave ${PITCHES[round.actual].toLowerCase()} the highest probability at ${percent(confidence)}.`;
  }
  const top = modelKey === 'transformer' && round.category === 'confident_wrong'
    ? `The Transformer’s top call missed despite giving ${PITCHES[topCode].toLowerCase()} ${percent(confidence)}.`
    : `${MODELS[modelKey]} favored ${PITCHES[topCode].toLowerCase()} at ${percent(confidence)}.`;
  if (rank < 0) return `${top} Its scores didn’t include the actual pitch.`;
  if (rank === 1 && confidence - actualProbability <= 0.1) {
    return `Only ${((confidence - actualProbability) * 100).toFixed(1).replace(/\.0$/, '')} percentage points separated the top call and the actual pitch.`;
  }
  return `${top} The actual pitch ranked ${ordinal(rank + 1)} at ${percent(actualProbability)}.`;
}

function rankings(round, modelKey) {
  const panel = el('div', 'ranking-panel');
  panel.id = 'score-panel';
  panel.setAttribute('role', 'tabpanel');
  panel.setAttribute('aria-labelledby', `model-${modelKey}`);
  panel.tabIndex = 0;
  const entries = round.models[modelKey];
  if (!entries) {
    panel.append(el('p', 'unavailable', `${MODELS[modelKey]} probabilities are unavailable for this pitch. This round is unscored for that model.`));
    return panel;
  }
  const legend = el('div', 'rank-legend');
  legend.append(el('span', '', 'Pitch probability'), el('span', '', 'Highest first'));
  const rows = el('ol', 'rankings');
  entries.forEach(([code, probability], index) => {
    const entry = el('li', 'rank-row');
    const label = el('div', 'rank-label', PITCHES[code]);
    const tags = el('span', 'rank-tags');
    if (index === 0) tags.append(el('span', 'rank-tag', 'Top call'));
    if (code === round.actual) tags.append(el('span', 'rank-tag actual-tag', 'Actual'));
    if (code === pick) tags.append(el('span', 'rank-tag pick-tag', 'Your call'));
    label.append(tags);
    const track = el('div', 'rank-track');
    const fill = el('span', code === round.actual ? 'rank-fill rank-actual' : 'rank-fill');
    fill.style.width = `${probability * 100}%`;
    track.append(fill);
    track.setAttribute('aria-hidden', 'true');
    entry.append(label, el('span', 'rank-value', percent(probability)), track);
    rows.append(entry);
  });
  panel.append(legend, rows, el('p', 'observation', observation(round, modelKey, entries)));
  return panel;
}

function makeModelTabs(round) {
  const region = el('div', 'model-scores');
  const tabs = el('div', 'model-tabs');
  tabs.setAttribute('role', 'tablist');
  tabs.setAttribute('aria-label', 'Prediction models');
  const tabButtons = modelKeys.map(key => {
    const tab = button(MODELS[key], () => select(key), { className: 'model-tab' });
    tab.id = `model-${key}`;
    tab.setAttribute('role', 'tab');
    tab.setAttribute('aria-controls', 'score-panel');
    tabs.append(tab);
    return tab;
  });

  function select(key, focus = false) {
    activeModel = key;
    const next = rankings(round, key);
    const current = region.querySelector('#score-panel');
    if (current) current.replaceWith(next);
    else region.append(next);
    modelKeys.forEach((model, index) => {
      const selected = model === key;
      tabButtons[index].setAttribute('aria-selected', String(selected));
      tabButtons[index].tabIndex = selected ? 0 : -1;
      if (selected && focus) tabButtons[index].focus();
    });
  }

  tabs.addEventListener('keydown', event => {
    const current = modelKeys.indexOf(activeModel);
    const offsets = { ArrowLeft: -1, ArrowRight: 1 };
    let next = current;
    if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = modelKeys.length - 1;
    else if (Object.hasOwn(offsets, event.key)) {
      next = (current + offsets[event.key] + modelKeys.length) % modelKeys.length;
    } else return;
    event.preventDefault();
    select(modelKeys[next], true);
  });

  region.append(tabs);
  select(activeModel);
  return region;
}

function nextRound() {
  if (roundIndex === rounds.length - 1) {
    phase = 'final';
  } else {
    roundIndex += 1;
    phase = 'pick';
  }
  showVideo = false;
  pick = '';
  activeModel = modelKeys[0];
  render();
  focusStage(phase === 'pick' ? '.round-line' : '.leaderboard h2');
}

function resultPanel(round) {
  const panel = el('section', 'call-panel result-panel');
  const result = el('div', 'result-summary');
  const heading = title('h2', PITCHES[round.actual]);
  const status = el('span', pick === round.actual ? 'result-status matched' : 'result-status', pick === round.actual ? 'You got it' : 'Actual pitch');
  const outcome = round.outcome.replaceAll('_', ' ');
  const resultDetails = el('p', 'panel-help');
  resultDetails.append(
    document.createTextNode(outcome.charAt(0).toUpperCase() + outcome.slice(1)),
    el('span', 'result-divider', '·'),
    document.createTextNode(`Your call: ${PITCHES[pick]}`),
  );
  result.append(heading, status, resultDetails);
  const actions = el('div', 'result-actions');
  const replay = button(showVideo ? 'Show zone' : 'Replay pitch', () => {
    showVideo = !showVideo;
    const visual = game.querySelector('.visual-panel');
    const next = showVideo ? clip(round) : chart(round, true);
    visual.replaceChildren(next);
    replay.replaceChildren(document.createTextNode(showVideo ? 'Show zone' : 'Replay pitch'), icon('replay'));
    if (showVideo) {
      playClip();
      next.scrollIntoView({ block: 'nearest' });
      next.focus({ preventScroll: true });
    }
  }, { className: 'button secondary', symbol: 'replay' });
  const more = button(roundIndex === rounds.length - 1 ? 'Final scores' : 'Next round', nextRound, { symbol: 'arrow' });
  actions.append(replay, more);
  panel.append(result, makeModelTabs(round), actions);
  return panel;
}

function leaderboard() {
  const scores = [
    { label: 'You', right: rounds.filter((round, i) => guesses[i] === round.actual).length, attempts: rounds.length, viewer: true },
    ...modelKeys.map(key => ({
      label: MODELS[key],
      right: rounds.filter(round => round.models[key]?.[0][0] === round.actual).length,
      attempts: rounds.filter(round => round.models[key]).length,
    })),
  ].sort((a, b) => (b.attempts ? b.right / b.attempts : -1) - (a.attempts ? a.right / a.attempts : -1));

  const board = el('section', 'leaderboard');
  const summary = el('div', 'leaderboard-summary');
  const viewer = scores.find(score => score.viewer);
  const heading = title('h2', 'Final scores');
  summary.append(
    heading,
    el('p', 'final-number', `${viewer.right} / ${rounds.length}`),
    el('p', 'final-caption', 'Your correct calls'),
    button('Play again', () => {
      roundIndex = 0;
      phase = 'pick';
      guesses = [];
      render();
      focusStage('.round-line');
    }, { symbol: 'replay' }),
  );

  const standings = el('div', 'standings');
  const table = el('table');
  const caption = el('caption', 'sr-only', 'Pitch prediction leaderboard');
  const head = el('thead');
  const header = el('tr');
  ['Player or model', 'Correct', 'Accuracy'].forEach(label => {
    const th = el('th', '', label);
    th.scope = 'col';
    header.append(th);
  });
  head.append(header);
  const body = el('tbody');
  scores.forEach(score => {
    const row = el('tr', score.viewer ? 'viewer-row' : '');
    const name = el('th', '', score.label);
    name.scope = 'row';
    const correct = el('td', '', score.attempts ? `${score.right} of ${score.attempts}` : 'Unavailable');
    const accuracy = el('td', '', score.attempts ? percent(score.right / score.attempts) : 'Unscored');
    row.append(name, correct, accuracy);
    body.append(row);
  });
  table.append(caption, head, body);
  standings.append(table, el('p', 'leaderboard-note', 'Model accuracy uses rounds with saved probabilities.'));
  board.append(summary, standings);
  return board;
}

function focusStage(selector = '.call-panel h2') {
  game.querySelector(selector)?.focus();
}

function render() {
  if (phase === 'final') {
    game.replaceChildren(progress(true), leaderboard());
    return;
  }

  const round = rounds[roundIndex];
  const grid = el('div', 'game-grid');
  const visual = el('div', 'visual-panel');
  visual.append(showVideo ? clip(round) : chart(round, phase === 'result'));
  const panel = phase === 'pick' ? choicePanel(round) : phase === 'watch' ? watchPanel() : resultPanel(round);
  grid.append(visual, panel);
  game.replaceChildren(progress(), matchup(round), grid);
}

async function load() {
  game.replaceChildren(el('div', 'load-state', 'Loading the first matchup…'));
  game.firstElementChild.setAttribute('role', 'status');
  try {
    let source = globalThis.embeddedRoundsCSV;
    if (typeof source !== 'string') {
      const response = await fetch('./rounds.csv');
      if (!response.ok) throw new Error(`Rounds request failed: HTTP ${response.status}`);
      source = await response.text();
    }
    rounds = parseRounds(source);
    render();
  } catch (error) {
    console.error(error);
    const status = el('div', 'load-state error-state');
    const message = el('p', '', 'The matchups couldn’t load. Check your connection and try again.');
    message.setAttribute('role', 'alert');
    status.append(message, button('Try again', load, { className: 'button secondary' }));
    game.replaceChildren(status);
    status.querySelector('button').focus();
  }
}

load();
