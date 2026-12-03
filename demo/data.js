export const PITCHES = Object.freeze({
  FF: 'Four-seam fastball',
  SI: 'Sinker',
  SL: 'Slider',
  CH: 'Changeup',
  FC: 'Cutter',
  CU: 'Curveball',
  FS: 'Splitter',
  KC: 'Knuckle curve',
  SV: 'Slurve',
  OTHER: 'Other',
  ST: 'Sweeper',
  FO: 'Forkball',
  CS: 'Slow curve',
  EP: 'Eephus',
  KN: 'Knuckleball',
  SC: 'Screwball',
});

export const MODELS = Object.freeze({
  transformer: 'Transformer',
  xgb: 'XGBoost',
  logreg: 'Logistic regression',
});

const columns = [
  'game_pk', 'at_bat_number', 'pitch_number', 'date', 'pitcher', 'batter', 'balls', 'strikes',
  'inning', 'half', 'away', 'home', 'sz_bot', 'sz_top', 'history', 'choices', 'actual',
  'plate_x', 'plate_z', 'outcome', 'category', 'transformer', 'xgb', 'logreg',
  'mlb_url', 'mp4_url', 'embed_url',
];

const gameStateColumns = [
  'on_1b', 'on_2b', 'on_3b', 'runner_count', 'home_score', 'away_score',
  'bat_score', 'fld_score', 'home_score_diff', 'bat_score_diff',
];
const outsColumn = 'outs_when_up';

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

export function parseCSV(source) {
  const rows = [];
  let row = [];
  let field = '';
  let inQuotes = false;
  let closedQuote = false;
  const csv = source.replace(/^\uFEFF/, '');

  for (let i = 0; i < csv.length; i += 1) {
    const char = csv[i];
    if (inQuotes) {
      if (char === '"' && csv[i + 1] === '"') {
        field += '"';
        i += 1;
      } else if (char === '"') {
        inQuotes = false;
        closedQuote = true;
      } else {
        field += char;
      }
    } else if (char === ',' || char === '\r' || char === '\n') {
      row.push(field);
      field = '';
      closedQuote = false;
      if (char !== ',') {
        if (char === '\r' && csv[i + 1] === '\n') i += 1;
        if (row.length > 1 || row[0] !== '') rows.push(row);
        row = [];
      }
    } else if (char === '"') {
      assert(!field && !closedQuote, 'Unexpected quote in CSV field.');
      inQuotes = true;
    } else {
      assert(!closedQuote, 'Unexpected text after a closing CSV quote.');
      field += char;
    }
  }

  assert(!inQuotes, 'An open CSV quote was not closed.');
  if (row.length || field || closedQuote) rows.push([...row, field]);
  return rows;
}

function numeric(value, name, min, max, integer = false) {
  const number = Number(value);
  assert((typeof value === 'number' || (typeof value === 'string' && value.trim() !== ''))
    && Number.isFinite(number) && number >= min && number <= max
    && (!integer || Number.isInteger(number)), `Invalid ${name}.`);
  return number;
}

function pitchCode(value) {
  assert(Object.hasOwn(PITCHES, value), `Unknown pitch code ${value}.`);
  return value;
}

function mediaURL(value) {
  if (!value) return '';
  const url = new URL(value);
  const host = url.hostname.toLowerCase();
  assert(url.protocol === 'https:' && !url.username && !url.password
    && (host === 'mlb.com' || host.endsWith('.mlb.com') || host.endsWith('.mlbstatic.com')),
  'Clip URLs must use an HTTPS MLB host.');
  return url.href;
}

function probabilities(value) {
  if (!value) return null;
  const data = JSON.parse(value);
  assert(data && typeof data === 'object' && !Array.isArray(data), 'Invalid model probabilities.');
  const entries = Object.entries(data).map(([code, probability]) => [
    pitchCode(code), numeric(probability, 'probability', 0, 1),
  ]);
  const total = entries.reduce((sum, [, probability]) => sum + probability, 0);
  assert(Math.abs(total - 1) <= 1e-6, 'Model probabilities must sum to 1.');
  return entries.sort((a, b) => b[1] - a[1]);
}

function prePitchState(row) {
  if (!Object.hasOwn(row, gameStateColumns[0])) return null;

  const onFirst = numeric(row.on_1b, 'runner-on-first flag', 0, 1, true);
  const onSecond = numeric(row.on_2b, 'runner-on-second flag', 0, 1, true);
  const onThird = numeric(row.on_3b, 'runner-on-third flag', 0, 1, true);
  const runnerCount = numeric(row.runner_count, 'runner count', 0, 3, true);
  assert(runnerCount === onFirst + onSecond + onThird,
    'Runner count does not match the occupied bases.');

  const homeScore = numeric(row.home_score, 'home score', 0, Infinity, true);
  const awayScore = numeric(row.away_score, 'away score', 0, Infinity, true);
  const battingScore = numeric(row.bat_score, 'batting-team score', 0, Infinity, true);
  const fieldingScore = numeric(row.fld_score, 'fielding-team score', 0, Infinity, true);
  const homeScoreDiff = numeric(row.home_score_diff, 'home score difference', -Infinity, Infinity, true);
  const battingScoreDiff = numeric(row.bat_score_diff, 'batting score difference', -Infinity, Infinity, true);
  assert(homeScoreDiff === homeScore - awayScore,
    'Home score difference does not match the home and away scores.');
  assert(battingScoreDiff === battingScore - fieldingScore,
    'Batting score difference does not match the batting and fielding scores.');
  const outs = Object.hasOwn(row, outsColumn)
    ? numeric(row[outsColumn], 'out count', 0, 2, true)
    : null;

  return {
    onFirst, onSecond, onThird, runnerCount,
    homeScore, awayScore, battingScore, fieldingScore,
    homeScoreDiff, battingScoreDiff, outs,
  };
}

function readRound(row) {
  const game = numeric(row.game_pk, 'game ID', 1, Infinity, true);
  const atBat = numeric(row.at_bat_number, 'at-bat number', 1, Infinity, true);
  const pitch = numeric(row.pitch_number, 'pitch number', 1, Infinity, true);
  const date = new Date(`${row.date}T12:00:00Z`);
  assert(/^\d{4}-\d{2}-\d{2}$/.test(row.date) && !Number.isNaN(date.valueOf())
    && date.toISOString().startsWith(row.date), 'Invalid game date.');
  assert([row.pitcher, row.batter, row.away, row.home, row.outcome].every(Boolean),
    'A matchup or outcome field is empty.');
  const balls = numeric(row.balls, 'ball count', 0, 3, true);
  const strikes = numeric(row.strikes, 'strike count', 0, 2, true);
  const inning = numeric(row.inning, 'inning', 1, Infinity, true);
  const half = row.half.toLowerCase();
  assert(['top', 'bot', 'bottom'].includes(half), 'Invalid inning half.');
  const bottom = numeric(row.sz_bot, 'strike zone bottom', 0, 5);
  const top = numeric(row.sz_top, 'strike zone top', bottom + 0.1, 7);
  const history = JSON.parse(row.history);
  assert(Array.isArray(history), 'Pitch history must be an array.');
  const previousPitches = history.map(({ n, type, x, z }) => ({
    n: numeric(n, 'prior pitch number', 1, pitch - 1, true),
    type: pitchCode(type),
    x: numeric(x, 'prior pitch horizontal position', -20, 20),
    z: numeric(z, 'prior pitch height', -5, 25),
  })).sort((a, b) => a.n - b.n);
  assert(new Set(previousPitches.map(({ n }) => n)).size === previousPitches.length,
    'Pitch history contains duplicate pitch numbers.');
  const choices = JSON.parse(row.choices);
  assert(Array.isArray(choices) && choices.length >= 2
    && new Set(choices).size === choices.length, 'Invalid pitch choices.');
  choices.forEach(pitchCode);
  const actual = pitchCode(row.actual);
  const x = numeric(row.plate_x, 'pitch horizontal position', -20, 20);
  const z = numeric(row.plate_z, 'pitch height', -5, 25);
  assert(['', 'correct', 'close', 'confident_wrong'].includes(row.category), 'Invalid round category.');
  const models = Object.fromEntries(Object.keys(MODELS).map(key => [key, probabilities(row[key])]));
  assert(models.transformer, 'The transformer prediction is missing.');
  assert(choices.includes(actual) && models.transformer.some(([code]) => code === actual),
    'The actual pitch must be represented among choices and transformer classes.');
  const footage = {
    mlb: mediaURL(row.mlb_url),
    mp4: mediaURL(row.mp4_url),
    embed: mediaURL(row.embed_url),
  };
  assert(footage.mlb && (footage.mp4 || footage.embed), 'An MLB clip and an inline player are required.');
  const gameState = prePitchState(row);

  return {
    id: `${game}:${atBat}:${pitch}`, pitch, date, pitcher: row.pitcher, batter: row.batter,
    balls, strikes, inning, half: half === 'top' ? 'Top' : 'Bottom', away: row.away, home: row.home,
    bottom, top, previousPitches, choices, actual, x, z, outcome: row.outcome,
    category: row.category, models, footage, gameState,
  };
}

function validateHeader(header) {
  assert(header?.length, 'The rounds CSV is missing a header.');
  const duplicates = [...new Set(header.filter((column, index) => header.indexOf(column) !== index))];
  assert(duplicates.length === 0, `The rounds CSV has duplicate headers: ${duplicates.join(', ')}.`);

  const allowed = new Set([...columns, ...gameStateColumns, outsColumn]);
  const unknown = header.filter(column => !allowed.has(column));
  assert(unknown.length === 0, `The rounds CSV has unknown headers: ${unknown.join(', ')}.`);
  const missing = columns.filter(column => !header.includes(column));
  assert(missing.length === 0, `The rounds CSV is missing required headers: ${missing.join(', ')}.`);

  const presentStateColumns = gameStateColumns.filter(column => header.includes(column));
  assert(presentStateColumns.length === 0 || presentStateColumns.length === gameStateColumns.length,
    `The optional game-state columns must be supplied as a complete group. Missing: ${gameStateColumns
      .filter(column => !header.includes(column)).join(', ')}.`);
  const hasOuts = header.includes(outsColumn);
  assert(!hasOuts || presentStateColumns.length === gameStateColumns.length,
    `${outsColumn} requires the complete optional game-state group.`);

  const expected = presentStateColumns.length
    ? [...columns, ...gameStateColumns, ...(hasOuts ? [outsColumn] : [])]
    : columns;
  assert(header.length === expected.length && expected.every((column, index) => header[index] === column),
    'The rounds CSV headers are not in the expected legacy order with the optional game-state group appended.');
}

export function parseRounds(csv) {
  const [header, ...rows] = parseCSV(csv);
  validateHeader(header);
  assert(rows.length > 0, 'The game requires at least one round.');
  const rounds = rows.map((values, index) => {
    try {
      assert(values.length === header.length, 'Incorrect field count.');
      return readRound(Object.fromEntries(header.map((column, i) => [column, values[i].trim()])));
    } catch (error) {
      throw new Error(`Round ${index + 1}: ${error.message}`, { cause: error });
    }
  });
  assert(new Set(rounds.map(({ id }) => id)).size === rounds.length, 'Each round needs a unique pitch.');
  return rounds;
}
