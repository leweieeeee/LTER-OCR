const escapeHtml = value => String(value ?? '').replace(/[&<>"']/g, char => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
}[char]));
const scoreBand = value => !Number.isFinite(value) ? 'unknown' : value < .85 ? 'low' : value < .95 ? 'medium' : 'high';
const scoreLabel = value => Number.isFinite(value) ? (value * 100).toFixed(1) + '%' : 'Unavailable';
const shownValue = value => value === null || value === undefined ? 'Unavailable' : value === '' ? 'Blank' : String(value);
const truthKey = value => {
  const text = String(value ?? '').trim();
  if (['', '-', '.', ',', '–', '—', '−'].includes(text)) return '';
  return Array.from(text, char => char === 'ı' ? char : char.toUpperCase().toLowerCase()).join('').replaceAll('ß', 'ss').replaceAll('ς', 'σ');
};
const measurementFields = new Set(['COUNT', 'SIZE', 'WET_WT', 'VIS', 'DIST', 'DISTANCE', 'DISTANCE_M',
  'F_1M', 'F_SFC', 'SFC_LONG', 'SFC_LENGTH', 'MEAN_F', 'MEAN_FROND', 'DEPTH', 'AREA', 'SAND_DEPTH']);
const dateFields = new Set(['DATE', 'SURVEY_DATE', 'DATE_COLLECTED', 'DATE_SORTED']);
const dateText = value => {
  const match = /^(\d{1,2})\/(\d{1,2})\/(\d{2}|\d{4})$/.exec(String(value ?? '').trim());
  if (!match) return null;
  const month = Number(match[1]), day = Number(match[2]);
  let year = Number(match[3]);
  if (match[3].length === 2) year += year <= 68 ? 2000 : 1900;
  const leap = year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);
  const days = [31, leap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
  if (year < 1 || month < 1 || month > 12 || day < 1 || day > days[month - 1]) return null;
  return year + '/' + month + '/' + day;
};
const numericText = value => {
  const text = String(value ?? '').trim();
  if (!/^-?(?:0|[1-9]\d*)(?:\.\d+)?$/.test(text)) return null;
  const digits = text.replace(/[-.]/g, '').replace(/^0+/, '');
  const decimals = text.includes('.') ? text.split('.')[1].length : 0;
  if (digits.length > 15 || decimals > 15) return null;
  const negative = text.startsWith('-');
  const [whole, fraction = ''] = text.replace(/^-/, '').split('.');
  const tail = fraction.replace(/0+$/, '');
  const unsigned = whole + (tail ? '.' + tail : '');
  return (negative && unsigned !== '0' ? '-' : '') + unsigned;
};
const truthStatus = (value, reference, header = '') => {
  if (value === null || value === undefined || !reference || !Object.hasOwn(reference, 'value')) return 'unverified';
  if (truthKey(value) === truthKey(reference.value)) return 'correct';
  const field = String(header).trim().toUpperCase().replace(/[^A-Z0-9]+/g, '_').replace(/^_|_$/g, '');
  const number = measurementFields.has(field) ? numericText(value) : null;
  if (number !== null && number === numericText(reference.value)) return 'formatting';
  const date = dateFields.has(field) ? dateText(value) : null;
  if (date !== null && date === dateText(reference.value)) return 'formatting';
  return truthKey(value) === '' ? 'missing' : 'incorrect';
};
const orderedKeys = (a, b) => {
  const [ar, ac] = a.split(':').map(Number), [br, bc] = b.split(':').map(Number);
  return ar - br || ac - bc;
};
const worksheetKey = (key, rows, headers) => {
  if (!/^(?:0|[1-9]\d*):(?:0|[1-9]\d*)$/.test(key ?? '')) return false;
  const [row, col] = key.split(':').map(Number);
  return row < rows.length && col < (headers.length || rows[row]?.length || 0) && Array.isArray(rows[row]);
};
const reviewErrors = (groundTruth, rows, edits = {}, excludedRows = [], headers = [], includeFormatting = false) => {
  const excluded = new Set(excludedRows);
  return Object.keys(groundTruth ?? {}).filter(key => {
    if (!worksheetKey(key, rows, headers)) return false;
    if (groundTruth[key]?.kind === 'administrative') return false;
    const [row, col] = key.split(':').map(Number);
    if (excluded.has(row)) return false;
    const value = Object.hasOwn(edits, key) ? edits[key] : rows[row][col];
    const status = truthStatus(value, groundTruth[key], headers[col]);
    return status === 'incorrect' || status === 'missing' || (includeFormatting && status === 'formatting');
  }).sort(orderedKeys);
};
const emptyAccuracy = () => ({correct: 0, formatting: 0, incorrect: 0, missing: 0});
const accuracyBucket = () => ({reviewed: emptyAccuracy(), original: emptyAccuracy(), scanReviewed: emptyAccuracy(),
  scanOriginal: emptyAccuracy(), missingRecords: 0, extraRecords: 0});
const addAccuracy = (target, source) => {
  for (const key of Object.keys(target)) target[key] += source[key] ?? 0;
  return target;
};
const addAccuracyBucket = (target, source) => {
  addAccuracy(target.reviewed, source.reviewed);
  addAccuracy(target.original, source.original);
  addAccuracy(target.scanReviewed, source.scanReviewed);
  addAccuracy(target.scanOriginal, source.scanOriginal);
  target.missingRecords += source.missingRecords;
  target.extraRecords += source.extraRecords;
  return target;
};
const summarizeAccuracy = (doc, corrections = doc?.corrections) => {
  const pageCount = doc?.pageCount ?? doc?.pages?.length;
  if (!Number.isInteger(pageCount) || pageCount < 0 || !Array.isArray(doc.rows) || !Array.isArray(doc.headers)) {
    throw Error('Invalid accuracy data');
  }
  const pages = Array.from({length: pageCount}, accuracyBucket), unassigned = accuracyBucket();
  const excluded = new Set(corrections?.excludedRows ?? []), edits = corrections?.edits ?? {};
  const rowPage = row => {
    const valid = page => Number.isInteger(page) && page >= 0 && page < pageCount;
    const page = valid(doc.rowPages?.[row]) ? doc.rowPages[row] : doc.rowSources?.[row]?.page;
    return valid(page) ? pages[page] : unassigned;
  };
  for (const [key, reference] of Object.entries(doc.groundTruth ?? {})) {
    if (!worksheetKey(key, doc.rows, doc.headers) || reference?.kind === 'administrative') continue;
    const [row, col] = key.split(':').map(Number);
    if (Object.hasOwn(doc.groundTruthRows ?? {}, row)) continue;
    const bucket = rowPage(row), original = String(doc.rows[row]?.[col] ?? '');
    const reviewed = Object.hasOwn(edits, key) ? String(edits[key] ?? '') : original;
    const before = truthStatus(original, reference, doc.headers[col]);
    const after = truthStatus(reviewed, reference, doc.headers[col]);
    if (before === 'unverified' || after === 'unverified') continue;
    bucket.original[before]++;
    if (!excluded.has(row)) bucket.reviewed[after]++;
  }
  for (const [rowText, reference] of Object.entries(doc.groundTruthRows ?? {})) {
    const row = Number(rowText);
    if (reference?.kind === 'no_record' && Number.isInteger(row) && row >= 0 && row < doc.rows.length && !excluded.has(row)) {
      rowPage(row).extraRecords++;
    }
  }
  for (const record of doc.groundTruthMissing ?? []) {
    const page = record?.page;
    (Number.isInteger(page) && page >= 0 && page < pageCount ? pages[page] : unassigned).missingRecords++;
  }
  for (const [id, reference] of Object.entries(doc.sourceTruth ?? {})) {
    const cell = doc.cells?.[id];
    if (!cell || cell.sharedHeader || !reference?.valueField || reference.kind === 'administrative' ||
        !Number.isInteger(cell.page) || cell.page < 0 || cell.page >= pageCount) continue;
    const bucket = pages[cell.page];
    if (Object.values(bucket.original).some(Boolean)) continue;
    const linked = (cell.targets ?? []).filter(key => worksheetKey(key, doc.rows, doc.headers) && doc.links?.[key]?.[0] === id);
    const eligible = linked.filter(key => {
      const row = Number(key.split(':')[0]);
      return !Object.hasOwn(doc.groundTruthRows ?? {}, row);
    });
    if (linked.length && !eligible.length) continue;
    const active = eligible.filter(key => !excluded.has(Number(key.split(':')[0])));
    const before = scanComparison(doc, id).status;
    if (before !== 'unverified') bucket.scanOriginal[before]++;
    if (eligible.length && !active.length) continue;
    const after = scanComparison(doc, id, edits, [...excluded]).status;
    if (after !== 'unverified') bucket.scanReviewed[after]++;
  }
  const total = [...pages, unassigned].reduce(addAccuracyBucket, accuracyBucket());
  return {pages, unassigned, total, hasChanges: Object.keys(edits).length > 0 || excluded.size > 0};
};
const accuracyScore = (counts, includeFormatting = false) => {
  const checked = Object.values(counts).reduce((sum, n) => sum + n, 0);
  const correct = counts.correct + (includeFormatting ? 0 : counts.formatting);
  return {correct, checked, percent: checked ? 100 * correct / checked : null};
};
const formatAccuracy = score => {
  if (!score || score.percent === null) return '—';
  if (score.correct === score.checked) return '100%';
  if (score.correct === 0) return '0%';
  if (score.percent >= 99.95) return '99.9%';
  if (score.percent < .05) return '<0.1%';
  return score.percent.toFixed(1).replace(/\.0$/, '') + '%';
};
const nextUnvisited = (candidates, visited, identify = value => value) => {
  if (!candidates.length) return null;
  let candidate = candidates.find(item => !visited.has(identify(item)));
  if (candidate === undefined) {
    visited.clear();
    candidate = candidates[0];
  }
  visited.add(identify(candidate));
  return candidate;
};
const fieldName = value => String(value ?? '').trim().toUpperCase().replace(/[^A-Z0-9]+/g, '_').replace(/^_|_$/g, '');
const referenceOrigin = reference => {
  if (!reference) return '';
  const row = String(reference.sourceRow ?? '').trim(), origin = String(reference.origin ?? '').trim();
  const repeated = /^\d+$/.test(row) ? new RegExp('\\b(?:row|record)\\s+' + row + '\\b', 'i').test(origin) :
    origin.toLowerCase().includes(row.toLowerCase());
  if (!row || repeated) return origin;
  return [/^\d+$/.test(row) ? 'Reference row ' + row : row, origin].filter(Boolean).join(' · ');
};
const referenceConflict = (reference, scan, header) => {
  const field = fieldName(header);
  if (!reference || reference.kind === 'administrative' || !scan?.valueField || !field ||
      fieldName(scan.valueField) !== field || (reference.sourceField && fieldName(reference.sourceField) !== field)) return false;
  const status = truthStatus(scan.value, reference, header);
  return status === 'incorrect' || status === 'missing';
};
const scanStatus = (cell, reference) => reference?.valueField ?
  truthStatus(cell?.currentText ?? cell?.text, reference, reference.valueField) : 'unverified';
const scanComparison = (doc, cellId, edits = {}, excludedRows = []) => {
  const cell = doc?.cells?.[cellId], reference = doc?.sourceTruth?.[cellId];
  const field = fieldName(reference?.valueField), rows = doc?.rows ?? [], headers = doc?.headers ?? [];
  const matching = field ? (cell?.targets ?? []).filter(key => worksheetKey(key, rows, headers) &&
    doc.links?.[key]?.[0] === cellId && fieldName(headers[Number(key.split(':')[1])]) === field) : [];
  const key = matching.length === 1 ? matching[0] : null;
  const edited = !!key && !excludedRows.includes(Number(key.split(':')[0])) && Object.hasOwn(edits, key);
  const value = edited ? edits[key] : cell?.currentText ?? cell?.text;
  return {key, edited, value, status: field ? truthStatus(value, reference, reference.valueField) : 'unverified'};
};
const errorTargets = (doc, edits = {}, excludedRows = [], includeFormatting = false) => {
  if (!doc) return [];
  const rows = doc.rows ?? [], headers = doc.headers ?? [], truth = doc.groundTruth ?? {};
  const excluded = new Set(excludedRows), extraRows = doc.groundTruthRows ?? {}, missing = doc.groundTruthMissing ?? [];
  const targets = reviewErrors(truth, rows, edits, excludedRows, headers, includeFormatting)
    .filter(key => !Object.hasOwn(extraRows, key.split(':')[0]))
    .map(key => ({type: 'cell', key, id: 'cell:' + key}));
  for (const [rowText, reference] of Object.entries(extraRows)) {
    const row = Number(rowText);
    if (reference?.kind !== 'no_record' || !Number.isInteger(row) || row < 0 || row >= rows.length || excluded.has(row)) continue;
    const keys = headers.map((_, col) => row + ':' + col);
    const key = keys.find(item => {
      const col = Number(item.split(':')[1]), source = doc.cells?.[doc.links?.[item]?.[0]];
      return source && source.table !== 'page_text' && !doc.propagation?.[item] && truthKey(rows[row][col]);
    }) ?? keys.find(item => truthKey(rows[row][Number(item.split(':')[1])])) ?? row + ':0';
    targets.push({type: 'row', row, key, id: 'row:' + row});
  }
  const overlapsMissing = cell => Array.isArray(missing) && missing.some(record => {
    if (record.page !== cell.page || !validBox(record.box) || !validBox(cell.box)) return false;
    const x = (cell.box[0] + cell.box[2]) / 2, y = (cell.box[1] + cell.box[3]) / 2;
    return x >= record.box[0] && x <= record.box[2] && y >= record.box[1] && y <= record.box[3];
  });
  const scans = [];
  for (const [cellId, reference] of Object.entries(doc.sourceTruth ?? {})) {
    const cell = doc.cells?.[cellId];
    if (!cell || cell.sharedHeader || overlapsMissing(cell)) continue;
    const linked = (cell.targets ?? []).filter(key => doc.links?.[key]?.[0] === cellId);
    if (linked.some(key => Object.hasOwn(truth, key))) continue;
    if (linked.length && linked.every(key => {
      const row = Number(key.split(':')[0]);
      return excluded.has(row) || extraRows[row]?.kind === 'no_record';
    })) continue;
    if (!reference?.valueField || (linked.length && !linked.some(key =>
      fieldName(headers[Number(key.split(':')[1])]) === fieldName(reference.valueField)))) continue;
    const comparison = scanComparison(doc, cellId, edits, excludedRows);
    if (comparison.key) {
      const row = Number(comparison.key.split(':')[0]);
      if (excluded.has(row) || extraRows[row]?.kind === 'no_record') continue;
    }
    const status = comparison.status;
    if (status === 'incorrect' || status === 'missing' || (includeFormatting && status === 'formatting')) {
      scans.push({type: 'scan', cell: cellId, id: 'scan:' + cellId});
    }
  }
  for (let index = 0; index < missing.length; index++) {
    const record = missing[index];
    if (Number.isInteger(record?.page) && validBox(record.box)) targets.push({type: 'missing', index, id: 'missing:' + index});
  }
  return [...targets, ...scans];
};
const correctionSnapshot = state => ({edits: {...(state?.edits ?? {})},
  excludedRows: [...new Set(state?.excludedRows ?? [])].sort((a, b) => a - b)});
const correctionValue = (state, key) => key.startsWith('e:') ? state.edits[key.slice(2)] : state.excludedRows.includes(Number(key.slice(2)));
const correctionKeys = state => [...Object.keys(state.edits).map(key => 'e:' + key), ...state.excludedRows.map(row => 'r:' + row)];
const correctionDiff = (before, after) => [...new Set([...correctionKeys(before), ...correctionKeys(after)])]
  .filter(key => correctionValue(before, key) !== correctionValue(after, key));
const setCorrectionValue = (state, key, value) => {
  if (key.startsWith('e:')) {
    if (value === undefined) delete state.edits[key.slice(2)];
    else state.edits[key.slice(2)] = value;
  } else {
    const row = Number(key.slice(2));
    state.excludedRows = state.excludedRows.filter(item => item !== row);
    if (value) state.excludedRows.push(row);
    state.excludedRows.sort((a, b) => a - b);
  }
};
const mergeCorrections = (base, local, remote, {sending = null, touched = null, choice = 'local'} = {}) => {
  const merged = correctionSnapshot(remote), conflicts = [];
  const keys = touched ?? [...new Set([...correctionDiff(base, local), ...(sending ? correctionDiff(sending, local) : [])])];
  for (const key of keys) {
    const before = correctionValue(base, key), mine = correctionValue(local, key), theirs = correctionValue(remote, key);
    const conflict = theirs !== before && theirs !== mine && (!sending || theirs !== correctionValue(sending, key));
    if (conflict) conflicts.push(key);
    if (!conflict || choice === 'local') setCorrectionValue(merged, key, mine);
  }
  return {state: merged, conflicts};
};
class CorrectionSession {
  constructor(id, {read, write, save, clear, notify = () => {}}) {
    this.id = id;
    this.read = read;
    this.write = write;
    this.save = save;
    this.clear = clear;
    this.notify = notify;
    this.base = {revision: 0, ...correctionSnapshot()};
    this.desired = correctionSnapshot();
    this.sending = null;
    this.touched = new Set();
    this.conflicts = new Set();
    this.journals = [];
    this.ready = false;
    this.running = false;
    this.checking = false;
    this.status = 'loading';
    this.error = '';
    this.legacy = null;
    this.legacyTouched = new Set();
    this.importedLegacy = false;
  }
  emit() { this.notify(this); }
  persist() {
    if (this.sending || this.conflicts.size || correctionDiff(this.base, this.desired).length || (!this.ready && this.touched.size)) {
      this.save({base: this.base, desired: this.desired, sending: this.sending, touched: [...this.touched], conflicts: [...this.conflicts]});
    } else if (this.ready) this.clear();
  }
  reconcile(remote, base = this.base, sending = this.sending, touched = this.touched) {
    const merged = mergeCorrections(base, this.desired, remote, {sending, touched: [...touched]});
    this.base = {...remote, ...correctionSnapshot(remote)};
    this.desired = merged.state;
    this.sending = null;
    this.conflicts = new Set(merged.conflicts);
    this.touched = new Set([...correctionDiff(this.base, this.desired), ...this.conflicts]);
  }
  async open(journals = [], legacy = null) {
    this.journals = journals;
    let remote;
    try { remote = await this.read(); } catch (error) { this.error = error.message; }
    if (remote) {
      this.ready = true;
      this.base = {...remote, ...correctionSnapshot(remote)};
      this.desired = correctionSnapshot(remote);
      for (const journal of journals) {
        const merged = mergeCorrections(journal.base, journal.desired, this.desired,
          {sending: journal.sending, touched: journal.touched});
        this.desired = merged.state;
        merged.conflicts.forEach(key => this.conflicts.add(key));
        for (const key of journal.conflicts ?? []) {
          if (correctionValue(this.desired, key) !== correctionValue(this.base, key)) this.conflicts.add(key);
        }
      }
      if (!journals.length && remote.revision === 0 && legacy) {
        this.desired = correctionSnapshot(legacy);
        this.importedLegacy = true;
      }
      this.touched = new Set([...correctionDiff(this.base, this.desired), ...this.conflicts]);
      this.status = this.conflicts.size ? 'conflict' : 'saved';
    } else {
      for (const journal of journals) {
        if (journal === journals[0]) this.base = {...journal.base, ...correctionSnapshot(journal.base)};
        const merged = mergeCorrections(journal.base, journal.desired,
          journal === journals[0] ? this.base : this.desired, {sending: journal.sending, touched: journal.touched});
        this.desired = merged.state;
        for (const key of journal.touched ?? correctionDiff(journal.base, journal.desired)) this.touched.add(key);
        this.sending = journal.sending ?? null;
      }
      if (!journals.length && legacy) {
        this.legacy = correctionSnapshot(legacy);
        this.desired = correctionSnapshot(legacy);
        this.touched = new Set(correctionDiff(this.base, this.desired));
      }
      this.status = 'failed';
    }
    this.persist();
    this.emit();
    if (this.ready && !this.conflicts.size) this.drain();
    return this;
  }
  update(next) {
    const snapshot = correctionSnapshot(next), changes = correctionDiff(this.desired, snapshot);
    if (!changes.length) return;
    for (const key of changes) {
      this.touched.add(key);
      if (this.legacy) this.legacyTouched.add(key);
    }
    this.desired = snapshot;
    this.persist();
    this.emit();
    if (this.ready && !this.conflicts.size) this.drain();
  }
  async drain() {
    if (!this.ready || this.running || this.conflicts.size) return;
    this.running = true;
    try {
      while (correctionDiff(this.base, this.desired).length) {
        const sent = correctionSnapshot(this.desired);
        this.sending = sent;
        this.status = 'saving';
        this.persist();
        this.emit();
        try {
          const result = await this.write({...sent, revision: this.base.revision});
          this.desired = mergeCorrections(sent, this.desired, result).state;
          this.base = {...result, ...correctionSnapshot(result)};
          this.sending = null;
          this.touched = new Set(correctionDiff(this.base, this.desired));
        } catch (error) {
          if (error.code === 'revision_conflict' && error.current) {
            this.reconcile(error.current, this.base, null, new Set(correctionDiff(this.base, this.desired)));
            if (this.conflicts.size) { this.status = 'conflict'; break; }
          } else {
            this.ready = false;
            this.error = error.message;
            this.status = 'failed';
            break;
          }
        }
      }
      if (this.ready && !this.conflicts.size) this.status = 'saved';
    } finally {
      this.running = false;
      this.persist();
      this.emit();
    }
  }
  async retry() {
    if (this.running || this.checking) return;
    this.checking = true;
    this.ready = false;
    this.status = 'loading';
    this.emit();
    try {
      const remote = await this.read();
      this.ready = true;
      if (this.legacy && remote.revision > 0) this.reconcile(remote, this.legacy, null, this.legacyTouched);
      else {
        if (this.legacy) this.importedLegacy = true;
        this.reconcile(remote);
      }
      this.legacy = null;
      this.legacyTouched.clear();
      this.error = '';
      this.status = this.conflicts.size ? 'conflict' : 'saved';
      this.persist();
      this.emit();
      if (!this.conflicts.size) await this.drain();
    } catch (error) {
      this.ready = false;
      this.error = error.message;
      this.status = 'failed';
      this.persist();
      this.emit();
    } finally { this.checking = false; }
  }
  resolve(choice) {
    if (!this.conflicts.size) return;
    if (choice === 'remote') for (const key of this.conflicts) setCorrectionValue(this.desired, key, correctionValue(this.base, key));
    this.conflicts.clear();
    this.touched = new Set(correctionDiff(this.base, this.desired));
    this.status = 'saved';
    this.persist();
    this.emit();
    this.drain();
  }
}
const w8Reasons = {
  cryptic_side_outside_I_O_literals: 'Cryptic Fish side should be I, O, 1 or 0.',
  post_arrow_cryptic_I_O_literal_abstention: 'Cryptic Fish side should be I, O, 1 or 0.',
  closed_site_authority_no_unique_observed_value: 'The site does not match an allowed site for this row.',
  post_arrow_row_site_authority_abstention: 'The site does not match an allowed site for this row.',
  closed_NS_no_unique_valid_evidence: 'Frond Density side should be N or S.',
  post_arrow_closed_NS_abstention: 'Frond Density side should be N or S.',
  post_date_field_grammar_abstention: 'The value is not a valid date.',
  post_arrow_typed_field_grammar_abstention: 'The value does not fit the numeric format for this column.'
};
const w8ReviewFor = (cell, {mode = 'current', edits = {}, excludedRows = [], key = null} = {}) => {
  const review = cell?.w8Review;
  if (mode !== 'current' || cell?.propagation?.kind === 'arrow' || !review ||
      typeof review.raw !== 'string' || ['', '-', '.', ',', '–', '—', '−'].includes(review.raw.trim()) ||
      !Array.isArray(review.rules) || !review.rules.length) return null;
  const targets = cell.targets ?? [], excluded = new Set(excludedRows);
  const active = target => !excluded.has(Number(target.split(':')[0])) && !Object.hasOwn(edits, target);
  if (key ? !targets.includes(key) || !active(key) : targets.length && !targets.some(active)) return null;
  return review;
};
const w8ReviewReasons = review => [...new Set((review?.rules ?? []).map(rule =>
  w8Reasons[rule] ?? 'The value did not pass a W8 field check.'))];
const uncertainRoots = ({rows = [], headers = [], links = {}, cells = {}, propagation = {}, edits = {}, excludedRows = []}) => {
  const excluded = new Set(excludedRows), groups = new Map(), ownership = new Map();
  for (const [key, ids] of Object.entries(links)) {
    const id = ids?.[0];
    if (!id || propagation[key]?.kind === 'arrow') continue;
    if (!ownership.has(id)) ownership.set(id, new Set());
    ownership.get(id).add(key);
  }
  for (let row = 0; row < rows.length; row++) {
    if (excluded.has(row)) continue;
    for (let col = 0; col < (headers.length || rows[row]?.length || 0); col++) {
      const key = row + ':' + col, copy = propagation[key];
      const rootId = copy?.kind === 'arrow' ? copy.rootId : links[key]?.[0];
      const root = cells[rootId];
      if (!rootId || !root || root.sharedHeader) continue;
      const rootKey = copy?.kind === 'arrow' ? copy.rootKey : key;
      const validRoot = worksheetKey(rootKey, rows, headers) && !excluded.has(Number(rootKey.split(':')[0]));
      if (validRoot && Object.hasOwn(edits, rootKey)) continue;
      if (!String(root.text ?? '').trim() && !String(root.currentText ?? '').trim() &&
          !String(rows[row]?.[col] ?? '').trim() && copy?.kind !== 'arrow') continue;
      const rootText = Object.hasOwn(root, 'currentText') ? root.currentText : root.text;
      const rootScore = Object.hasOwn(root, 'currentConfidence') ? root.currentConfidence : root.confidence;
      const score = String(rootText ?? '').trim() && Number.isFinite(rootScore) ? rootScore : null;
      const review = !!w8ReviewFor(root);
      if (!review && score !== null && score >= .85) continue;
      const group = groups.get(rootId) ?? {cell: rootId, score, review, direct: new Set(), roots: new Set()};
      if (validRoot) (copy?.kind === 'arrow' ? group.roots : group.direct).add(rootKey);
      groups.set(rootId, group);
    }
  }
  return [...groups.values()].map(group => {
    const keys = new Set([...group.direct, ...group.roots]);
    return {key: keys.size === 1 && (ownership.get(group.cell)?.size ?? 0) <= 1 ? [...keys][0] : null,
      cell: group.cell, score: group.score, ...(group.review ? {review: true} : {})};
  });
};
const columnName = index => {
  let result = '';
  for (let n = index + 1; n > 0; n = Math.floor((n - 1) / 26)) result = String.fromCharCode(65 + (n - 1) % 26) + result;
  return result;
};
const address = key => {
  if (!/^\d+:\d+$/.test(key ?? '')) return '—';
  const [row, col] = key.split(':').map(Number);
  return columnName(col) + (row + 2);
};
const validBox = box => Array.isArray(box) && box.length === 4 && box.every(Number.isFinite) && box[2] > box[0] && box[3] > box[1];
const unionBox = boxes => {
  const good = boxes.filter(validBox);
  if (!good.length) return null;
  return [Math.min(...good.map(b => b[0])), Math.min(...good.map(b => b[1])), Math.max(...good.map(b => b[2])), Math.max(...good.map(b => b[3]))];
};
const readingFor = (cell, mode, edits, selectedKey) => {
  if (!cell) return {text: null, confidence: null, edited: false};
  if (mode === 'current') {
    const targets = cell.targets ?? [];
    const edited = targets.filter(key => Object.hasOwn(edits, key));
    const key = targets.length === 1 && edited.length === 1 ? edited[0] : null;
    if (key) return {text: edits[key], confidence: null, edited: true};
    return {text: Object.hasOwn(cell, 'currentText') ? cell.currentText : cell.text,
      confidence: Object.hasOwn(cell, 'currentConfidence') ? cell.currentConfidence : cell.confidence,
      edited: false, relatedEdit: targets.length > 1 && edited.length > 0};
  }
  if (mode === 'original') return {text: cell.text, confidence: cell.confidence, edited: false};
  const stage = (cell.stages ?? []).find(item => item.name === mode);
  return stage ? {text: stage.value, confidence: stage.confidence, edited: false} : {text: null, confidence: null, edited: false};
};
const outputScore = (history, value, edited) => {
  if (edited || !Array.isArray(history) || !history.length) return null;
  const last = history[history.length - 1];
  return last.value !== null && String(last.value) === String(value ?? '') && Number.isFinite(last.confidence) ? last.confidence : null;
};
const comparisonMatches = (item, filter, field, search) => {
  if (filter === 'differences' && item.status === 'unchanged') return false;
  if (filter === 'becameCorrect' && item.reference?.result !== 'wrongToCorrect') return false;
  if (filter === 'becameIncorrect' && item.reference?.result !== 'correctToWrong') return false;
  if (!['differences', 'all', 'becameCorrect', 'becameIncorrect'].includes(filter) && item.status !== filter) return false;
  if (field && item.field !== field) return false;
  const term = String(search ?? '').trim().toLocaleLowerCase();
  if (!term) return true;
  return [item.status, item.field, ...[item.before, item.after].filter(Boolean).flatMap(info =>
    [info.value, info.preview, address(info.key), 'page ' + ((info.page ?? -1) + 1)])]
    .some(value => String(value ?? '').toLocaleLowerCase().includes(term));
};
const documentReady = item => !!item && item.ready !== false;
const isExample = item => !!item && (item.example === true || item.id?.startsWith('l-'));

const difficultTarget = (doc, selection, page) => {
  if (!selection || !doc?.pages?.[page]) return null;
  if (validBox(selection.inspectBox)) {
    const box = selection.inspectBox;
    return {target: {kind: 'region', page, box}, page, box};
  }
  if (Number.isInteger(selection.word)) {
    const box = doc.pages[page].words?.[selection.word]?.box;
    return validBox(box) ? {target: {kind: 'word', page, index: selection.word}, page, box} : null;
  }
  const cell = doc.cells?.[selection.cell];
  if (!cell || cell.sharedHeader || cell.page !== page || !validBox(cell.box)) return null;
  return {target: {kind: 'cell', id: selection.cell}, page, box: cell.box};
};
const sameDifficultBox = (a, b) => validBox(a) && validBox(b) && a.every((value, index) => Math.abs(value - b[index]) < .001);
const matchingDifficultCase = (cases, selection) => {
  if (!selection) return null;
  const target = selection.target;
  return (cases ?? []).find(item => item.mapping !== 'unresolved' && item.kind === target.kind &&
    item.page === selection.page && (target.kind === 'cell' ? item.cell === target.id :
      target.kind === 'word' ? item.word === target.index : sameDifficultBox(item.box, selection.box))) ?? null;
};
const difficultOutputKeys = (doc, cases) => {
  const keys = new Set();
  for (const item of cases ?? []) {
    if (item.mapping === 'unresolved') continue;
    const cell = doc?.cells?.[item.cell] ?? doc?.cells?.[doc?.pages?.[item.page]?.words?.[item.word]?.cell];
    for (const key of item.targets ?? cell?.targets ?? []) {
      if (/^(?:0|[1-9]\d*):(?:0|[1-9]\d*)$/.test(key)) keys.add(key);
    }
  }
  return keys;
};
const difficultLocation = (item, doc = null) => {
  const cell = doc?.cells?.[item.cell];
  const word = Number.isInteger(item.word) ? doc?.pages?.[item.page]?.words?.[item.word] : null;
  const keys = (item.targets ?? []).filter(key => /^(?:0|[1-9]\d*):(?:0|[1-9]\d*)$/.test(key));
  const field = item.field ?? (keys.length && doc ? doc.headers?.[Number(keys[0].split(':')[1])] : null);
  const row = item.row ?? cell?.row, col = item.col ?? cell?.col;
  const grid = Number.isInteger(row) && row >= 0 && Number.isInteger(col) && col >= 0 ?
    'Grid row ' + (row + 1) + ', column ' + (col + 1) : '';
  const text = String(item.sourceText ?? word?.text ?? cell?.text ?? '').trim();
  const coordinates = validBox(item.box) ? 'Box ' + item.box.map(value => Math.round(value * 10) / 10).join(', ') : '';
  const excel = keys.length ? 'Excel ' + address(keys[0]) + (keys.length > 1 ? ' +' + (keys.length - 1) : '') : '';
  const type = ({cell: 'Cell', word: 'OCR text box', region: 'Inspected region'})[item.kind] ?? 'Source region';
  const gridLabel = grid ? grid.replace('Grid row', 'Table grid row') + ' (includes headings)' : '';
  const place = [Number.isInteger(item.page) ? 'Page ' + (item.page + 1) : '', type, excel, excel ? '' : gridLabel, field].filter(Boolean).join(' · ');
  const detail = [item.kind === 'word' && text ? '“' + text.slice(0, 90) + '”' : '', coordinates].filter(Boolean).join(' · ');
  return {place, detail, search: [place, detail, grid, text, item.documentName, item.kind, item.note].filter(Boolean).join(' ').toLocaleLowerCase()};
};
const sourceInkBox = (box, page, selection) => {
  if (!validBox(box)) return null;
  if (!selection?.cell || selection.word != null || validBox(selection.inspectBox) || Number.isInteger(selection.missingIndex)) return box;
  const words = (page?.words ?? []).filter(word => word.cell === selection.cell && validBox(word.box));
  return unionBox(words.map(word => word.box)) ?? box;
};
const difficultNavigationDocument = (item, currentId, currentCases) =>
  (currentCases ?? []).some(entry => entry.id === item.id && entry.mapping === 'resolved') ? currentId : item.documentId;
class DifficultCaseSession {
  constructor(id, {read, write, notify = () => {}}) {
    this.id = id;
    this.read = read;
    this.write = write;
    this.notify = notify;
    this.cases = [];
    this.revision = null;
    this.status = 'loading';
    this.message = '';
    this.pending = null;
  }
  accept(data) {
    if (!Array.isArray(data?.cases) || !Number.isInteger(data.revision) || data.revision < 0) {
      throw Error('Invalid difficult-case file response.');
    }
    this.cases = data.cases;
    this.revision = data.revision;
  }
  run(status, operation) {
    this.status = status;
    this.message = '';
    const task = Promise.resolve().then(operation).catch(error => {
      this.status = 'failed';
      this.revision = null;
      this.message = 'Could not confirm the file state. Refresh marks. ' + (error.message || 'Difficult-case file unavailable.');
      return false;
    }).finally(() => {
      this.pending = null;
      this.notify(this);
    });
    this.pending = task;
    this.notify(this);
    return task;
  }
  refresh() {
    if (this.pending) return this.pending;
    return this.run('loading', async () => {
      this.accept(await this.read());
      this.status = 'ready';
      return true;
    });
  }
  change(action) {
    if (this.pending || this.revision === null) return Promise.resolve(false);
    return this.run('saving', async () => {
      try {
        this.accept(await this.write({...action, revision: this.revision}));
        this.status = 'ready';
        return true;
      } catch (error) {
        if (error.status !== 409) throw error;
        this.accept(await this.read());
        this.status = 'conflict';
        this.message = 'The difficult-case file changed elsewhere. Review the latest marks and retry.';
        return false;
      }
    });
  }
}

const reviewTargetId = target => {
  if (!target) return '';
  if (target.kind === 'output') return 'output:' + target.key;
  if (target.kind === 'cell') return 'cell:' + target.id;
  if (target.kind === 'word') return 'word:' + target.page + ':' + target.index;
  if (target.kind === 'region' && validBox(target.box)) return 'region:' + target.page + ':' + target.box.map(n => Math.round(n * 1000) / 1000).join(',');
  return '';
};
const cleanTagNames = values => {
  const tags = [], seen = new Set();
  for (const value of values ?? []) {
    const tag = String(value).trim();
    const key = tag.toLowerCase();
    if (!tag || Array.from(tag).length > 40 || /[\u0000-\u001f\u007f]/.test(tag) || seen.has(key)) continue;
    if (tags.length === 12) break;
    seen.add(key);
    tags.push(tag);
  }
  return tags;
};
const reviewSnapshot = data => ({progress: {page: Number.isInteger(data?.progress?.page) ? data.progress.page : 0,
  selectedTarget: data?.progress?.selectedTarget ?? null, uncertainCursor: data?.progress?.uncertainCursor ?? null,
  errorCursor: data?.progress?.errorCursor ?? null}, tags: (data?.tags ?? []).map(item => ({target: item.target, tags: cleanTagNames(item.tags)}))});
const sameReview = (a, b) => JSON.stringify(reviewSnapshot(a)) === JSON.stringify(reviewSnapshot(b));
class ReviewStateSession {
  constructor(id, {read, write, notify = () => {}}) {
    this.id = id;
    this.read = read;
    this.write = write;
    this.notify = notify;
    this.base = null;
    this.desired = reviewSnapshot();
    this.status = 'loading';
    this.message = '';
    this.remote = null;
    this.timer = 0;
    this.running = null;
  }
  accept(data) {
    if (!Number.isInteger(data?.revision) || data.revision < 0 || !Array.isArray(data.tags) || !data.progress) {
      throw Error('Invalid saved review response.');
    }
    this.base = {revision: data.revision, ...reviewSnapshot(data)};
  }
  emit() { this.notify(this); }
  async open() {
    this.status = 'loading';
    this.emit();
    try {
      const data = await this.read();
      this.accept(data);
      this.desired = reviewSnapshot(data);
      this.status = 'saved';
      this.message = '';
    } catch (error) {
      this.base = null;
      this.status = 'failed';
      this.message = 'Could not load saved review. ' + error.message;
    }
    this.emit();
    return this;
  }
  update(next, immediate = false) {
    if (!this.base || this.status === 'conflict') return false;
    const snapshot = reviewSnapshot(next);
    if (sameReview(snapshot, this.desired)) return true;
    this.desired = snapshot;
    clearTimeout(this.timer);
    if (this.status !== 'failed') this.status = 'pending';
    this.emit();
    if (immediate) this.flush();
    else this.timer = setTimeout(() => this.flush(), 250);
    return true;
  }
  async drain() {
    while (!sameReview(this.base, this.desired)) {
      const sent = reviewSnapshot(this.desired);
      this.status = 'saving';
      this.emit();
      try {
        const data = await this.write({revision: this.base.revision, ...sent});
        const unchanged = sameReview(sent, this.desired);
        this.accept(data);
        if (unchanged) this.desired = reviewSnapshot(data);
      } catch (error) {
        if (error.status === 409 && error.current) {
          this.remote = error.current;
          this.status = 'conflict';
          this.message = 'This review changed in another window. Choose which tags and progress to keep. The other version will be replaced.';
        } else {
          this.status = 'failed';
          this.message = 'Could not save review. ' + error.message;
        }
        this.emit();
        return false;
      }
    }
    this.status = 'saved';
    this.message = '';
    this.emit();
    return true;
  }
  async flush() {
    clearTimeout(this.timer);
    if (this.running) return this.running;
    if (!this.base || this.status === 'conflict') return false;
    this.running = this.drain().finally(() => { this.running = null; });
    return this.running;
  }
  async retry() {
    if (this.running) return this.running;
    if (!this.base) { await this.open(); return this.status === 'saved'; }
    if (this.status === 'conflict') return false;
    return this.flush();
  }
  async resolve(choice) {
    if (!this.remote || this.status !== 'conflict') return false;
    const mine = reviewSnapshot(this.desired);
    this.accept(this.remote);
    this.remote = null;
    this.desired = choice === 'remote' ? reviewSnapshot(this.base) : mine;
    this.status = 'pending';
    return this.flush();
  }
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {escapeHtml, scoreBand, scoreLabel, shownValue, columnName, address, validBox, unionBox, readingFor, outputScore,
    comparisonMatches, documentReady, truthKey, truthStatus, reviewErrors, summarizeAccuracy, accuracyScore, formatAccuracy,
    accuracyBucket, addAccuracyBucket, uncertainRoots, nextUnvisited, scanStatus, errorTargets, w8ReviewFor, w8ReviewReasons,
    referenceOrigin, referenceConflict, scanComparison, correctionSnapshot, correctionDiff, mergeCorrections, CorrectionSession,
    difficultTarget, sameDifficultBox, matchingDifficultCase, difficultOutputKeys, difficultLocation, sourceInkBox,
    difficultNavigationDocument, DifficultCaseSession, reviewTargetId, cleanTagNames, reviewSnapshot, sameReview, ReviewStateSession};
}

if (typeof document !== 'undefined') {
  const $ = id => document.getElementById(id);
  const icon = name => `<svg aria-hidden="true"><use href="#i-${name}"/></svg>`;
  const query = id => new URLSearchParams({id}).toString();
  const hasEdit = key => Object.hasOwn(state.edits, key);
  const originalValue = key => {
    const [row, col] = key.split(':').map(Number);
    return String(state.doc?.rows[row]?.[col] ?? '');
  };
  const valueAt = key => hasEdit(key) ? state.edits[key] : originalValue(key);
  const cellFor = id => id == null ? null : state.doc?.cells?.[id] ?? null;
  const targetsFor = id => cellFor(id)?.targets ?? [];
  const sourcesFor = key => state.doc?.links?.[key] ?? [];
  const validKey = key => {
    if (!/^\d+:\d+$/.test(key ?? '')) return false;
    const [row, col] = key.split(':').map(Number);
    return row < (state.doc?.rows?.length ?? 0) && col < (state.doc?.headers?.length ?? 0);
  };
  const state = {
    catalog: [], doc: null, page: 0, selection: null, edits: {}, excludedRows: [], undo: [], zoom: 1,
    focus: null, fitMode: 'width', inspector: false, bounds: {}, cellsByPage: [], loading: 0, syncing: null,
    noticeTimer: 0, resizeTimer: 0, busy: false, currentId: null, version: 'latest',
    comparisons: new Map(), comparison: null, comparisonLimit: 100, overlayMode: 'truth',
    errorVisited: new Set(), uncertainVisited: new Set(), activePane: 'source', inspectorReturnY: 0, correction: null,
    difficult: null, difficultWaiting: false, difficultDrafts: new Map(), difficultList: null, difficultActivation: null,
    review: null, restoring: false, tagEditor: null, tagFingerprint: '', areaSelecting: false, areaDrag: null
  };
  const accuracy = {version: null, generation: 0, entries: new Map(), navigating: false};
  const correctionSessions = new Map();
  const openCorrectionSessions = new Set();
  const difficultSessions = new Map();
  const reviewSessions = new Map();
  let lastOpenedWrite = Promise.resolve();
  const writerId = globalThis.crypto?.randomUUID?.() ?? Date.now() + '-' + Math.random().toString(36).slice(2);
  const truthFor = key => state.doc?.groundTruth?.[key] ?? null;
  const outputStatus = key => {
    if (!validKey(key) || state.excludedRows.includes(Number(key.split(':')[0])) || truthFor(key)?.kind === 'administrative' ||
        Object.hasOwn(state.doc?.groundTruthRows ?? {}, key.split(':')[0])) return 'unverified';
    return truthStatus(valueAt(key), truthFor(key), state.doc.headers[Number(key.split(':')[1])]);
  };
  const primaryKeys = id => targetsFor(id).filter(key => validKey(key) && sourcesFor(key)[0] === id);
  const cellStatus = id => {
    const keys = primaryKeys(id), selected = state.selection?.key;
    if (selected && keys.includes(selected)) {
      if (truthFor(selected) && truthFor(selected).kind !== 'administrative') return outputStatus(selected);
      const comparison = scanComparison(state.doc, id, state.edits, state.excludedRows);
      return comparison.edited && comparison.key !== selected ? 'unverified' : comparison.status;
    }
    const included = keys.filter(key => !state.excludedRows.includes(Number(key.split(':')[0])));
    const verified = included.filter(key => truthFor(key) && truthFor(key).kind !== 'administrative');
    if (verified.length && verified.length !== included.length) return 'unverified';
    if (verified.length) {
      const statuses = [...new Set(verified.map(outputStatus))];
      return ['incorrect', 'missing', 'formatting', 'correct', 'unverified'].find(status => statuses.includes(status)) ?? 'unverified';
    }
    return scanComparison(state.doc, id, state.edits, state.excludedRows).status;
  };
  const hasTruth = () => ['groundTruth', 'groundTruthRows', 'sourceTruth'].some(name => Object.keys(state.doc?.[name] ?? {}).length) ||
    !!state.doc?.groundTruthMissing?.length;
  const statusLabel = status => ({correct: 'Correct', incorrect: 'Different', missing: 'Missing', formatting: 'Formatting only', unverified: 'Unverified'})[status];
  const statusSymbol = status => ({correct: '✓', incorrect: '×', missing: '∅', formatting: '≈', unverified: '?'})[status];
  const includeFormatting = () => $('show-truth').checked && $('include-formatting').checked;
  const currentErrors = () => errorTargets(state.doc, state.edits, state.excludedRows, includeFormatting());
  const uncertainCandidates = () => uncertainRoots({...state.doc, edits: state.edits, excludedRows: state.excludedRows});
  const activeW8Review = (cell, mode = 'current', key = null) => w8ReviewFor(cell,
    {mode, key, edits: state.edits, excludedRows: state.excludedRows});
  const reviewTitle = review => review ? 'Field check · ' + w8ReviewReasons(review).join(' ') : '';

  async function reviewRequest(id, body = null) {
    const controller = new AbortController(), timer = setTimeout(() => controller.abort(), 10000);
    try {
      const response = await fetch('/api/review-state?' + query(id), {method: body ? 'POST' : 'GET', cache: 'no-store',
        signal: controller.signal, ...(body ? {headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)} : {})});
      const data = await response.json();
      if (!response.ok) {
        const error = Error(data.error ?? 'Review file unavailable.');
        error.status = response.status;
        error.current = data.current;
        throw error;
      }
      return data;
    } finally { clearTimeout(timer); }
  }
  async function reviewSession(doc) {
    if (!reviewSessions.has(doc.id)) {
      const session = new ReviewStateSession(doc.id, {read: () => reviewRequest(doc.id),
        write: body => reviewRequest(doc.id, body), notify: reviewChanged});
      reviewSessions.set(doc.id, session.open().then(() => session));
    } else {
      const session = await reviewSessions.get(doc.id);
      if (session.base && !session.running && session.status !== 'conflict' && sameReview(session.base, session.desired)) await session.open();
    }
    return reviewSessions.get(doc.id);
  }
  function reviewChanged(session) {
    if (state.review !== session || state.doc?.id !== session.id) return;
    renderReviewStatus();
    renderTagControls();
    refreshTagArt();
    if ($('tag-list-dialog').open) renderTagList();
  }
  function renderReviewStatus() {
    const session = state.review, label = $('review-save-status');
    const status = session?.status ?? 'loading';
    const labels = {loading: 'Loading tags & progress…', pending: 'Saving tags & progress…', saving: 'Saving tags & progress…', saved: 'Tags & progress saved',
      failed: 'Tags & progress not saved', conflict: 'Review changed elsewhere'};
    label.textContent = labels[status];
    label.dataset.state = status;
    const problem = status === 'failed' || status === 'conflict';
    $('review-save-problem').hidden = !problem;
    $('review-save-message').textContent = session?.message ?? '';
    $('review-retry').hidden = status !== 'failed';
    $('review-use-file').hidden = status !== 'conflict';
    $('review-keep-mine').hidden = status !== 'conflict';
    $('feedback-open').disabled = !state.doc || !session?.base || problem;
  }
  const outputTarget = key => validKey(key) ? {kind: 'output', key} : null;
  function currentTagTargets() {
    const selection = state.selection;
    if (!selection) return [];
    const output = outputTarget(selection.key);
    const source = cellFor(selection.cell);
    const cell = source && !source.sharedHeader ? {kind: 'cell', id: selection.cell} : null;
    const word = Number.isInteger(selection.word) && pageData()?.words?.[selection.word] ?
      {kind: 'word', page: state.page, index: selection.word} : null;
    const region = validBox(selection.inspectBox) ? {kind: 'region', page: state.page,
      box: selection.inspectBox.map(n => Math.round(n * 1000) / 1000)} : null;
    const ordered = state.activePane === 'sheet' ? [output, word, cell, region] : [region, word, cell, output];
    return ordered.filter(Boolean);
  }
  function targetDescription(target) {
    if (!target) return 'Unknown target';
    if (target.kind === 'output') {
      if (!validKey(target.key)) return 'Unavailable output cell';
      const col = Number(target.key.split(':')[1]);
      return 'Excel ' + address(target.key) + ' · ' + state.doc.headers[col] + ' · ' + shownValue(valueAt(target.key));
    }
    if (target.kind === 'cell') {
      const cell = cellFor(target.id);
      return cell ? 'Source cell · Page ' + (cell.page + 1) + ' · ' + shownValue(cell.currentText ?? cell.text) : 'Unavailable source cell';
    }
    if (target.kind === 'word') {
      const word = state.doc?.pages?.[target.page]?.words?.[target.index];
      return word ? 'Text box · Page ' + (target.page + 1) + ' · ' + shownValue(word.text) : 'Unavailable text box';
    }
    if (target.kind === 'region') return 'Source area · Page ' + (target.page + 1) + ' · ' + (target.box ?? []).map(Math.round).join(', ');
    return 'Unknown target';
  }
  function tagEntry(target) {
    const id = reviewTargetId(target);
    return (state.review?.desired.tags ?? []).find(item => reviewTargetId(item.target) === id);
  }
  function renderTagControls() {
    const session = state.review, count = session?.desired.tags.length ?? 0;
    const ready = !!session?.base && session.status !== 'conflict' && session.status !== 'failed';
    $('tag-selection').disabled = !ready || !currentTagTargets().length;
    $('tag-list-open').disabled = !session?.base;
    $('tag-count').textContent = count.toLocaleString();
  }
  function tagSourceBox(target, kind) {
    if (target.kind === 'cell') {
      const cell = cellFor(target.id);
      if (!cell || cell.sharedHeader || cell.page !== state.page || kind === 'table' && cell.table === 'page_text') return null;
      return cell.box;
    }
    if (kind !== 'source' || target.page !== state.page) return null;
    if (target.kind === 'word') return pageData()?.words?.[target.index]?.box ?? null;
    if (target.kind === 'region') return target.box;
    return null;
  }
  function tagMarkup(kind) {
    return (state.review?.desired.tags ?? []).map(item => {
      const box = tagSourceBox(item.target, kind);
      return validBox(box) ? boxRect(box, 'tagged-region', '', item.tags.join(', ')) : '';
    }).join('');
  }
  function taggedOutputKeys() {
    return new Set((state.review?.desired.tags ?? []).filter(item => item.target.kind === 'output').map(item => item.target.key));
  }
  function tagBadge(tags) {
    return '<span class="tag-flag" role="img" aria-label="Tagged: ' + escapeHtml(tags.join(', ')) + '" title="' + escapeHtml(tags.join(', ')) + '">#</span>';
  }
  function refreshTagArt() {
    const fingerprint = JSON.stringify(state.review?.desired.tags ?? []);
    if (state.tagFingerprint === fingerprint) return;
    state.tagFingerprint = fingerprint;
    for (const kind of ['source', 'table']) {
      const overlay = $(kind + '-view').querySelector('.tag-overlay');
      if (overlay) overlay.innerHTML = tagMarkup(kind);
    }
    const keys = taggedOutputKeys();
    $('sheet-grid').querySelectorAll('td[data-key]').forEach(cell => {
      const key = cell.dataset.key, badge = cell.querySelector('.tag-flag');
      if (keys.has(key) && !badge) cell.querySelector('.cell-marks')?.insertAdjacentHTML('beforeend', tagBadge(tagEntry({kind: 'output', key}).tags));
      if (!keys.has(key) && badge) badge.remove();
      if (keys.has(key) && badge) badge.title = tagEntry({kind: 'output', key}).tags.join(', ');
    });
  }
  function saveReviewProgress() {
    const session = state.review;
    if (!session?.base || state.restoring || session.status === 'conflict') return;
    const target = currentTagTargets()[0] ?? null;
    session.update({...session.desired, progress: {page: state.page, selectedTarget: target,
      uncertainCursor: JSON.stringify([...state.uncertainVisited]), errorCursor: JSON.stringify([...state.errorVisited])}});
  }
  function cursorSet(value) {
    try {
      const ids = JSON.parse(value ?? '[]');
      return new Set(Array.isArray(ids) ? ids.filter(id => typeof id === 'string') : []);
    } catch { return new Set(); }
  }
  function selectReviewTarget(target) {
    if (!target) return false;
    if (target.kind === 'output' && validKey(target.key)) {
      state.activePane = 'sheet';
      chooseKey(target.key, null, true);
      return true;
    }
    if (target.kind === 'cell' && cellFor(target.id) && !cellFor(target.id).sharedHeader) {
      state.activePane = 'source';
      chooseSourceOnly(target.id);
      return true;
    }
    if (target.kind === 'word' && Number.isInteger(target.page) && Number.isInteger(target.index)) {
      const word = state.doc?.pages?.[target.page]?.words?.[target.index];
      if (!word) return false;
      state.activePane = 'source';
      if (state.page !== target.page) setPage(target.page);
      chooseCell(word.cell ?? null, target.index);
      return true;
    }
    if (target.kind === 'region' && Number.isInteger(target.page) && state.doc?.pages?.[target.page] && validBox(target.box)) {
      state.activePane = 'source';
      inspectCandidate(target.box, target.page);
      return true;
    }
    return false;
  }
  function restoreReview(session) {
    const progress = session?.desired.progress;
    if (!session?.base || !progress) return;
    state.selection = null;
    state.errorVisited = cursorSet(progress.errorCursor);
    state.uncertainVisited = cursorSet(progress.uncertainCursor);
    if (progress.page >= 0 && progress.page < state.doc.pages.length && state.page !== progress.page) setPage(progress.page);
    if (progress.selectedTarget?.kind === 'cell' && cellFor(progress.selectedTarget.id)) {
      state.activePane = 'source';
      chooseCell(progress.selectedTarget.id);
    } else selectReviewTarget(progress.selectedTarget);
    renderMarks();
    renderInspector();
  }
  function rememberOpened(id) {
    lastOpenedWrite = lastOpenedWrite.catch(() => {}).then(async () => {
      await request('/api/session?' + query(id), {method: 'POST', keepalive: true, headers: {'Content-Type': 'application/json'}, body: '{}'});
    });
    return lastOpenedWrite.catch(error => notice('Could not save the last opened document. ' + error.message, true));
  }
  function openTagEditor(targets = currentTagTargets()) {
    if (!state.review?.base || ['failed', 'conflict'].includes(state.review.status) || !targets.length) return;
    commitPending();
    const drafts = new Map(targets.map(target => [reviewTargetId(target), [...(tagEntry(target)?.tags ?? [])]]));
    state.tagEditor = {targets, drafts, target: reviewTargetId(targets[0]), busy: false};
    $('tag-target').innerHTML = targets.map(target => '<option value="' + escapeHtml(reviewTargetId(target)) + '">' +
      escapeHtml(targetDescription(target)) + '</option>').join('');
    $('tag-target').disabled = targets.length === 1;
    const suggestions = [...new Set(state.review.desired.tags.flatMap(item => item.tags))].sort((a, b) => a.localeCompare(b));
    $('tag-suggestions').innerHTML = suggestions.map(tag => '<option value="' + escapeHtml(tag) + '"></option>').join('');
    $('tag-input').value = '';
    $('tag-validation').textContent = '';
    renderTagChips();
    $('tag-dialog').showModal();
    $('tag-input').focus();
  }
  function renderTagChips() {
    const editor = state.tagEditor;
    const tags = editor?.drafts.get(editor.target) ?? [];
    $('tag-chips').innerHTML = tags.length ? tags.map((tag, index) => '<span class="tag-chip">' + escapeHtml(tag) +
      '<button type="button" data-tag-remove="' + index + '" aria-label="Remove ' + escapeHtml(tag) + '">×</button></span>').join('') :
      '<span class="tag-help">No tags on this target.</span>';
  }
  function addTagInput() {
    const editor = state.tagEditor;
    if (!editor || editor.busy) return false;
    const input = $('tag-input'), values = input.value.split(',').map(tag => tag.trim()).filter(Boolean);
    if (!values.length) { input.value = ''; return true; }
    if (values.some(tag => Array.from(tag).length > 40 || /[\u0000-\u001f\u007f]/.test(tag))) {
      $('tag-validation').textContent = 'Each tag must be 40 characters or fewer and contain no control characters.';
      return false;
    }
    const before = editor.drafts.get(editor.target) ?? [];
    const merged = cleanTagNames([...before, ...values]);
    const unique = new Set([...before, ...values].map(tag => tag.toLowerCase()));
    if (unique.size > 12) { $('tag-validation').textContent = 'A target can have up to 12 tags.'; return false; }
    editor.drafts.set(editor.target, merged);
    input.value = '';
    $('tag-validation').textContent = '';
    renderTagChips();
    return true;
  }
  async function saveTags() {
    const editor = state.tagEditor, session = state.review;
    if (!editor || editor.busy || !session?.base || !addTagInput()) return;
    const entries = new Map(session.desired.tags.map(item => [reviewTargetId(item.target), item]));
    for (const target of editor.targets) {
      const id = reviewTargetId(target), tags = editor.drafts.get(id) ?? [];
      if (tags.length) entries.set(id, {target, tags}); else entries.delete(id);
    }
    editor.busy = true;
    for (const id of ['tag-save', 'tag-cancel', 'tag-close', 'tag-target', 'tag-input', 'tag-add']) $(id).disabled = true;
    $('tag-validation').textContent = 'Saving tags…';
    session.update({...session.desired, tags: [...entries.values()]});
    const saved = await session.flush();
    editor.busy = false;
    for (const id of ['tag-save', 'tag-cancel', 'tag-close', 'tag-input', 'tag-add']) $(id).disabled = false;
    $('tag-target').disabled = editor.targets.length === 1;
    if (saved) {
      $('tag-dialog').close();
      notice('Tags saved to this document.', false, true);
    } else $('tag-validation').textContent = session.message || 'Tags could not be saved. Close this editor to resolve the review save problem.';
  }
  function renderTagList() {
    const tags = state.review?.desired.tags ?? [];
    const search = $('tag-search').value.trim().toLocaleLowerCase();
    const filtered = tags.filter(item => [targetDescription(item.target), ...item.tags].join(' ').toLocaleLowerCase().includes(search));
    $('tag-list-results').innerHTML = filtered.length ? filtered.map(item => {
      const id = reviewTargetId(item.target);
      return '<div class="tag-list-item"><div><strong>' + escapeHtml(targetDescription(item.target)) + '</strong><div class="tag-chips">' +
        item.tags.map(tag => '<span class="tag-chip">' + escapeHtml(tag) + '</span>').join('') + '</div></div><div class="tag-list-actions">' +
        '<button class="small-button" data-tag-view="' + escapeHtml(id) + '">View</button>' +
        '<button class="small-button" data-tag-edit="' + escapeHtml(id) + '">Edit tags</button></div></div>';
    }).join('') : '<p class="comparison-empty">' + (search ? 'No tagged items match this search.' : 'No tags saved for this document yet.') + '</p>';
    $('tag-list-status').textContent = filtered.length.toLocaleString() + ' of ' + tags.length.toLocaleString() + ' tagged targets';
  }
  function setAreaSelecting(enabled) {
    state.areaSelecting = enabled;
    state.areaDrag = null;
    $('select-area').setAttribute('aria-pressed', String(enabled));
    $('select-area').innerHTML = icon('area') + (enabled ? 'Cancel selection' : 'Select area');
    $('area-hint').hidden = !enabled;
    $('source-view').classList.toggle('area-selecting', enabled);
    $('source-view').querySelector('.area-drag-preview')?.remove();
    state.areaKeyboard = null;
    if (enabled) {
      const page = pageData(), group = $('source-view').querySelector('.selection-marks');
      if (!page || !group) return;
      const center = viewCenter('source') ?? [page.width / 2, page.height / 2];
      const width = page.width * .16, height = page.height * .08;
      const x = Math.max(0, Math.min(page.width - width, center[0] - width / 2));
      const y = Math.max(0, Math.min(page.height - height, center[1] - height / 2));
      state.areaKeyboard = [x, y, x + width, y + height];
      group.insertAdjacentHTML('beforeend', boxRect(state.areaKeyboard, 'area-drag-preview'));
    }
  }
  function sourcePoint(event) {
    const svg = $('source-view').querySelector('.page-art'), page = pageData();
    if (!svg || !page || !svg.getScreenCTM()) return null;
    const point = svg.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    const local = point.matrixTransform(svg.getScreenCTM().inverse());
    return [Math.max(0, Math.min(page.width, local.x)), Math.max(0, Math.min(page.height, local.y))];
  }
  function dragBox(a, b) {
    return [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.max(a[0], b[0]), Math.max(a[1], b[1])];
  }
  function areaPointerDown(event) {
    if (!state.areaSelecting || event.button !== 0) return;
    const point = sourcePoint(event);
    if (!point) return;
    event.preventDefault();
    state.areaDrag = {point, pointer: event.pointerId};
    $('source-view').setPointerCapture(event.pointerId);
  }
  function areaPointerMove(event) {
    if (!state.areaDrag || state.areaDrag.pointer !== event.pointerId) return;
    const point = sourcePoint(event), group = $('source-view').querySelector('.selection-marks');
    if (!point || !group) return;
    group.querySelector('.area-drag-preview')?.remove();
    group.insertAdjacentHTML('beforeend', boxRect(dragBox(state.areaDrag.point, point), 'area-drag-preview'));
  }
  function areaPointerUp(event) {
    if (!state.areaDrag || state.areaDrag.pointer !== event.pointerId) return;
    const point = sourcePoint(event), start = state.areaDrag.point;
    const box = point ? dragBox(start, point) : null;
    setAreaSelecting(false);
    state.suppressAreaClick = true;
    if (!validBox(box) || box[2] - box[0] < 2 || box[3] - box[1] < 2) return;
    state.activePane = 'source';
    inspectCandidate(box, state.page);
    notice('Area selected. Choose Tag selection to label it.', false, true);
  }
  function areaKeydown(event) {
    if (!state.areaSelecting) return;
    if (event.key === 'Escape') { event.preventDefault(); setAreaSelecting(false); return; }
    const page = pageData();
    if (!page) return;
    const movement = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[event.key];
    const box = state.areaKeyboard ?? [page.width * .42, page.height * .42, page.width * .58, page.height * .50];
    if (event.key === 'Enter') {
      event.preventDefault();
      setAreaSelecting(false);
      state.activePane = 'source';
      inspectCandidate(box, state.page);
      notice('Area selected. Choose Tag selection to label it.', false, true);
      return;
    }
    if (!movement) return;
    event.preventDefault();
    const dx = movement[0] * page.width * .01, dy = movement[1] * page.height * .01;
    if (event.shiftKey) {
      box[2] = Math.max(box[0] + 2, Math.min(page.width, box[2] + dx));
      box[3] = Math.max(box[1] + 2, Math.min(page.height, box[3] + dy));
    } else {
      const x = Math.max(-box[0], Math.min(page.width - box[2], dx));
      const y = Math.max(-box[1], Math.min(page.height - box[3], dy));
      box[0] += x; box[2] += x; box[1] += y; box[3] += y;
    }
    state.areaKeyboard = box;
    const group = $('source-view').querySelector('.selection-marks');
    if (group) {
      group.querySelector('.area-drag-preview')?.remove();
      group.insertAdjacentHTML('beforeend', boxRect(box, 'area-drag-preview'));
    }
    positionView('source', [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]);
  }
  async function flushCorrections(session) {
    if (!session) throw Error('Corrections are not available.');
    if (!session.ready && !session.running) await session.retry();
    if (session.conflicts.size) throw Error('Resolve the correction file conflict before downloading.');
    await session.drain();
    const end = Date.now() + 15000;
    while ((session.running || session.checking) && Date.now() < end) await new Promise(resolve => setTimeout(resolve, 40));
    if (!session.ready || session.running || session.conflicts.size || correctionDiff(session.base, session.desired).length) {
      throw Error('Corrections could not be confirmed saved. Check the save status and retry.');
    }
  }
  async function flushDifficult(session) {
    if (!session) throw Error('Difficult cases are not available.');
    if (state.difficultActivation) await state.difficultActivation;
    if (session.pending && !await session.pending) throw Error('A difficult-case change could not be confirmed saved. Refresh the marks and retry.');
    if (session.revision === null || session.status === 'conflict' || session.status === 'failed') {
      throw Error('Difficult-case marks could not be confirmed saved. Refresh the marks and retry.');
    }
    const prefix = session.id + ':';
    for (const [key, note] of [...state.difficultDrafts]) {
      if (!key.startsWith(prefix)) continue;
      const id = key.slice(prefix.length), item = session.cases.find(entry => entry.id === id);
      if (!item) { state.difficultDrafts.delete(key); continue; }
      if (note !== (item.note ?? '') && !await session.change({action: 'note', id, note: note.slice(0, 500)})) {
        throw Error('A difficult-case note could not be saved. Review the marks and retry.');
      }
      state.difficultDrafts.delete(key);
    }
  }
  async function downloadFeedback() {
    if (!state.doc || state.feedbackBusy) return;
    commitPending();
    saveReviewProgress();
    state.feedbackBusy = true;
    $('feedback-download').disabled = true;
    $('feedback-cancel').disabled = true;
    $('feedback-close').disabled = true;
    $('feedback-status').dataset.state = 'saving';
    $('feedback-status').textContent = 'Saving edits, tags, bookmarks and progress…';
    try {
      await flushCorrections(state.correction);
      await flushDifficult(state.difficult);
      if (!state.review || !await state.review.flush()) throw Error(state.review?.message || 'Review progress could not be confirmed saved.');
      $('feedback-status').textContent = 'Saved. Preparing the ZIP…';
      const params = new URLSearchParams({id: state.doc.id, corrections: String(state.correction.base.revision),
        cases: String(state.difficult.revision), review: String(state.review.base.revision)});
      const response = await request('/api/feedback?' + params.toString());
      const url = URL.createObjectURL(await response.blob());
      const link = document.createElement('a');
      link.href = url;
      link.download = state.doc.name.replace(/\.pdf$/i, '') + '_feedback.zip';
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      $('feedback-status').dataset.state = 'saved';
      $('feedback-status').textContent = 'Saved and prepared. Review the ZIP before sharing it manually.';
    } catch (error) {
      $('feedback-status').dataset.state = 'error';
      $('feedback-status').textContent = 'Download stopped. ' + error.message;
    } finally {
      state.feedbackBusy = false;
      $('feedback-download').disabled = false;
      $('feedback-cancel').disabled = false;
      $('feedback-close').disabled = false;
    }
  }
  function syncOverlayControls() {
    const available = hasTruth(), mode = !available && state.overlayMode === 'truth' ? 'confidence' : state.overlayMode;
    $('show-truth').disabled = !available;
    $('show-truth').checked = mode === 'truth';
    $('show-confidence').checked = mode === 'confidence';
    if (mode !== 'truth') $('include-formatting').checked = false;
    $('legend').hidden = mode !== 'confidence';
    $('truth-legend').hidden = mode !== 'truth';
  }
  function renderTruthControls() {
    const counts = {correct: 0, incorrect: 0, missing: 0, formatting: 0, unverified: 0};
    const rows = state.doc?.rows ?? [], headers = state.doc?.headers ?? [];
    rows.forEach((_, row) => {
      if (state.excludedRows.includes(row) || Object.hasOwn(state.doc?.groundTruthRows ?? {}, row)) return;
      headers.forEach((__, col) => counts[outputStatus(row + ':' + col)]++);
    });
    for (const [status, count] of Object.entries(counts)) {
      const item = $('truth-legend').querySelector('[data-count="' + status + '"]');
      item.textContent = count.toLocaleString();
      item.parentElement.hidden = status === 'formatting' && !count;
    }
    const all = errorTargets(state.doc, state.edits, state.excludedRows, true);
    const formatted = counts.formatting > 0 || all.some(item => item.type === 'scan' &&
      scanComparison(state.doc, item.cell, state.edits, state.excludedRows).status === 'formatting');
    $('formatting-option').hidden = !formatted;
    if (!formatted) $('include-formatting').checked = false;
    const extras = all.filter(item => item.type === 'row').length;
    const missing = all.filter(item => item.type === 'missing').length;
    const scans = currentErrors().filter(item => item.type === 'scan').length;
    const notes = [extras ? extras + ' extra rows' : '', missing ? missing + ' missing records' : '', scans ? scans + ' scan differences' : ''].filter(Boolean);
    $('record-counts').hidden = !notes.length;
    $('record-counts').textContent = notes.join(' · ');
    const errors = currentErrors();
    $('error-count').textContent = errors.length.toLocaleString();
    $('next-error').disabled = !errors.length;
    $('next-error').title = hasTruth() ? 'Visit each verified difference and missing record' : 'No ground truth is available for this document';
    const candidates = state.doc ? uncertainCandidates() : [];
    $('uncertain').disabled = !candidates.length;
    $('uncertain').title = candidates.length + ' source readings with low confidence or a field check';
  }
  const legacyKey = id => 'lter-review-v1:' + id;
  const historyKey = id => 'lter-review-history-v2:' + id;
  const journalPrefix = id => 'lter-review-sync-v2:' + encodeURIComponent(id) + ':';

  async function correctionRequest(id, body = null) {
    const controller = new AbortController(), timeout = setTimeout(() => controller.abort(), body ? 10000 : 5000);
    try {
      const response = await fetch('/api/corrections?' + query(id), {method: body ? 'POST' : 'GET', cache: 'no-store',
        signal: controller.signal, ...(body ? {headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)} : {})});
      const data = await response.json();
      if (!response.ok) {
        const error = Error(data.error ?? 'File save failed.');
        error.code = data.code;
        error.current = data.current;
        throw error;
      }
      return data;
    } finally { clearTimeout(timeout); }
  }
  function documentSnapshot(doc, value) {
    const edits = Object.fromEntries(Object.entries(value?.edits ?? {}).filter(([key, text]) => {
      if (!/^(?:0|[1-9]\d*):(?:0|[1-9]\d*)$/.test(key) || typeof text !== 'string') return false;
      const [row, col] = key.split(':').map(Number);
      return row < doc.rows.length && col < doc.headers.length && text !== String(doc.rows[row][col] ?? '');
    }));
    const excludedRows = Array.isArray(value?.excludedRows) ? value.excludedRows.filter(row => Number.isInteger(row) && row >= 0 && row < doc.rows.length) : [];
    return correctionSnapshot({edits, excludedRows});
  }
  function readBrowserData(doc) {
    const captured = [], prefix = journalPrefix(doc.id);
    let legacy = null, history = null;
    try {
      const raw = localStorage.getItem(legacyKey(doc.id));
      if (raw && !localStorage.getItem('lter-review-migrated-v2:' + doc.id)) {
        const data = JSON.parse(raw);
        legacy = {snapshot: documentSnapshot(doc, data), undo: data.undo};
      }
      const saved = localStorage.getItem(historyKey(doc.id));
      if (saved) history = JSON.parse(saved);
      for (let i = 0; i < localStorage.length; i++) {
        const key = localStorage.key(i);
        if (!key?.startsWith(prefix)) continue;
        const rawJournal = localStorage.getItem(key), journal = JSON.parse(rawJournal);
        if (!journal?.base || !journal?.desired || !Number.isInteger(journal.base.revision)) continue;
        const clean = {...journal, base: {...journal.base, ...documentSnapshot(doc, journal.base)},
          desired: documentSnapshot(doc, journal.desired), sending: journal.sending ? documentSnapshot(doc, journal.sending) : null};
        captured.push({key, raw: rawJournal, data: clean});
      }
    } catch {}
    return {captured, legacy, history};
  }
  async function correctionSession(doc) {
    if (correctionSessions.has(doc.id)) {
      const session = await correctionSessions.get(doc.id);
      if (session.ready && !session.running && !session.conflicts.size && !correctionDiff(session.base, session.desired).length) await session.retry();
      return session;
    }
    const opening = (async () => {
      const browser = readBrowserData(doc), ownKey = journalPrefix(doc.id) + writerId;
      const session = new CorrectionSession(doc.id, {
        read: () => correctionRequest(doc.id), write: body => correctionRequest(doc.id, body),
        save: journal => {
          try { localStorage.setItem(ownKey, JSON.stringify(journal)); session.browserBackup = true; }
          catch { session.browserBackup = false; }
        },
        clear: () => {
          try {
            localStorage.removeItem(ownKey);
            for (const entry of browser.captured) if (localStorage.getItem(entry.key) === entry.raw) localStorage.removeItem(entry.key);
            if (session.importedLegacy) localStorage.setItem('lter-review-migrated-v2:' + doc.id, '1');
          } catch {}
        },
        notify: changed => correctionChanged(changed)
      });
      session.browserBackup = null;
      session.browserHistory = browser.history;
      session.legacyHistory = browser.legacy;
      openCorrectionSessions.add(session);
      await session.open(browser.captured.map(entry => entry.data), browser.legacy?.snapshot ?? null);
      return session;
    })();
    correctionSessions.set(doc.id, opening);
    return opening;
  }
  function renderCorrectionStatus() {
    const session = state.correction, label = $('correction-status');
    if (!session) return;
    const status = session.status, pending = correctionDiff(session.base, session.desired).length > 0 || !!session.sending;
    const labels = {loading: 'Checking file…', saving: 'Saving to file…', conflict: 'File changed elsewhere',
      failed: pending ? (session.browserBackup ? 'File save failed · browser backup' : 'File save failed · no browser backup') : 'File unavailable',
      saved: session.base.revision > 0 ? 'Saved to file' : 'File saving ready'};
    label.textContent = labels[status] ?? 'File saving ready';
    label.dataset.state = status;
    label.title = [session.base.storagePath ?? 'Local correction file', status === 'failed' ? session.error : ''].filter(Boolean).join(' · ');
    $('correction-retry').hidden = status !== 'failed';
    $('correction-conflict').hidden = status !== 'conflict';
  }
  function correctionChanged(session) {
    if (state.correction !== session || state.doc?.id !== session.id) return;
    const current = {edits: state.edits, excludedRows: state.excludedRows};
    if (correctionDiff(current, session.desired).length) {
      const key = state.selection?.key, draft = validKey(key) && $('formula').value !== valueAt(key) ? $('formula').value : null;
      const next = correctionSnapshot(session.desired);
      state.edits = next.edits;
      state.excludedRows = next.excludedRows;
      saveHistory();
      refreshEdits();
      if (draft !== null && state.selection?.key === key) $('formula').value = draft;
    }
    renderCorrectionStatus();
  }
  function saveHistory() {
    if (!state.doc) return;
    const history = {snapshot: correctionSnapshot(state), undo: state.undo.slice(-50)};
    if (state.correction) state.correction.browserHistory = history;
    try {
      localStorage.setItem(historyKey(state.doc.id), JSON.stringify(history));
    } catch {}
  }
  function restoreHistory(session) {
    const history = session.browserHistory, legacy = session.legacyHistory;
    const saved = history && !correctionDiff(documentSnapshot(state.doc, history.snapshot), session.desired).length ? history :
      ((session.importedLegacy || session.legacy) && legacy && !correctionDiff(legacy.snapshot, session.desired).length ? legacy : null);
    state.undo = Array.isArray(saved?.undo) ? saved.undo.slice(-50).filter(item => item?.before && item?.after)
      .map(item => ({before: cleanEdits(item.before), after: cleanEdits(item.after),
        beforeExcluded: cleanRows(item.beforeExcluded), afterExcluded: cleanRows(item.afterExcluded)})) : [];
  }

  async function request(url, options = {}) {
    const response = await fetch(url, options);
    if (!response.ok) {
      let message = `Request failed (${response.status}).`;
      try { message = (await response.json()).error ?? message; } catch {}
      throw Error(message);
    }
    return response;
  }
  const getJson = async url => (await request(url)).json();
  function accuracyId(item, version) {
    return documentReady(item) ? (version === 'previous' ? item.baseline_id : item.id) : null;
  }
  function resetAccuracy() {
    accuracy.generation++;
    accuracy.version = null;
    accuracy.entries.clear();
    accuracy.navigating = true;
    renderAccuracy();
  }
  function activeAccuracy() {
    if (!state.doc || accuracy.version !== state.version) return;
    const item = state.catalog.find(entry => entry.id === state.currentId);
    if (!item || accuracyId(item, state.version) !== state.doc.id) return;
    const summary = summarizeAccuracy(state.doc, {edits: state.edits, excludedRows: state.excludedRows});
    accuracy.entries.set(item.id, {status: 'ready', summary});
  }
  async function loadAccuracyEntry(item, id, entry, generation) {
    try {
      const data = await getJson('/api/accuracy?' + query(id));
      if (data.id !== id) throw Error('Accuracy data belongs to a different result.');
      const summary = summarizeAccuracy(data);
      if (generation !== accuracy.generation || accuracy.entries.get(item.id) !== entry) return;
      accuracy.entries.set(item.id, {status: 'ready', summary});
    } catch (error) {
      if (generation !== accuracy.generation || accuracy.entries.get(item.id) !== entry) return;
      accuracy.entries.set(item.id, {status: 'error', message: error.message});
    }
    renderAccuracy();
  }
  function activateAccuracy() {
    accuracy.navigating = false;
    if (!state.doc) { renderAccuracy(); return; }
    if (accuracy.version === state.version) {
      activeAccuracy();
      renderAccuracy();
      return;
    }
    const generation = ++accuracy.generation;
    accuracy.version = state.version;
    accuracy.entries.clear();
    const jobs = [], seen = new Set();
    for (const item of state.catalog) {
      const id = accuracyId(item, state.version);
      if (!id || seen.has(id)) {
        accuracy.entries.set(item.id, {status: 'unavailable',
          message: seen.has(id) ? 'Shared result already counted' : state.version === 'previous' ? 'Previous result unavailable' : 'Result unavailable'});
        continue;
      }
      seen.add(id);
      const entry = {status: 'loading'};
      accuracy.entries.set(item.id, entry);
      if (id !== state.doc.id) jobs.push([item, id, entry]);
    }
    activeAccuracy();
    renderAccuracy();
    let next = 0;
    const worker = async () => {
      while (generation === accuracy.generation && next < jobs.length) {
        const [item, id, entry] = jobs[next++];
        await loadAccuracyEntry(item, id, entry, generation);
      }
    };
    for (let i = 0; i < Math.min(3, jobs.length); i++) worker();
  }
  function allAccuracy() {
    const total = accuracyBucket();
    let files = 0, scored = 0, loading = false, errors = 0, unavailable = 0, changes = false;
    for (const item of state.catalog) {
      const entry = accuracy.entries.get(item.id);
      files++;
      if (!entry || entry.status === 'loading') { loading = true; continue; }
      if (entry.status === 'error') { errors++; continue; }
      if (entry.status !== 'ready') { unavailable++; continue; }
      addAccuracyBucket(total, entry.summary.total);
      if (accuracyScore(entry.summary.total.reviewed).checked) scored++;
      changes ||= entry.summary.hasChanges;
    }
    return {total, files, scored, loading, errors, unavailable, changes};
  }
  function accuracyNumber(counts, formatting) {
    const score = accuracyScore(counts, formatting);
    return '<span class="accuracy-number' + (score.checked ? '' : ' is-empty') + '"><strong>' +
      escapeHtml(formatAccuracy(score)) + '</strong><small>' +
      (score.checked ? score.correct.toLocaleString() + ' / ' + score.checked.toLocaleString() : 'No verified cells') + '</small></span>';
  }
  function accuracyNotes(bucket) {
    const notes = [];
    if (bucket.missingRecords) notes.push(bucket.missingRecords.toLocaleString() + ' missing ' + (bucket.missingRecords === 1 ? 'record' : 'records'));
    if (bucket.extraRecords) notes.push(bucket.extraRecords.toLocaleString() + ' extra ' + (bucket.extraRecords === 1 ? 'record' : 'records'));
    return notes.join(' · ');
  }
  function accuracyColumns(bucket, formatting, originals, scan = false) {
    return accuracyNumber(scan ? bucket.scanReviewed : bucket.reviewed, formatting) +
      (originals ? '<span class="accuracy-original">' + accuracyNumber(scan ? bucket.scanOriginal : bucket.original, formatting) + '</span>' : '');
  }
  function usesScanAccuracy(bucket) {
    return !!bucket && !accuracyScore(bucket.original).checked && !!accuracyScore(bucket.scanOriginal).checked;
  }
  function renderAccuracy() {
    const formatting = $('include-formatting').checked;
    const all = allAccuracy(), entry = accuracy.entries.get(state.currentId);
    const page = entry?.status === 'ready' ? entry.summary.pages[state.page] : null;
    const scan = usesScanAccuracy(page);
    const pageScore = page ? accuracyScore(scan ? page.scanReviewed : page.reviewed, formatting) : null;
    const complete = !accuracy.navigating && !!accuracy.version && !all.loading && !all.errors;
    $('accuracy-page-label').textContent = state.doc ? 'Page ' + (state.page + 1) + (scan ? ' · Scan' : '') : 'Page';
    $('accuracy-page-value').textContent = accuracy.navigating ? '…' : formatAccuracy(pageScore);
    $('accuracy-all-value').textContent = accuracy.navigating || all.loading ? '…' :
      complete ? formatAccuracy(accuracyScore(all.total.reviewed, formatting)) : '—';
    const scope = 'All files';
    $('accuracy-all-label').textContent = complete && all.scored < all.files ? scope + ' · ' + all.scored + '/' + all.files : scope;
    $('accuracy-open').title = complete ? 'Accuracy across ' + all.scored + ' of ' + all.files + ' files with verified cells' :
      'Open accuracy details and coverage';
    if (!$('accuracy-dialog').open) return;
    $('accuracy-version').textContent = (accuracy.version === 'previous' ? 'Previous' : 'Latest') + ' results · ' +
      (formatting ? 'Formatting differences count as errors.' : 'Formatting-only differences count as correct.');
    const status = accuracy.navigating ? 'Opening result…' : all.errors ?
      'Could not load ' + all.errors + ' file' + (all.errors === 1 ? '' : 's') + '. Total is unavailable.' :
      all.loading ? 'Loading file accuracy…' :
      all.scored + ' / ' + all.files + ' files have verified cells · ' +
        accuracyScore(all.total.reviewed).checked.toLocaleString() + ' verified cells';
    $('accuracy-status').textContent = status;
    $('accuracy-retry').hidden = !all.errors;
    const originals = all.changes;
    const headings = '<div class="accuracy-column-head"><span>Result</span><span>' + (originals ? 'Reviewed' : 'Accuracy') + '</span>' +
      (originals ? '<span>Original</span>' : '') + '</div>';
    const total = complete ? '<section class="accuracy-total"><div class="accuracy-total-head"><span>' + scope + '</span>' +
      accuracyColumns(all.total, formatting, originals) + '</div></section>' : '';
    const files = state.catalog.map(item => {
      const current = accuracy.entries.get(item.id);
      const name = escapeHtml(item.name ?? item.id);
      if (current?.status !== 'ready') {
        const message = current?.status === 'error' ? 'Could not load accuracy' : current?.status === 'unavailable' ?
          current.message : 'Loading…';
        return '<section class="accuracy-file"><div class="accuracy-file-head"><span>' + name +
          '<small>' + escapeHtml(message) + '</small></span>' + accuracyNumber(emptyAccuracy(), formatting) +
          (originals ? accuracyNumber(emptyAccuracy(), formatting) : '') + '</div></section>';
      }
      const summary = current.summary, notes = accuracyNotes(summary.total);
      const header = '<div class="accuracy-file-head"><span>' + name +
        '<small>' + summary.pages.length + (summary.pages.length === 1 ? ' page' : ' pages') + (notes ? ' · ' + escapeHtml(notes) : '') + '</small></span>' +
        accuracyColumns(summary.total, formatting, originals) + '</div>';
      const pages = summary.pages.map((bucket, index) => {
        const selected = item.id === state.currentId && index === state.page;
        const note = accuracyNotes(bucket);
        const scan = usesScanAccuracy(bucket);
        return '<button type="button" class="accuracy-page" data-accuracy-document="' + escapeHtml(item.id) +
          '" data-accuracy-page="' + index + '"' + (selected ? ' aria-current="page"' : '') +
          '><span>Page ' + (index + 1) + (scan ? '<small>Scan reference' + (note ? ' · ' + escapeHtml(note) : '') + '</small>' :
            note ? '<small>' + escapeHtml(note) + '</small>' : '') + '</span>' +
          accuracyColumns(bucket, formatting, originals, scan) + '</button>';
      }).join('');
      const unassigned = summary.unassigned;
      const unassignedRow = accuracyScore(unassigned.original).checked || unassigned.missingRecords || unassigned.extraRecords ?
        '<div class="accuracy-page"><span>Unassigned page<small>' + escapeHtml(accuracyNotes(unassigned)) +
        '</small></span>' + accuracyColumns(unassigned, formatting, originals) + '</div>' : '';
      return '<section class="accuracy-file">' + header + pages + unassignedRow + '</section>';
    }).join('');
    const body = $('accuracy-breakdown');
    body.classList.toggle('accuracy-single', !originals);
    body.innerHTML = headings + total + files +
      '<p class="accuracy-explanation">Cells without a reference are unscored. A blank matches a blank reference and counts as missing when a value was expected. Pages without verified Excel cells may show Scan accuracy from verified scan readings. File and all-files totals use Excel cells only.' +
      (originals ? ' Original uses the unedited workbook, including excluded rows.' : '') +
      ' Unassigned cells count in the file and all-files totals.</p>';
  }
  async function difficultRequest(id = null, body = null) {
    const controller = new AbortController(), timer = setTimeout(() => controller.abort(), 10000);
    try {
      const response = await fetch('/api/difficult-cases' + (id ? '?' + query(id) : ''), {
        method: body ? 'POST' : 'GET', cache: 'no-store', signal: controller.signal,
        ...(body ? {headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)} : {})
      });
      const data = await response.json();
      if (!response.ok) {
        const error = Error(data.error ?? 'Difficult-case file unavailable.');
        error.status = response.status;
        throw error;
      }
      return data;
    } catch (error) {
      if (error.name === 'AbortError') throw Error('The request timed out. Refresh the marks to check the file.');
      throw error;
    } finally { clearTimeout(timer); }
  }
  function activateDifficult(doc) {
    let session = difficultSessions.get(doc.id);
    if (!session) {
      session = new DifficultCaseSession(doc.id, {read: () => difficultRequest(doc.id),
        write: body => difficultRequest(doc.id, body), notify: difficultChanged});
      difficultSessions.set(doc.id, session);
    }
    state.difficult = session;
    state.difficultWaiting = true;
    renderDifficultControls();
    const pending = [...difficultSessions.values()].map(item => item.pending).filter(Boolean);
    state.difficultActivation = Promise.allSettled(pending).then(() => {
      if (state.difficult !== session || state.doc?.id !== doc.id) return;
      state.difficultWaiting = false;
      return session.refresh();
    });
  }
  function difficultChanged(session) {
    if (state.difficult !== session || state.doc?.id !== session.id) return;
    renderDifficultControls();
    refreshDifficultArt();
    renderInspector();
    if ($('difficult-dialog').open && $('difficult-scope').value === 'current') renderDifficultList();
  }
  function renderDifficultControls() {
    const session = state.difficult;
    $('difficult-count').textContent = session?.revision === null && session?.status === 'failed' ? '!' :
      (session?.cases.length ?? 0).toLocaleString();
    $('difficult-list-open').title = 'Browse saved difficult cases across documents';
    const target = difficultTarget(state.doc, state.selection, state.page);
    const found = matchingDifficultCase(session?.cases, target);
    const button = $('mark-difficult');
    button.disabled = !target || !session || state.difficultWaiting || !!session.pending || session.revision === null;
    button.innerHTML = icon('flag') + (found ? ' Unmark difficult' : ' Mark difficult');
    button.setAttribute('aria-pressed', String(!!found));
    button.title = target ? 'Bookmark this source region for future review' : 'Select a source region to bookmark it';
  }
  function difficultInspector(selection = state.selection) {
    const target = difficultTarget(state.doc, selection, state.page);
    if (!target) return '';
    const session = state.difficult, found = matchingDifficultCase(session?.cases, target);
    const busy = !session || state.difficultWaiting || !!session.pending || session.revision === null;
    let html = '<div class="section difficult-section"><div class="section-title">Difficult case</div>';
    if (found) {
      const key = session.id + ':' + found.id, note = state.difficultDrafts.get(key) ?? found.note ?? '';
      html += '<p class="difficult-saved"><span aria-hidden="true">⚑</span> Marked for future review</p>' +
        '<label class="difficult-note">Note (optional)<textarea maxlength="500" data-difficult-note="' +
        escapeHtml(found.id) + '" placeholder="Why is this difficult?"' + (busy ? ' disabled' : '') + '>' + escapeHtml(note) + '</textarea></label>' +
        '<div class="difficult-actions"><button class="small-button" data-difficult-action="note" data-mark-id="' +
        escapeHtml(found.id) + '"' + (busy || note === (found.note ?? '') ? ' disabled' : '') + '>Save note</button>' +
        '<button class="small-button" data-difficult-action="unmark" data-mark-id="' + escapeHtml(found.id) + '"' +
        (busy ? ' disabled' : '') + '>Unmark</button></div>';
    } else {
      html += '<p class="muted">Save this source region for future tests and reviews.</p>' +
        '<button class="small-button mark-difficult" data-difficult-action="mark"' + (busy ? ' disabled' : '') +
        '>' + icon('flag') + ' Mark difficult</button>';
    }
    if (state.difficultWaiting || session?.status === 'loading' || session?.status === 'saving') {
      html += '<p class="difficult-status" role="status">' + (session?.status === 'saving' ? 'Saving…' : 'Loading marks…') + '</p>';
    } else if (session?.status === 'failed' || session?.status === 'conflict') {
      html += '<p class="warning" role="status">' + escapeHtml(session.message) + '</p>' +
        '<button class="small-button" data-difficult-action="refresh">Refresh marks</button>';
    }
    return html + '</div>';
  }
  async function difficultAction(action, id = null) {
    const session = state.difficult;
    if (!session) return;
    if (action === 'refresh') {
      await session.refresh();
      return;
    }
    if (state.difficultWaiting || session.pending || session.revision === null) return;
    const selected = difficultTarget(state.doc, state.selection, state.page);
    const found = matchingDifficultCase(session.cases, selected);
    if (action === 'mark' && !selected || action !== 'mark' && (!found || found.id !== id)) return;
    const draftKey = session.id + ':' + id;
    const payload = action === 'mark' ? {action, target: selected.target} :
      action === 'note' ? {action, id, note: (state.difficultDrafts.get(draftKey) ?? found.note ?? '').slice(0, 500)} : {action, id};
    const saved = await session.change(payload);
    if (saved && action === 'mark') notice('Difficult case saved. Use the Inspector to add a note.', false, true);
    if (saved && action === 'unmark') notice('Difficult case removed.', false, true);
    if (!saved) notice(session.message || 'The difficult-case change could not be saved. Refresh the marks and retry.', true);
    if (saved && action !== 'mark') {
      state.difficultDrafts.delete(draftKey);
      if (state.difficult === session) renderInspector();
    }
  }
  async function loadDifficultList() {
    const list = {status: 'loading', cases: [], message: '', limit: 100, jumping: false};
    state.difficultList = list;
    renderDifficultList();
    try {
      const data = await difficultRequest();
      if (!Array.isArray(data.cases)) throw Error('Invalid difficult-case list.');
      list.cases = data.cases;
      list.status = 'ready';
    } catch (error) {
      list.status = 'failed';
      list.message = error.message;
    }
    if (state.difficultList === list) renderDifficultList();
  }
  function listDifficultCases() {
    return $('difficult-scope').value === 'current' ? state.difficult?.cases ?? [] : state.difficultList?.cases ?? [];
  }
  function renderDifficultList() {
    const list = state.difficultList, current = $('difficult-scope').value === 'current';
    const session = state.difficult, status = current ? (state.difficultWaiting ? 'loading' : session?.status ?? 'loading') : list?.status ?? 'loading';
    const message = current ? session?.message : list?.message;
    const term = $('difficult-search').value.trim().toLocaleLowerCase();
    const all = listDifficultCases();
    const location = item => difficultLocation(item, current || item.documentId === state.doc?.id ? state.doc : null);
    const filtered = all.filter(item => location(item).search.includes(term));
    const limit = list?.limit ?? 100;
    $('difficult-results').innerHTML = filtered.length ? filtered.slice(0, limit).map(item => {
      const place = location(item);
      const label = [item.documentName ?? state.doc?.name ?? 'Document', place.place].filter(Boolean).join(' · ');
      const unresolved = item.mapping === 'unresolved';
      return '<div class="difficult-list-item"><div><strong>' + escapeHtml(label) + '</strong>' +
        '<p>' + escapeHtml(place.detail) + '</p><p>' + escapeHtml(item.note || 'No note') + '</p>' +
        (unresolved ? '<small>Source could not be matched in this result.</small>' : '') +
        '</div><div class="difficult-actions"><button class="small-button" data-difficult-open="' + escapeHtml(item.id) + '"' +
        (unresolved || list?.jumping ? ' disabled' : '') + '>View source</button>' +
        (current && unresolved ? '<button class="small-button" data-difficult-remove="' + escapeHtml(item.id) + '"' +
          (session?.pending || session?.revision === null ? ' disabled' : '') + '>Unmark</button>' : '') + '</div></div>';
    }).join('') : '<p class="comparison-empty">' + (status === 'loading' ? 'Loading saved marks…' :
      term ? 'No cases match this search.' : 'No difficult cases saved here yet.') + '</p>';
    $('difficult-list-status').textContent = status === 'failed' || status === 'conflict' ? message || 'Could not load saved marks.' :
      list?.jumping ? 'Opening source…' : status === 'loading' ? 'Loading saved marks…' :
        filtered.length.toLocaleString() + ' of ' + all.length.toLocaleString() + ' saved cases';
    $('difficult-list-retry').hidden = !['failed', 'conflict'].includes(status);
    $('difficult-list-more').hidden = filtered.length <= limit;
  }
  function openDifficultList() {
    $('difficult-scope').value = 'current';
    $('difficult-search').value = '';
    state.difficultList = {status: 'idle', cases: [], message: '', limit: 100, jumping: false};
    $('difficult-dialog').showModal();
    renderDifficultList();
    if (state.difficult && !state.difficultWaiting) state.difficult.refresh();
  }
  function jumpToDifficult(item) {
    if (item.mapping === 'unresolved' || !Number.isInteger(item.page) || !state.doc?.pages?.[item.page] || !validBox(item.box)) return false;
    if (item.kind === 'cell') {
      const cell = cellFor(item.cell);
      if (!cell || cell.page !== item.page || cell.sharedHeader) return false;
      chooseCell(item.cell);
    } else if (item.kind === 'word') {
      const word = state.doc.pages[item.page].words?.[item.word];
      if (!word || !sameDifficultBox(word.box, item.box)) return false;
      if (state.page !== item.page) setPage(item.page);
      chooseCell(word.cell ?? null, item.word);
    } else if (item.kind === 'region') {
      commitPending();
      state.selection = {key: null, cell: null, word: null, inspectBox: item.box};
      if (state.page !== item.page) setPage(item.page, false);
      else updateSelection();
    } else return false;
    setInspector(true);
    revealReviewPane('source');
    return true;
  }
  async function openDifficultSource(id) {
    const item = listDifficultCases().find(entry => entry.id === id), list = state.difficultList;
    if (!item || !list || list.jumping) return;
    list.jumping = true;
    renderDifficultList();
    let errorMessage = '';
    try {
      const documentId = difficultNavigationDocument(item, state.doc?.id, state.difficult?.cases);
      if (documentId !== state.doc?.id) {
        const entry = state.catalog.find(doc => doc.id === documentId || doc.baseline_id === documentId);
        if (!entry || !documentReady(entry)) throw Error('This document is not available in the reviewer.');
        const version = entry.id === documentId ? 'latest' : 'previous';
        if (!await loadDocument(entry.id, version)) throw Error('Could not open this document.');
        await state.difficultActivation;
      }
      const resolved = state.difficult?.cases.find(entry => entry.id === id);
      if (!resolved || !jumpToDifficult(resolved)) throw Error('This source region could not be matched in the selected result.');
      $('difficult-dialog').close();
    } catch (error) {
      errorMessage = error.message;
    } finally {
      list.jumping = false;
      if ($('difficult-dialog').open) {
        renderDifficultList();
        if (errorMessage) $('difficult-list-status').textContent = errorMessage;
      }
    }
  }
  async function removeListedDifficult(id) {
    const session = state.difficult;
    if (!session?.cases.some(item => item.id === id && item.mapping === 'unresolved')) return;
    await session.change({action: 'unmark', id});
  }
  function notice(message, error = false, temporary = false) {
    clearTimeout(state.noticeTimer);
    $('notice').textContent = message;
    $('notice').classList.toggle('error', error);
    $('notice').hidden = !message;
    if (message && temporary) state.noticeTimer = setTimeout(() => { $('notice').hidden = true; }, 4500);
  }
  function cleanEdits(values) {
    return Object.fromEntries(Object.entries(values).filter(([key, value]) => validKey(key) && typeof value === 'string'));
  }
  function cleanRows(rows) {
    return Array.isArray(rows) ? [...new Set(rows.filter(row => Number.isInteger(row) && row >= 0 && row < (state.doc?.rows?.length ?? 0)))].sort((a, b) => a - b) : [];
  }
  function commitEdits(next, excludedRows = state.excludedRows) {
    const before = {...state.edits};
    const beforeExcluded = [...state.excludedRows], afterExcluded = cleanRows(excludedRows);
    if (JSON.stringify(before) === JSON.stringify(next) && JSON.stringify(beforeExcluded) === JSON.stringify(afterExcluded)) return;
    state.undo.push({before, after: {...next}, beforeExcluded, afterExcluded});
    state.undo = state.undo.slice(-50);
    state.edits = next;
    state.excludedRows = afterExcluded;
    saveHistory();
    state.correction?.update({edits: state.edits, excludedRows: state.excludedRows});
    refreshEdits();
  }
  function applyEdit() {
    const key = state.selection?.key;
    if (!validKey(key) || $('formula').disabled) return;
    const value = $('formula').value;
    const next = {...state.edits};
    if (value === originalValue(key)) delete next[key];
    else next[key] = value;
    commitEdits(next);
    $('formula').value = valueAt(key);
  }
  function undoEdit() {
    const operation = state.undo.at(-1);
    if (!operation) return;
    const inverse = mergeCorrections({edits: operation.after, excludedRows: operation.afterExcluded ?? []},
      {edits: operation.before, excludedRows: operation.beforeExcluded ?? []}, {edits: state.edits, excludedRows: state.excludedRows});
    if (inverse.conflicts.length) {
      notice('This change was updated elsewhere. Review the current value before editing it again.', true);
      return;
    }
    state.undo.pop();
    state.edits = inverse.state.edits;
    state.excludedRows = inverse.state.excludedRows;
    saveHistory();
    state.correction?.update({edits: state.edits, excludedRows: state.excludedRows});
    refreshEdits();
  }
  function refreshEdits() {
    activeAccuracy();
    const sheet = $('sheet-scroll'), left = sheet.scrollLeft, top = sheet.scrollTop;
    renderTruthControls();
    renderAccuracy();
    renderSheet();
    sheet.scrollLeft = left;
    sheet.scrollTop = top;
    renderTable();
    renderMarks();
    refreshTruthArt();
    renderSelection();
    renderInspector();
    updateEditControls();
    ensureSelectionVisible();
    if (state.selection?.key) scrollToCell(state.selection.key);
  }
  function updateEditControls() {
    const count = Object.keys(state.edits).length;
    const excluded = state.excludedRows.length;
    const labels = [];
    if (count) labels.push(count + ' edited ' + (count === 1 ? 'cell' : 'cells'));
    if (excluded) labels.push(excluded + ' excluded ' + (excluded === 1 ? 'row' : 'rows'));
    $('edit-count').textContent = labels.length ? labels.join(' · ') : 'No changes';
    $('undo').disabled = !state.undo.length;
    $('clear').disabled = !count && !excluded;
    const row = state.selection?.key ? Number(state.selection.key.split(':')[0]) : null;
    $('exclude-row').disabled = row === null;
    $('exclude-row').textContent = row !== null && state.excludedRows.includes(row) ? 'Restore row' : 'Exclude row';
  }
  function toggleRow() {
    const key = state.selection?.key;
    if (!validKey(key)) return;
    commitPending();
    const row = Number(key.split(':')[0]);
    const excluded = state.excludedRows.includes(row) ? state.excludedRows.filter(r => r !== row) : [...state.excludedRows, row];
    commitEdits({...state.edits}, excluded);
  }
  async function loadCatalog() {
    state.catalog = await getJson('/api/catalog');
    resetAccuracy();
    renderCatalog();
  }
  function renderCatalog() {
    const option = item => `<option value="${escapeHtml(item.id)}"${documentReady(item) ? '' : ' disabled'}>${escapeHtml(item.name)}${item.difficult ? ' · historical challenge' : ''}${documentReady(item) ? '' : ' · unavailable'}</option>`;
    const examples = state.catalog.filter(isExample);
    const uploads = state.catalog.filter(item => !isExample(item));
    $('document').innerHTML = uploads.length && examples.length
      ? '<optgroup label="Examples">' + examples.map(option).join('') + '</optgroup><optgroup label="Uploaded PDFs">' + uploads.map(option).join('') + '</optgroup>'
      : state.catalog.map(option).join('');
    if (state.currentId) $('document').value = state.currentId;
  }
  function renderProcessing(doc, version) {
    const processing = doc.processing ?? {};
    const parts = [];
    if (processing.w8) parts.push('<span title="' + escapeHtml(processing.w8) + '"><strong>W8</strong> ' + escapeHtml(processing.w8) + '</span>');
    if (processing.w10) parts.push('<span title="' + escapeHtml(processing.w10) + '"><strong>W10</strong> ' + escapeHtml(processing.w10) + '</span>');
    if (processing.header_model && processing.header_requests) {
      const successful = processing.header_successes ?? 0, requests = processing.header_requests ?? 0;
      const warning = processing.header_status !== 'complete' || successful !== requests || !requests;
      const count = requests ? ` · ${successful}/${requests} pages` : '';
      const cached = processing.header_cache_hits ? ` · ${processing.header_cache_hits} cached` : '';
      parts.push('<span class="' + (warning ? 'model-warning' : '') + '"><strong>Header</strong> ' +
        escapeHtml(processing.header_model + count + cached + (warning ? ' · incomplete' : '')) + '</span>');
      if (Number.isInteger(processing.header_candidates)) parts.push('<span><strong>Header sources</strong> ' +
        escapeHtml(`${processing.header_accepted} accepted · ${processing.header_withheld} withheld`) + '</span>');
    } else if (processing.header_model || version === 'previous') {
      parts.push('<span><strong>Header model</strong> ' + escapeHtml(processing.header_model ?? 'Not recorded') + '</span>');
    }
    const versionLabel = (version === 'previous' ? 'Previous result' : 'Latest result') +
      (doc.pipeline_version && doc.pipeline_version !== 'historical' ? ' · ' + doc.pipeline_version : '');
    if (!parts.length && doc.pipeline_version) parts.push('<span>' + escapeHtml(doc.pipeline_version) + '</span>');
    $('processing-summary').innerHTML = '<strong>' + escapeHtml(versionLabel) + '</strong>' + parts.join('');
    $('processing-summary').hidden = !parts.length;
  }
  async function loadDocument(id, version = 'latest') {
    const item = state.catalog.find(entry => entry.id === id);
    if (!documentReady(item)) return false;
    const documentId = version === 'previous' ? item?.baseline_id : id;
    if (!documentId) return false;
    const token = ++state.loading;
    accuracy.navigating = true;
    renderAccuracy();
    $('download').disabled = true;
    $('compare').disabled = true;
    notice('');
    try {
      if (state.doc) {
        commitPending();
        saveReviewProgress();
        if ([...state.difficultDrafts.keys()].some(key => key.startsWith(state.doc.id + ':'))) await flushDifficult(state.difficult);
        if (state.review?.base && !await state.review.flush()) throw Error(state.review.message || 'Save the current review before switching documents.');
      }
      const doc = await getJson('/api/document?' + query(documentId));
      if (token !== state.loading) return false;
      const [session, review] = await Promise.all([correctionSession(doc), reviewSession(doc)]);
      if (token !== state.loading) return false;
      state.restoring = true;
      state.review = null;
      state.difficult = null;
      state.difficultWaiting = true;
      state.doc = doc;
      state.correction = session;
      state.review = review;
      state.tagFingerprint = '';
      setAreaSelecting(false);
      state.currentId = id;
      state.version = version;
      state.page = 0;
      state.zoom = 1;
      state.fitMode = 'width';
      state.selection = null;
      state.focus = null;
      state.activePane = 'source';
      state.cellsByPage = Array.from({length: doc.pages.length}, () => []);
      for (const [cellId, cell] of Object.entries(doc.cells ?? {})) {
        if (state.cellsByPage[cell.page]) state.cellsByPage[cell.page].push([cellId, cell]);
      }
      const snapshot = correctionSnapshot(session.desired);
      state.edits = snapshot.edits;
      state.excludedRows = snapshot.excludedRows;
      restoreHistory(session);
      renderCorrectionStatus();
      state.errorVisited.clear();
      state.uncertainVisited.clear();
      renderReviewStatus();
      renderTagControls();
      syncOverlayControls();
      renderTruthControls();
      activateAccuracy();
      $('document').value = id;
      $('version').value = version;
      $('version').disabled = !item?.baseline_id;
      $('version').querySelector('[value="previous"]').disabled = !item?.baseline_id;
      $('compare').disabled = !item?.baseline_id;
      renderProcessing(doc, version);
      $('document-meta').textContent = `${doc.pages.length} ${doc.pages.length === 1 ? 'page' : 'pages'}${item?.difficult ? ' · Historical merged sections' : ''}`;
      $('document-kind').textContent = isExample(item) ? 'Example' : 'Uploaded PDF';
      $('document-kind').dataset.kind = isExample(item) ? 'example' : 'pdf';
      $('document-kind').hidden = false;
      $('open-pdf').href = '/api/pdf?' + query(doc.id);
      $('page').innerHTML = doc.pages.map((_, index) => `<option value="${index}">Page ${index + 1}</option>`).join('');
      const stages = [...new Set(Object.values(doc.cells ?? {}).flatMap(cell => (cell.stages ?? []).map(stage => stage.name)).filter(Boolean))];
      $('reading').innerHTML = '<option value="current">Current reading</option><option value="original">Selected OCR (original)</option>' +
        stages.map(name => `<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`).join('');
      $('visual-views').classList.remove('focus-source', 'focus-table');
      updateFocusButtons();
      renderPageControls();
      renderSheet();
      $('sheet-scroll').scrollLeft = 0;
      $('sheet-scroll').scrollTop = 0;
      renderViews();
      startAtTable();
      restoreReview(review);
      state.restoring = false;
      renderSelection();
      renderInspector();
      updateEditControls();
      activateDifficult(doc);
      $('download').disabled = false;
      if (doc.processing?.message && ['partial', 'skipped'].includes(doc.processing.status)) notice(doc.processing.message);
      else if (doc.notice) notice(doc.notice);
      await rememberOpened(doc.id);
      return token === state.loading;
    } catch (error) {
      state.restoring = false;
      if (token !== state.loading) return false;
      activateAccuracy();
      notice(error.message, true);
      if (state.doc) {
        $('document').value = state.currentId;
        $('version').value = state.version;
        $('compare').disabled = !state.catalog.find(entry => entry.id === state.currentId)?.baseline_id;
        $('download').disabled = false;
      }
      return false;
    }
  }
  function renderPageControls() {
    $('page').value = String(state.page);
    $('w8-review-legend').hidden = !(state.cellsByPage[state.page] ?? []).some(([, cell]) => w8ReviewFor(cell));
    $('prev-page').disabled = state.page <= 0;
    $('next-page').disabled = state.page >= (state.doc?.pages?.length ?? 1) - 1;
    $('zoom-value').textContent = Math.round(state.zoom * 100) + '%';
    $('zoom-out').disabled = state.zoom <= 1;
    $('zoom-in').disabled = state.zoom >= 8;
    $('focus-selection').disabled = !selectionBox();
  }
  function pageData() {
    return state.doc?.pages?.[state.page];
  }
  function boxAttrs(box) {
    return `x="${box[0]}" y="${box[1]}" width="${box[2] - box[0]}" height="${box[3] - box[1]}"`;
  }
  function boxRect(box, className, attrs = '', title = '') {
    if (!validBox(box)) return '';
    return `<rect ${boxAttrs(box)} class="${className}" ${attrs}>${title ? `<title>${escapeHtml(title)}</title>` : ''}</rect>`;
  }
  function cellTitle(cell, reading, review = null) {
    return [shownValue(reading.text), reading.relatedEdit ? 'Related output edited' : reading.edited ? 'Edited output' : scoreLabel(reading.confidence),
      reviewTitle(review)].filter(Boolean).join(' · ');
  }
  function rootDescription(propagation) {
    if (!propagation || propagation.kind !== 'arrow') return '';
    if (validKey(propagation.rootKey)) return address(propagation.rootKey);
    const root = cellFor(propagation.rootId);
    if (!root) return 'an unavailable source';
    return ['page ' + (root.page + 1), Number.isInteger(root.row) ? 'table row ' + (root.row + 1) : '',
      Number.isInteger(root.col) ? 'column ' + columnName(root.col) : ''].filter(Boolean).join(', ');
  }
  function arrowTitle(propagation) {
    return propagation?.kind === 'arrow' ? 'Copied by arrow from ' + rootDescription(propagation) : '';
  }
  function arrowMark(box) {
    const width = box[2] - box[0], height = box[3] - box[1], size = Math.min(height * .65, width * .3);
    return '<g class="arrow-mark" pointer-events="none"><rect x="' + (box[2] - size) + '" y="' + box[1] +
      '" width="' + size + '" height="' + size + '"/><text x="' + (box[2] - size / 2) + '" y="' +
      (box[1] + size / 2) + '" font-size="' + (size * .85) + '" text-anchor="middle" dominant-baseline="central">↳</text></g>';
  }
  function w8Mark(box, id) {
    const size = Math.min((box[3] - box[1]) * .48, (box[2] - box[0]) * .22);
    return '<g class="w8-review-mark" data-w8-review-cell="' + escapeHtml(id) + '" pointer-events="none" aria-hidden="true"><rect x="' + (box[2] - size) + '" y="' + box[1] +
      '" width="' + size + '" height="' + size + '"/><text x="' + (box[2] - size / 2) + '" y="' + (box[1] + size / 2) +
      '" font-size="' + (size * .8) + '" text-anchor="middle" dominant-baseline="central">!</text></g>';
  }
  function truthRegion(id, cell) {
    const status = cellStatus(id);
    return boxRect(cell.box, 'truth-region truth-' + status, `data-truth-cell="${escapeHtml(id)}"`, statusLabel(status));
  }
  function missingRecordRegions() {
    const seen = new Set();
    return (state.doc?.groundTruthMissing ?? []).filter(record => {
      if (record.page !== state.page || !validBox(record.box)) return false;
      const key = record.box.join(':');
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    }).map(record => boxRect(record.box, 'truth-region truth-missing', '', 'Missing record · reference row ' + record.sourceRow)).join('');
  }
  function refreshTruthArt() {
    for (const kind of ['source', 'table']) {
      const view = $(kind + '-view');
      view.querySelectorAll('[data-truth-cell]').forEach(element => {
        const status = cellStatus(element.dataset.truthCell);
        for (const name of ['correct', 'incorrect', 'missing', 'formatting', 'unverified']) element.classList.toggle('truth-' + name, name === status);
        element.dataset.truthStatus = status;
      });
      view.querySelectorAll('[data-cell]').forEach(element => { element.dataset.truthStatus = cellStatus(element.dataset.cell); });
    }
  }
  function selectedReading(cell, id) {
    const mode = $('reading').value, comparison = scanComparison(state.doc, id, state.edits, state.excludedRows);
    if (mode === 'current' && comparison.edited) return {text: comparison.value, confidence: null, edited: true};
    const edits = state.doc?.sourceTruth?.[id] && !comparison.edited ? {} : state.edits;
    return readingFor(cell, mode, edits, state.selection?.key);
  }
  function boundsForTable(page) {
    const box = unionBox((page.tables ?? []).map(table => table.box));
    if (!box) return null;
    const pad = Math.min(page.width, page.height) * .015;
    return [Math.max(0, box[0] - pad), Math.max(0, box[1] - pad), Math.min(page.width, box[2] + pad), Math.min(page.height, box[3] + pad)];
  }
  function tableText(cell, reading, heading) {
    const b = cell.box;
    if (!validBox(b) || reading.text === null || reading.text === undefined || reading.text === '') return '';
    const text = String(reading.text).replace(/[\r\n]+/g, ' ');
    const width = b[2] - b[0], height = b[3] - b[1];
    const font = Math.max(1, Math.min(height * .43, (width * .89) / Math.max(1, text.length * .54), 32));
    return `<text class="grid-text" x="${(b[0] + b[2]) / 2}" y="${(b[1] + b[3]) / 2}" font-size="${font}" font-weight="${heading ? 700 : 500}" text-anchor="middle" dominant-baseline="central" pointer-events="none">${escapeHtml(text)}</text>`;
  }
  function difficultMarkup(kind) {
    if (!$('show-difficult').checked) return '';
    let html = '';
    for (const item of state.difficult?.cases ?? []) {
      if (item.mapping === 'unresolved' || item.page !== state.page || !validBox(item.box)) continue;
      const word = Number.isInteger(item.word) ? pageData()?.words?.[item.word] : null;
      const cell = cellFor(item.cell ?? word?.cell);
      const box = kind === 'source' ? item.box :
        cell && !cell.sharedHeader && cell.table !== 'page_text' && cell.page === state.page ? cell.box : null;
      if (!validBox(box)) continue;
      const [x1, y1, x2, y2] = box, size = Math.min(16, (x2 - x1) * .3, (y2 - y1) * .48);
      html += boxRect(box, 'difficult-region');
      if (size >= 3) html += `<path class="difficult-corner" d="M${x2 - size} ${y1}H${x2}V${y1 + size}Z"/>`;
    }
    return html;
  }
  function difficultBadge() {
    return '<span class="difficult-flag" role="img" aria-label="Linked to a difficult case" title="Linked to a difficult case">⚑</span>';
  }
  function refreshDifficultArt() {
    for (const kind of ['source', 'table']) {
      const overlay = $(kind + '-view').querySelector('.difficult-overlay');
      if (overlay) overlay.innerHTML = difficultMarkup(kind);
    }
    const keys = $('show-difficult').checked ? difficultOutputKeys(state.doc, state.difficult?.cases) : new Set();
    $('sheet-grid').querySelectorAll('td[data-key]').forEach(cell => {
      const marked = keys.has(cell.dataset.key), badge = cell.querySelector('.difficult-flag');
      if (marked && !badge) cell.querySelector('.cell-marks')?.insertAdjacentHTML('beforeend', difficultBadge());
      if (!marked && badge) badge.remove();
    });
  }
  function artMarkup(kind, page, bounds) {
    const showTables = $('show-tables').checked, showWords = $('show-words').checked, showConfidence = $('show-confidence').checked;
    const showTruth = $('show-truth').checked;
    const cells = state.cellsByPage[state.page] ?? [];
    const words = page.words ?? [];
    let parts = '';
    if (kind === 'source') {
      const url = '/api/page?' + query(state.doc.id) + '&page=' + state.page;
      parts += `<image href="${escapeHtml(url)}" x="0" y="0" width="${page.width}" height="${page.height}" preserveAspectRatio="none"/>`;
      if (showConfidence) parts += words.map(word => boxRect(word.box, 'confidence-box ' + scoreBand(word.confidence))).join('');
      if (showTruth) parts += cells.filter(([id, cell]) => !cell.sharedHeader &&
        (cell.table !== 'page_text' || cell.targets?.length || state.doc.sourceTruth?.[id])).map(([id, cell]) => truthRegion(id, cell)).join('');
      if (showTables) parts += (page.tables ?? []).map(table => boxRect(table.box, 'table-boundary')).join('');
      if (showWords) parts += words.map(word => boxRect(word.box, 'word-box')).join('');
      parts += cells.filter(([, cell]) => !cell.sharedHeader).map(([id, cell]) => boxRect(cell.box, 'hit',
        `data-cell="${escapeHtml(id)}" data-truth-status="${cellStatus(id)}"`,
        [cellTitle(cell, selectedReading(cell, id), activeW8Review(cell, $('reading').value)), arrowTitle(cell.propagation)].filter(Boolean).join(' · '))).join('');
      if (showWords) parts += words.map((word, index) => boxRect(word.box, 'hit', `data-word="${index}"`, `${shownValue(word.text)} · ${scoreLabel(word.confidence)}`)).join('');
    } else {
      const ids = [...new Set((page.tables ?? []).flatMap(table => table.cells ?? []))];
      for (const id of ids) {
        const cell = cellFor(id);
        if (!cell || !validBox(cell.box)) continue;
        const reading = selectedReading(cell, id);
        const review = activeW8Review(cell, $('reading').value);
        const heading = cell.row === 0;
        const band = showTruth ? ' truth-' + cellStatus(id) : showConfidence ? ' ' + scoreBand(reading.confidence) : '';
        parts += boxRect(cell.box, 'grid-cell' + (heading ? ' heading' : '') + (cell.sharedHeader ? ' shared-header' : '') + band,
          showTruth ? `data-truth-cell="${escapeHtml(id)}" data-truth-status="${cellStatus(id)}"` : '');
        parts += tableText(cell, reading, heading);
        if (cell.propagation?.kind === 'arrow') parts += arrowMark(cell.box);
        if (review) parts += w8Mark(cell.box, id);
        if (reading.relatedEdit) {
          const b = cell.box, s = Math.min(b[2] - b[0], b[3] - b[1]) * .22;
          parts += `<path class="related-edit" d="M${b[2] - s} ${b[1]}H${b[2]}V${b[1] + s}Z"/>`;
        }
        const arrow = cell.propagation?.kind === 'arrow' ? ' data-propagation="arrow"' : '';
        parts += boxRect(cell.box, 'hit', `data-cell="${escapeHtml(id)}" data-truth-status="${cellStatus(id)}"` + arrow,
          [cellTitle(cell, reading, review), arrowTitle(cell.propagation)].filter(Boolean).join(' · '));
      }
      if (showTables) parts += (page.tables ?? []).map(table => boxRect(table.box, 'table-boundary')).join('');
      if (showWords) parts += words.map(word => boxRect(word.box, 'word-box')).join('');
    }
    if (showTruth) parts += missingRecordRegions();
    return `<svg class="page-art" data-kind="${kind}" xmlns="http://www.w3.org/2000/svg" viewBox="${bounds[0]} ${bounds[1]} ${bounds[2] - bounds[0]} ${bounds[3] - bounds[1]}" aria-label="${kind === 'source' ? 'Original page' : 'Reconstructed tables'}">${parts}<g class="difficult-overlay" pointer-events="none">${difficultMarkup(kind)}</g><g class="tag-overlay" pointer-events="none">${tagMarkup(kind)}</g><g class="selection-marks" pointer-events="none"></g></svg>`;
  }
  function renderViews(preserve = false) {
    const page = pageData();
    if (!page) return;
    const centers = preserve ? {source: viewCenter('source'), table: viewCenter('table')} : null;
    const sourceBox = [0, 0, page.width, page.height];
    const tableBox = boundsForTable(page);
    state.bounds = {source: sourceBox, table: tableBox};
    $('source-holder').innerHTML = artMarkup('source', page, sourceBox);
    $('table-holder').innerHTML = tableBox ? artMarkup('table', page, tableBox) : '<div class="empty-view">No table was detected on this page.</div>';
    sizeViews();
    renderMarks();
    if (centers) {
      state.syncing = {kind: 'both', until: performance.now() + 100};
      positionView('source', centers.source);
      positionView('table', centers.table);
    }
  }
  function sizeViews() {
    for (const kind of ['source', 'table']) {
      const viewport = $(kind + '-view'), art = viewport.querySelector('.page-art'), box = state.bounds[kind];
      if (!art || !box || !viewport.clientWidth || !viewport.clientHeight) continue;
      const width = box[2] - box[0], height = box[3] - box[1];
      const widthScale = Math.max(1, viewport.clientWidth - 24) / width;
      const fitScale = state.fitMode === 'page' ? Math.min(widthScale, Math.max(1, viewport.clientHeight - 24) / height) : widthScale;
      const scale = fitScale * state.zoom;
      art.style.width = width * scale + 'px';
      art.style.height = height * scale + 'px';
    }
  }
  function selectionBox() {
    const selection = state.selection;
    if (!selection) return null;
    if (validBox(selection.inspectBox)) return selection.inspectBox;
    if (selection.word !== null && selection.word !== undefined) return pageData()?.words?.[selection.word]?.box ?? null;
    const cell = cellFor(selection.cell);
    return cell?.sharedHeader && state.focus !== 'table' ? null : cell?.box ?? null;
  }
  function renderMarks() {
    const selection = state.selection;
    for (const kind of ['source', 'table']) {
      const group = $(kind + '-view').querySelector('.selection-marks');
      if (!group) continue;
      let marks = '';
      if (selection?.cell) {
        const cell = cellFor(selection.cell);
        if (cell?.page === state.page && (kind === 'source' ? !cell.sharedHeader : cell.table !== 'page_text')) marks += boxRect(cell.box, 'selected-box');
      } else if (selection?.key) {
        for (const id of sourcesFor(selection.key)) {
          const cell = cellFor(id);
          if (cell?.page === state.page && (kind === 'source' ? !cell.sharedHeader : cell.table !== 'page_text')) marks += boxRect(cell.box, 'selected-box candidate-box');
        }
      }
      if (selection?.word !== null && selection?.word !== undefined && kind === 'source') {
        marks += boxRect(pageData()?.words?.[selection.word]?.box, 'selected-box');
      }
      if (validBox(selection?.inspectBox) && kind === 'source') marks += boxRect(selection.inspectBox, 'selected-box candidate-box');
      group.innerHTML = marks;
    }
  }
  function setPage(page, clear = true) {
    if (!state.doc || page < 0 || page >= state.doc.pages.length) return;
    if (state.areaSelecting) setAreaSelecting(false);
    state.page = page;
    renderAccuracy();
    if (clear) state.selection = null;
    state.zoom = 1;
    renderPageControls();
    renderViews();
    if (clear) startAtTable();
    else ensureSelectionVisible();
    if (clear) alignSheetToPage(page);
    else if (state.selection?.key) scrollToCell(state.selection.key);
    renderSelection();
    renderInspector();
  }

  function commitPending() {
    const key = state.selection?.key;
    if (validKey(key) && !$('formula').disabled && $('formula').value !== valueAt(key)) applyEdit();
  }
  function chooseCell(id, word = null) {
    commitPending();
    const cell = cellFor(id);
    const targets = targetsFor(id).filter(validKey);
    const previous = state.selection?.key;
    const key = targets.includes(previous) ? previous : targets.length === 1 ? targets[0] : null;
    state.selection = {cell: cell ? id : null, key, word};
    if (cell && cell.page !== state.page) setPage(cell.page, false);
    else updateSelection(true);
  }
  function chooseSourceOnly(id) {
    const cell = cellFor(id);
    if (!cell) return;
    commitPending();
    state.selection = {cell: id, key: null, word: null, sourceOnly: true};
    if (cell.page !== state.page) setPage(cell.page, false);
    else updateSelection(true);
  }
  function chooseKey(key, cellId = null, scroll = false) {
    if (!validKey(key)) return;
    if (key !== state.selection?.key) commitPending();
    const refs = sourcesFor(key).filter(id => cellFor(id));
    const previous = cellId ?? state.selection?.cell;
    const cell = refs.includes(previous) ? previous : refs.length === 1 ? refs[0] : null;
    state.selection = {key, cell, word: null};
    const row = Number(key.split(':')[0]);
    const targetPage = cell ? cellFor(cell).page : refs.length ? cellFor(refs[0]).page : state.doc.rowPages?.[row];
    if (Number.isInteger(targetPage) && targetPage >= 0 && targetPage < state.doc.pages.length && targetPage !== state.page) {
      setPage(targetPage, false);
    } else updateSelection(true);
    if (scroll) scrollToCell(key);
  }
  function updateSelection(refreshTable = false) {
    if (refreshTable && Object.keys(state.edits).length) renderTable();
    renderMarks();
    refreshTruthArt();
    renderSelection();
    renderInspector();
    renderPageControls();
    ensureSelectionVisible();
    if (state.selection?.key) scrollToCell(state.selection.key);
  }
  function renderTable() {
    const page = pageData(), bounds = state.bounds.table;
    if (!page || !bounds) return;
    const center = viewCenter('table');
    $('table-holder').innerHTML = artMarkup('table', page, bounds);
    sizeViews();
    if (center) {
      state.syncing = {kind: 'table', until: performance.now() + 100};
      positionView('table', center);
    }
    renderMarks();
  }
  function sheetWidth(header, col) {
    const sample = (state.doc.rows ?? []).slice(0, 60).map(row => String(row[col] ?? '').length);
    const length = Math.max(String(header ?? '').length, ...sample);
    return Math.max(104, Math.min(218, 24 + length * 7));
  }
  function sourceScore(key) {
    if (hasEdit(key)) return null;
    const refs = sourcesFor(key);
    if (refs.length !== 1) return null;
    const cell = cellFor(refs[0]);
    return cell && !cell.sharedHeader && cell.text && Number.isFinite(cell.confidence) ? cell.confidence : null;
  }
  function renderSheet() {
    if (!state.doc) return;
    const headers = state.doc.headers ?? [], rows = state.doc.rows ?? [];
    const difficult = $('show-difficult').checked ? difficultOutputKeys(state.doc, state.difficult?.cases) : new Set();
    const tags = new Map((state.review?.desired.tags ?? []).filter(item => item.target.kind === 'output').map(item => [item.target.key, item.tags]));
    const widths = headers.map(sheetWidth);
    const cols = '<col style="width:42px">' + widths.map(width => '<col style="width:' + width + 'px">').join('');
    const letters = '<tr class="letters"><th scope="col"></th>' + headers.map((_, col) => '<th scope="col">' + columnName(col) + '</th>').join('') + '</tr>';
    const labels = '<tr class="labels"><th scope="row">1</th>' + headers.map(header =>
      '<th scope="col" title="' + escapeHtml(header) + '">' + escapeHtml(header) + '</th>').join('') + '</tr>';
    const body = rows.map((row, r) => {
      const cells = headers.map((_, col) => {
        const key = r + ':' + col, value = valueAt(key), edited = hasEdit(key);
        const score = sourceScore(key);
        const status = outputStatus(key), showTruth = $('show-truth').checked;
        const band = showTruth ? ' truth-' + status : $('show-confidence').checked ? ' ' + scoreBand(score) : '';
        const propagation = state.doc.propagation?.[key], arrow = propagation?.kind === 'arrow';
        const source = sourcesFor(key).length === 1 ? cellFor(sourcesFor(key)[0]) : null;
        const review = arrow ? null : activeW8Review(cellFor(sourcesFor(key)[0]), 'current', key);
        const scoreInfo = edited ? 'Edited output · no source score shown' :
          'Source OCR' + (source ? ' ' + shownValue(source.text) : '') + ' · ' + scoreLabel(score);
        const arrowDetail = arrowTitle(propagation);
        const detail = [address(key), shownValue(value), showTruth ? statusLabel(status) : scoreInfo,
          edited && arrowDetail ? 'Original: ' + arrowDetail : arrowDetail, reviewTitle(review)].filter(Boolean).join(' · ');
        const marks = (showTruth && status !== 'correct' ? '<span class="truth-flag" aria-hidden="true">' + statusSymbol(status) + '</span>' : '') +
          (arrow ? '<span class="copy-badge" aria-hidden="true">↳</span>' : '') +
          (review ? '<span class="w8-review-badge" aria-hidden="true">!</span>' : '') + (difficult.has(key) ? difficultBadge() : '') +
          (tags.has(key) ? tagBadge(tags.get(key)) : '');
        return '<td tabindex="-1" data-key="' + key + '" data-truth-status="' + status + '"' +
          (arrow ? ' data-propagation="arrow"' : '') + (review ? ' data-w8-review="true"' : '') + ' class="' + (edited ? 'edited' : '') + band +
          '" title="' + escapeHtml(detail) + '" aria-label="' + escapeHtml(detail) + '">' +
          '<span class="cell-value">' + escapeHtml(value) + '</span><span class="cell-marks">' + marks + '</span></td>';
      }).join('');
      const excluded = state.excludedRows.includes(r), extra = state.doc.groundTruthRows?.[r]?.kind === 'no_record';
      return '<tr' + (excluded ? ' class="excluded"' : extra ? ' class="extra-record"' : '') + '><th scope="row" title="' +
        (excluded ? 'Excluded from export' : extra ? 'No matching hand-entered record' : 'Excel row') + '">' + (r + 2) +
        (extra && !excluded ? ' ×' : '') + '</th>' + cells + '</tr>';
    }).join('');
    $('sheet-grid').style.width = (42 + widths.reduce((sum, width) => sum + width, 0)) + 'px';
    $('sheet-grid').innerHTML = '<colgroup>' + cols + '</colgroup><thead>' + letters + labels + '</thead><tbody>' + body + '</tbody>';
    $('sheet-meta').textContent = rows.length + ' rows · ' + headers.length + ' columns';
    renderSelection();
  }
  function scrollToCell(key) {
    const cell = $('sheet-grid').querySelector('[data-key="' + key + '"]');
    if (!cell) return;
    const viewport = $('sheet-scroll'), box = cell.getBoundingClientRect(), frame = viewport.getBoundingClientRect();
    const header = $('sheet-grid').querySelector('thead');
    const headerHeight = header ? header.getBoundingClientRect().height : 55;
    const left = frame.left + 42, right = frame.left + viewport.clientWidth;
    const top = frame.top + headerHeight, bottom = frame.top + viewport.clientHeight;
    if (box.left < left) viewport.scrollLeft -= left - box.left;
    else if (box.right > right) viewport.scrollLeft += box.right - right;
    if (box.top < top) viewport.scrollTop -= top - box.top;
    else if (box.bottom > bottom) viewport.scrollTop += box.bottom - bottom;
  }
  function alignSheetToPage(page) {
    const viewport = $('sheet-scroll');
    const row = (state.doc.rowPages ?? []).findIndex(value => value === page);
    viewport.scrollTop = 0;
    if (row < 0) return;
    const target = $('sheet-grid').querySelector('[data-key="' + row + ':0"]');
    const header = $('sheet-grid').querySelector('thead');
    if (!target || !header) return;
    const frame = viewport.getBoundingClientRect();
    viewport.scrollTop += target.getBoundingClientRect().top - frame.top - header.getBoundingClientRect().height;
  }
  function renderSelection() {
    const selection = state.selection;
    $('sheet-grid').querySelectorAll('td.selected').forEach(cell => {
      cell.classList.remove('selected');
      cell.tabIndex = -1;
    });
    const key = selection?.key;
    if (validKey(key)) {
      const cell = $('sheet-grid').querySelector('[data-key="' + key + '"]');
      if (cell) { cell.classList.add('selected'); cell.tabIndex = 0; }
      $('cell-address').textContent = address(key);
      $('formula').disabled = false;
      $('formula').value = valueAt(key);
      $('apply-edit').disabled = false;
    } else {
      $('cell-address').textContent = '—';
      $('formula').value = '';
      $('formula').disabled = true;
      $('apply-edit').disabled = true;
      const first = $('sheet-grid').querySelector('td[data-key]');
      if (first) first.tabIndex = 0;
    }
    renderTray();
    renderTruthPreview();
    updateEditControls();
    renderTagControls();
    renderDifficultControls();
    saveReviewProgress();
  }
  function reviewDetails() {
    const selection = state.selection;
    if (!selection) return null;
    if (Number.isInteger(selection.missingIndex)) return {missing: state.doc?.groundTruthMissing?.[selection.missingIndex]};
    if (validBox(selection.inspectBox)) return null;
    const targets = selection.cell ? targetsFor(selection.cell).filter(validKey) : [];
    const suggested = selection.cell ? scanComparison(state.doc, selection.cell, state.edits, state.excludedRows).key : null;
    const key = selection.key ?? targets.find(item => truthFor(item) && truthFor(item).kind !== 'administrative') ?? suggested ?? targets[0] ?? null;
    const cellId = selection.cell ?? (key ? sourcesFor(key)[0] : null);
    const cell = cellFor(cellId), reference = key ? truthFor(key) : null;
    const scan = state.doc?.sourceTruth?.[cellId] ?? null;
    const row = key ? Number(key.split(':')[0]) : null;
    const rowNote = row === null ? null : state.doc?.groundTruthRows?.[row];
    const propagation = (key ? state.doc?.propagation?.[key] : null) ?? cell?.propagation;
    const comparison = cellId ? scanComparison(state.doc, cellId, state.edits, state.excludedRows) : null;
    return {key, cellId, cell, reference, scan, row, rowNote, targets, propagation, comparison};
  }
  function originLabel(reference) {
    return referenceOrigin(reference);
  }
  function rootButton(propagation, id = '', edited = false) {
    if (propagation?.kind !== 'arrow') return '';
    const canGo = !!cellFor(propagation.rootId) || validKey(propagation.rootKey);
    return '<span class="propagation-note">↳ ' + escapeHtml((edited ? 'Original: ' : '') + arrowTitle(propagation)) + '</span>' +
      (canGo ? '<button ' + (id ? 'id="' + id + '" ' : '') + 'class="small-button" data-action="go-root">View source</button>' : '') +
      (propagation.sourceValueDiffers ? '<span class="preview-hint">Source reading has since changed</span>' : '');
  }
  function renderTruthPreview() {
    const preview = $('truth-preview'), details = reviewDetails();
    if (!details) {
      preview.innerHTML = '<span class="preview-hint">' + (hasTruth() ?
        'Select a box or Excel cell to compare the reference and output.' : 'Ground truth is unavailable for this document. Select a box or Excel cell to inspect its output.') + '</span>';
      return;
    }
    if (details.missing) {
      const record = details.missing;
      const preferred = ['SP_CODE', 'SPECIES_CODE', 'PLANT', 'QUAD', 'TRANSECT', 'SIDE', 'SIZE', 'COUNT', 'WET_WT', 'DIST', 'F_1M', 'NEW'];
      const entries = Object.entries(record.values ?? {}).filter(([, value]) => String(value ?? '').trim());
      const rank = field => preferred.includes(fieldName(field)) ? preferred.indexOf(fieldName(field)) : 100;
      const values = entries.sort(([a], [b]) => rank(a) - rank(b)).slice(0, 5)
        .map(([field, value]) => field + ' ' + shownValue(value)).join(' · ');
      preview.innerHTML = '<span class="preview-status truth-missing">∅ Missing record</span><span><b>Ground truth</b> ' +
        escapeHtml('Row ' + record.sourceRow + (values ? ' · ' + values : '')) + '</span><span><b>Excel output</b> No record</span>';
      return;
    }
    const {key, cell, reference, scan, rowNote, targets, propagation} = details;
    let html = '';
    if (rowNote?.kind === 'no_record') {
      html = '<span class="preview-status truth-incorrect">× Extra row</span><span><b>Ground truth</b> No matching record</span>' +
        '<span><b>Excel</b> Row ' + (details.row + 2) + '</span><span class="preview-hint">' +
        escapeHtml(rowNote.sourceRow ?? 'Exclude the row if appropriate.') + '</span>';
    } else if (reference && reference.kind !== 'administrative') {
      const status = outputStatus(key);
      const excluded = state.excludedRows.includes(details.row);
      html = '<span class="preview-status truth-' + status + '">' + statusSymbol(status) + ' ' +
        (excluded ? 'Excluded row' : statusLabel(status)) + '</span><span title="' + escapeHtml(originLabel(reference)) +
        '"><b>Ground truth</b> ' + escapeHtml(shownValue(reference.value)) + '</span><span><b>Excel ' + address(key) +
        '</b> ' + escapeHtml(shownValue(valueAt(key))) + '</span>';
      const header = state.doc.headers[Number(key.split(':')[1])];
      if (referenceConflict(reference, scan, header)) html += '<span class="reference-conflict" title="The scan and hand CSV differ">Scan ' +
        escapeHtml(shownValue(scan.value)) + ' · CSV ' + escapeHtml(shownValue(reference.value)) + '</span>';
    } else if (scan) {
      const comparison = details.comparison, status = comparison?.edited && comparison.key !== key ? 'unverified' : comparison?.status ?? 'unverified';
      html = '<span class="preview-status truth-' + status + '">' + statusSymbol(status) + ' Scan · ' + statusLabel(status) + '</span>' +
        '<span title="' + escapeHtml(originLabel(scan)) + '"><b>Scan reference</b> ' + escapeHtml(shownValue(scan.value)) +
        '</span>' + (comparison?.edited ? '' : '<span><b>Table reading</b> ' + escapeHtml(shownValue(cell?.currentText ?? cell?.text)) + '</span>') +
        (key ? '<span><b>Excel ' + address(key) + '</b> ' + escapeHtml(shownValue(valueAt(key))) + '</span>' : '');
    } else {
      html = '<span class="preview-status truth-unverified">? Unverified</span><span><b>Ground truth</b> Unavailable</span>' +
        (key ? '<span><b>Excel ' + address(key) + '</b> ' + escapeHtml(shownValue(valueAt(key))) + '</span>' :
          cell ? '<span><b>Table reading</b> ' + escapeHtml(shownValue(cell.currentText ?? cell.text)) + '</span>' : '');
    }
    if (targets.length > 1) {
      html += '<label class="preview-choice">Linked output <select id="truth-choice" aria-label="Choose linked Excel cell">' +
        targets.map(target => '<option value="' + target + '"' + (target === key ? ' selected' : '') + '>' + address(target) +
          ' · ' + escapeHtml(statusLabel(outputStatus(target))) + '</option>').join('') + '</select></label>';
    }
    html += rootButton(propagation, 'root-navigation', key ? hasEdit(key) : false);
    preview.innerHTML = html;
  }
  function renderTray() {
    const selection = state.selection, tray = $('selection-tray');
    let content = '';
    if (selection?.cell) {
      const targets = targetsFor(selection.cell).filter(validKey);
      if (targets.length > 1) {
        content = '<label>Source outputs <select data-choice="key" aria-label="Choose linked Excel cell"><option value="">Select a cell</option>' +
          targets.map(key => '<option value="' + key + '"' + (key === selection.key ? ' selected' : '') + '>' + address(key) + ' · ' + escapeHtml(shownValue(valueAt(key))) + '</option>').join('') + '</select></label>';
      } else if (!targets.length) content = '<span>No Excel link</span>';
    } else if (selection?.key) {
      const refs = sourcesFor(selection.key).filter(id => cellFor(id));
      if (refs.length > 1) {
        content = '<label>Source regions <select data-choice="cell" aria-label="Choose linked source region"><option value="">Select a region</option>' +
          refs.map((id, index) => {
            const cell = cellFor(id);
            return '<option value="' + escapeHtml(id) + '">Page ' + (cell.page + 1) + ' · region ' + (index + 1) + ' · ' + escapeHtml(shownValue(cell.text)) + '</option>';
          }).join('') + '</select></label>';
      } else if (!refs.length) content = '<span>No source link</span>';
    } else if (selection?.word !== null && selection?.word !== undefined && !selection.cell) {
      content = '<span>No linked table cell</span>';
    }
    if (selection?.key && selection.cell && targetsFor(selection.cell).length <= 1) {
      const refs = sourcesFor(selection.key).filter(id => cellFor(id));
      if (refs.length > 1) {
        content = '<label>Source regions <select data-choice="cell" aria-label="Choose linked source region">' +
          refs.map((id, index) => {
            const cell = cellFor(id);
            return '<option value="' + escapeHtml(id) + '"' + (id === selection.cell ? ' selected' : '') + '>Page ' +
              (cell.page + 1) + ' · region ' + (index + 1) + ' · ' + escapeHtml(shownValue(cell.text)) + '</option>';
          }).join('') + '</select></label>';
      }
    }
    tray.innerHTML = content;
    tray.hidden = !content;
  }
  function chip(score) {
    return '<span class="score-chip ' + scoreBand(score) + '">' + scoreLabel(score) + '</span>';
  }
  function stageName(name) {
    const labels = {W7: 'Table records', W8: 'Field corrections', W9: 'Expanded records', W10: 'Page details', W11: 'Excel output'};
    const match = /^(W7|W8|W9|W10|W11)(.*)$/.exec(name ?? '');
    return match ? match[1] + ' · ' + labels[match[1]] + match[2] : name;
  }
  function withoutRepeated(stages, shown) {
    return (stages ?? []).filter(stage => !(shown ?? []).some(item =>
      item.name === stage.name && item.value === stage.value && item.confidence === stage.confidence));
  }
  function detailText(detail) {
    if (detail === null || detail === undefined || detail === '') return '';
    return '<small>' + escapeHtml(typeof detail === 'string' ? detail : JSON.stringify(detail)) + '</small>';
  }
  function stageList(stages) {
    if (!Array.isArray(stages) || !stages.length) return '<p class="muted">No saved steps for this selection.</p>';
    return stages.map(stage => '<div class="stage"><div class="stage-label"><span>' + escapeHtml(stageName(stage.name)) + '</span>' +
      chip(stage.confidence) + '</div><div class="stage-value">' + escapeHtml(shownValue(stage.value)) + '</div>' +
      detailText(stage.detail) + '</div>').join('');
  }
  function cropMarkup(box, page) {
    if (!validBox(box) || !page) return '';
    const ink = sourceInkBox(box, page, state.selection);
    const iw = ink[2] - ink[0], ih = ink[3] - ink[1];
    const centerX = (ink[0] + ink[2]) / 2, centerY = (ink[1] + ink[3]) / 2;
    const halfW = Math.max(iw * .7, page.width * .027), halfH = Math.max(ih * 1.3, page.height * .018);
    const x = Math.max(0, centerX - halfW), y = Math.max(0, centerY - halfH);
    const w = Math.min(page.width, centerX + halfW) - x, h = Math.min(page.height, centerY + halfH) - y;
    const url = '/api/page?' + query(state.doc.id) + '&page=' + state.page;
    return '<svg class="crop" xmlns="http://www.w3.org/2000/svg" viewBox="' + [x, y, w, h].join(' ') + '" aria-label="Selected source crop">' +
      '<image href="' + escapeHtml(url) + '" width="' + page.width + '" height="' + page.height + '" preserveAspectRatio="none"/>' +
      boxRect(ink, 'selected-box') + '</svg>';
  }
  function inspectButton(box, page, label = 'View source') {
    return validBox(box) && Number.isInteger(page) ? '<button class="small-button" data-inspect-box="' +
      escapeHtml(JSON.stringify(box)) + '" data-inspect-page="' + page + '">' + escapeHtml(label) + '</button>' : '';
  }
  function inspectCandidate(box, page) {
    if (!validBox(box) || !Number.isInteger(page) || !state.doc?.pages?.[page]) return;
    commitPending();
    const previous = state.selection;
    const origin = validBox(previous?.inspectBox) ? previous.originSelection :
      previous ? {selection: {...previous}, page: state.page} : null;
    state.selection = {key: null, cell: null, word: null, inspectBox: box, originSelection: origin};
    if (page !== state.page) setPage(page, false);
    else updateSelection();
  }
  function returnToInspectionOrigin() {
    const origin = state.selection?.originSelection;
    if (!origin) return;
    state.selection = origin.selection;
    if (origin.page !== state.page) setPage(origin.page, false);
    else updateSelection();
  }
  function modelSection(page, field = null) {
    const model = state.doc?.pageModels?.[String(page)];
    if (!model) return '';
    const candidates = (model.decisions ?? []).filter(item => !field || item.field === field);
    let html = '<div class="section"><div class="section-title">Page header model</div><div class="stage-value">' +
      escapeHtml(model.model ?? 'Unknown model') + ' · ' + escapeHtml(model.status ?? 'Unknown status') + '</div>' +
      '<small>' + (model.status !== 'ok' ? 'Response failed' : model.cacheHit ? 'Reused verified response' : 'Live response') +
      (Number.isFinite(model.responseTokens) ? ' · ' + model.responseTokens + ' response tokens' : '') + '</small>';
    if (candidates.length) {
      html += candidates.map(item => '<div class="stage"><div class="stage-label"><span>' + escapeHtml(item.field) +
        '</span></div><div class="stage-value">' + escapeHtml((item.values ?? []).filter(Boolean).join(' ') || 'No value') +
        '</div><small>' + escapeHtml([item.label, item.reason?.replaceAll('_', ' '), item.accepted ? 'Accepted source: ' + item.accepted : 'No source accepted']
          .filter(Boolean).join(' · ')) + '</small><div>' + inspectButton(item.labelBox, page, 'View label') +
          (item.valueBoxes ?? []).map((box, index) => inspectButton(box, page, 'View value ' + (index + 1))).join(' ') + '</div></div>').join('');
    } else if (field) html += '<p class="muted">No model candidate for this field on this page.</p>';
    if (model.response) html += '<details><summary>Model reply</summary><pre>' + escapeHtml(model.response) + '</pre></details>';
    return html + '</div>';
  }
  function renderInspector() {
    const selection = state.selection, body = $('inspector-body');
    if (!selection) {
      body.innerHTML = '<p class="muted">Select a region on the scan, a reconstructed cell or an Excel cell to see its evidence and mark difficult cases.</p>' + modelSection(state.page);
      return;
    }
    const review = reviewDetails();
    if (review?.missing) {
      const record = review.missing;
      body.innerHTML = '<h3>Missing record</h3>' + difficultInspector(selection) + '<div class="section"><div class="section-title">Ground truth</div>' +
        '<small>' + escapeHtml(originLabel(record)) + '</small>' + Object.entries(record.values ?? {}).map(([field, value]) =>
          '<div class="stage"><div class="stage-label">' + escapeHtml(field) + '</div><div class="stage-value">' +
          escapeHtml(shownValue(value)) + '</div></div>').join('') + '</div><div class="section"><div class="section-title">Excel output</div>' +
        '<p class="warning">No matching Excel record exists for this source row.</p>' + cropMarkup(record.box, pageData()) + '</div>';
      return;
    }
    if (validBox(selection.inspectBox)) {
      const origin = selection.originSelection?.selection, key = origin?.key;
      body.innerHTML = '<h3>Source region</h3>' + difficultInspector(selection) +
        '<div class="section"><div class="section-title">Page ' + (state.page + 1) + ' · source crop</div>' +
        cropMarkup(selection.inspectBox, pageData()) + '</div>' +
        (origin ? '<button class="small-button row-action" data-action="return-inspection">Return to selection</button>' : '') +
        modelSection(state.page, validKey(key) ? state.doc.headers[Number(key.split(':')[1])] : null);
      return;
    }
    const cell = cellFor(selection.cell);
    const word = selection.word !== null && selection.word !== undefined ? pageData()?.words?.[selection.word] : null;
    let html = '<h3>' + (selection.key ? 'Excel ' + address(selection.key) : 'Source region') + '</h3>' + difficultInspector(selection);
    const reviewFlag = activeW8Review(cell, 'current', selection.key ?? null) ??
      (selection.sourceOnly && uncertainCandidates().some(root => root.cell === selection.cell && root.review) ? w8ReviewFor(cell) : null);
    if (reviewFlag) {
      html += '<div class="section w8-review-section"><div class="section-title">Field check · review</div>' +
        '<div class="stage-value">Original OCR: ' + escapeHtml(shownValue(reviewFlag.raw)) + '</div>' +
        w8ReviewReasons(reviewFlag).map(reason => '<p>' + escapeHtml(reason) + '</p>').join('') +
        '<small>Check the source and edit the output if needed.</small></div>';
    }
    if (review?.reference && review.reference.kind !== 'administrative') {
      html += '<div class="section"><div class="section-title">Ground truth</div><div class="stage-label"><span>' +
        escapeHtml(statusLabel(outputStatus(review.key))) + '</span></div><div class="stage-value">' +
        escapeHtml(shownValue(review.reference.value)) + '</div><small>' + escapeHtml(originLabel(review.reference)) + '</small></div>';
    }
    if (review?.scan) {
      const header = review.key ? state.doc.headers[Number(review.key.split(':')[1])] : null;
      const conflict = referenceConflict(review.reference, review.scan, header);
      const comparedEdit = review.comparison?.edited && review.comparison.key === review.key;
      html += '<div class="section"><div class="section-title">Scan reference</div><div class="stage-value">' +
        escapeHtml(shownValue(review.scan.value)) + '</div><small>' + escapeHtml(originLabel(review.scan)) + '</small>' +
        (conflict ? '<p class="warning">The scan reads ' + escapeHtml(shownValue(review.scan.value)) +
          '. The hand CSV says ' + escapeHtml(shownValue(review.reference.value)) + '. Excel is checked against the CSV.</p>' :
          review.reference ? '<p class="muted">The Excel comparison uses the hand-entered record.</p>' :
          comparedEdit ? '<p class="muted">Scan comparison uses edited Excel ' + address(review.key) +
            '. Original table reading: ' + escapeHtml(shownValue(review.cell?.currentText ?? review.cell?.text)) + '.</p>' : '') + '</div>';
    }
    if (review?.rowNote?.kind === 'no_record') html += '<div class="section"><p class="warning">No hand-entered record matches this Excel row. Review the scan before excluding it.</p></div>';
    if (review?.rowNote?.origin) html += '<div class="section"><div class="section-title">Row evidence</div><small>' +
      escapeHtml(review.rowNote.origin) + '</small></div>';
    if (review?.propagation?.kind === 'arrow') html += '<div class="section"><div class="section-title">Arrow copy</div>' +
      rootButton(review.propagation, '', review.key ? hasEdit(review.key) : false) + '</div>';
    if (selection.key) {
      const col = Number(selection.key.split(':')[1]);
      const row = Number(selection.key.split(':')[0]), excluded = state.excludedRows.includes(row);
      html += '<p class="muted">' + escapeHtml(state.doc.headers[col]) + '</p>';
      html += '<div class="section"><div class="section-title">Current output</div><div class="stage-value">' +
        escapeHtml(shownValue(valueAt(selection.key))) + '</div>' +
        (hasEdit(selection.key) ? '<small>Edited locally · original ' + escapeHtml(shownValue(originalValue(selection.key))) + '</small>' : '') +
        (excluded ? '<p class="warning">This row will be omitted from the Excel export.</p>' : '') +
        '<button class="small-button row-action" data-action="edit-output">Edit output</button> ' +
        '<button class="small-button row-action" data-action="toggle-row">' + (excluded ? 'Restore row' : 'Exclude row') + '</button></div>';
    }
    const box = selection.inspectBox ?? word?.box ?? (cell?.sharedHeader ? null : cell?.box);
    if (box) {
      html += '<div class="section"><div class="section-title">Page ' + (state.page + 1) + ' · source crop</div>' + cropMarkup(box, pageData()) + '</div>';
    }
    if (word) {
      html += '<div class="section"><div class="section-title">Page OCR text box</div><div class="stage-label">' +
        '<span>' + escapeHtml(shownValue(word.text)) + '</span>' + chip(word.confidence) + '</div></div>';
    }
    if (cell) {
      if (cell.sharedHeader) html += '<div class="section"><p class="warning">This heading was copied from another section. There is no local OCR reading at this position.</p></div>';
      if ((cell.targets ?? []).length > 1) {
        const edited = cell.targets.filter(hasEdit).length;
        html += '<div class="section"><p class="muted">This source is linked to ' + cell.targets.length +
          ' Excel cells.' + (edited ? ' ' + edited + ' related output ' + (edited === 1 ? 'is' : 'are') + ' edited.' : '') +
          ' The shared OCR reading stays unchanged.</p></div>';
      }
      html += '<div class="section"><div class="section-title">Selected OCR</div><div class="stage-label"><span>' +
        escapeHtml(shownValue(cell.text)) + '</span>' + chip(cell.confidence) + '</div></div>';
      html += '<div class="section"><div class="section-title">Source processing steps</div>' + stageList(cell.stages) + '</div>';
    } else if (!word && !selection.inspectBox) {
      html += '<div class="section"><p class="warning">' + (selection.key && sourcesFor(selection.key).length > 1 ?
        'Choose a source region in the selection bar to inspect it.' : 'No source region is linked to this output cell.') + '</p></div>';
    }
    if (selection.key) {
      const steps = withoutRepeated(state.doc.history?.[selection.key], cell?.stages);
      html += '<div class="section"><div class="section-title">Output processing steps</div>' + stageList(steps) + '</div>';
      const considered = state.doc.outputCandidates?.[selection.key] ?? [];
      if (considered.length) html += '<div class="section"><div class="section-title">Considered header readings</div>' +
        considered.map(item => '<div class="stage"><div class="stage-value">' + escapeHtml(shownValue(item.value)) +
          '</div><small>' + escapeHtml(String(item.reason ?? '').replaceAll('_', ' ')) + '</small><div>' +
          inspectButton(item.box, item.page) + '</div></div>').join('') + '</div>';
      const references = state.doc.references?.[selection.key] ?? [];
      if (references.length) {
        html += '<div class="section"><div class="section-title">Historical reference</div>' +
          references.map(ref => '<div class="stage"><div class="stage-value">' + escapeHtml(shownValue(ref.value)) +
            '</div><small>Reference row ' + escapeHtml(ref.sourceRow) + '</small>' + detailText(ref.detail) + '</div>').join('') + '</div>';
      }
    }
    html += modelSection(state.page, selection.key ? state.doc.headers[Number(selection.key.split(':')[1])] : null);
    body.innerHTML = html;
  }

  function startAtTable() {
    const page = pageData(), bounds = state.bounds.table;
    if (!page || state.fitMode === 'page') return;
    const viewport = $('source-view'), art = viewport.querySelector('.page-art');
    const table = $('table-view');
    state.syncing = {kind: 'both', until: performance.now() + 100};
    viewport.scrollTop = viewport.scrollLeft = table.scrollTop = table.scrollLeft = 0;
    if (!art || !bounds) return;
    const frame = viewport.getBoundingClientRect(), image = art.getBoundingClientRect();
    const top = Math.max(0, bounds[1] - page.height * .025);
    viewport.scrollTop = Math.max(0, image.top - frame.top + top / page.height * image.height - 8);
  }
  function ensureSelectionVisible() {
    const selected = state.selection, cell = cellFor(selected?.cell);
    if (validBox(selected?.inspectBox)) {
      const b = selected.inspectBox;
      positionView('source', [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]);
      return;
    }
    if (Number.isInteger(selected?.word) && !cell) {
      const box = pageData()?.words?.[selected.word]?.box;
      if (validBox(box)) positionView('source', [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]);
      return;
    }
    if (!selected || !cell || cell.page !== state.page) return;
    state.syncing = {kind: 'both', until: performance.now() + 100};
    for (const kind of ['source', 'table']) {
      if (kind === 'source' && cell.sharedHeader || kind === 'table' && cell.table === 'page_text') continue;
      const viewport = $(kind + '-view'), art = viewport.querySelector('.page-art'), bounds = state.bounds[kind];
      const box = kind === 'source' && selected.word != null ? pageData()?.words?.[selected.word]?.box ?? cell.box : cell.box;
      if (!art || !bounds || !validBox(box) || !viewport.clientWidth || !viewport.clientHeight) continue;
      const frame = viewport.getBoundingClientRect(), image = art.getBoundingClientRect();
      const sx = image.width / (bounds[2] - bounds[0]), sy = image.height / (bounds[3] - bounds[1]);
      const left = image.left + (box[0] - bounds[0]) * sx, right = image.left + (box[2] - bounds[0]) * sx;
      const top = image.top + (box[1] - bounds[1]) * sy, bottom = image.top + (box[3] - bounds[1]) * sy;
      if (left < frame.left + 6 || right > frame.right - 6 || top < frame.top + 6 || bottom > frame.bottom - 6) {
        positionView(kind, [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]);
      }
    }
  }
  function viewCenter(kind) {
    const viewport = $(kind + '-view'), art = viewport.querySelector('.page-art'), box = state.bounds[kind];
    if (!art || !box || !viewport.clientWidth) return null;
    const frame = viewport.getBoundingClientRect(), image = art.getBoundingClientRect();
    if (!image.width || !image.height) return null;
    return [
      box[0] + (frame.left + viewport.clientWidth / 2 - image.left) / image.width * (box[2] - box[0]),
      box[1] + (frame.top + viewport.clientHeight / 2 - image.top) / image.height * (box[3] - box[1])
    ];
  }
  function positionView(kind, point) {
    const viewport = $(kind + '-view'), art = viewport.querySelector('.page-art'), box = state.bounds[kind];
    if (!art || !box || !point || !viewport.clientWidth) return;
    const frame = viewport.getBoundingClientRect(), image = art.getBoundingClientRect();
    const x = image.left + (point[0] - box[0]) / (box[2] - box[0]) * image.width;
    const y = image.top + (point[1] - box[1]) / (box[3] - box[1]) * image.height;
    viewport.scrollLeft += x - frame.left - viewport.clientWidth / 2;
    viewport.scrollTop += y - frame.top - viewport.clientHeight / 2;
  }
  function visibleView() {
    return state.focus === 'table' && state.bounds.table ? 'table' : 'source';
  }
  function setZoom(zoom, point = null) {
    const center = point ?? viewCenter(visibleView());
    state.zoom = Math.max(1, Math.min(8, zoom));
    sizeViews();
    state.syncing = {kind: 'both', until: performance.now() + 100};
    if (state.zoom > 1 && center) {
      positionView('source', center);
      positionView('table', center);
    } else {
      for (const kind of ['source', 'table']) {
        $(kind + '-view').scrollLeft = 0;
        $(kind + '-view').scrollTop = 0;
      }
      if (state.fitMode === 'width') startAtTable();
    }
    renderPageControls();
  }
  function focusSelection() {
    const box = selectionBox(), kind = visibleView(), bounds = state.bounds[kind];
    if (!validBox(box) || !bounds) return;
    const viewport = $(kind + '-view');
    const widthScale = (viewport.clientWidth - 24) / (bounds[2] - bounds[0]);
    const scale = state.fitMode === 'page' ? Math.min(widthScale, (viewport.clientHeight - 24) / (bounds[3] - bounds[1])) : widthScale;
    const zoom = Math.min(viewport.clientWidth * .72 / ((box[2] - box[0]) * scale), viewport.clientHeight * .62 / ((box[3] - box[1]) * scale));
    setZoom(zoom, [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]);
  }
  function syncViews(kind) {
    if (state.fitMode === 'page' && state.zoom <= 1 || state.focus) return;
    if (state.syncing && performance.now() < state.syncing.until && (state.syncing.kind === kind || state.syncing.kind === 'both')) return;
    const center = viewCenter(kind), other = kind === 'source' ? 'table' : 'source';
    if (!center || !state.bounds[other]) return;
    state.syncing = {kind: other, until: performance.now() + 90};
    positionView(other, center);
  }
  function updateFocusButtons() {
    document.querySelectorAll('[data-focus]').forEach(button => {
      const focused = button.dataset.focus === state.focus;
      const label = focused ? 'Restore both views' : 'Expand ' + (button.dataset.focus === 'source' ? 'original scan' : 'reconstructed table');
      button.title = label;
      button.setAttribute('aria-label', label);
      button.setAttribute('aria-pressed', String(focused));
      button.innerHTML = icon(focused ? 'close' : 'expand');
    });
  }
  function toggleFocus(kind) {
    state.focus = state.focus === kind ? null : kind;
    $('visual-views').classList.toggle('focus-source', state.focus === 'source');
    $('visual-views').classList.toggle('focus-table', state.focus === 'table');
    updateFocusButtons();
    requestAnimationFrame(() => setZoom(1));
  }
  function setInspector(open) {
    const wasOpen = state.inspector, stacked = window.matchMedia('(max-width: 780px)').matches;
    if (stacked && open && !wasOpen) state.inspectorReturnY = window.scrollY;
    const centers = {source: viewCenter('source'), table: viewCenter('table')};
    state.inspector = open;
    $('inspector').hidden = !open;
    $('work-area').classList.toggle('inspector-open', open);
    $('inspect-toggle').setAttribute('aria-pressed', String(open));
    renderInspector();
    requestAnimationFrame(() => {
      sizeViews();
      state.syncing = {kind: 'both', until: performance.now() + 100};
      positionView('source', centers.source);
      positionView('table', centers.table);
      ensureSelectionVisible();
      if (state.selection?.key) scrollToCell(state.selection.key);
      if (stacked && open && !wasOpen) $('inspector').scrollIntoView({block: 'start'});
      if (stacked && !open && wasOpen) window.scrollTo({top: state.inspectorReturnY, behavior: 'auto'});
    });
  }
  function revealReviewPane(pane) {
    if (!window.matchMedia('(max-width: 780px)').matches) return;
    let panel = $(pane + '-panel');
    if (!panel || !panel.getClientRects().length) panel = $('source-panel');
    const toolbar = $('review-toolbar'), box = panel.getBoundingClientRect();
    if (box.top < toolbar.offsetHeight + 5 || box.bottom > window.innerHeight) {
      window.scrollTo({top: Math.max(0, window.scrollY + box.top - toolbar.offsetHeight - 8), behavior: 'auto'});
    }
    state.activePane = pane;
  }
  function goToRoot(propagation) {
    if (propagation?.kind !== 'arrow') return;
    const root = propagation.rootId, key = propagation.rootKey;
    if (validKey(key) && (!cellFor(root) || sourcesFor(key).includes(root))) chooseKey(key, root, true);
    else if (cellFor(root)) chooseSourceOnly(root);
  }
  function nextError() {
    if (!state.doc) return;
    commitPending();
    const target = nextUnvisited(currentErrors(), state.errorVisited, item => item.id);
    if (!target) {
      notice('No verified differences or missing records remain.', false, true);
      return;
    }
    if (target.type === 'cell' || target.type === 'row') {
      state.activePane = 'sheet';
      chooseKey(target.key, null, true);
      $('sheet-grid').querySelector('[data-key="' + target.key + '"]')?.focus({preventScroll: true});
      revealReviewPane(state.activePane);
    } else if (target.type === 'scan') {
      state.activePane = 'source';
      chooseSourceOnly(target.cell);
      revealReviewPane('source');
    }
    else if (target.type === 'missing') {
      const record = state.doc.groundTruthMissing[target.index];
      state.selection = {key: null, cell: null, word: null, missingIndex: target.index, inspectBox: record.box};
      if (record.page !== state.page) setPage(record.page, false);
      else updateSelection();
      revealReviewPane('source');
    }
  }
  function nextUncertain() {
    if (!state.doc) return;
    commitPending();
    const target = nextUnvisited(uncertainCandidates(), state.uncertainVisited, item => item.cell);
    if (!target) {
      notice('No uncertain source readings remain.', false, true);
      return;
    }
    state.activePane = 'source';
    if (target.key && sourcesFor(target.key).includes(target.cell)) {
      chooseKey(target.key, target.cell, true);
      $('sheet-grid').querySelector('[data-key="' + target.key + '"]')?.focus({preventScroll: true});
    } else chooseSourceOnly(target.cell);
    revealReviewPane(state.activePane === 'table' ? 'table' : 'source');
  }
  async function exportExcel() {
    if (!state.doc) return;
    commitPending();
    $('download').disabled = true;
    try {
      const response = await request('/api/export?' + query(state.doc.id), {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({edits: state.edits, excludedRows: state.excludedRows})
      });
      const url = URL.createObjectURL(await response.blob());
      const link = document.createElement('a');
      link.href = url;
      link.download = state.doc.name.replace(/\.pdf$/i, '') + '_' + state.version + '.xlsx';
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      notice('Excel export prepared with your current edits.', false, true);
    } catch (error) {
      notice(error.message, true);
    } finally {
      $('download').disabled = false;
    }
  }
  function comparisonSide(info, side) {
    if (!info) return '<span class="muted">—</span>';
    const value = info.preview ?? shownValue(info.value);
    const page = Number.isInteger(info.page) ? ' · page ' + (info.page + 1) : '';
    const place = info.preview !== undefined ? 'Row ' + (info.row + 2) : address(info.key);
    return '<div>' + escapeHtml(value || 'Blank') + '</div><small>' + escapeHtml(place + page) + '</small>' +
      (info.key ? '<button class="small-button" data-review-side="' + side + '" data-key="' + escapeHtml(info.key) + '">Review ' +
        (side === 'previous' ? 'previous' : 'latest') + '</button>' : '');
  }
  function renderComparison() {
    const data = state.comparison;
    if (!data) return;
    const filter = $('comparison-filter').value, field = $('comparison-field').value, search = $('comparison-search').value;
    const matched = data.items.filter(item => comparisonMatches(item, filter, field, search));
    const visible = matched.slice(0, state.comparisonLimit);
    const labels = {filled: 'Filled', cleared: 'Cleared', changed: 'Changed', unchanged: 'Unchanged',
      added: 'Added record', removed: 'Removed record', unpaired: 'Unmatched record'};
    $('comparison-results').innerHTML = visible.length ? '<table class="comparison-table"><thead><tr><th>Change</th><th>Previous</th><th>Latest</th></tr></thead><tbody>' +
      visible.map(item => '<tr><td><strong>' + escapeHtml(labels[item.status] ?? item.status) + '</strong><small>' +
        escapeHtml(item.field ?? (item.side === 'before' ? 'Previous only' : 'Latest only')) + '</small>' +
        (item.equivalent && item.status !== 'unchanged' ? '<small>Equivalent after case and blank-mark handling</small>' : '') +
        (item.reference ? '<small>Reference ' + escapeHtml(shownValue(item.reference.value)) + ' · row ' +
          escapeHtml(item.reference.sourceRow) + '</small><small>' + escapeHtml(item.reference.result.replace('To', ' → ')) +
          (item.reference.strictResult !== item.reference.result ? ' · strict ' + escapeHtml(item.reference.strictResult.replace('To', ' → ')) : '') + '</small>' : '') +
        '</td><td>' + comparisonSide(item.before, 'previous') + '</td><td>' + comparisonSide(item.after, 'latest') + '</td></tr>').join('') +
      '</tbody></table>' : '<p class="comparison-empty">No results match these filters.</p>';
    $('comparison-count').textContent = `Showing ${visible.length} of ${matched.length} results`;
    $('comparison-more').hidden = visible.length >= matched.length;
  }
  async function openComparison() {
    if (!state.currentId) return;
    commitPending();
    const id = state.currentId, dialog = $('comparison-dialog');
    state.comparison = null;
    state.comparisonLimit = 100;
    $('comparison-filter').value = 'differences';
    $('comparison-search').value = '';
    $('comparison-field').innerHTML = '<option value="">All fields</option>';
    $('comparison-summary').innerHTML = '';
    $('comparison-subtitle').textContent = 'Saved results before manual edits';
    $('comparison-results').innerHTML = '<p class="comparison-empty">Loading comparison…</p>';
    $('comparison-count').textContent = '';
    $('comparison-more').hidden = true;
    dialog.showModal();
    try {
      const data = state.comparisons.get(id) ?? await getJson('/api/comparison?' + query(id));
      state.comparisons.set(id, data);
      if (!dialog.open || state.currentId !== id) return;
      state.comparison = data;
      const s = data.summary, r = data.referenceSummary;
      $('comparison-subtitle').textContent = 'Saved results before manual edits · ' + s.comparableFields + ' fields in ' + s.pairedRows + ' matched records';
      const metrics = [`${s.previousRows} → ${s.latestRows} records`, `${s.filled} filled`, `${s.cleared} cleared`,
        `${s.changed} changed`, `${s.added} added`, `${s.removed} removed`, `${s.unpairedPrevious} previous / ${s.unpairedLatest} latest unmatched`];
      $('comparison-summary').innerHTML = metrics.map(label => '<span>' + escapeHtml(label) + '</span>').join('') +
        '<p>' + (r?.scored ? `Hand-linked subset with the same source position, ${r.scored} fields · ${r.wrongToCorrect} wrong → correct · ${r.correctToWrong} correct → wrong. Primary scoring treats standalone dash, dot and comma as blank and ignores case. ` +
          (r.strictDashOnly ? `Strict dash-only scoring gives ${r.strictDashOnly.wrongToCorrect} wrong → correct and ${r.strictDashOnly.correctToWrong} correct → wrong.` : '') :
          'No hand-linked fields could be scored on the same source position. Unmatched records are excluded from value comparisons.') + '</p>';
      $('comparison-field').innerHTML = '<option value="">All fields</option>' + [...new Set(data.fields)].map(field =>
        '<option value="' + escapeHtml(field) + '">' + escapeHtml(field) + '</option>').join('');
      renderComparison();
    } catch (error) {
      if (dialog.open) $('comparison-results').innerHTML = '<p class="comparison-empty">' + escapeHtml(error.message) + '</p>';
    }
  }
  async function reviewComparison(side, key) {
    const id = state.currentId;
    $('comparison-dialog').close();
    if (state.version !== side && !await loadDocument(id, side)) return;
    if (validKey(key)) {
      setInspector(true);
      chooseKey(key, null, true);
    }
  }
  async function uploadPdf(file) {
    if (!file || state.busy) return;
    if (!/\.pdf$/i.test(file.name)) {
      notice('Choose a PDF file to review.', true);
      return;
    }
    state.busy = true;
    $('upload-button').disabled = true;
    notice('Uploading ' + file.name + '…');
    try {
      let result = await (await request('/api/upload?name=' + encodeURIComponent(file.name), {
        method: 'POST', headers: {'Content-Type': 'application/pdf'}, body: file
      })).json();
      if (result.job) {
        notice('Processing ' + file.name + ' locally. You can keep reviewing while it runs.');
        const job = result.job;
        do {
          await new Promise(resolve => setTimeout(resolve, 1500));
          result = await getJson('/api/job?' + query(job));
          if (result.status === 'failed') throw Error(result.message ?? 'PDF processing failed.');
          if (result.status === 'running' && result.message) notice(file.name + ' · ' + result.message);
        } while (result.status === 'running');
      }
      if (!result.id) throw Error(result.message ?? 'The server did not return a document.');
      commitPending();
      await loadCatalog();
      if (!state.catalog.some(item => item.id === result.id)) {
        state.catalog.push({id: result.id, name: file.name, pages: 0, difficult: false});
        renderCatalog();
      }
      await loadDocument(result.id);
    } catch (error) {
      notice(error.message, true);
    } finally {
      state.busy = false;
      $('upload-button').disabled = false;
      $('upload-file').value = '';
    }
  }
  function setSheetHeight(height) {
    const max = Math.max(180, Math.min(800, window.innerHeight * .52));
    document.documentElement.style.setProperty('--sheet-height', Math.max(160, Math.min(max, height)) + 'px');
  }
  function bindEvents() {
    $('accuracy-open').addEventListener('click', () => {
      commitPending();
      $('accuracy-dialog').showModal();
      $('accuracy-open').setAttribute('aria-expanded', 'true');
      renderAccuracy();
    });
    $('accuracy-close').addEventListener('click', () => $('accuracy-dialog').close());
    $('accuracy-dialog').addEventListener('close', () => $('accuracy-open').setAttribute('aria-expanded', 'false'));
    $('accuracy-retry').addEventListener('click', () => {
      resetAccuracy();
      activateAccuracy();
    });
    $('accuracy-breakdown').addEventListener('click', async event => {
      const button = event.target.closest('[data-accuracy-document][data-accuracy-page]');
      if (!button || accuracy.navigating) return;
      const id = button.dataset.accuracyDocument, page = Number(button.dataset.accuracyPage), version = accuracy.version;
      if (state.currentId !== id || state.version !== version) {
        if (!await loadDocument(id, version)) return;
      }
      if (!Number.isInteger(page) || page < 0 || page >= (state.doc?.pages?.length ?? 0)) return;
      $('accuracy-dialog').close();
      setPage(page);
    });
    $('document').addEventListener('change', event => {
      commitPending();
      loadDocument(event.target.value);
    });
    $('version').addEventListener('change', event => {
      commitPending();
      if (state.currentId) loadDocument(state.currentId, event.target.value);
    });
    $('compare').addEventListener('click', openComparison);
    $('close-comparison').addEventListener('click', () => $('comparison-dialog').close());
    for (const id of ['comparison-filter', 'comparison-field', 'comparison-search']) {
      $(id).addEventListener(id === 'comparison-search' ? 'input' : 'change', () => {
        state.comparisonLimit = 100;
        $('comparison-results').scrollTop = 0;
        renderComparison();
      });
    }
    $('comparison-more').addEventListener('click', () => { state.comparisonLimit += 100; renderComparison(); });
    $('comparison-results').addEventListener('click', event => {
      const button = event.target.closest('[data-review-side]');
      if (button) reviewComparison(button.dataset.reviewSide, button.dataset.key);
    });
    $('page').addEventListener('change', event => {
      commitPending();
      setPage(Number(event.target.value));
    });
    $('prev-page').addEventListener('click', () => { commitPending(); setPage(state.page - 1); });
    $('next-page').addEventListener('click', () => { commitPending(); setPage(state.page + 1); });
    $('zoom-in').addEventListener('click', () => setZoom(state.zoom * 1.4));
    $('zoom-out').addEventListener('click', () => setZoom(state.zoom / 1.4));
    $('fit').addEventListener('click', () => { state.fitMode = 'page'; setZoom(1); });
    $('fit-width').addEventListener('click', () => { state.fitMode = 'width'; setZoom(1); });
    $('focus-selection').addEventListener('click', focusSelection);
    for (const id of ['show-tables', 'show-words', 'reading']) {
      $(id).addEventListener('change', () => {
        if (!state.doc) return;
        renderViews(true);
      });
    }
    $('show-difficult').addEventListener('change', () => {
      if (!state.doc) return;
      refreshDifficultArt();
    });
    for (const [id, mode] of [['show-confidence', 'confidence'], ['show-truth', 'truth']]) {
      $(id).addEventListener('change', () => {
        commitPending();
        state.overlayMode = $(id).checked ? mode : 'none';
        syncOverlayControls();
        renderTruthControls();
        renderAccuracy();
        if (state.doc) { renderViews(true); renderSheet(); renderTruthPreview(); }
      });
    }
    $('include-formatting').addEventListener('change', () => {
      state.errorVisited.clear();
      renderTruthControls();
      renderAccuracy();
    });
    $('truth-preview').addEventListener('change', event => {
      if (event.target.id === 'truth-choice' && validKey(event.target.value)) chooseKey(event.target.value, state.selection?.cell, true);
    });
    $('truth-preview').addEventListener('click', event => {
      if (event.target.closest('[data-action="go-root"]')) goToRoot(reviewDetails()?.propagation);
    });
    for (const kind of ['source', 'table']) {
      const viewport = $(kind + '-view');
      viewport.addEventListener('click', event => {
        if (kind === 'source' && (state.areaSelecting || state.suppressAreaClick)) return;
        const word = event.target.closest('[data-word]');
        const cell = event.target.closest('[data-cell]');
        if (word) {
          state.activePane = kind;
          const index = Number(word.dataset.word), entry = pageData()?.words?.[index];
          chooseCell(entry?.cell ?? null, index);
        } else if (cell) {
          state.activePane = kind;
          chooseCell(cell.dataset.cell);
        }
      });
      viewport.addEventListener('scroll', () => syncViews(kind), {passive: true});
    }
    $('select-area').addEventListener('click', () => {
      if (!state.doc) return;
      setAreaSelecting(!state.areaSelecting);
      if (state.areaSelecting) {
        $('source-view').focus({preventScroll: true});
        notice('Drag across the scan to select an area, then choose Tag selection.', false, true);
      }
    });
    $('source-view').addEventListener('pointerdown', areaPointerDown);
    $('source-view').addEventListener('pointermove', areaPointerMove);
    $('source-view').addEventListener('pointerup', event => {
      areaPointerUp(event);
      setTimeout(() => { state.suppressAreaClick = false; }, 0);
    });
    $('source-view').addEventListener('pointercancel', () => { if (state.areaSelecting) setAreaSelecting(false); });
    $('source-view').addEventListener('keydown', areaKeydown);
    document.querySelectorAll('[data-focus]').forEach(button => button.addEventListener('click', () => toggleFocus(button.dataset.focus)));
    $('inspect-toggle').addEventListener('click', () => setInspector(!state.inspector));
    $('close-inspector').addEventListener('click', () => setInspector(false));
    $('inspector-body').addEventListener('click', event => {
      const difficult = event.target.closest('[data-difficult-action]');
      if (difficult) difficultAction(difficult.dataset.difficultAction, difficult.dataset.markId ?? null);
      const inspect = event.target.closest('[data-inspect-box]');
      if (inspect) inspectCandidate(JSON.parse(inspect.dataset.inspectBox), Number(inspect.dataset.inspectPage));
      if (event.target.closest('[data-action="toggle-row"]')) toggleRow();
      if (event.target.closest('[data-action="go-root"]')) goToRoot(reviewDetails()?.propagation);
      if (event.target.closest('[data-action="return-inspection"]')) returnToInspectionOrigin();
      if (event.target.closest('[data-action="edit-output"]')) {
        $('formula').focus();
        $('formula').select();
      }
    });
    $('inspector-body').addEventListener('input', event => {
      const id = event.target.dataset.difficultNote;
      if (!id || !state.difficult) return;
      state.difficultDrafts.set(state.difficult.id + ':' + id, event.target.value);
      const button = $('inspector-body').querySelector('[data-difficult-action="note"]');
      const found = state.difficult.cases.find(item => item.id === id);
      if (button) button.disabled = !!state.difficult.pending || state.difficult.revision === null ||
        event.target.value === (found?.note ?? '');
    });
    $('difficult-list-open').addEventListener('click', openDifficultList);
    $('mark-difficult').addEventListener('click', () => {
      const target = difficultTarget(state.doc, state.selection, state.page);
      const found = matchingDifficultCase(state.difficult?.cases, target);
      if (target) difficultAction(found ? 'unmark' : 'mark', found?.id ?? null);
    });
    $('difficult-close').addEventListener('click', () => $('difficult-dialog').close());
    $('difficult-scope').addEventListener('change', () => {
      if (state.difficultList) state.difficultList.limit = 100;
      if ($('difficult-scope').value === 'all') loadDifficultList();
      else {
        renderDifficultList();
        if (state.difficult && !state.difficultWaiting) state.difficult.refresh();
      }
    });
    $('difficult-search').addEventListener('input', () => {
      if (state.difficultList) state.difficultList.limit = 100;
      renderDifficultList();
    });
    $('difficult-list-retry').addEventListener('click', () => {
      if ($('difficult-scope').value === 'all') loadDifficultList();
      else state.difficult?.refresh();
    });
    $('difficult-list-more').addEventListener('click', () => {
      if (state.difficultList) state.difficultList.limit += 100;
      renderDifficultList();
    });
    $('difficult-results').addEventListener('click', event => {
      const open = event.target.closest('[data-difficult-open]'), remove = event.target.closest('[data-difficult-remove]');
      if (open) openDifficultSource(open.dataset.difficultOpen);
      if (remove) removeListedDifficult(remove.dataset.difficultRemove);
    });
    $('tag-selection').addEventListener('click', () => openTagEditor());
    $('tag-close').addEventListener('click', () => $('tag-dialog').close());
    $('tag-cancel').addEventListener('click', () => $('tag-dialog').close());
    $('tag-dialog').addEventListener('close', () => { state.tagEditor = null; });
    $('tag-dialog').addEventListener('cancel', event => { if (state.tagEditor?.busy) event.preventDefault(); });
    $('tag-target').addEventListener('change', event => {
      const editor = state.tagEditor;
      if (!editor) return;
      if (!addTagInput()) { event.target.value = editor.target; return; }
      editor.target = event.target.value;
      renderTagChips();
    });
    $('tag-add').addEventListener('click', addTagInput);
    $('tag-input').addEventListener('keydown', event => {
      if (event.key === 'Enter' || event.key === ',') { event.preventDefault(); addTagInput(); }
    });
    $('tag-chips').addEventListener('click', event => {
      const button = event.target.closest('[data-tag-remove]'), editor = state.tagEditor;
      if (!button || !editor || editor.busy) return;
      const tags = editor.drafts.get(editor.target) ?? [];
      tags.splice(Number(button.dataset.tagRemove), 1);
      renderTagChips();
    });
    $('tag-form').addEventListener('submit', event => { event.preventDefault(); saveTags(); });
    $('tag-list-open').addEventListener('click', () => {
      commitPending();
      $('tag-search').value = '';
      renderTagList();
      $('tag-list-dialog').showModal();
    });
    $('tag-list-close').addEventListener('click', () => $('tag-list-dialog').close());
    $('tag-search').addEventListener('input', renderTagList);
    $('tag-list-results').addEventListener('click', event => {
      const view = event.target.closest('[data-tag-view]'), edit = event.target.closest('[data-tag-edit]');
      const id = view?.dataset.tagView ?? edit?.dataset.tagEdit;
      const item = state.review?.desired.tags.find(entry => reviewTargetId(entry.target) === id);
      if (!item) return;
      $('tag-list-dialog').close();
      if (edit) openTagEditor([item.target]);
      else if (selectReviewTarget(item.target)) revealReviewPane(item.target.kind === 'output' ? 'sheet' : 'source');
      else notice('This tagged target is unavailable in this result.', true);
    });
    $('review-retry').addEventListener('click', async () => {
      const session = state.review;
      if (!session) return;
      const hadBase = !!session.base;
      if (await session.retry() && !hadBase) {
        state.restoring = true;
        restoreReview(session);
        state.restoring = false;
        renderSelection();
      }
    });
    $('review-use-file').addEventListener('click', async () => {
      const session = state.review;
      if (!session || !await session.resolve('remote')) return;
      state.restoring = true;
      state.errorVisited.clear();
      state.uncertainVisited.clear();
      restoreReview(session);
      state.restoring = false;
      renderSelection();
    });
    $('review-keep-mine').addEventListener('click', () => state.review?.resolve('local'));
    $('feedback-open').addEventListener('click', () => {
      commitPending();
      saveReviewProgress();
      $('feedback-status').textContent = '';
      $('feedback-status').dataset.state = '';
      $('feedback-dialog').showModal();
    });
    $('feedback-close').addEventListener('click', () => $('feedback-dialog').close());
    $('feedback-cancel').addEventListener('click', () => $('feedback-dialog').close());
    $('feedback-dialog').addEventListener('cancel', event => { if (state.feedbackBusy) event.preventDefault(); });
    $('feedback-download').addEventListener('click', downloadFeedback);
    $('selection-tray').addEventListener('change', event => {
      const choice = event.target.dataset.choice, value = event.target.value;
      if (!value) return;
      if (choice === 'key') chooseKey(value, state.selection?.cell, true);
      if (choice === 'cell') chooseKey(state.selection?.key, value, true);
    });
    $('sheet-grid').addEventListener('click', event => {
      const cell = event.target.closest('td[data-key]');
      if (cell) { state.activePane = 'sheet'; chooseKey(cell.dataset.key); }
    });
    $('sheet-grid').addEventListener('dblclick', event => {
      const cell = event.target.closest('td[data-key]');
      if (!cell) return;
      chooseKey(cell.dataset.key);
      $('formula').focus();
      $('formula').select();
    });
    $('sheet-grid').addEventListener('keydown', event => {
      const cell = event.target.closest('td[data-key]');
      if (!cell) return;
      state.activePane = 'sheet';
      const [row, col] = cell.dataset.key.split(':').map(Number);
      const movement = {ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1]}[event.key];
      if (movement) {
        event.preventDefault();
        const next = (row + movement[0]) + ':' + (col + movement[1]);
        if (validKey(next)) {
          chooseKey(next, null, true);
          $('sheet-grid').querySelector('[data-key="' + next + '"]')?.focus({preventScroll: true});
        }
      } else if (event.key === 'Enter' || event.key === 'F2') {
        event.preventDefault();
        chooseKey(cell.dataset.key);
        $('formula').focus();
        $('formula').select();
      } else if (event.key === 'Delete' || event.key === 'Backspace') {
        event.preventDefault();
        chooseKey(cell.dataset.key);
        $('formula').value = '';
        applyEdit();
      } else if (event.key.length === 1 && !event.ctrlKey && !event.metaKey && !event.altKey) {
        event.preventDefault();
        chooseKey(cell.dataset.key);
        $('formula').value = event.key;
        $('formula').focus();
      }
    });
    $('formula').addEventListener('keydown', event => {
      if (event.key === 'Enter') {
        event.preventDefault();
        applyEdit();
        const key = state.selection?.key;
        if (key) $('sheet-grid').querySelector('[data-key="' + key + '"]')?.focus({preventScroll: true});
      } else if (event.key === 'Escape') {
        event.preventDefault();
        const key = state.selection?.key;
        if (key) {
          $('formula').value = valueAt(key);
          $('sheet-grid').querySelector('[data-key="' + key + '"]')?.focus({preventScroll: true});
        }
      }
    });
    $('apply-edit').addEventListener('click', applyEdit);
    $('undo').addEventListener('click', () => { commitPending(); undoEdit(); });
    $('correction-retry').addEventListener('click', () => state.correction?.retry());
    $('correction-use-file').addEventListener('click', () => state.correction?.resolve('remote'));
    $('correction-keep-mine').addEventListener('click', () => state.correction?.resolve('local'));
    $('exclude-row').addEventListener('click', toggleRow);
    $('clear').addEventListener('click', () => {
      commitPending();
      if (Object.keys(state.edits).length || state.excludedRows.length) commitEdits({}, []);
    });
    $('uncertain').addEventListener('click', nextUncertain);
    $('next-error').addEventListener('click', nextError);
    $('download').addEventListener('click', exportExcel);
    $('upload-button').addEventListener('click', () => $('upload-file').click());
    $('upload-file').addEventListener('change', event => uploadPdf(event.target.files[0]));
    document.addEventListener('keydown', event => {
      if (document.querySelector('dialog[open]')) return;
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'z' && !event.target.closest('input,textarea,[contenteditable]')) {
        if (state.undo.length) { event.preventDefault(); undoEdit(); }
      }
      if (event.key === 'Escape' && state.focus && !event.target.closest('input,textarea')) toggleFocus(state.focus);
    });
    const handle = $('sheet-resize');
    handle.addEventListener('pointerdown', event => {
      const y = event.clientY, height = $('sheet-scroll').clientHeight;
      handle.setPointerCapture(event.pointerId);
      const move = e => setSheetHeight(height + y - e.clientY);
      const end = () => {
        handle.removeEventListener('pointermove', move);
        handle.removeEventListener('pointerup', end);
        handle.removeEventListener('pointercancel', end);
      };
      handle.addEventListener('pointermove', move);
      handle.addEventListener('pointerup', end);
      handle.addEventListener('pointercancel', end);
    });
    handle.addEventListener('keydown', event => {
      if (event.key !== 'ArrowUp' && event.key !== 'ArrowDown') return;
      event.preventDefault();
      setSheetHeight($('sheet-scroll').clientHeight + (event.key === 'ArrowUp' ? 30 : -30));
    });
    window.addEventListener('resize', () => {
      clearTimeout(state.resizeTimer);
      state.resizeTimer = setTimeout(sizeViews, 100);
    });
    window.addEventListener('online', () => {
      for (const session of openCorrectionSessions) if (session.status === 'failed') session.retry();
    });
    window.addEventListener('focus', () => {
      const session = state.correction;
      if (session?.status === 'saved' && !session.running && !session.checking) session.retry();
    });
    window.addEventListener('storage', event => {
      const session = state.correction;
      if (event.key?.startsWith('lter-review-sync-v2:') && event.newValue === null && session?.status === 'saved' &&
          !session.running && !session.checking) session.retry();
    });
    window.addEventListener('beforeunload', event => {
      const key = state.selection?.key;
      const formulaDraft = validKey(key) && !$('formula').disabled && $('formula').value !== valueAt(key);
      const editor = state.tagEditor;
      const tagDraft = editor && ($('tag-input').value.trim() || editor.targets.some(target =>
        JSON.stringify(editor.drafts.get(reviewTargetId(target)) ?? []) !== JSON.stringify(tagEntry(target)?.tags ?? [])));
      if ([...openCorrectionSessions].some(session => session.sending || session.conflicts.size ||
          correctionDiff(session.base, session.desired).length) ||
          (state.review?.base && !sameReview(state.review.base, state.review.desired)) || state.difficultDrafts.size || formulaDraft || tagDraft) {
        event.preventDefault();
        event.returnValue = '';
      }
    });
  }
  async function start() {
    bindEvents();
    $('download').disabled = true;
    try {
      await loadCatalog();
      let last = null;
      try { last = (await getJson('/api/session')).lastDocumentId; }
      catch (error) { notice('Could not restore the last document. ' + error.message, true); }
      const selected = state.catalog.find(item => documentReady(item) && (item.id === last || item.baseline_id === last));
      const first = selected ?? state.catalog.find(item => documentReady(item) && isExample(item)) ?? state.catalog.find(documentReady);
      if (first) await loadDocument(first.id, first.baseline_id === last && last ? 'previous' : 'latest');
      else {
        activateAccuracy();
        notice(state.catalog.length ? 'Saved results are unavailable. Upload a PDF to process it.' : 'No documents are available. Upload a PDF to begin.');
      }
    } catch (error) {
      accuracy.navigating = false;
      renderAccuracy();
      notice(error.message, true);
    }
  }
  start();
}
