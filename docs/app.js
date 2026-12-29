const searchForm = document.querySelector('#search-form');
const queryInput = document.querySelector('#player-search');
const positionFilter = document.querySelector('#position-filter');
const yearFilter = document.querySelector('#year-filter');
const resultList = document.querySelector('#result-list');
const resultCount = document.querySelector('#result-count');
const detail = document.querySelector('#player-detail');

const number = value => value === null || value === undefined || value === '' || Number.isNaN(Number(value)) ? null : Number(value);
const show = (value, digits = 2) => number(value) === null ? '—' : Number(value).toFixed(digits);
const integer = value => number(value) === null ? '—' : Math.round(Number(value)).toLocaleString();
const yearText = value => number(value) === null ? '—' : String(Math.round(Number(value))); 
const safe = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let prospects = [];
let comparables = [];
let selectedId = '';

function buttonFor(player) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'result-item';
  button.dataset.playerId = String(player.nfl_id);
  button.setAttribute('aria-pressed', String(String(player.nfl_id) === selectedId));
  button.innerHTML = `<span class="result-main"><span>${safe(player.display_name)}</span><span class="position-pill">${safe(player.combine_position)}</span></span><span class="result-meta"><span>${safe(player.nfl_position || 'Position n/a')}</span><span>${safe(player.draft_year)} class</span></span>`;
  button.addEventListener('click', () => selectPlayer(player));
  return button;
}

function renderResults(query = '') {
  const term = query.trim().toLowerCase();
  const pos = positionFilter.value;
  const year = yearFilter.value;
  const matches = prospects.filter(player => (pos === 'ALL' || player.combine_position === pos) && (year === 'ALL' || String(player.draft_year) === year) && (!term || String(player.display_name).toLowerCase().includes(term) || String(player.nfl_id).includes(term))).sort((a,b) => Number(b.draft_year) - Number(a.draft_year) || String(a.display_name).localeCompare(String(b.display_name))).slice(0, 40);
  resultList.replaceChildren(...matches.map(buttonFor));
  resultCount.textContent = `${matches.length}${matches.length === 40 ? '+' : ''} shown`;
  if (!matches.length) {
    selectedId = '';
    detail.innerHTML = '<div class="empty-detail"><h3>No match</h3><p>Try a shorter name or an NFL ID.</p></div>';
    const empty = document.createElement('p');
    empty.className = 'no-comps';
    empty.style.padding = '12px 16px';
    empty.textContent = 'No matching prospects. Try a shorter name or NFL ID.';
    resultList.replaceChildren(empty);
  }
  if (!selectedId && matches.length) selectPlayer(matches[0], false);
  if (selectedId && !matches.some(p => String(p.nfl_id) === selectedId)) selectPlayer(matches[0], false);
  [...resultList.querySelectorAll('.result-item')].forEach(button => button.setAttribute('aria-pressed', String(button.dataset.playerId === selectedId)));
}

function metric(label, value, digits = 2) {
  const formatted = typeof value === 'string' ? value : show(value, digits);
  return `<div class="metric-row"><span>${safe(label)}</span><strong>${safe(formatted)}</strong></div>`;
}

function selectPlayer(player, updateButtons = true) {
  if (!player) return;
  selectedId = String(player.nfl_id);
  if (updateButtons) [...resultList.querySelectorAll('.result-item')].forEach(button => {
    button.setAttribute('aria-pressed', String(button.dataset.playerId === selectedId));
  });
  const plays = number(player.rookie_tracked_pass_plays);
  const roleLabel = player.combine_position === 'WR' ? 'Rookie routes' : 'Defensive plays';
  const roleValue = player.combine_position === 'WR' ? player.rookie_routes : player.rookie_defensive_plays;
  const coverageMetric = player.combine_position === 'DB' ? metric('Coverage assignments', player.rookie_coverage_assignments, 0) : ''; 
  const comparablesForPlayer = comparables.filter(row => String(row.prospect_id) === selectedId).sort((a,b) => Number(a.rank) - Number(b.rank));
  const compsHtml = comparablesForPlayer.length ? `<div class="table-scroll"><table class="comps-table"><thead><tr><th>Rank</th><th>Earlier profile</th><th>Year</th><th>Outcome score</th></tr></thead><tbody>${comparablesForPlayer.map(row => `<tr><td>${integer(row.rank)}</td><td>${safe(row.historical_comp)}</td><td>${yearText(row.historical_year)}</td><td>${show(row.historical_rookie_outcome_score)}</td></tr>`).join('')}</tbody></table></div>` : '<p class="no-comps">No earlier-class sensor matches are available.</p>';
  detail.innerHTML = `<div class="player-heading"><div><h3>${safe(player.display_name)}</h3><p>${safe(player.nfl_position || 'Position not listed')} · NFL ID ${safe(player.nfl_id)}</p><p class="value-note">Movement scores are relative within draft class and drill.</p></div><span class="player-year">${safe(player.combine_position)} / ${yearText(player.draft_year)}</span></div>
    <div class="metric-groups">
      <section class="metric-group"><h4>Combine profile</h4>${metric('40-yard dash', player.forty)}${metric('10-yard split', player.ten_yd_split)}${metric('Braking', player.position_braking_rate)}${metric('Re-acceleration', player.position_reaccel_rate)}${metric('Path efficiency', player.position_path_efficiency)}${metric('Direction change', player.position_turn_total, 1)}</section>
      <section class="metric-group"><h4>Rookie sample</h4>${metric(roleLabel, roleValue, 0)}${metric('Tracked pass plays', plays, 0)}${coverageMetric}${metric('Rookie outcome score', player.outcome_score)}</section>
      <section class="metric-group"><h4>Game movement median</h4>${metric('Braking', player.game_braking_rate)}${metric('Re-acceleration', player.game_reaccel_rate)}${metric('Path efficiency', player.game_path_efficiency)}${metric('Direction change', player.game_turn_total, 1)}</section>
    </div>
    <h4 class="comps-title">Closest earlier-class sensor profiles</h4>${compsHtml}
    <p class="no-comps">${plays === null || plays === 0 ? 'No qualifying rookie pass-play tracking is available for this player.' : `Movement medians use ${integer(plays)} qualifying rookie pass plays.`}</p>`;
}

searchForm.addEventListener('submit', event => { event.preventDefault(); renderResults(queryInput.value); });
queryInput.addEventListener('input', () => renderResults(queryInput.value));
positionFilter.addEventListener('change', () => renderResults(queryInput.value));
yearFilter.addEventListener('change', () => renderResults(queryInput.value));

Promise.all([
  fetch('data/prospects.json').then(response => { if (!response.ok) throw new Error('Prospect data could not be loaded.'); return response.json(); }),
  fetch('data/comparables.json').then(response => { if (!response.ok) throw new Error('Comparable data could not be loaded.'); return response.json(); })
]).then(([players, comps]) => {
  prospects = players;
  comparables = comps;
  resultCount.textContent = `${prospects.length} prospects`;
  renderResults('');
}).catch(error => {
  resultCount.textContent = 'Unavailable';
  resultList.innerHTML = `<p class="no-comps" style="padding:12px 16px">${safe(error.message)} Open the source notebook for the complete analysis.</p>`;
});
