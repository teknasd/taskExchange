/**
 * TaskExchange Board — client-side app
 *
 * Responsibilities:
 *  - Fetch all tasks on load and render Kanban board
 *  - Connect SSE stream to move cards in real time
 *  - Poll /api/tasks every 10s as fallback
 *  - Provide "New Task" modal form
 *  - Task action buttons on each card
 */

'use strict';

// ── State ────────────────────────────────────────────────────────────────────
const state = {
  tasks: {},           // { [task_id]: taskRow }
  sseConnected: false,
  openDrawerTaskId: null,
};

// ── DOM refs ─────────────────────────────────────────────────────────────────
const board           = document.getElementById('board');
const modalBackdrop   = document.getElementById('modalBackdrop');
const taskForm        = document.getElementById('taskForm');
const btnAddTask      = document.getElementById('btnAddTask');
const btnModalClose   = document.getElementById('btnModalClose');
const btnCancel       = document.getElementById('btnCancel');
const btnRefresh      = document.getElementById('btnRefresh');
const sseStatusEl     = document.getElementById('sseStatus');
const toastArea       = document.getElementById('toastArea');

const COLUMNS = ['queued', 'planning', 'awaiting_approval', 'auctioned', 'in_progress', 'subtasking', 'needs_input', 'verifying', 'completed', 'failed', 'blocked_by_permission', 'cancelled', 'archived'];

// ── Utilities ────────────────────────────────────────────────────────────────

function truncate(str, n) {
  if (!str) return '';
  return str.length > n ? str.slice(0, n - 1) + '…' : str;
}

function fmt(val, digits = 3) {
  const n = parseFloat(val);
  return isNaN(n) ? '—' : n.toFixed(digits);
}

function toast(msg, type = 'info', duration = 3500) {
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.textContent = msg;
  toastArea.appendChild(el);
  setTimeout(() => el.remove(), duration);
}

// ── SSE connection ────────────────────────────────────────────────────────────

function connectSSE() {
  const es = new EventSource('/api/events');

  es.onopen = () => {
    sseStatusEl.className = 'sse-status connected';
    sseStatusEl.querySelector('.sse-label').textContent = 'Live';
    state.sseConnected = true;
  };

  es.onerror = () => {
    sseStatusEl.className = 'sse-status error';
    sseStatusEl.querySelector('.sse-label').textContent = 'Reconnecting…';
    state.sseConnected = false;
    // Browser auto-reconnects EventSource
  };

  es.onmessage = (e) => {
    let event;
    try { event = JSON.parse(e.data); } catch (_) { return; }
    handleSSEEvent(event);
  };
}

function handleSSEEvent(event) {
  const { type, task_id } = event;

  if (type === 'task_created') {
    // Fetch just the new task and render it
    fetchTask(task_id).then(task => {
      if (task) {
        state.tasks[task_id] = task;
        renderCard(task, true);
        updateCounts();
        toast(`Task created: ${truncate(task.title, 50)}`, 'success');
      }
    });
    return;
  }

  if (type === 'task_deleted') {
    delete state.tasks[task_id];
    removeCardFromDOM(task_id);
    updateCounts();
    refreshEmptyPlaceholders();
    if (state.openDrawerTaskId === task_id) closeDrawer();
    toast('Task deleted', 'info');
    return;
  }

  if (type === 'state_change') {
    const { state: newState, winner_agent_id, score, actual_cost_usd } = event;
    const existing = state.tasks[task_id];
    if (existing) {
      // Update in-memory state
      const updated = { ...existing, state: newState };
      if (winner_agent_id) updated.winner_agent_id = winner_agent_id;
      if (score != null) updated.score = score;
      if (actual_cost_usd != null) updated.actual_cost_usd = actual_cost_usd;
      state.tasks[task_id] = updated;
      moveCard(task_id, newState, updated);
      updateCounts();
    } else {
      // Unknown task — full refresh
      fetchTask(task_id).then(task => {
        if (task) {
          state.tasks[task_id] = task;
          renderCard(task, true);
          updateCounts();
        }
      });
    }

    if (state.openDrawerTaskId === task_id && ['awaiting_approval', 'needs_input', 'verifying', 'completed', 'failed', 'blocked_by_permission'].includes(newState)) {
      // Completion details arrive just after the state event; refetch shortly.
      setTimeout(() => refreshOpenDrawer(task_id), 500);
    }
    return;
  }

  if (['execution_event', 'needs_input', 'question_answered', 'task_output', 'artifact_created'].includes(type) && state.openDrawerTaskId === task_id) {
    refreshOpenDrawer(task_id);
  }
}

// ── API calls ─────────────────────────────────────────────────────────────────

async function fetchAllTasks() {
  const res = await fetch('/api/tasks');
  if (!res.ok) throw new Error('Failed to fetch tasks');
  return res.json();
}

async function fetchTask(taskId) {
  const res = await fetch(`/api/tasks/${taskId}`);
  if (!res.ok) return null;
  return res.json();
}

async function apiRunTask(taskId) {
  const res = await fetch(`/api/tasks/${taskId}/run`, { method: 'POST' });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

async function apiResetTask(taskId) {
  const res = await fetch(`/api/tasks/${taskId}/reset`, { method: 'POST' });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

async function apiCancelTask(taskId) {
  const res = await fetch(`/api/tasks/${taskId}/cancel`, { method: 'POST' });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

async function apiArchiveTask(taskId) {
  const res = await fetch(`/api/tasks/${taskId}/archive`, { method: 'POST' });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

async function apiDeleteTask(taskId) {
  const res = await fetch(`/api/tasks/${taskId}`, { method: 'DELETE' });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

async function apiAnswerQuestion(taskId, questionId, answer) {
  const res = await fetch(`/api/tasks/${taskId}/questions/${questionId}/answer`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ answer }),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

async function apiResumeTask(taskId) {
  const res = await fetch(`/api/tasks/${taskId}/resume`, { method: 'POST' });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

async function apiApprovePlan(taskId) {
  const res = await fetch(`/api/tasks/${taskId}/approve-plan`, { method: 'POST' });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

async function apiRejectPlan(taskId) {
  const res = await fetch(`/api/tasks/${taskId}/reject-plan`, { method: 'POST' });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

async function apiCreateTask(payload) {
  const res = await fetch('/api/tasks', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `HTTP ${res.status}`);
  }
  return res.json();
}

// ── Rendering ────────────────────────────────────────────────────────────────

function buildCard(task) {
  const card = document.createElement('div');
  card.className = 'task-card';
  card.dataset.id = task.id;
  card.dataset.state = task.state;
  card.setAttribute('role', 'button');
  card.setAttribute('tabindex', '0');
  card.setAttribute('aria-label', `Task: ${task.title || task.id}`);

  const caps = (() => {
    try { return JSON.parse(task.required_capabilities || '[]'); }
    catch (_) { return []; }
  })();

  const agentHTML = task.winner_agent_id
    ? `<div class="card-agent">
        <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/>
          <circle cx="12" cy="7" r="4"/>
        </svg>
        ${escHtml(task.winner_agent_id)}
       </div>`
    : '';

  const metricsHTML = (task.score || task.actual_cost_usd)
    ? `<div class="card-metrics">
        ${task.score ? `<span class="metric"><strong>Score</strong> ${fmt(task.score, 2)}</span>` : ''}
        ${task.actual_cost_usd ? `<span class="metric"><strong>Cost</strong> $${fmt(task.actual_cost_usd, 4)}</span>` : ''}
        ${task.actual_latency_s ? `<span class="metric"><strong>Latency</strong> ${fmt(task.actual_latency_s, 1)}s</span>` : ''}
       </div>`
    : '';

  const isRunning = ['in_progress', 'auctioned', 'subtasking', 'verifying', 'planning'].includes(task.state);
  const isQueued  = task.state === 'queued';
  const isDone    = ['completed', 'failed', 'blocked_by_permission', 'cancelled', 'archived'].includes(task.state);
  const isCompleted = task.state === 'completed';
  const isFailed = task.state === 'failed';
  const isArchived = task.state === 'archived';
  const canArchive = isCompleted || isFailed;
  const canRerun = isQueued || ['completed', 'failed', 'blocked_by_permission', 'cancelled'].includes(task.state);
  const canReset = ['failed', 'blocked_by_permission', 'cancelled'].includes(task.state);
  const needsInput = task.state === 'needs_input';
  const awaitingApproval = task.state === 'awaiting_approval';

  card.innerHTML = `
    <div class="card-title">${escHtml(truncate(task.title, 80))}</div>
    <div class="card-badges">
      <span class="badge badge-type">${escHtml(task.task_type)}</span>
      ${caps.slice(0, 3).map(c => `<span class="badge badge-cap">${escHtml(c)}</span>`).join('')}
    </div>
    ${agentHTML}
    ${metricsHTML}
    <div class="card-actions">
      ${awaitingApproval ? `<button class="btn-run btn-approve-plan" data-id="${escHtml(task.id)}">Approve</button>` : canRerun ? `<button class="btn-run" data-id="${escHtml(task.id)}" ${isRunning ? 'disabled' : ''}>
        ${isQueued ? '▶ Run' : '▶ Re-run'}
      </button>` : needsInput ? `<button class="btn-run" data-id="${escHtml(task.id)}" disabled>Needs input</button>` : `<button class="btn-run" data-id="${escHtml(task.id)}" disabled>Running…</button>`}
      ${isRunning ? `<button class="btn-reset btn-cancel" data-id="${escHtml(task.id)}">Cancel</button>` : ''}
      ${canReset ? `<button class="btn-reset btn-reset-task" data-id="${escHtml(task.id)}">↩ Reset</button>` : ''}
      ${canArchive ? `<button class="btn-reset btn-archive" data-id="${escHtml(task.id)}">Archive</button>` : ''}
      ${(canArchive || isArchived) ? `<button class="btn-reset btn-delete" data-id="${escHtml(task.id)}">Delete</button>` : ''}
    </div>
  `;

  // Attach event listeners
  const btnRun = card.querySelector('.btn-run');
  if (btnRun && !btnRun.disabled && !btnRun.classList.contains('btn-approve-plan')) {
    btnRun.addEventListener('click', (e) => { e.stopPropagation(); onRunTask(task.id, btnRun); });
  }
  const btnReset = card.querySelector('.btn-reset-task');
  if (btnReset) {
    btnReset.addEventListener('click', (e) => { e.stopPropagation(); onResetTask(task.id); });
  }
  const btnApprove = card.querySelector('.btn-approve-plan');
  if (btnApprove) {
    btnApprove.addEventListener('click', (e) => { e.stopPropagation(); onApprovePlan(task.id); });
  }
  const btnCancelTask = card.querySelector('.btn-cancel');
  if (btnCancelTask) {
    btnCancelTask.addEventListener('click', (e) => { e.stopPropagation(); onCancelTask(task.id); });
  }
  const btnArchive = card.querySelector('.btn-archive');
  if (btnArchive) {
    btnArchive.addEventListener('click', (e) => { e.stopPropagation(); onArchiveTask(task.id); });
  }
  const btnDelete = card.querySelector('.btn-delete');
  if (btnDelete) {
    btnDelete.addEventListener('click', (e) => { e.stopPropagation(); onDeleteTask(task.id); });
  }

  // Click anywhere on the card body opens the detail drawer
  card.addEventListener('click', () => openDrawer(task.id));
  card.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openDrawer(task.id); }
  });

  return card;
}

function escHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function renderCard(task, animated = false) {
  const colBody = document.getElementById(`col-${task.state}`);
  if (!colBody) return;

  // Remove existing card if present
  removeCardFromDOM(task.id);

  const card = buildCard(task);
  if (!animated) card.style.animationDuration = '0s';
  colBody.prepend(card);
  refreshEmptyPlaceholders();
}

function removeCardFromDOM(taskId) {
  const existing = document.querySelector(`.task-card[data-id="${taskId}"]`);
  if (existing) existing.remove();
}

function moveCard(taskId, newState, updatedTask) {
  removeCardFromDOM(taskId);
  const colBody = document.getElementById(`col-${newState}`);
  if (!colBody) return;
  const card = buildCard(updatedTask);
  colBody.prepend(card);
  refreshEmptyPlaceholders();
}

function renderBoard(tasks) {
  // Clear all columns
  COLUMNS.forEach(s => {
    const el = document.getElementById(`col-${s}`);
    if (el) el.innerHTML = '';
  });

  // Sort: newest updated_at first
  tasks.sort((a, b) => (b.updated_at || '').localeCompare(a.updated_at || ''));

  tasks.forEach(t => {
    state.tasks[t.id] = t;
    renderCard(t, false);
  });

  updateCounts();
  refreshEmptyPlaceholders();
}

function updateCounts() {
  const counts = {};
  COLUMNS.forEach(s => { counts[s] = 0; });
  Object.values(state.tasks).forEach(t => {
    if (counts[t.state] != null) counts[t.state]++;
  });
  COLUMNS.forEach(s => {
    const el = document.getElementById(`count-${s}`);
    if (el) el.textContent = counts[s];
  });
}

function refreshEmptyPlaceholders() {
  COLUMNS.forEach(s => {
    const col = document.getElementById(`col-${s}`);
    if (!col) return;
    const hasCards = col.querySelector('.task-card');
    const existing = col.querySelector('.col-empty');
    if (!hasCards && !existing) {
      const ph = document.createElement('div');
      ph.className = 'col-empty';
      ph.textContent = 'No tasks here';
      col.appendChild(ph);
    } else if (hasCards && existing) {
      existing.remove();
    }
  });
}

// ── Card actions ─────────────────────────────────────────────────────────────

async function onRunTask(taskId, btn) {
  btn.disabled = true;
  btn.textContent = 'Dispatching…';
  try {
    await apiRunTask(taskId);
    toast('Task dispatched to engine', 'success');
  } catch (err) {
    toast(`Run failed: ${err.message}`, 'error');
    btn.disabled = false;
    btn.textContent = '▶ Run';
  }
}

async function onResetTask(taskId) {
  try {
    const result = await apiResetTask(taskId);
    const task = state.tasks[taskId];
    if (task) {
      const updated = { ...task, state: 'queued' };
      state.tasks[taskId] = updated;
      moveCard(taskId, 'queued', updated);
      updateCounts();
    }
    toast('Task reset to queued', 'info');
  } catch (err) {
    toast(`Reset failed: ${err.message}`, 'error');
  }
}

async function onApprovePlan(taskId) {
  try {
    await apiApprovePlan(taskId);
    toast('Plan approved and dispatched', 'success');
    setTimeout(loadBoard, 500);
  } catch (err) {
    toast(`Approve failed: ${err.message}`, 'error');
  }
}

async function onCancelTask(taskId) {
  try {
    await apiCancelTask(taskId);
    toast('Task cancellation requested', 'info');
    setTimeout(loadBoard, 500);
  } catch (err) {
    toast(`Cancel failed: ${err.message}`, 'error');
  }
}

async function onArchiveTask(taskId) {
  try {
    await apiArchiveTask(taskId);
    const task = state.tasks[taskId];
    if (task) {
      const updated = { ...task, state: 'archived' };
      state.tasks[taskId] = updated;
      moveCard(taskId, 'archived', updated);
      updateCounts();
    }
    toast('Task archived', 'info');
  } catch (err) {
    toast(`Archive failed: ${err.message}`, 'error');
  }
}

async function onDeleteTask(taskId) {
  const ok = window.confirm('Delete this task from the board? Workspace files will be left on disk.');
  if (!ok) return;
  try {
    await apiDeleteTask(taskId);
    delete state.tasks[taskId];
    removeCardFromDOM(taskId);
    updateCounts();
    refreshEmptyPlaceholders();
    if (state.openDrawerTaskId === taskId) closeDrawer();
    toast('Task deleted', 'info');
  } catch (err) {
    toast(`Delete failed: ${err.message}`, 'error');
  }
}

// ── New Task Modal ────────────────────────────────────────────────────────────

function openModal() {
  taskForm.reset();
  document.getElementById('errDescription').hidden = true;
  modalBackdrop.hidden = false;
  document.getElementById('fDescription').focus();
}

function closeModal() {
  modalBackdrop.hidden = true;
  resetSubmitBtn();
}

function resetSubmitBtn() {
  document.getElementById('submitLabel').hidden = false;
  document.getElementById('submitSpinner').hidden = true;
  document.getElementById('btnSubmitTask').disabled = false;
}

btnAddTask.addEventListener('click', openModal);
btnModalClose.addEventListener('click', closeModal);
btnCancel.addEventListener('click', closeModal);

modalBackdrop.addEventListener('click', (e) => {
  if (e.target === modalBackdrop) closeModal();
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && !modalBackdrop.hidden) closeModal();
});

taskForm.addEventListener('submit', async (e) => {
  e.preventDefault();

  const desc = document.getElementById('fDescription').value.trim();
  if (!desc) {
    document.getElementById('errDescription').hidden = false;
    document.getElementById('fDescription').focus();
    return;
  }
  document.getElementById('errDescription').hidden = true;

  const capsRaw = document.getElementById('fCaps').value;
  const caps = capsRaw
    ? capsRaw.split(',').map(s => s.trim()).filter(Boolean)
    : [];

  const payload = {
    title:                 document.getElementById('fTitle').value.trim(),
    description:           desc,
    mode:                  document.getElementById('fMode').value,
    task_type:             document.getElementById('fType').value,
    required_capabilities: caps,
    max_budget:            parseFloat(document.getElementById('fBudget').value) || 1.0,
    max_latency:           parseFloat(document.getElementById('fLatency').value) || 30.0,
    min_confidence:        0.0,
  };

  // Show spinner
  document.getElementById('submitLabel').hidden = true;
  document.getElementById('submitSpinner').hidden = false;
  document.getElementById('btnSubmitTask').disabled = true;

  try {
    await apiCreateTask(payload);
    closeModal();
    // SSE event will trigger card render; do a full refresh as fallback
    setTimeout(loadBoard, 800);
  } catch (err) {
    toast(`Failed to create task: ${err.message}`, 'error');
    resetSubmitBtn();
  }
});

// ── Initial load & polling ────────────────────────────────────────────────────

async function loadBoard() {
  try {
    const tasks = await fetchAllTasks();
    renderBoard(tasks);
  } catch (err) {
    console.error('Board load error:', err);
    toast('Could not load tasks', 'error');
  }
}

btnRefresh.addEventListener('click', () => {
  loadBoard();
  toast('Board refreshed', 'info', 1500);
});

// Polling fallback every 10 seconds
setInterval(async () => {
  try {
    const tasks = await fetchAllTasks();
    tasks.forEach(t => {
      state.tasks[t.id] = t;
    });
    renderBoard(tasks);
  } catch (_) { /* silent */ }
}, 10_000);

// ── Task Detail Drawer ────────────────────────────────────────────────────────

const drawerBackdrop   = document.getElementById('drawerBackdrop');
const drawer           = document.getElementById('drawer');
const drawerTitle      = document.getElementById('drawerTitle');
const drawerStateBadge = document.getElementById('drawerStateBadge');
const drawerBody       = document.getElementById('drawerBody');
const btnDrawerClose   = document.getElementById('btnDrawerClose');
const drawerResizeHandle = document.getElementById('drawerResizeHandle');
const DRAWER_WIDTH_KEY = 'taskexchange.drawer.width';
const DRAWER_MIN_WIDTH = 420;
const DRAWER_MAX_VW = 0.92;

function clampDrawerWidth(width) {
  const maxWidth = Math.max(DRAWER_MIN_WIDTH, Math.floor(window.innerWidth * DRAWER_MAX_VW));
  return Math.min(Math.max(width, DRAWER_MIN_WIDTH), maxWidth);
}

function setDrawerWidth(width) {
  const next = clampDrawerWidth(width);
  drawer.style.setProperty('--drawer-width', `${next}px`);
  return next;
}

function restoreDrawerWidth() {
  const saved = parseInt(localStorage.getItem(DRAWER_WIDTH_KEY) || '', 10);
  setDrawerWidth(Number.isFinite(saved) ? saved : 520);
}

function openDrawer(taskId) {
  restoreDrawerWidth();
  state.openDrawerTaskId = taskId;
  // Show drawer immediately with a loading state
  drawerTitle.textContent = 'Loading…';
  drawerStateBadge.textContent = '';
  drawerStateBadge.className = 'drawer-state-badge';
  drawerBody.innerHTML = '<div class="drawer-loading"><span class="spinner"></span> Loading…</div>';

  drawerBackdrop.classList.add('is-open');
  drawer.classList.add('is-open');

  fetchDetail(taskId).then(detail => {
    if (!detail) {
      drawerBody.innerHTML = '<p class="no-data">Could not load task details.</p>';
      return;
    }
    renderDetail(detail);
  }).catch(err => {
    drawerBody.innerHTML = `<p class="no-data">Error: ${escHtml(err.message)}</p>`;
  });
}

function closeDrawer() {
  state.openDrawerTaskId = null;
  drawer.classList.remove('is-open');
  drawerBackdrop.classList.remove('is-open');
}

function refreshOpenDrawer(taskId) {
  if (state.openDrawerTaskId !== taskId || !drawer.classList.contains('is-open')) return;
  fetchDetail(taskId).then(detail => {
    if (detail && state.openDrawerTaskId === taskId) renderDetail(detail);
  }).catch(() => {});
}

btnDrawerClose.addEventListener('click', closeDrawer);
drawerBackdrop.addEventListener('click', closeDrawer);
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && drawer.classList.contains('is-open')) closeDrawer();
});
window.addEventListener('resize', () => {
  const current = drawer.getBoundingClientRect().width || 520;
  localStorage.setItem(DRAWER_WIDTH_KEY, String(setDrawerWidth(current)));
});

if (drawerResizeHandle) {
  drawerResizeHandle.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    drawer.classList.add('is-resizing');
    drawerResizeHandle.setPointerCapture(e.pointerId);
  });
  drawerResizeHandle.addEventListener('pointermove', (e) => {
    if (!drawer.classList.contains('is-resizing')) return;
    const width = window.innerWidth - e.clientX;
    setDrawerWidth(width);
  });
  drawerResizeHandle.addEventListener('pointerup', (e) => {
    if (!drawer.classList.contains('is-resizing')) return;
    drawer.classList.remove('is-resizing');
    localStorage.setItem(DRAWER_WIDTH_KEY, String(Math.round(drawer.getBoundingClientRect().width)));
    drawerResizeHandle.releasePointerCapture(e.pointerId);
  });
  drawerResizeHandle.addEventListener('pointercancel', () => {
    drawer.classList.remove('is-resizing');
  });
}

async function fetchDetail(taskId) {
  try {
    const res = await fetch(`/api/tasks/${taskId}/detail`);
    if (!res.ok) return null;
    return res.json();
  } catch (_) { return null; }
}

// State label map
const STATE_LABELS = {
  queued:      'Todo',
  planning:    'Planning',
  awaiting_approval: 'Awaiting Approval',
  auctioned:   'Auctioned',
  in_progress: 'In Progress',
  subtasking:  'Subtasking',
  needs_input: 'Needs Input',
  verifying:   'Verifying',
  completed:   'Completed',
  failed:      'Failed',
  blocked_by_permission: 'Blocked',
  cancelled:   'Cancelled',
  archived:    'Archived',
};

function renderDetail(detail) {
  const { task, payload, last_run, winner_profile, events = [], questions = [], open_question = null, artifacts = [] } = detail;
  const stateRaw = task.state || 'queued';

  // Update header
  drawerTitle.textContent = task.title || 'Task Detail';
  drawerStateBadge.textContent = STATE_LABELS[stateRaw] || stateRaw;
  drawerStateBadge.className = `drawer-state-badge state-${stateRaw}`;

  const chatSections = [];
  const detailSections = [];

  // ── Description ──────────────────────────────────────────────────────────
  chatSections.push(section('User Request',
    `<div class="chat-message role-user"><div class="chat-avatar">You</div><div class="chat-bubble">${escHtml(payload.description || task.description || '—')}</div></div>`
  ));

  // ── Execution Summary ─────────────────────────────────────────────────────
  const winner = task.winner_agent_id || (last_run?.winner?.profile_name) || '';
  const modelId = winner_profile?.model_id || last_run?.winner?.model_id || '—';
  const provider = winner_profile?.provider || last_run?.winner?.provider || '—';
  const execCalls = last_run?.execution?.execution_calls ?? task.stage_count ?? '—';
  const score = task.score ? task.score.toFixed(3) : (last_run?.result?.score?.toFixed(3) ?? '—');
  const costUsd = task.actual_cost_usd ? `$${task.actual_cost_usd.toFixed(5)}` : (last_run?.result?.actual_cost_usd != null ? `$${last_run.result.actual_cost_usd.toFixed(5)}` : '—');
  const latency = task.actual_latency_s ? `${task.actual_latency_s.toFixed(2)}s` : (last_run?.result?.actual_latency_s != null ? `${last_run.result.actual_latency_s.toFixed(2)}s` : '—');

  // Fabrication flag
  const fabrication = last_run?.credibility_audit?.likely_fabrication;
  const fabHtml = fabrication
    ? `<div class="fabrication-warning">⚠ Fabrication detected — agent may have generated stats without accessing the source. Reputation penalised.</div>`
    : '';

  detailSections.push(section('Execution Summary', `
    <div class="summary-grid">
      <div class="summary-item wide">
        <div class="summary-label">Winner Agent</div>
        <div class="summary-value">${escHtml(winner || '—')}</div>
        ${winner_profile?.description ? `<div class="summary-sub">${escHtml(winner_profile.description)}</div>` : ''}
      </div>
      <div class="summary-item">
        <div class="summary-label">Model</div>
        <div class="summary-value" style="font-size:11px;font-family:monospace">${escHtml(modelId)}</div>
        <div class="summary-sub">${escHtml(provider)}</div>
      </div>
      <div class="summary-item">
        <div class="summary-label">LLM Calls</div>
        <div class="summary-value">${escHtml(String(execCalls))}</div>
      </div>
      <div class="summary-item">
        <div class="summary-label">Score</div>
        <div class="summary-value">${escHtml(String(score))}</div>
      </div>
      <div class="summary-item">
        <div class="summary-label">Total Cost</div>
        <div class="summary-value">${escHtml(costUsd)}</div>
      </div>
      <div class="summary-item">
        <div class="summary-label">Latency</div>
        <div class="summary-value">${escHtml(latency)}</div>
      </div>
      ${task.subtask_count > 0 ? `
      <div class="summary-item">
        <div class="summary-label">Subtasks</div>
        <div class="summary-value">${task.subtask_count}</div>
        ${task.failed_subtasks > 0 ? `<div class="summary-sub" style="color:#E74C3C">${task.failed_subtasks} failed</div>` : ''}
      </div>` : ''}
    </div>
    ${fabHtml}
  `));

  const contractVerdict = last_run?.contract_verdict || last_run?.result?.contract_verdict || null;
  if (stateRaw === 'failed' && contractVerdict?.reasons?.length) {
    chatSections.push(section('Why This Failed', `
      <div class="failure-reason-box">
        <div class="failure-reason-title">Contract verdict: ${escHtml(contractVerdict.status || 'failed')}</div>
        <ul>
          ${contractVerdict.reasons.map(r => `<li>${escHtml(r)}</li>`).join('')}
        </ul>
      </div>
    `));
  }

  // ── Agent Profile ─────────────────────────────────────────────────────────
  if (winner_profile) {
    const caps = (winner_profile.specs?.capabilities || [])
      .map(c => `<span class="badge badge-cap">${escHtml(c)}</span>`).join('');
    detailSections.push(section('Agent Profile', `
      <div class="agent-box">
        <div class="agent-name">${escHtml(winner_profile.profile_name)}</div>
        ${winner_profile.description ? `<div class="agent-desc">${escHtml(winner_profile.description)}</div>` : ''}
        <div class="agent-model">${escHtml(winner_profile.model_id)}</div>
        ${caps ? `<div class="agent-caps">${caps}</div>` : ''}
      </div>
      <div class="summary-grid" style="margin-top:10px">
        <div class="summary-item">
          <div class="summary-label">Reputation</div>
          <div class="summary-value">${winner_profile.stats?.reputation?.toFixed(3) ?? '—'}</div>
        </div>
        <div class="summary-item">
          <div class="summary-label">Success Rate</div>
          <div class="summary-value">${winner_profile.stats?.success_rate != null ? (winner_profile.stats.success_rate * 100).toFixed(1) + '%' : '—'}</div>
        </div>
        <div class="summary-item">
          <div class="summary-label">Tasks Run</div>
          <div class="summary-value">${winner_profile.stats?.task_count ?? '—'}</div>
        </div>
        <div class="summary-item">
          <div class="summary-label">Cost/1M in</div>
          <div class="summary-value">$${winner_profile.specs?.cost_per_1m_input_tokens?.toFixed(2) ?? '—'}</div>
        </div>
      </div>
    `));
  }

  // ── Live Execution Cockpit ───────────────────────────────────────────────
  chatSections.push(section('Chat', renderCockpit(events, questions, open_question, task.id)));
  if (stateRaw === 'awaiting_approval') {
    chatSections.push(section('Plan Approval', `
      <div class="question-card">
        <div class="question-title">Plan is ready</div>
        <div class="question-body">Approve to convert this task to agent mode and execute it, or reject to close it.</div>
        <div class="question-actions">
          <button class="btn-secondary" id="btnRejectPlan" data-task-id="${escHtml(task.id)}">Reject</button>
          <button class="btn-primary" id="btnApprovePlanDrawer" data-task-id="${escHtml(task.id)}">Approve & Run</button>
        </div>
      </div>
    `));
  }
  if (stateRaw === 'completed' || stateRaw === 'failed' || stateRaw === 'archived') {
    chatSections.push(section('Task Management', `
      <div class="question-card task-management-card">
        <div class="question-title">${stateRaw === 'archived' ? 'Archived task actions' : 'Task actions'}</div>
        <div class="question-body">Archive keeps this task on the board for reference. Delete removes its board metadata and source task JSON, but leaves workspace files on disk.</div>
        <div class="question-actions">
          ${stateRaw === 'completed' || stateRaw === 'failed' ? `<button class="btn-secondary" id="btnArchiveTaskDrawer" data-task-id="${escHtml(task.id)}">Archive</button>` : ''}
          <button class="btn-secondary danger" id="btnDeleteTaskDrawer" data-task-id="${escHtml(task.id)}">Delete</button>
        </div>
      </div>
    `));
  }

  // ── Artifacts ────────────────────────────────────────────────────────────
  chatSections.push(section('Artifacts', renderArtifacts(artifacts, contractVerdict)));

  // ── Output ────────────────────────────────────────────────────────────────
  const outputText = task.output_text || last_run?.result?.output_text || '';
  chatSections.push(section('Output', outputText
    ? `<div class="chat-message role-agent"><div class="chat-avatar">Agent</div><div class="chat-bubble output-chat">${escHtml(outputText)}</div></div>`
    : `<div class="output-box output-empty">No output yet${stateRaw === 'queued' ? ' — task has not been run' : ''}.${stateRaw === 'failed' ? ' Task failed, check the timeline for details.' : ''}</div>`
  ));

  // ── Stage Pipeline ────────────────────────────────────────────────────────
  const stages = last_run?.stage_traces || [];
  if (stages.length > 0) {
    const pipelineHtml = stages.map((s, i) => {
      const cls = s.status === 'completed' ? 'completed' : s.status === 'skipped' ? 'skipped' : 'failed';
      const icon = s.status === 'completed' ? '✓' : s.status === 'skipped' ? '—' : '✗';
      return (i > 0 ? '<span class="stage-arrow">→</span>' : '') +
        `<span class="stage-pill ${cls}">${icon} ${escHtml(s.stage)}</span>`;
    }).join('');

    const tableRows = stages.map(s => `
      <tr>
        <td class="stage-name">${escHtml(s.stage)}</td>
        <td class="stage-status-${s.status === 'completed' ? 'ok' : s.status === 'skipped' ? 'skip' : 'fail'}">${escHtml(s.status)}</td>
        <td>${escHtml(s.winner_agent_id || '—')}</td>
        <td>$${(s.actual_cost_usd || 0).toFixed(5)}</td>
        <td>${(s.actual_latency_s || 0).toFixed(2)}s</td>
        <td>${s.execution_calls ?? '—'}</td>
      </tr>
    `).join('');

    detailSections.push(section('Stage Pipeline', `
      <div class="stage-pipeline">${pipelineHtml}</div>
      <table class="stage-table">
        <thead>
          <tr>
            <th>Stage</th><th>Status</th><th>Agent</th><th>Cost</th><th>Latency</th><th>Calls</th>
          </tr>
        </thead>
        <tbody>${tableRows}</tbody>
      </table>
    `));
  }

  // ── Subtask Runs ──────────────────────────────────────────────────────────
  const subtasks = last_run?.subtask_runs || [];
  if (subtasks.length > 0) {
    const rows = subtasks.map(s => `
      <tr>
        <td class="stage-name">${escHtml(s.task_type)}</td>
        <td class="stage-status-${s.status === 'success' ? 'ok' : 'fail'}">${escHtml(s.status)}</td>
        <td>${escHtml(s.winner_agent_id || '—')}</td>
        <td>${s.score?.toFixed(3) ?? '—'}</td>
        <td>$${(s.actual_cost_usd || 0).toFixed(5)}</td>
        ${s.likely_fabrication ? '<td style="color:#E74C3C">⚠ fabricated</td>' : '<td>—</td>'}
      </tr>
    `).join('');
    detailSections.push(section('Subtask Runs', `
      <table class="stage-table">
        <thead><tr><th>Type</th><th>Status</th><th>Agent</th><th>Score</th><th>Cost</th><th>Flags</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    `));
  }

  // ── Bids (auction) ────────────────────────────────────────────────────────
  const bids = last_run?.bids || [];
  if (bids.length > 0) {
    const rows = bids.map(b => {
      const isWinner = b.agent_id === (last_run?.winner?.profile_name);
      return `<tr ${isWinner ? 'style="background:rgba(108,142,245,.07)"' : ''}>
        <td class="stage-name">${escHtml(b.agent_id)}${isWinner ? ' <span style="color:#6C8EF5;font-size:10px">WINNER</span>' : ''}</td>
        <td>${(b.confidence * 100).toFixed(0)}%</td>
        <td>$${b.cost_estimate_usd?.toFixed(4) ?? '—'}</td>
        <td>${b.latency_estimate_s?.toFixed(1) ?? '—'}s</td>
      </tr>`;
    }).join('');
    detailSections.push(section(`Auction Bids (${bids.length} agents)`, `
      <table class="stage-table">
        <thead><tr><th>Agent</th><th>Confidence</th><th>Est. Cost</th><th>Est. Latency</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    `));
  }

  // ── State Timeline ────────────────────────────────────────────────────────
  const history = payload.state_history || [];
  if (history.length > 0) {
    const items = history.map(h => {
      const st = h.state || 'queued';
      const ts = h.timestamp_utc ? new Date(h.timestamp_utc).toLocaleString() : '';
      const extras = [
        h.winner_agent_id ? `Agent: ${h.winner_agent_id}` : '',
        h.last_score != null ? `Score: ${h.last_score.toFixed(3)}` : '',
        h.last_actual_cost_usd != null ? `Cost: $${h.last_actual_cost_usd.toFixed(5)}` : '',
        h.auction_bid_count != null ? `${h.auction_bid_count} bids, ${h.auction_eligible_count} eligible` : '',
      ].filter(Boolean).join(' · ');
      return `
        <div class="tl-item">
          <div class="tl-dot ${st}"></div>
          <div class="tl-content">
            <div class="tl-state">${STATE_LABELS[st] || st}</div>
            ${extras ? `<div class="tl-meta">${escHtml(extras)}</div>` : ''}
            ${ts ? `<div class="tl-meta">${escHtml(ts)}</div>` : ''}
          </div>
        </div>
      `;
    }).join('');
    detailSections.push(section('State Timeline', `<div class="timeline">${items}</div>`));
  }

  // Render all sections
  drawerBody.innerHTML = renderDrawerTabs(chatSections, detailSections);
  bindQuestionForm(task.id, open_question);
  bindPlanApproval(task.id, stateRaw);
  bindTaskManagement(task.id, stateRaw);
  bindDrawerTabs();
}

function renderDrawerTabs(chatSections, detailSections) {
  return `
    <div class="drawer-tabs" role="tablist">
      <button class="drawer-tab is-active" data-drawer-tab="chat" type="button">Conversation</button>
      <button class="drawer-tab" data-drawer-tab="details" type="button">Run Details</button>
    </div>
    <div class="drawer-tab-panel chat-panel is-active" data-drawer-panel="chat">
      <div class="conversation-shell">
        ${chatSections.join('')}
      </div>
    </div>
    <div class="drawer-tab-panel" data-drawer-panel="details">
      <div class="details-shell">
        ${detailSections.length ? detailSections.join('') : '<div class="cockpit-empty">No run details yet.</div>'}
      </div>
    </div>
  `;
}

function bindDrawerTabs() {
  const tabs = [...drawerBody.querySelectorAll('.drawer-tab')];
  const panels = [...drawerBody.querySelectorAll('.drawer-tab-panel')];
  tabs.forEach(tab => {
    tab.addEventListener('click', () => {
      const target = tab.dataset.drawerTab;
      tabs.forEach(t => t.classList.toggle('is-active', t === tab));
      panels.forEach(panel => panel.classList.toggle('is-active', panel.dataset.drawerPanel === target));
    });
  });
}

function section(title, content) {
  return `
    <div class="detail-section">
      <div class="detail-section-title">${escHtml(title)}</div>
      ${content}
    </div>
  `;
}

function renderCockpit(events, questions, openQuestion, taskId) {
  const questionHtml = openQuestion ? `
    <div class="question-card">
      <div class="question-title">Agent needs input</div>
      <div class="question-body">${escHtml(openQuestion.question)}</div>
      ${openQuestion.required_input ? `<div class="question-required">${escHtml(openQuestion.required_input)}</div>` : ''}
      <textarea id="answerInput" class="answer-input" rows="4" placeholder="Reply with the missing context or decision..."></textarea>
      <div class="question-actions">
        <button class="btn-primary" id="btnAnswerResume" data-task-id="${escHtml(taskId)}" data-question-id="${escHtml(openQuestion.id)}">Reply & Resume</button>
      </div>
    </div>
  ` : '';

  const answeredHtml = questions
    .filter(q => q.status === 'answered' && q.answer)
    .map(q => `
      <div class="chat-message role-user">
        <div class="chat-avatar">You</div>
        <div class="chat-bubble">
          <div class="chat-label">Answer</div>
          ${escHtml(q.answer)}
        </div>
      </div>
    `).join('');

  const chatEvents = events.filter(isChatEvent);
  const rows = chatEvents.length
    ? chatEvents.map(renderEventRow).join('')
    : '<div class="cockpit-empty">No live events yet. Run the task to stream execution here.</div>';

  return `
    <div class="cockpit">
      ${questionHtml}
      <div class="event-list">
        ${rows}
        ${answeredHtml}
      </div>
    </div>
  `;
}

function isChatEvent(event) {
  const type = event.event_type || '';
  return ![
    'bid_received',
    'stage_winner',
    'auctioned',
    'in_progress',
  ].includes(type);
}

function renderArtifacts(artifacts, verdict) {
  const manifest = artifacts.find(a => a.artifact_type === 'manifest');
  const files = artifacts.filter(a => a.artifact_type !== 'manifest');
  const metadata = manifest?.metadata || verdict?.manifest || {};
  const sampleRows = files.slice(0, 8).map(a => `
    <div class="artifact-row">
      <span class="artifact-type">${escHtml(a.artifact_type || 'file')}</span>
      <span class="artifact-path">${escHtml(a.path || '')}</span>
      <span class="artifact-size">${escHtml(String(a.size_bytes || 0))} bytes</span>
    </div>
  `).join('');
  const reasons = (verdict?.reasons || []).map(r => `<li>${escHtml(r)}</li>`).join('');
  const failures = (metadata.failures || verdict?.manifest?.failures || []).slice(0, 8)
    .map(f => `<li>${escHtml(f.url || '')}${f.error ? ` — ${escHtml(f.error)}` : ''}</li>`)
    .join('');

  if (!artifacts.length && !verdict) {
    return '<div class="cockpit-empty">No artifacts recorded yet.</div>';
  }

  return `
    <div class="artifact-panel">
      <div class="summary-grid">
        <div class="summary-item">
          <div class="summary-label">Verifier</div>
          <div class="summary-value">${escHtml(verdict?.status || '—')}</div>
        </div>
        <div class="summary-item">
          <div class="summary-label">Files</div>
          <div class="summary-value">${files.length}</div>
        </div>
        <div class="summary-item">
          <div class="summary-label">Manifest Saved</div>
          <div class="summary-value">${manifest ? 'yes' : 'no'}</div>
        </div>
        <div class="summary-item">
          <div class="summary-label">Failures</div>
          <div class="summary-value">${escHtml(String(metadata.failure_count ?? verdict?.manifest?.failure_count ?? 0))}</div>
        </div>
      </div>
      ${manifest ? `<div class="artifact-manifest">Manifest: <code>${escHtml(manifest.path)}</code></div>` : ''}
      ${metadata.workspace_path ? `<div class="artifact-manifest">Workspace: <code>${escHtml(metadata.workspace_path)}</code></div>` : ''}
      ${metadata.output_dir ? `<div class="artifact-manifest">Output: <code>${escHtml(metadata.output_dir)}</code></div>` : ''}
      ${sampleRows ? `<div class="artifact-list">${sampleRows}</div>` : ''}
      ${reasons ? `<div class="artifact-failures"><strong>Verifier reasons</strong><ul>${reasons}</ul></div>` : ''}
      ${failures ? `<div class="artifact-failures"><strong>Download failures</strong><ul>${failures}</ul></div>` : ''}
    </div>
  `;
}

function renderEventRow(event) {
  const metadata = event.metadata || {};
  const type = event.event_type || 'event';
  const isUser = (event.role || '') === 'user' || type === 'user_answer';
  const isAgentText = ['turn_output', 'summary_completed', 'task_output', 'needs_input'].includes(type);
  const title = readableEventTitle(event);
  const ts = event.created_at ? new Date(event.created_at).toLocaleTimeString() : '';
  const metrics = [
    metadata.turn ? `turn ${metadata.turn}` : '',
    metadata.cost_usd != null ? `$${fmt(metadata.cost_usd, 5)}` : '',
    metadata.latency_s != null ? `${fmt(metadata.latency_s, 2)}s` : '',
    metadata.input_tokens != null ? `${metadata.input_tokens} in` : '',
    metadata.output_tokens != null ? `${metadata.output_tokens} out` : '',
  ].filter(Boolean).join(' · ');
  const content = event.content || summarizeEventMetadata(metadata);
  if (isUser || isAgentText) {
    return `
      <div class="chat-message role-${isUser ? 'user' : 'agent'}">
        <div class="chat-avatar">${isUser ? 'You' : 'Agent'}</div>
        <div class="chat-bubble">
          <div class="chat-label">
            <span>${escHtml(title)}</span>
            ${ts ? `<span>${escHtml(ts)}</span>` : ''}
          </div>
          ${content ? `<div>${escHtml(content)}</div>` : ''}
          ${metrics ? `<div class="event-metrics">${escHtml(metrics)}</div>` : ''}
        </div>
      </div>
    `;
  }

  return `
    <div class="tool-call-card">
      <div class="tool-call-header">
        <span class="tool-call-icon">${escHtml(toolIconFor(type))}</span>
        <span>${escHtml(title)}</span>
        ${ts ? `<span class="tool-call-time">${escHtml(ts)}</span>` : ''}
      </div>
      ${content ? `<div class="tool-call-content">${escHtml(content)}</div>` : ''}
      ${metrics ? `<div class="event-metrics">${escHtml(metrics)}</div>` : ''}
    </div>
  `;
}

function readableEventTitle(event) {
  const type = event.event_type || 'event';
  const stage = event.stage ? ` · ${event.stage}` : '';
  const agent = event.agent_id ? ` · ${event.agent_id}` : '';
  const labels = {
    task_started: 'Task started',
    task_plan_created: 'Plan',
    stage_started: 'Stage started',
    retrieval_result: 'Retrieved source',
    workspace_ready: 'Workspace ready',
    download_saved: 'Saved file',
    download_failed: 'Download failed',
    artifact_created: 'Artifact created',
    summary_completed: 'Summary',
    verifying: 'Verifying',
    completed: 'Completed',
    failed: 'Failed',
    needs_input: 'Needs input',
    task_output: 'Final output',
    turn_started: 'Thinking',
    turn_output: 'Agent response',
    user_answer: 'Answer',
  };
  return `${labels[type] || type}${stage}${agent}`;
}

function toolIconFor(type) {
  if (type.includes('download') || type === 'artifact_created') return 'file';
  if (type.includes('retrieval')) return 'web';
  if (type.includes('plan')) return 'plan';
  if (type.includes('verify')) return 'check';
  if (type.includes('failed')) return '!';
  return 'tool';
}

function summarizeEventMetadata(metadata) {
  if (metadata.url) return `${metadata.status || 'fetch'} ${metadata.url}`;
  if (metadata.question) return metadata.question;
  if (metadata.reasoning) return metadata.reasoning;
  return '';
}

function bindQuestionForm(taskId, openQuestion) {
  if (!openQuestion) return;
  const btn = document.getElementById('btnAnswerResume');
  const input = document.getElementById('answerInput');
  if (!btn || !input) return;
  btn.addEventListener('click', async () => {
    const answer = input.value.trim();
    if (!answer) {
      toast('Answer is required before resuming', 'error');
      input.focus();
      return;
    }
    btn.disabled = true;
    btn.textContent = 'Resuming...';
    try {
      await apiAnswerQuestion(taskId, openQuestion.id, answer);
      await apiResumeTask(taskId);
      toast('Task resumed with your answer', 'success');
      setTimeout(() => refreshOpenDrawer(taskId), 500);
      setTimeout(loadBoard, 500);
    } catch (err) {
      toast(`Resume failed: ${err.message}`, 'error');
      btn.disabled = false;
      btn.textContent = 'Reply & Resume';
    }
  });
}

function bindPlanApproval(taskId, stateRaw) {
  if (stateRaw !== 'awaiting_approval') return;
  const approve = document.getElementById('btnApprovePlanDrawer');
  const reject = document.getElementById('btnRejectPlan');
  if (approve) {
    approve.addEventListener('click', async () => {
      approve.disabled = true;
      approve.textContent = 'Dispatching...';
      try {
        await apiApprovePlan(taskId);
        toast('Plan approved and dispatched', 'success');
        setTimeout(() => refreshOpenDrawer(taskId), 500);
        setTimeout(loadBoard, 500);
      } catch (err) {
        toast(`Approve failed: ${err.message}`, 'error');
        approve.disabled = false;
        approve.textContent = 'Approve & Run';
      }
    });
  }
  if (reject) {
    reject.addEventListener('click', async () => {
      reject.disabled = true;
      try {
        await apiRejectPlan(taskId);
        toast('Plan rejected', 'info');
        setTimeout(() => refreshOpenDrawer(taskId), 500);
        setTimeout(loadBoard, 500);
      } catch (err) {
        toast(`Reject failed: ${err.message}`, 'error');
        reject.disabled = false;
      }
    });
  }
}

function bindTaskManagement(taskId, stateRaw) {
  if (!['completed', 'failed', 'archived'].includes(stateRaw)) return;
  const archive = document.getElementById('btnArchiveTaskDrawer');
  const del = document.getElementById('btnDeleteTaskDrawer');
  if (archive) {
    archive.addEventListener('click', async () => {
      archive.disabled = true;
      try {
        await onArchiveTask(taskId);
        setTimeout(() => refreshOpenDrawer(taskId), 300);
      } catch (_) {
        archive.disabled = false;
      }
    });
  }
  if (del) {
    del.addEventListener('click', () => onDeleteTask(taskId));
  }
}

// ── Boot ─────────────────────────────────────────────────────────────────────

connectSSE();
loadBoard();
