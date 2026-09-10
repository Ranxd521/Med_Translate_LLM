// ========== State ==========
let conversations = {};
let currentChatId = 'current';
let isLoading = false;
let isDark = false;
let showSidebar = true;
let currentUser = null; // { email, nickname, token }
let currentTheme = 'zijin';
let currentView = 'chat';
let pdfTaskId = null;
let pdfPollInterval = null;
let selectedPdfFile = null;
let pdfPureModeRequested = false;
let pdfFiles = [];       // [{file, uploadId, status, taskId, pollInterval, langIn, langOut, pureMode}]
const PDF_MAX_FILES = 10;
let sttTaskId = null;
let sttPollInterval = null;
let selectedSttFile = null;

// ========== DOM Helpers ==========
function $(sel, parent) {
  return (parent || document).querySelector(sel);
}

function $$(sel, parent) {
  return Array.from((parent || document).querySelectorAll(sel));
}

// ========== Init ==========
document.addEventListener('DOMContentLoaded', () => {
  initTheme();
  loadThemePreference();
  loadConversations();
  bindEvents();
  autoResize($('#chatInput'));
  initPdfTool();
  initSttTool();
  loadTranslateHistory();
  initKeyboardShortcuts();
  initAuth();
  initScrollButton();
  initDynamicGreeting();
});

// ========== Toast Notification ==========
function showToast(message, duration = 2000) {
  let container = $('#toastContainer');
  if (!container) {
    container = document.createElement('div');
    container.id = 'toastContainer';
    document.body.appendChild(container);
  }
  const toast = document.createElement('div');
  toast.className = 'toast';
  toast.textContent = message;
  container.appendChild(toast);
  requestAnimationFrame(() => toast.classList.add('show'));
  setTimeout(() => {
    toast.classList.remove('show');
    setTimeout(() => toast.remove(), 300);
  }, duration);
}

// ========== LocalStorage Persistence ==========
function saveConversations() {
  try {
    const data = { conversations, currentChatId };
    localStorage.setItem('ky_conversations', JSON.stringify(data));
  } catch (e) {}
}

function loadConversations() {
  try {
    const saved = localStorage.getItem('ky_conversations');
    if (saved) {
      const data = JSON.parse(saved);
      conversations = data.conversations || {};
      currentChatId = data.currentChatId || 'current';
      renderChatHistory();
      // Restore current chat messages
      const msgs = conversations[currentChatId] || [];
      if (msgs.length > 0) {
        $('#landingPage').classList.add('hidden');
        $('#chatArea').classList.remove('hidden');
        msgs.forEach((msg) => appendMessage(msg.role, msg.content, false));
      }
    }
  } catch (e) {}
}

function clearAllConversations() {
  if (!confirm('确定要清除所有对话记录吗？此操作不可恢复。')) return;
  conversations = {};
  currentChatId = 'current';
  localStorage.removeItem('ky_conversations');
  renderChatHistory();
  $('#landingPage').classList.remove('hidden');
  $('#chatArea').classList.add('hidden');
  $('#messagesContainer').innerHTML = '';
  showToast('已清除所有对话');
}

// ========== Chat History Rendering ==========
function renderChatHistory() {
  const historyEl = $('#chatHistory');
  historyEl.innerHTML = '';

  const meta = conversations._meta || {};
  const entries = Object.entries(conversations)
    .filter(([id, msgs]) => id !== '_meta' && Array.isArray(msgs) && msgs.length > 0)
    .map(([id, msgs]) => ({
      id,
      msgs,
      time: parseInt(id.replace('chat_', '')) || 0,
      label: meta[id]?.title || msgs[0]?.content?.slice(0, 25) + (msgs[0]?.content?.length > 25 ? '...' : '') || '新对话',
    }))
    .sort((a, b) => b.time - a.time);

  // Group by date
  const groups = { today: [], yesterday: [], week: [], older: [] };
  const now = new Date();
  const todayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const yesterdayStart = todayStart - 86400000;
  const weekStart = todayStart - 6 * 86400000;

  entries.forEach(entry => {
    if (entry.time >= todayStart) groups.today.push(entry);
    else if (entry.time >= yesterdayStart) groups.yesterday.push(entry);
    else if (entry.time >= weekStart) groups.week.push(entry);
    else groups.older.push(entry);
  });

  const groupLabels = [
    ['today', '今天'],
    ['yesterday', '昨天'],
    ['week', '过去 7 天'],
    ['older', '更早'],
  ];

  groupLabels.forEach(([key, label]) => {
    if (groups[key].length === 0) return;
    const header = document.createElement('div');
    header.className = 'history-group-label';
    header.textContent = label;
    historyEl.appendChild(header);

    groups[key].forEach(entry => {
      const item = document.createElement('div');
      item.className = 'history-item' + (entry.id === currentChatId ? ' active' : '');
      item.dataset.id = entry.id;
      item.innerHTML = `
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none"><path d="M21 15a2 2 0 01-2 2H7l-4 4V5a2 2 0 012-2h14a2 2 0 012 2z" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>
        <span>${escapeHtml(entry.label)}</span>
        <button class="history-delete-btn" title="删除">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none"><path d="M18 6L6 18M6 6l12 12" stroke="currentColor" stroke-width="2" stroke-linecap="round"/></svg>
        </button>
      `;
      item.addEventListener('click', (e) => {
        if (e.target.closest('.history-delete-btn')) {
          e.stopPropagation();
          deleteConversation(entry.id);
          return;
        }
        if (e.target.closest('.rename-input')) return;
        switchChat(entry.id);
      });
      initRename(item, entry.id);
      historyEl.appendChild(item);
    });
  });

  // If no conversations, show empty state
  if (entries.length === 0) {
    historyEl.innerHTML = '<div class="history-empty">暂无对话记录</div>';
  }
}

function deleteConversation(id) {
  delete conversations[id];
  if (currentChatId === id) {
    currentChatId = 'chat_' + Date.now();
    conversations[currentChatId] = [];
    $('#landingPage').classList.remove('hidden');
    $('#chatArea').classList.add('hidden');
    $('#messagesContainer').innerHTML = '';
  }
  saveConversations();
  renderChatHistory();
  showToast('对话已删除');
}

// ========== Theme ==========
function initTheme() {
  document.body.classList.add('zijin');
  if (isDark) {
    document.body.classList.add('dark');
  } else {
    document.body.classList.add('light');
  }
  updateThemeIcon();
}

function toggleTheme() {
  isDark = !isDark;
  document.body.classList.toggle('dark', isDark);
  document.body.classList.toggle('light', !isDark);
  updateThemeIcon();
  updateDarkToggleUI();
  saveThemePreference();
}

function updateThemeIcon() {
  const sun = $('#themeIconSun');
  const moon = $('#themeIconMoon');
  if (sun) sun.classList.toggle('hidden', isDark);
  if (moon) moon.classList.toggle('hidden', !isDark);
}

function updateDarkToggleUI() {
  const toggle = $('#darkModeToggle');
  if (toggle) toggle.checked = isDark;
}

function loadThemePreference() {
  try {
    const saved = localStorage.getItem('aiTheme');
    if (saved) {
      const { theme, dark } = JSON.parse(saved);
      if (theme === 'zijin') {
        currentTheme = 'zijin';
        document.body.classList.add('zijin');
      }
      if (dark) {
        isDark = true;
        document.body.classList.add('dark');
        document.body.classList.remove('light');
      }
    }
  } catch (e) {}
  updateDarkToggleUI();
  updateThemeSelectorUI();
  updateThemeText();
}

function saveThemePreference() {
  try {
    localStorage.setItem('aiTheme', JSON.stringify({ theme: currentTheme, dark: isDark }));
  } catch (e) {}
}

function switchTheme(theme) {
  currentTheme = theme;
  if (theme === 'zijin') {
    document.body.classList.add('zijin');
  } else {
    document.body.classList.remove('zijin');
  }
  updateThemeSelectorUI();
  updateThemeText();
  saveThemePreference();
}

function updateThemeSelectorUI() {
  $$('.theme-option').forEach((opt) => {
    opt.classList.toggle('active', opt.dataset.theme === currentTheme);
  });
}

function updateThemeText() {
  const topTitle = $('#topBarTitle');
  if (topTitle) topTitle.textContent = currentTheme === 'zijin' ? '医学云译' : '医学AI';
  const landingTitle = $('#landingTitle');
  if (landingTitle) landingTitle.textContent = currentTheme === 'zijin' ? '你好，我是医学云译' : '你好，我来帮你';
  const landingSub = $('#landingSubtitle');
  if (landingSub) landingSub.textContent = '你可以问我任何关于医学翻译与医学知识的问题';
}

// ========== Sidebar ==========
function toggleSidebar() {
  const sidebar = $('#sidebar');
  if (window.innerWidth <= 768) {
    sidebar.classList.toggle('open');
    $('#sidebarOverlay').classList.toggle('show');
  } else {
    sidebar.classList.toggle('collapsed');
    if (sidebar.classList.contains('collapsed')) {
      $('#sidebarSearch').classList.add('hidden');
      $('#searchInput').value = '';
    }
  }
}

function hideSidebar() {
  $('#sidebar').classList.remove('open');
  $('#sidebarOverlay').classList.remove('show');
}

// ========== Auto Resize ==========
function autoResize(el) {
  if (!el) return;
  el.addEventListener('input', () => {
    el.style.height = 'auto';
    el.style.height = Math.min(el.scrollHeight, 150) + 'px';
  });
}

// ========== Bind Events ==========
function bindEvents() {
  $('#hamburgerBtn').addEventListener('click', toggleSidebar);
  $('#sidebarOverlay').addEventListener('click', hideSidebar);

  // Settings
  $('#settingsBtn').addEventListener('click', () => {
    $('#settingsOverlay').classList.remove('hidden');
  });
  $('#settingsCloseBtn').addEventListener('click', () => {
    $('#settingsOverlay').classList.add('hidden');
  });
  $('#settingsOverlay').addEventListener('click', (e) => {
    if (e.target === e.currentTarget) $('#settingsOverlay').classList.add('hidden');
  });

  // Theme toggle
  $('#topThemeBtn').addEventListener('click', toggleTheme);
  $('#darkModeToggle').addEventListener('change', (e) => {
    isDark = e.target.checked;
    document.body.classList.toggle('dark', isDark);
    document.body.classList.toggle('light', !isDark);
    updateThemeIcon();
    saveThemePreference();
  });

  // Theme selector
  $$('.theme-option').forEach((opt) => {
    opt.addEventListener('click', () => switchTheme(opt.dataset.theme));
  });

  // Sidebar visibility
  $('#sidebarToggle').addEventListener('change', (e) => {
    showSidebar = e.target.checked;
    $('#sidebar').style.display = showSidebar ? '' : 'none';
  });

  // Login / Register
  $('#loginBtn').addEventListener('click', () => {
    $('#settingsOverlay').classList.add('hidden');
    if (!currentUser) {
      openAuthModal('login');
    }
  });
  const logoutBtn = $('#logoutBtn');
  if (logoutBtn) logoutBtn.addEventListener('click', handleLogout);

  $('#loginCloseBtn').addEventListener('click', () => $('#loginOverlay').classList.add('hidden'));
  $('#loginOverlay').addEventListener('click', (e) => {
    if (e.target === e.currentTarget) $('#loginOverlay').classList.add('hidden');
  });
  $('#loginSubmitBtn').addEventListener('click', handleLogin);
  $('#registerSubmitBtn').addEventListener('click', handleRegister);
  $('#loginPassword').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') handleLogin();
  });
  $('#regPasswordConfirm').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') handleRegister();
  });

  // Auth tabs
  $$('.login-tab').forEach(tab => {
    tab.addEventListener('click', () => {
      switchAuthTab(tab.dataset.tab);
    });
  });

  // New chat
  $('#newChatBtn').addEventListener('click', newChat);

  // Search
  $('#searchBtn').addEventListener('click', () => {
    const searchEl = $('#sidebarSearch');
    const sidebar = $('#sidebar');
    if (sidebar.classList.contains('collapsed')) sidebar.classList.remove('collapsed');
    searchEl.classList.toggle('hidden');
    if (!searchEl.classList.contains('hidden')) $('#searchInput').focus();
  });
  $('#searchInput').addEventListener('input', (e) => {
    const query = e.target.value.trim().toLowerCase();
    $$('.history-item').forEach((item) => {
      const text = item.querySelector('span')?.textContent.toLowerCase() || '';
      item.style.display = text.includes(query) ? '' : 'none';
    });
    $$('.history-group-label').forEach(label => {
      label.style.display = query ? 'none' : '';
    });
  });

  // Fullscreen
  $('#topFullscreenBtn').addEventListener('click', () => {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen();
  });

  // Suggestion cards
  $$('.suggestion-card:not(.tool-card)').forEach((card) => {
    card.addEventListener('click', () => {
      const input = $('#chatInput');
      if (input && card.dataset.prompt) {
        input.value = card.dataset.prompt;
        handleSend();
      }
    });
  });

  // Send
  $('#sendBtn').addEventListener('click', handleSend);
  $('#chatInput').addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  });

  // Avatar
  $('#avatarBtn').addEventListener('click', () => {
    if (!currentUser) openAuthModal('login');
    else {
      $('#settingsOverlay').classList.remove('hidden');
    }
  });

  // File upload (chat)
  $$('.attach-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const input = document.createElement('input');
      input.type = 'file';
      input.onchange = (e) => {
        const file = e.target.files[0];
        if (file) showToast('已选择文件: ' + file.name);
      };
      input.click();
    });
  });

  // Clear all conversations (settings)
  const clearBtn = $('#clearAllBtn');
  if (clearBtn) clearBtn.addEventListener('click', clearAllConversations);
}

// ========== New Chat ==========
function newChat() {
  const newId = 'chat_' + Date.now();
  conversations[newId] = [];
  currentChatId = newId;
  saveConversations();
  renderChatHistory();

  if (currentView !== 'chat') showChatView();
  $('#landingPage').classList.remove('hidden');
  $('#chatArea').classList.add('hidden');
  $('#messagesContainer').innerHTML = '';
  $('#chatInput').value = '';
  hideSidebar();
}

// ========== Switch Chat ==========
function switchChat(id) {
  if (id === currentChatId) { hideSidebar(); return; }
  currentChatId = id;
  if (currentView !== 'chat') showChatView();

  const msgs = conversations[id] || [];
  if (msgs.length === 0) {
    $('#landingPage').classList.remove('hidden');
    $('#chatArea').classList.add('hidden');
    $('#messagesContainer').innerHTML = '';
  } else {
    $('#landingPage').classList.add('hidden');
    $('#chatArea').classList.remove('hidden');
    $('#messagesContainer').innerHTML = '';
    msgs.forEach((msg) => appendMessage(msg.role, msg.content, false));
  }

  saveConversations();
  renderChatHistory();
  hideSidebar();
}

// ========== Handle Send ==========
async function handleSend() {
  const text = $('#chatInput').value.trim();
  if (!text || isLoading) return;

  if (currentView !== 'chat') showChatView();
  $('#landingPage').classList.add('hidden');
  $('#chatArea').classList.remove('hidden');

  appendMessage('user', text);
  if (!conversations[currentChatId]) conversations[currentChatId] = [];
  conversations[currentChatId].push({ role: 'user', content: text });
  saveConversations();
  renderChatHistory();

  $('#chatInput').value = '';
  $('#chatInput').style.height = 'auto';

  isLoading = true;
  const loadingEl = showLoading();

  try {
    const reply = await getAIResponse(text);
    loadingEl.remove();
    await appendMessageStreaming('ai', reply);
    conversations[currentChatId].push({ role: 'ai', content: reply });
    saveConversations();
  } catch (err) {
    loadingEl.remove();
    appendMessage('ai', '抱歉，发生了错误，请稍后重试。');
  }

  isLoading = false;
}

// ========== Append Message ==========
function getAvatarHtml(role) {
  if (role === 'user') {
    const letter = currentUser ? currentUser.nickname[0].toUpperCase() : 'U';
    return `<div class="message-avatar user-avatar">${letter}</div>`;
  }
  return `<div class="message-avatar ai-avatar"><svg width="18" height="18" viewBox="0 0 24 24" fill="none"><path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg></div>`;
}

function appendMessage(role, content, animate) {
  const msg = document.createElement('div');
  msg.className = `message ${role}`;
  msg.dataset.content = content;
  const rendered = role === 'ai' ? renderMarkdown(content) : escapeHtml(content);

  msg.innerHTML = `
    ${getAvatarHtml(role)}
    <div class="message-body">
      <div class="message-content">${rendered}</div>
      ${role === 'ai' ? getMessageActions() : ''}
    </div>
  `;

  bindMessageActions(msg, content);
  if (animate !== false) msg.classList.add('msg-animate-in');
  $('#messagesContainer').appendChild(msg);
  scrollToBottom();
}

async function appendMessageStreaming(role, content) {
  const msg = document.createElement('div');
  msg.className = `message ${role}`;
  msg.dataset.content = content;

  msg.innerHTML = `
    ${getAvatarHtml(role)}
    <div class="message-body">
      <div class="message-content"></div>
    </div>
  `;

  msg.classList.add('msg-animate-in');
  $('#messagesContainer').appendChild(msg);

  const contentEl = msg.querySelector('.message-content');
  const chars = content.split('');
  let displayed = '';
  const chunkSize = 3;
  const delay = 15;

  for (let i = 0; i < chars.length; i += chunkSize) {
    displayed += chars.slice(i, i + chunkSize).join('');
    contentEl.innerHTML = renderMarkdown(displayed);
    scrollToBottom();
    await new Promise(r => setTimeout(r, delay));
  }

  contentEl.innerHTML = renderMarkdown(content);
  // Add action bar after streaming completes
  const actionsHtml = getMessageActions();
  msg.querySelector('.message-body').insertAdjacentHTML('beforeend', actionsHtml);
  bindMessageActions(msg, content);
  scrollToBottom();
}

function getMessageActions() {
  return `
    <div class="message-actions">
      <button class="msg-action-btn copy-btn" title="复制">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none"><rect x="9" y="9" width="13" height="13" rx="2" stroke="currentColor" stroke-width="2"/><path d="M5 15H4a2 2 0 01-2-2V4a2 2 0 012-2h9a2 2 0 012 2v1" stroke="currentColor" stroke-width="2"/></svg>
        <span>复制</span>
      </button>
      <button class="msg-action-btn regen-btn" title="重新生成">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none"><path d="M1 4v6h6M23 20v-6h-6" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/><path d="M20.49 9A9 9 0 005.64 5.64L1 10m22 4l-4.64 4.36A9 9 0 013.51 15" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>
        <span>重新生成</span>
      </button>
    </div>
  `;
}

function copyTextToClipboard(text) {
  if (navigator.clipboard && window.isSecureContext) {
    return navigator.clipboard.writeText(text);
  }
  return new Promise((resolve, reject) => {
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.left = '-9999px';
      ta.style.top = '0';
      ta.setAttribute('readonly', '');
      document.body.appendChild(ta);
      ta.select();
      ta.setSelectionRange(0, ta.value.length);
      const ok = document.execCommand('copy');
      document.body.removeChild(ta);
      ok ? resolve() : reject(new Error('execCommand copy failed'));
    } catch (e) {
      reject(e);
    }
  });
}

function bindMessageActions(msg, content) {
  const copyBtn = msg.querySelector('.copy-btn');
  if (copyBtn) {
    copyBtn.addEventListener('click', (e) => {
      e.preventDefault();
      e.stopPropagation();
      const text = msg.dataset.content || content;
      copyTextToClipboard(text)
        .then(() => showToast('已复制到剪贴板', 800))
        .catch(() => showToast('复制失败，请手动选择复制'));
    });
  }
  const regenBtn = msg.querySelector('.regen-btn');
  if (regenBtn) {
    regenBtn.addEventListener('click', () => regenerateMessage(msg));
  }
}

async function regenerateMessage(msgEl) {
  if (isLoading) return;
  // Find the user message before this AI message
  const msgs = conversations[currentChatId];
  if (!msgs || msgs.length < 2) return;

  // Remove last AI message from data
  const lastAi = msgs[msgs.length - 1];
  if (lastAi.role !== 'ai') return;
  msgs.pop();

  const userMsg = msgs[msgs.length - 1]?.content;
  if (!userMsg) return;

  // Replace the message element with loading
  msgEl.remove();
  isLoading = true;
  const loadingEl = showLoading();

  try {
    const reply = await getAIResponse(userMsg);
    loadingEl.remove();
    await appendMessageStreaming('ai', reply);
    msgs.push({ role: 'ai', content: reply });
    saveConversations();
  } catch (err) {
    loadingEl.remove();
    appendMessage('ai', '抱歉，重新生成失败，请稍后重试。');
  }
  isLoading = false;
}

function escapeHtml(text) {
  const el = document.createElement('div');
  el.textContent = text;
  return el.innerHTML;
}

// ========== Markdown ==========
function renderMarkdown(text) {
  text = escapeHtml(text);
  text = text.replace(/```(\w*)\n?([\s\S]*?)```/g, (_, lang, code) => {
    const langLabel = lang ? `<span class="code-lang">${lang}</span>` : '';
    return `<div class="code-block">${langLabel}<button class="code-copy-btn" onclick="copyCode(this)">复制</button><pre><code>${code}</code></pre></div>`;
  });
  text = text.replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>');
  text = text.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
  text = text.replace(/^&gt; (.+)$/gm, '<blockquote>$1</blockquote>');
  text = text.replace(/^(\d+)\. (.+)$/gm, '<li>$2</li>');
  text = text.replace(/^- (.+)$/gm, '<li>$1</li>');
  text = text.replace(/(<li>[\s\S]*?<\/li>\n?)+/g, (m) => '<ul>' + m + '</ul>');
  text = text.replace(/\n\n/g, '</p><p>');
  text = text.replace(/\n/g, '<br>');
  text = '<p>' + text + '</p>';
  text = text.replace(/<p>\s*<\/p>/g, '');
  text = text.replace(/<p>(<ul>)/g, '$1');
  text = text.replace(/(<\/ul>)<\/p>/g, '$1');
  text = text.replace(/<p>(<div class="code-block">)/g, '$1');
  text = text.replace(/(<\/div>)<\/p>/g, '$1');
  text = text.replace(/<p>(<blockquote>)/g, '$1');
  text = text.replace(/(<\/blockquote>)<\/p>/g, '$1');
  return text;
}

function copyCode(btn) {
  const code = btn.closest('.code-block').querySelector('code').textContent;
  copyTextToClipboard(code).then(() => {
    btn.textContent = '已复制';
    setTimeout(() => btn.textContent = '复制', 1500);
  }).catch(() => {
    btn.textContent = '复制失败';
    setTimeout(() => btn.textContent = '复制', 1500);
  });
}
window.copyCode = copyCode;

// ========== Loading (Skeleton) ==========
function showLoading() {
  const el = document.createElement('div');
  el.className = 'message ai';
  el.innerHTML = `
    <div class="message-avatar ai-avatar"><svg width="18" height="18" viewBox="0 0 24 24" fill="none"><path d="M12 2L2 7l10 5 10-5-10-5zM2 17l10 5 10-5M2 12l10 5 10-5" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg></div>
    <div class="message-body">
      <div class="message-content">
        <div class="skeleton-loading">
          <div class="skeleton-line"></div>
          <div class="skeleton-line short"></div>
          <div class="skeleton-line medium"></div>
        </div>
      </div>
    </div>
  `;
  $('#messagesContainer').appendChild(el);
  scrollToBottom();
  return el;
}

// ========== Scroll ==========
function scrollToBottom() {
  const area = $('#chatArea');
  if (area) area.scrollTop = area.scrollHeight;
}

function initScrollButton() {
  const area = $('#chatArea');
  if (!area) return;
  let btn = $('#scrollBottomBtn');
  if (!btn) {
    btn = document.createElement('button');
    btn.id = 'scrollBottomBtn';
    btn.className = 'scroll-bottom-btn hidden';
    btn.title = '回到底部';
    btn.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none"><path d="M7 13l5 5 5-5M7 6l5 5 5-5" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>';
    btn.addEventListener('click', scrollToBottom);
    area.parentElement.appendChild(btn);
  }
  area.addEventListener('scroll', () => {
    const distFromBottom = area.scrollHeight - area.scrollTop - area.clientHeight;
    btn.classList.toggle('hidden', distFromBottom < 100);
  });
}

// ========== AI Response ==========
async function getAIResponse(userMessage) {
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: userMessage }),
    });
    if (res.ok) {
      const data = await res.json();
      return data.reply;
    }
  } catch (e) {}
  return mockResponse(userMessage);
}

// ========== Mock Responses ==========
function mockResponse(msg) {
  const lower = msg.toLowerCase();
  const replies = {
    '心肌梗死': '**心肌梗死**（Myocardial Infarction, MI）是冠状动脉急性、持续性缺血缺氧所引起的心肌坏死。\n\n- **常见英文术语**：acute myocardial infarction（急性心肌梗死，AMI）、ST-elevation myocardial infarction（STEMI）\n- **典型表现**：胸痛、胸闷，可放射至左肩、下颌，伴冷汗、恶心\n- **关键标志物**：肌钙蛋白（troponin）升高',
    'informed consent': '**informed consent** 的标准中文译名为**知情同意**。\n\n指受试者/患者在对研究或诊疗的目的、流程、风险与获益充分知晓并理解后，自愿作出参与或接受的决定，通常需签署知情同意书（informed consent form, ICF）。',
    '不良反应': '**不良反应（adverse reaction / adverse event）**与**副作用（side effect）**的区别：\n\n- **副作用**：药物在治疗剂量下出现的、与治疗目的无关的作用，通常较轻微、可预期\n- **不良反应**：合格药品在正常用法用量下出现的有害的、非预期的反应，范围更广，包括严重过敏反应、肝肾功能损害等',
    '随机对照试验': '**随机对照试验**（Randomized Controlled Trial, RCT）是评价干预措施效果的黄金标准设计：\n\n1. **随机化**：受试者被随机分配至试验组或对照组\n2. **对照**：设置安慰剂或标准治疗对照\n3. **盲法**：常采用单盲/双盲以减少偏倚\n4. **结局评估**：预先定义主要/次要终点并进行统计学比较',
  };
  for (const [key, reply] of Object.entries(replies)) {
    if (lower.includes(key)) return reply;
  }
  return `感谢您的提问！关于"${msg}"，这是一个很好的问题。\n\n我是医学云译 AI 助手，可以帮您解答**医学术语翻译**、**医学文献理解**、**基础医学知识**等方面的问题。\n\n请尝试问我更具体的医学相关问题，我会为您提供详细的解答。`;
}

// ========== Keyboard Shortcuts ==========
function initKeyboardShortcuts() {
  document.addEventListener('keydown', (e) => {
    const isMod = e.metaKey || e.ctrlKey;
    if (isMod && e.key === 'n') { e.preventDefault(); newChat(); }
    if (isMod && e.key === 'k') { e.preventDefault(); $('#searchBtn').click(); }
    if (isMod && e.key === 'd') { e.preventDefault(); toggleTheme(); }
    if (isMod && e.shiftKey && e.key === 'S') { e.preventDefault(); toggleSidebar(); }
    if (e.key === 'Escape') {
      if (!$('#settingsOverlay').classList.contains('hidden')) $('#settingsOverlay').classList.add('hidden');
      else if (!$('#loginOverlay').classList.contains('hidden')) $('#loginOverlay').classList.add('hidden');
      else if (currentView !== 'chat') showChatView();
    }
  });
}

// ========== PDF Translation Tool (Multi-file) ==========
function showToolPage(toolId) {
  if (toolId === 'pdf-translate') {
    currentView = 'pdf-tool';
    $('#landingPage').classList.add('hidden');
    $('#chatArea').classList.add('hidden');
    $('#inputArea').classList.add('hidden');
    $('#pdfToolPage').classList.remove('hidden');
    $('#sttToolPage').classList.add('hidden');
    $$('.history-item').forEach(el => el.classList.remove('active'));
  } else if (toolId === 'stt') {
    currentView = 'stt-tool';
    $('#landingPage').classList.add('hidden');
    $('#chatArea').classList.add('hidden');
    $('#inputArea').classList.add('hidden');
    $('#pdfToolPage').classList.add('hidden');
    $('#sttToolPage').classList.remove('hidden');
    $$('.history-item').forEach(el => el.classList.remove('active'));
  }
}

function showChatView() {
  currentView = 'chat';
  $('#pdfToolPage').classList.add('hidden');
  $('#sttToolPage').classList.add('hidden');
  $('#inputArea').classList.remove('hidden');
  const msgs = conversations[currentChatId] || [];
  if (msgs.length === 0) { $('#landingPage').classList.remove('hidden'); $('#chatArea').classList.add('hidden'); }
  else { $('#landingPage').classList.add('hidden'); $('#chatArea').classList.remove('hidden'); }
  renderChatHistory();
}

function initPdfTool() {
  const zone = $('#pdfUploadZone');
  const fileInput = $('#pdfFileInput');
  zone.addEventListener('click', () => fileInput.click());
  zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('dragover'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
  zone.addEventListener('drop', (e) => {
    e.preventDefault(); zone.classList.remove('dragover');
    const files = Array.from(e.dataTransfer.files).filter(f => f.name.toLowerCase().endsWith('.pdf'));
    if (files.length) addPdfFiles(files);
  });
  fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) addPdfFiles(Array.from(e.target.files));
    e.target.value = '';
  });
  $('#pdfTranslateBtn').addEventListener('click', startAllTranslations);
  $('#pdfDownloadAllBtn').addEventListener('click', downloadAllCompleted);
  $('#pdfToolBackBtn').addEventListener('click', showChatView);
  $('#landingPdfTool').addEventListener('click', () => showToolPage('pdf-translate'));
}

const LANG_OPTIONS = [
  {value:'en', label:'English'}, {value:'zh', label:'简体中文'}, {value:'zh-TW', label:'繁體中文'},
  {value:'ja', label:'日本語'}, {value:'ko', label:'한국어'}, {value:'fr', label:'Français'},
  {value:'de', label:'Deutsch'}, {value:'ru', label:'Русский'}, {value:'es', label:'Español'},
  {value:'it', label:'Italiano'}, {value:'ar', label:'العربية'}, {value:'th', label:'ไทย'},
  {value:'mn', label:'Монгол'},
];

function langSelect(name, selected) {
  return `<select class="pdf-inline-select" data-field="${name}">${LANG_OPTIONS.map(o =>
    `<option value="${o.value}"${o.value === selected ? ' selected' : ''}>${o.label}</option>`
  ).join('')}</select>`;
}

function addPdfFiles(newFiles) {
  for (const file of newFiles) {
    if (pdfFiles.length >= PDF_MAX_FILES) { showToast(`最多上传 ${PDF_MAX_FILES} 个文件`); break; }
    if (file.size > 500 * 1024 * 1024) { showToast(`${file.name} 超过 500MB，已跳过`); continue; }
    if (pdfFiles.some(f => f.file.name === file.name && f.file.size === file.size)) continue;
    const entry = {
      file, uploadId: null, status: 'uploading', taskId: null, pollInterval: null,
      langIn: 'en', langOut: 'zh', pureMode: false, enhancedMode: false,
    };
    pdfFiles.push(entry);
    uploadPdfFileEntry(entry);
  }
  renderPdfFileList();
  updateTranslateBtn();
}

function renderPdfFileList() {
  const container = $('#pdfFileList');
  container.innerHTML = '';
  if (pdfFiles.length === 0) {
    $('#pdfUploadZone').classList.remove('hidden');
    $('#pdfDownloadAllBtn').classList.add('hidden');
    return;
  }
  $('#pdfUploadZone').classList.remove('hidden');

  const doneCount = pdfFiles.filter(f => f.status === 'done').length;
  if (doneCount >= 2) {
    $('#pdfDownloadAllBtn').classList.remove('hidden');
  } else {
    $('#pdfDownloadAllBtn').classList.add('hidden');
  }

  pdfFiles.forEach((entry, idx) => {
    const div = document.createElement('div');
    div.className = 'pdf-file-item';
    div.dataset.idx = idx;

    const canEdit = entry.status === 'uploading' || entry.status === 'ready';

    div.innerHTML = `
      <div class="pdf-file-row-top">
        <div class="pdf-file-detail">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none"><path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z" stroke="currentColor" stroke-width="2"/><path d="M14 2v6h6" stroke="currentColor" stroke-width="2"/></svg>
          <span class="pdf-file-name" title="${entry.file.name}">${entry.file.name}</span>
          <span class="pdf-file-size">${(entry.file.size / 1024 / 1024).toFixed(1)}MB</span>
          <span class="pdf-upload-status ${entry.status}">${getStatusText(entry)}</span>
        </div>
        <div class="pdf-file-actions">
          ${entry.status === 'done' ? `
            <button class="pdf-dl-btn" onclick="downloadTask('${entry.taskId}','mono')">译文</button>
            <button class="pdf-dl-btn" onclick="downloadTask('${entry.taskId}','dual')">对照</button>
          ` : ''}
          ${entry.status !== 'translating' ? `<button class="pdf-file-remove" onclick="removePdfFile(${idx})">✕</button>` : `<button class="pdf-cancel-btn" onclick="cancelTranslation(${idx})">${entry.cancelling ? '取消中...' : '取消翻译'}</button>`}
        </div>
      </div>
      ${canEdit ? `
      <div class="pdf-file-row-config">
        <div class="pdf-file-lang">
          ${langSelect('langIn', entry.langIn)} <span class="pdf-lang-arrow-sm">→</span> ${langSelect('langOut', entry.langOut)}
        </div>
        <label class="pdf-pure-label">
          <input type="checkbox" class="pdf-pure-check" ${entry.pureMode ? 'checked' : ''}> Infoxmed 模型
        </label>
        <label class="pdf-pure-label">
          <input type="checkbox" class="pdf-enhanced-check" ${entry.enhancedMode ? 'checked' : ''}> DeepSeek API
        </label>
      </div>
      ` : ''}
      ${entry.status === 'translating' ? `
        <div class="pdf-progress-bar"><div class="pdf-progress-fill" style="width:${entry.progress || 10}%"></div></div>
        <span class="pdf-progress-info">${entry.progressText || '翻译中...'}</span>
      ` : ''}
      ${entry.status === 'error' ? `<span class="pdf-file-error">${entry.errorMsg || '翻译失败'}</span>` : ''}
    `;
    container.appendChild(div);

    // 绑定配置变更事件
    if (canEdit) {
      const selects = div.querySelectorAll('.pdf-inline-select');
      selects.forEach(sel => {
        sel.addEventListener('change', () => {
          const field = sel.dataset.field;
          entry[field] = sel.value;
        });
      });
      const pureCheck = div.querySelector('.pdf-pure-check');
      const enhancedCheck = div.querySelector('.pdf-enhanced-check');
      if (pureCheck) {
        pureCheck.addEventListener('change', () => {
          entry.pureMode = pureCheck.checked;
          if (pureCheck.checked && enhancedCheck) {
            entry.enhancedMode = false;
            enhancedCheck.checked = false;
          }
        });
      }
      if (enhancedCheck) {
        enhancedCheck.addEventListener('change', () => {
          entry.enhancedMode = enhancedCheck.checked;
          if (enhancedCheck.checked && pureCheck) {
            entry.pureMode = false;
            pureCheck.checked = false;
          }
        });
      }
    }
  });
}

function getStatusText(entry) {
  switch (entry.status) {
    case 'uploading': return entry.uploadProgress || '上传中…';
    case 'ready': return '✓ 就绪';
    case 'translating': return '翻译中';
    case 'cancelling': return '取消中…';
    case 'cancelled': return '已取消';
    case 'done': return '✓ 完成';
    case 'error': return '✕ 失败';
    default: return '';
  }
}

function updateTranslateBtn() {
  const hasReady = pdfFiles.some(f => f.status === 'ready');
  $('#pdfTranslateBtn').disabled = !hasReady;
}

async function cancelTranslation(idx) {
  const entry = pdfFiles[idx];
  if (!entry || entry.status !== 'translating' || !entry.taskId || entry.cancelling) return;
  entry.cancelling = true;
  renderPdfFileList();
  try {
    const res = await fetch(`/api/translate/${entry.taskId}/cancel`, { method: 'POST' });
    const data = await res.json();
    if (!data.success) {
      entry.cancelling = false;
      renderPdfFileList();
      showToast(data.error || '取消失败');
    }
    // 成功后保持「取消中」，轮询会收到 cancelled 状态
  } catch (e) {
    entry.cancelling = false;
    renderPdfFileList();
    showToast('取消失败：网络错误');
  }
}

function removePdfFile(idx) {
  const entry = pdfFiles[idx];
  if (entry.pollInterval) clearInterval(entry.pollInterval);
  if (entry.file._uploadXhr) try { entry.file._uploadXhr.abort(); } catch (e) {}
  if (entry.uploadId) {
    fetch('/api/upload/' + entry.uploadId, { method: 'DELETE' }).catch(() => {});
  }
  pdfFiles.splice(idx, 1);
  renderPdfFileList();
  updateTranslateBtn();
}

function uploadPdfFileEntry(entry) {
  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/api/upload', true);
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) {
      entry.uploadProgress = `上传 ${((e.loaded / e.total) * 100).toFixed(0)}%`;
      renderPdfFileList();
    }
  };
  xhr.onload = () => {
    let data = null;
    try { data = JSON.parse(xhr.responseText); } catch (e) {}
    if (xhr.status >= 200 && xhr.status < 300 && data && data.success) {
      entry.uploadId = data.upload_id;
      entry.status = 'ready';
      // 自动检测语言
      detectLanguage(entry);
    } else {
      entry.status = 'error';
      entry.errorMsg = '上传失败：' + ((data && data.error) || 'HTTP ' + xhr.status);
    }
    renderPdfFileList();
    updateTranslateBtn();
  };
  xhr.onerror = () => {
    entry.status = 'error';
    entry.errorMsg = '上传失败：网络错误';
    renderPdfFileList();
    updateTranslateBtn();
  };
  const fd = new FormData();
  fd.append('file', entry.file);
  xhr.send(fd);
  entry.file._uploadXhr = xhr;
}

async function detectLanguage(entry) {
  try {
    const res = await fetch('/api/detect-language', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ upload_id: entry.uploadId }),
    });
    const data = await res.json();
    if (data.success && data.lang) {
      entry.langIn = data.lang;
      // 自动设置目标语言：源语言是中文则翻译为英文，否则翻译为中文
      if (data.lang === 'zh' || data.lang === 'zh-TW') {
        entry.langOut = 'en';
      } else {
        entry.langOut = 'zh';
      }
      renderPdfFileList();
    }
  } catch (e) { /* 检测失败不影响使用 */ }
}

function authJsonHeaders() {
  const headers = { 'Content-Type': 'application/json' };
  const token = localStorage.getItem('ky_user_token');
  if (token) headers['Authorization'] = 'Bearer ' + token;
  return headers;
}

async function startAllTranslations() {
  const readyFiles = pdfFiles.filter(f => f.status === 'ready');
  if (readyFiles.length === 0) return;
  $('#pdfTranslateBtn').disabled = true;
  $('#pdfTranslateBtn').textContent = '翻译中...';
  $('#pdfError').classList.add('hidden');

  for (const entry of readyFiles) {
    try {
      const res = await fetch('/api/translate', {
        method: 'POST',
        headers: authJsonHeaders(),
        body: JSON.stringify({
          upload_id: entry.uploadId,
          lang_in: entry.langIn,
          lang_out: entry.langOut,
          pure_mode: false,
          enhanced_mode: entry.enhancedMode,
        }),
      });
      const data = await res.json();
      if (!data.success) throw new Error(data.error || '创建任务失败');
      entry.taskId = data.task_id;
      entry.uploadId = null;
      entry.status = 'translating';
      entry.progress = 10;
      entry.progressText = '正在翻译...';
      pollFileTranslation(entry);
    } catch (err) {
      entry.status = 'error';
      entry.errorMsg = err.message;
    }
  }
  renderPdfFileList();
  checkAllDone();
}

function pollFileTranslation(entry) {
  entry.pollInterval = setInterval(async () => {
    try {
      const res = await fetch(`/api/translate/${entry.taskId}/status`);
      const data = await res.json();
      if (data.status === 'done') {
        clearInterval(entry.pollInterval);
        entry.status = 'done';
        entry.progress = 100;
        renderPdfFileList();
        checkAllDone();
      } else if (data.status === 'cancelled') {
        clearInterval(entry.pollInterval);
        entry.status = 'cancelled';
        entry.progressText = '';
        renderPdfFileList();
        checkAllDone();
      } else if (data.status === 'error') {
        clearInterval(entry.pollInterval);
        entry.status = 'error';
        entry.errorMsg = data.error || '翻译失败';
        renderPdfFileList();
        checkAllDone();
      } else {
        const p = data.progress;
        if (p && p.total) {
          const ratio = Math.min(p.current / p.total, 1);
          entry.progress = 10 + ratio * 85;
          entry.progressText = `${p.current} / ${p.total} 页`;
        }
        renderPdfFileList();
      }
    } catch (e) {
      clearInterval(entry.pollInterval);
      entry.status = 'error';
      entry.errorMsg = '网络错误';
      renderPdfFileList();
      checkAllDone();
    }
  }, 2000);
}

function checkAllDone() {
  const active = pdfFiles.some(f => f.status === 'translating');
  if (!active) {
    $('#pdfTranslateBtn').disabled = false;
    $('#pdfTranslateBtn').textContent = '开始翻译';
    const doneCount = pdfFiles.filter(f => f.status === 'done').length;
    if (doneCount > 0) showToast(`${doneCount} 个文件翻译完成`);
    renderPdfFileList();
    loadTranslateHistory();
  }
}

async function loadTranslateHistory() {
  const el = $('#translateHistory');
  if (!el) return;
  try {
    const headers = {};
    const token = localStorage.getItem('ky_user_token');
    if (token) headers['Authorization'] = 'Bearer ' + token;
    const res = await fetch('/api/history', { headers });
    const data = await res.json();
    if (data.need_login) {
      el.innerHTML = '<div class="history-empty">登录后查看翻译记录</div>';
      return;
    }
    renderTranslateHistory(data.history || []);
  } catch (e) {
    el.innerHTML = '<div class="history-empty">暂无翻译记录</div>';
  }
}

function renderTranslateHistory(list) {
  const el = $('#translateHistory');
  if (!list.length) {
    el.innerHTML = '<div class="history-empty">暂无翻译记录</div>';
    return;
  }
  el.innerHTML = list.map(h => `
    <div class="th-item" title="${escapeHtml(h.filename)}">
      <div class="th-name">${escapeHtml(h.filename)}</div>
      <div class="th-meta">${escapeHtml(h.created_at || '')} · ${h.size_kb || 0}KB</div>
      <div class="th-actions">
        <button class="pdf-dl-btn" onclick="downloadTask('${escapeHtml(h.task_id)}','mono')">译文</button>
        <button class="pdf-dl-btn" onclick="downloadTask('${escapeHtml(h.task_id)}','dual')">对照</button>
      </div>
    </div>
  `).join('');
}

function downloadTask(taskId, kind) {
  const a = document.createElement('a');
  a.href = `/api/translate/${taskId}/${kind}`;
  a.rel = 'noopener';
  document.body.appendChild(a);
  a.click();
  setTimeout(() => { try { a.remove(); } catch (e) {} }, 1000);
}

function downloadAllCompleted() {
  const doneFiles = pdfFiles.filter(f => f.status === 'done' && f.taskId);
  doneFiles.forEach((entry, i) => {
    setTimeout(() => downloadTask(entry.taskId, 'mono'), i * 500);
  });
}

function showPdfError(msg) {
  $('#pdfError').classList.remove('hidden');
  $('#pdfErrorText').textContent = msg;
  $('#pdfTranslateBtn').disabled = false;
  $('#pdfTranslateBtn').textContent = '开始翻译';
}

// ========== Speech-to-Text Tool ==========
function initSttTool() {
  const zone = $('#sttUploadZone');
  const fileInput = $('#sttFileInput');

  zone.addEventListener('click', () => fileInput.click());
  zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('dragover'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
  zone.addEventListener('drop', (e) => {
    e.preventDefault(); zone.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file) selectSttFile(file);
  });
  fileInput.addEventListener('change', (e) => { if (e.target.files[0]) selectSttFile(e.target.files[0]); });
  $('#sttFileRemove').addEventListener('click', clearSttFile);
  $('#sttStartBtn').addEventListener('click', startTranscription);
  $('#sttToolBackBtn').addEventListener('click', showChatView);
  const landingStt = $('#landingSttTool');
  if (landingStt) {
    landingStt.addEventListener('click', () => {
      if (landingStt.classList.contains('disabled')) return;
      showToolPage('stt');
    });
  }

  // 检测 STT 功能可用性
  checkSttAvailability();
}

async function checkSttAvailability() {
  const card = $('#landingSttTool');
  if (!card) return;
  try {
    const res = await fetch('/api/stt/config');
    const config = await res.json();

    if (!config.available) {
      card.classList.add('disabled');
    } else if (config.device === 'cpu') {
      const desc = card.querySelector('.suggestion-text span');
      desc.textContent = '上传音频/视频文件，AI 自动转写为文字和字幕（CPU 模式）';
    }
  } catch (e) {
    // 接口不可达时隐藏工具卡片
    card.classList.add('disabled');
  }
}

function selectSttFile(file) {
  const allowedExts = ['.mp3', '.wav', '.flac', '.m4a', '.mp4', '.avi', '.mkv', '.webm', '.ogg', '.wma'];
  const ext = '.' + file.name.split('.').pop().toLowerCase();
  if (!allowedExts.includes(ext)) { showToast('不支持的文件格式'); return; }
  if (file.size > 50 * 1024 * 1024) { showToast('文件大小不能超过 50MB'); return; }
  selectedSttFile = file;
  $('#sttFileName').textContent = file.name;
  $('#sttFileInfo').classList.remove('hidden');
  $('#sttUploadZone').classList.add('hidden');
  $('#sttStartBtn').disabled = false;
  $('#sttResults').classList.add('hidden');
  $('#sttError').classList.add('hidden');
}

function clearSttFile() {
  selectedSttFile = null;
  $('#sttFileInput').value = '';
  $('#sttFileInfo').classList.add('hidden');
  $('#sttUploadZone').classList.remove('hidden');
  $('#sttStartBtn').disabled = true;
  $('#sttResults').classList.add('hidden');
  $('#sttError').classList.add('hidden');
}

async function startTranscription() {
  if (!selectedSttFile) return;
  $('#sttResults').classList.add('hidden');
  $('#sttError').classList.add('hidden');
  $('#sttProgress').classList.remove('hidden');
  $('#sttStartBtn').disabled = true;
  $('#sttStartBtn').textContent = '转写中...';
  $('#sttProgressFill').style.width = '5%';
  $('#sttProgressText').textContent = '正在上传文件...';

  const formData = new FormData();
  formData.append('file', selectedSttFile);
  formData.append('language', $('#sttLanguage').value);

  try {
    const res = await fetch('/api/transcribe', { method: 'POST', body: formData });
    const data = await res.json();
    if (!data.success) throw new Error(data.error || '上传失败');
    sttTaskId = data.task_id;
    $('#sttProgressFill').style.width = '10%';
    $('#sttProgressText').textContent = '正在转写，请稍候...';
    pollTranscriptionStatus();
  } catch (err) {
    showSttError(err.message);
  }
}

function pollTranscriptionStatus() {
  sttPollInterval = setInterval(async () => {
    try {
      const res = await fetch(`/api/transcribe/${sttTaskId}/status`);
      const data = await res.json();
      if (data.status === 'done') {
        clearInterval(sttPollInterval);
        $('#sttProgressFill').style.width = '100%';
        $('#sttProgressText').textContent = '转写完成！';
        setTimeout(() => showSttResults(data), 500);
      } else if (data.status === 'error') {
        clearInterval(sttPollInterval);
        showSttError(data.error || '转写失败，请重试');
      } else {
        const progress = Math.max(10, data.progress || 10);
        $('#sttProgressFill').style.width = progress + '%';
        $('#sttProgressText').textContent = `正在转写... ${progress}%`;
      }
    } catch (e) {
      clearInterval(sttPollInterval);
      showSttError('网络错误，请检查连接');
    }
  }, 2000);
}

function showSttResults(data) {
  $('#sttProgress').classList.add('hidden');
  $('#sttResults').classList.remove('hidden');
  $('#sttStartBtn').disabled = false;
  $('#sttStartBtn').textContent = '开始转写';

  const langName = data.language || '未知';
  const duration = data.duration ? formatDuration(data.duration) : '--';
  $('#sttResultsMeta').innerHTML = `<span>语言: ${langName}</span> · <span>时长: ${duration}</span>`;

  const segments = data.segments || [];
  let html = '';
  segments.forEach(seg => {
    html += `<div class="stt-segment">
      <span class="stt-timestamp">${formatSttTs(seg.start)}</span>
      <span class="stt-text">${escapeHtml(seg.text)}</span>
    </div>`;
  });
  $('#sttResultsText').innerHTML = html;

  $('#sttDownloadTxt').onclick = () => window.open(`/api/transcribe/${sttTaskId}/txt`, '_blank');
  $('#sttDownloadSrt').onclick = () => window.open(`/api/transcribe/${sttTaskId}/srt`, '_blank');
  showToast('转写完成');
}

function showSttError(msg) {
  $('#sttProgress').classList.add('hidden');
  $('#sttError').classList.remove('hidden');
  $('#sttErrorText').textContent = msg;
  $('#sttStartBtn').disabled = false;
  $('#sttStartBtn').textContent = '开始转写';
}

function formatDuration(seconds) {
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = Math.floor(seconds % 60);
  if (h > 0) return `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  return `${m}:${String(s).padStart(2, '0')}`;
}

function formatSttTs(seconds) {
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

// ========== Auth ==========
function initAuth() {
  const token = localStorage.getItem('ky_user_token');
  if (!token) return;
  fetch('/api/user', {
    headers: { 'Authorization': 'Bearer ' + token }
  }).then(res => res.json()).then(data => {
    if (data.success) {
      currentUser = { ...data.user, token };
      updateAuthUI();
    } else {
      localStorage.removeItem('ky_user_token');
    }
  }).catch(() => {
    // 网络错误时不清除token，下次再试
  });
}

function updateAuthUI() {
  if (currentUser) {
    const initial = currentUser.nickname ? currentUser.nickname[0].toUpperCase() : currentUser.email[0].toUpperCase();
    $('#avatarBtn span').textContent = initial;
    $('#loginStatusText').textContent = currentUser.nickname + ' (' + currentUser.email + ')';
    $('#accountActionText').textContent = '账户信息';
    const logoutBtn = $('#logoutBtn');
    if (logoutBtn) logoutBtn.classList.remove('hidden');
  } else {
    $('#avatarBtn span').textContent = 'S';
    $('#loginStatusText').textContent = '当前未登录';
    $('#accountActionText').textContent = '登录 / 注册';
    const logoutBtn = $('#logoutBtn');
    if (logoutBtn) logoutBtn.classList.add('hidden');
  }
}

function openAuthModal(tab) {
  $('#loginOverlay').classList.remove('hidden');
  hideAuthError();
  switchAuthTab(tab || 'login');
}

function switchAuthTab(tab) {
  $$('.login-tab').forEach(t => t.classList.toggle('active', t.dataset.tab === tab));
  $('#loginForm').classList.toggle('hidden', tab !== 'login');
  $('#registerForm').classList.toggle('hidden', tab !== 'register');
  hideAuthError();
}

function showAuthError(msg) {
  const el = $('#authError');
  el.textContent = msg;
  el.classList.remove('hidden');
}

function hideAuthError() {
  $('#authError').classList.add('hidden');
}

async function handleLogin() {
  const email = $('#loginEmail').value.trim();
  const password = $('#loginPassword').value;
  if (!email) { $('#loginEmail').focus(); return; }
  if (!password) { $('#loginPassword').focus(); return; }
  hideAuthError();

  try {
    const res = await fetch('/api/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ email, password }),
    });
    const data = await res.json();
    if (data.success) {
      currentUser = { ...data.user, token: data.token };
      localStorage.setItem('ky_user_token', data.token);
      $('#loginOverlay').classList.add('hidden');
      $('#loginEmail').value = '';
      $('#loginPassword').value = '';
      updateAuthUI();
      showToast('登录成功');
      loadTranslateHistory();
    } else {
      showAuthError(data.error || '登录失败');
    }
  } catch (e) {
    showAuthError('网络错误，请稍后重试');
  }
}

async function handleRegister() {
  const nickname = $('#regNickname').value.trim();
  const email = $('#regEmail').value.trim();
  const password = $('#regPassword').value;
  const confirm = $('#regPasswordConfirm').value;

  if (!nickname) { $('#regNickname').focus(); return; }
  if (!email) { $('#regEmail').focus(); return; }
  if (!password) { $('#regPassword').focus(); return; }
  if (password.length < 6) { showAuthError('密码至少6位'); return; }
  if (password !== confirm) { showAuthError('两次密码输入不一致'); return; }
  hideAuthError();

  try {
    const res = await fetch('/api/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ nickname, email, password }),
    });
    const data = await res.json();
    if (data.success) {
      currentUser = { ...data.user, token: data.token };
      localStorage.setItem('ky_user_token', data.token);
      $('#loginOverlay').classList.add('hidden');
      $('#regNickname').value = '';
      $('#regEmail').value = '';
      $('#regPassword').value = '';
      $('#regPasswordConfirm').value = '';
      updateAuthUI();
      showToast('注册成功');
      loadTranslateHistory();
    } else {
      showAuthError(data.error || '注册失败');
    }
  } catch (e) {
    showAuthError('网络错误，请稍后重试');
  }
}

async function handleLogout() {
  if (!currentUser) return;
  try {
    await fetch('/api/logout', {
      method: 'POST',
      headers: { 'Authorization': 'Bearer ' + currentUser.token },
    });
  } catch (e) { /* ignore */ }
  currentUser = null;
  localStorage.removeItem('ky_user_token');
  updateAuthUI();
  loadTranslateHistory();
  $('#settingsOverlay').classList.add('hidden');
  showToast('已退出登录');
}

// ========== Dynamic Greeting ==========
function initDynamicGreeting() {
  const h = new Date().getHours();
  let greeting;
  if (h < 6) greeting = '夜深了，';
  else if (h < 12) greeting = '早上好，';
  else if (h < 18) greeting = '下午好，';
  else greeting = '晚上好，';

  const title = $('#landingTitle');
  if (title) title.textContent = greeting + '我是医学云译';

  // Animate suggestion cards on load
  $$('.suggestion-card').forEach((card, i) => {
    card.style.opacity = '0';
    card.style.transform = 'translateY(16px)';
    setTimeout(() => {
      card.style.transition = 'opacity 0.4s ease, transform 0.4s ease';
      card.style.opacity = '1';
      card.style.transform = 'translateY(0)';
    }, 100 + i * 80);
  });
}

// ========== Conversation Rename ==========
function initRename(el, chatId) {
  const span = el.querySelector('span');
  if (!span) return;
  let clicks = 0;
  let timer = null;
  el.addEventListener('click', (e) => {
    if (e.target.closest('.delete-btn')) return;
    clicks++;
    if (clicks === 1) {
      timer = setTimeout(() => { clicks = 0; }, 300);
    } else if (clicks === 2) {
      clearTimeout(timer);
      clicks = 0;
      startRename(span, chatId);
    }
  });
}

function startRename(span, chatId) {
  const oldText = span.textContent;
  const input = document.createElement('input');
  input.type = 'text';
  input.value = oldText;
  input.className = 'rename-input';
  span.replaceWith(input);
  input.focus();
  input.select();

  const finish = () => {
    const newText = input.value.trim() || oldText;
    const newSpan = document.createElement('span');
    newSpan.textContent = newText;
    input.replaceWith(newSpan);
    // Save rename to conversations metadata
    if (!conversations._meta) conversations._meta = {};
    conversations._meta[chatId] = { title: newText };
    saveConversations();
  };

  input.addEventListener('blur', finish);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') { e.preventDefault(); input.blur(); }
    if (e.key === 'Escape') { input.value = oldText; input.blur(); }
  });
}
