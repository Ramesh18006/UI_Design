/* ============================================================
   PenPix — main.js
   Handles: Light/Dark mode toggle, upload preview, drag-drop,
            sidebar project search, copy code, and HITL edits.
   ============================================================ */

/* ---- Helper: Show a toast notification ---- */
function showToast(message, type = 'success') {
  const existing = document.querySelector('.toast');
  if (existing) existing.remove();

  const toast = document.createElement('div');
  toast.className = `toast ${type}`;
  toast.textContent = message;
  document.body.appendChild(toast);

  setTimeout(() => toast.classList.add('show'), 10);
  setTimeout(() => {
    toast.classList.remove('show');
    setTimeout(() => toast.remove(), 400);
  }, 3000);
}

/* ---- Light / Dark Theme Toggle ---- */
function initThemeToggle() {
  const btns = document.querySelectorAll('[data-theme-toggle]');
  const updateButtons = (theme) => {
    btns.forEach((btn) => {
      btn.textContent = theme === 'dark' ? '☀️ Light' : '🌙 Dark';
      btn.title = theme === 'dark' ? 'Switch to Light Mode' : 'Switch to Dark Mode';
    });
  };

  const current = document.documentElement.getAttribute('data-theme') || 'light';
  updateButtons(current);

  btns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const active = document.documentElement.getAttribute('data-theme') || 'light';
      const next = active === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', next);
      localStorage.setItem('penpix-theme', next);
      updateButtons(next);
    });
  });
}

/* ---- Live Sidebar Project Search ---- */
function initProjectSearch() {
  const searchInput = document.getElementById('project-search-input');
  const items = document.querySelectorAll('.project-item');
  if (!searchInput || !items.length) return;

  searchInput.addEventListener('input', () => {
    const q = searchInput.value.trim().toLowerCase();
    items.forEach((item) => {
      const name = item.querySelector('.project-name')?.textContent.toLowerCase() || '';
      item.style.display = name.includes(q) ? 'flex' : 'none';
    });
  });
}

/* ---- Image Upload Preview ---- */
function initUploadZone() {
  const zone    = document.getElementById('upload-zone');
  const input   = document.getElementById('sketch-input');
  const preview = document.getElementById('image-preview');
  const label   = document.getElementById('upload-label-text');
  const btn     = document.getElementById('analyze-btn');

  if (!zone || !input) return;

  input.addEventListener('change', () => {
    const file = input.files[0];
    if (file) showPreview(file);
  });

  zone.addEventListener('dragover', (e) => {
    e.preventDefault();
    zone.classList.add('drag-over');
  });

  zone.addEventListener('dragleave', () => {
    zone.classList.remove('drag-over');
  });

  zone.addEventListener('drop', (e) => {
    e.preventDefault();
    zone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
      const dt = new DataTransfer();
      dt.items.add(file);
      input.files = dt.files;
      showPreview(file);
    }
  });

  function showPreview(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
      preview.src = e.target.result;
      preview.style.display = 'block';
      if (label) label.textContent = file.name;
      if (btn) btn.disabled = false;
    };
    reader.readAsDataURL(file);
  }
}

/* ---- Sidebar Tab Switching ---- */
function initTabs() {
  const tabs = document.querySelectorAll('.tab-btn');
  tabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      tabs.forEach((t) => t.classList.remove('active'));
      tab.classList.add('active');
    });
  });
}

/* ---- Copy Code Button ---- */
function initCopyBtn() {
  const copyBtn  = document.getElementById('copy-code-btn');
  const codeElem = document.getElementById('generated-code');

  if (!copyBtn || !codeElem) return;

  copyBtn.addEventListener('click', () => {
    const text = codeElem.textContent;
    navigator.clipboard.writeText(text).then(() => {
      copyBtn.textContent = '✓ Copied!';
      copyBtn.classList.add('copied');
      showToast('Code copied to clipboard!');
      setTimeout(() => {
        copyBtn.textContent = '📋 Copy';
        copyBtn.classList.remove('copied');
      }, 2000);
    }).catch(() => {
      showToast('Copy failed — please select manually.', 'error');
    });
  });
}

/* ---- HITL Table: Track edits & serialize for form ---- */
function initHitlTable() {
  const form = document.getElementById('regenerate-form');
  if (!form) return;

  form.addEventListener('submit', () => {
    const rows = document.querySelectorAll('.hitl-table tbody tr');
    const components = [];
    rows.forEach((row) => {
      const cells = row.querySelectorAll('td[data-field]');
      const obj = {};
      cells.forEach((cell) => {
        obj[cell.dataset.field] = cell.textContent.trim();
      });
      components.push(obj);
    });
    const hidden = document.getElementById('components-json');
    if (hidden) hidden.value = JSON.stringify(components);
  });
}

/* ---- Confidence slider value display ---- */
function initSlider() {
  const slider  = document.getElementById('conf-slider');
  const display = document.getElementById('conf-value');
  if (!slider || !display) return;

  slider.addEventListener('input', () => {
    display.textContent = parseFloat(slider.value).toFixed(2);
  });
}

/* ---- Analyze form submission with loading transition ---- */
function initAnalyzeForm() {
  const form = document.getElementById('analyze-form');
  const btn  = document.getElementById('analyze-btn');
  if (!form) return;

  form.addEventListener('submit', () => {
    if (btn) {
      btn.disabled = true;
      btn.innerHTML = '⏳ Analyzing...';
    }
    const overlay = document.getElementById('page-overlay');
    if (overlay) overlay.classList.add('active');
  });
}

/* ---- Run everything on page load ---- */
document.addEventListener('DOMContentLoaded', () => {
  initThemeToggle();
  initProjectSearch();
  initUploadZone();
  initTabs();
  initCopyBtn();
  initHitlTable();
  initSlider();
  initAnalyzeForm();

  const overlay = document.getElementById('page-overlay');
  if (overlay) {
    setTimeout(() => overlay.classList.remove('active'), 40);
  }
});
