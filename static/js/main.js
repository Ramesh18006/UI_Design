/* ============================================================
   PenPix — main.js
   Handles: upload preview, drag-drop, cancel upload,
            sidebar project search, and copy code.
   ============================================================ */

/* ---- Helper: Show a toast notification ---- */
function showToast(message) {
  const existing = document.querySelector('.toast');
  if (existing) existing.remove();

  const toast = document.createElement('div');
  toast.className = 'toast';
  toast.textContent = message;
  document.body.appendChild(toast);

  setTimeout(() => toast.classList.add('show'), 10);
  setTimeout(() => {
    toast.classList.remove('show');
    setTimeout(() => toast.remove(), 400);
  }, 3000);
}

/* ---- Interactive Dot-Grid Mouse Glow ---- */
function initGridGlow() {
  const grids = document.querySelectorAll(
    '.main-content.dot-grid, .auth-page.dot-grid, .loading-page.dot-grid, .results-main.dot-grid'
  );
  grids.forEach((grid) => {
    grid.addEventListener('mousemove', (e) => {
      const rect = grid.getBoundingClientRect();
      const x = e.clientX - rect.left + grid.scrollLeft;
      const y = e.clientY - rect.top + grid.scrollTop;
      grid.style.setProperty('--gx', `${x}px`);
      grid.style.setProperty('--gy', `${y}px`);
    });

    grid.addEventListener('mouseleave', () => {
      grid.style.setProperty('--gx', '-999px');
      grid.style.setProperty('--gy', '-999px');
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

/* ---- Image Upload Preview + Cancel Button ---- */
function initUploadZone() {
  const zone      = document.getElementById('upload-zone');
  const input     = document.getElementById('sketch-input');
  const preview   = document.getElementById('image-preview');
  const label     = document.getElementById('upload-label-text');
  const btn       = document.getElementById('analyze-btn');
  const cancelBtn = document.getElementById('cancel-upload-btn');

  if (!zone || !input) return;

  const defaultLabel = 'Drop your sketch here, or click to browse';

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

  if (cancelBtn) {
    cancelBtn.addEventListener('click', () => {
      input.value = '';
      preview.src = '';
      preview.style.display = 'none';
      if (label) label.textContent = defaultLabel;
      if (btn) btn.disabled = true;
      cancelBtn.style.display = 'none';
    });
  }

  function showPreview(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
      preview.src = e.target.result;
      preview.style.display = 'block';
      if (label) label.textContent = file.name;
      if (btn) btn.disabled = false;
      if (cancelBtn) cancelBtn.style.display = 'inline-flex';
    };
    reader.readAsDataURL(file);
  }
}

/* ---- Copy Code Button ---- */
function initCopyBtn() {
  const copyBtn  = document.getElementById('copy-code-btn');
  const codeElem = document.getElementById('generated-code');

  if (!copyBtn || !codeElem) return;

  copyBtn.addEventListener('click', () => {
    const text = codeElem.textContent;
    navigator.clipboard.writeText(text).then(() => {
      copyBtn.textContent = 'Copied';
      showToast('Code copied to clipboard.');
      setTimeout(() => {
        copyBtn.textContent = 'Copy';
      }, 2000);
    }).catch(() => {
      showToast('Copy failed. Please select and copy manually.');
    });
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
      btn.textContent = 'Analyzing...';
    }
    const overlay = document.getElementById('page-overlay');
    if (overlay) overlay.classList.add('active');
  });
}

/* ---- Run everything on page load ---- */
document.addEventListener('DOMContentLoaded', () => {
  initGridGlow();
  initProjectSearch();
  initUploadZone();
  initCopyBtn();
  initSlider();
  initAnalyzeForm();

  const overlay = document.getElementById('page-overlay');
  if (overlay) {
    setTimeout(() => overlay.classList.remove('active'), 40);
  }
});
