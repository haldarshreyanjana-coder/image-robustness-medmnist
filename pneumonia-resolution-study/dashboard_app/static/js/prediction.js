(() => {
  const choice = document.getElementById('modelChoice');
  const resolution = document.getElementById('singleResolution');
  if (choice && resolution) {
    const sync = () => { resolution.hidden = choice.value === 'all'; };
    choice.addEventListener('change', sync); sync();
  }
  const input = document.getElementById('xrayInput');
  if (input) input.addEventListener('change', () => {
    const file = input.files && input.files[0];
    const title = document.getElementById('uploadTitle');
    const hint = document.getElementById('uploadHint');
    const wrap = document.getElementById('previewWrap');
    if (!file) return;
    title.textContent = file.name;
    hint.textContent = `${(file.size / 1024 / 1024).toFixed(2)} MB · selected for local inference`;
    if (file.type === 'image/png' || file.type === 'image/jpeg') {
      const img = document.getElementById('imagePreview');
      if (img.dataset.objectUrl) URL.revokeObjectURL(img.dataset.objectUrl);
      img.dataset.objectUrl = URL.createObjectURL(file); img.src = img.dataset.objectUrl;
      document.getElementById('previewName').textContent = file.name; wrap.hidden = false;
    } else { wrap.hidden = true; }
  });
})();
