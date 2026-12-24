const theme = document.querySelector('#theme')
const preference = matchMedia('(prefers-color-scheme: dark)')
document.addEventListener('DOMContentLoaded', () => {
  function start(v) {
    v.muted = true
    v.play().catch(() => {})
  }
  const observer = 'IntersectionObserver' in window && new IntersectionObserver(entries => {
    for (const entry of entries) {
      if (entry.isIntersecting && entry.target.paused) start(entry.target)
    }
  })
  for (const video of document.querySelectorAll('video')) {
    start(video)
    if (observer) observer.observe(video)
  }
})

function setTheme(dark) {
  document.documentElement.classList.toggle('dark', dark)
  theme.setAttribute('aria-pressed', dark)
}

setTheme(preference.matches)
preference.onchange = event => setTheme(event.matches)
theme.onclick = () => setTheme(!document.documentElement.classList.contains('dark'))

const dialog = document.querySelector('dialog')
const zoom = document.querySelector('#zoom')
const viewport = dialog.querySelector('.viewport')
const preview = viewport.querySelector('img')

function setZoom(active) {
  viewport.classList.toggle('zoomed', active)
  zoom.setAttribute('aria-pressed', active)
  viewport.scrollTo(0, 0)
}

for (const link of document.querySelectorAll('.expand')) {
  link.onclick = event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey) return
    event.preventDefault()
    const img = link.querySelector('img')
    preview.src = img.currentSrc || img.src
    preview.alt = img.alt
    document.querySelector('#caption').textContent = img.alt
    dialog.showModal()
    setZoom(false)
  }
}

zoom.onclick = () => setZoom(!viewport.classList.contains('zoomed'))
document.querySelector('#close').onclick = () => dialog.close()
dialog.onclick = event => {
  if (event.target === dialog) dialog.close()
}
