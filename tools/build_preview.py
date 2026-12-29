"""Build the self-contained, offline HTML interface preview from the live app."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
static=ROOT/'app'/'static'
html=(static/'index.html').read_text(encoding='utf-8')
css=(static/'styles.css').read_text(encoding='utf-8')
js=(static/'app.js').read_text(encoding='utf-8')
html=html.replace('<link rel="stylesheet" href="/static/styles.css">', '<style>\n'+css+'\n</style>')
html=html.replace('<script src="/static/app.js" defer></script>', '')
html=html.replace('</body>', '<script>window.LENSLAB_PREVIEW = true;\n'+js+'\n</script>\n</body>')
(ROOT/'preview.html').write_text(html, encoding='utf-8')
