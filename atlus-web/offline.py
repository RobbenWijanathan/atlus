"""Create a self-contained local fallback file. No models, server or network required."""
from pathlib import Path
root=Path(__file__).resolve().parent
def read(name):
    return (root/name).read_text(encoding='utf8')
html=read('index.html').replace('<link rel="stylesheet" href="style.css">','<style>'+read('style.css')+'</style>')
for file in ['directions.js','benchmark.js','library.js','context.js','samples.js','app.js','metro.js']:
    text=read(file)
    assert '</script' not in text.lower()
    html=html.replace(f'<script src="{file}"></script>','<script>'+text+'</script>')
(root/'Atlus Offline.html').write_text(html,encoding='utf8')
