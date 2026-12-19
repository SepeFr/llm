# MiniPLE — Track A Presentation Slides

Per vedere le slide apri [main.pdf](main.pdf). Il PDF incorpora i font.

Per modificarle apri [main.tex](main.tex). Ogni ambiente `frame` corrisponde a una slide.
I diagrammi TikZ e le tabelle sono nel sorgente. Il grafico delle curve è
[un PNG](slide_images/light_png/07_curves_3b_real.png). Mantieni la struttura delle cartelle.

## Compilazione

Usa **LuaLaTeX** con Beamer, fontspec, TikZ e booktabs. Dalla radice del progetto esegui

```sh
cd slides
latexmk -lualatex main.tex
```

In alternativa, dalla cartella `slides` esegui due volte `lualatex main.tex`.
Prima di condividere le modifiche, controlla il nuovo `main.pdf` e includilo insieme al sorgente.

## Aggiornare il grafico dei risultati (facoltativo)

Il PNG è già incluso. Per rigenerarlo dai [dati di validazione](data/val_curves_3b.json)
servono Python 3 e `rsvg-convert`. Dalla cartella `slides` esegui

```sh
python3 generate_slide_svgs.py
rsvg-convert -z 2 slide_svgs/light/07_curves_3b_real.svg -o slide_images/light_png/07_curves_3b_real.png
latexmk -lualatex main.tex
```

Le etichette delle curve sono in `make_07_curves_3b_real` nel generatore.
I tempi di training sono nel frame `Results` di `main.tex`. Per Webb sono
ore di training attivo, esclusa la pausa per il riavvio.

## Font

Il PDF attuale usa Latin Modern Sans. Per passare ad Atkinson Hyperlegible Next,
rimuovi i commenti `%%` dall'intero blocco `\setsansfont` all'inizio di `main.tex`,
inclusa la parentesi finale. LuaLaTeX legge i quattro file in [static/](static/)
senza installarli nel sistema. [Licenza SIL OFL](OFL.txt).
