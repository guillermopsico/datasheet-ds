# datasheet-ds

Buscador y comparador **determinista** de datasheets PDF.

Pensado para **Samsung Galaxy S25 FE**, pero **usable en cualquier smartphone
Android** con Termux (y también en Linux de escritorio).

No usa ningún LLM generativo → **no alucina**. Extrae el texto con `pdftotext` y
recupera los **pasajes reales** por similitud de embeddings (`nomic-embed-text`,
768d). Cada resultado trae **archivo + página**. Mismo query → mismo resultado.

> Idea: para DATOS exactos conviene código determinista, no un LLM chico (que
> alucina). Acá el "modelo" solo embebe para **buscar**, nunca para redactar la
> respuesta.

## Por qué no revienta (OOM)

Un intento previo voló por el lmkd (low-memory killer): cargaba **bge-m3 (2 GB)**
por GPU indexando muchos PDFs juntos. Acá:
- **nomic-embed (84 MB)** en vez de bge-m3.
- **un PDF por vez**, en **lotes** de 48 pasajes.
- **GPU (Vulkan) por defecto** — seguro porque el modelo es chico; `--cpu` si hace falta.

## Uso

```
ds index [pdf-o-carpeta] [--mod NOMBRE]   # indexa (GPU; --cpu para forzar CPU)
ds buscar "pregunta" [-k 5] [--mod NAME]  # pasajes reales + archivo + página
ds comparar "feature" mod1 mod2 ...       # mejor pasaje de cada módulo, lado a lado
ds list                                   # módulos indexados
ds borrar <mod>                           # saca un módulo del índice
```

`ds index` sin argumento usa la carpeta por defecto **`/sdcard/Download/datasheet`**
(cambiable con la variable `DS_DIR`). El nombre del módulo sale del archivo, sin el
sufijo `_datasheet`.

Ejemplos:
```
ds index                                  # indexa todos los PDF de la carpeta default
ds buscar "soporta banda B28 700 MHz"
ds comparar "bandas LTE soportadas" QUECTEL_BG96 SIMCOM_SIM7670G
```

## Requisitos (Termux)

Corre **nativo en Termux** (y también en el proot Debian; el script es portable).
Necesita en Termux:
- `pdftotext` (poppler) → `pkg install poppler`
- `numpy` → `pkg install python-numpy`
- `llama-cpp` + `llama-cpp-backend-vulkan` (GPU) y el modelo
  `~/Models/nomic-embed-text-v1.5.Q4_K_M.gguf` (84 MB).

Instalación: copiar `ds.py` a `~/datasheet-ds/` y `bin/ds` a `$PREFIX/bin/ds`.

## Notas

- PDFs **escaneados** (solo imagen) no traen texto → haría falta OCR (no incluido).
- El índice vive en `index.db` (SQLite, fuera de git). Los PDF tampoco van al repo.
- Determinista = recupera, no genera. Si querés una respuesta **redactada**, pasá
  los pasajes citados a un modelo grande/cloud; el núcleo queda verificable.
